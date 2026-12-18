"""Evaluate the immune model for one cell and target via run.py."""

import os
import numpy as np
import torch
import pyBigWig
import pandas as pd
import matplotlib.pyplot as plt

from pyfaidx import Fasta
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, roc_curve, auc

from .model import UNet1D


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Test chromosomes
CHR_TEST = [f"chr{i}" for i in range(16, 23)] + ["chrX"]

BIN_BP = 200
WINDOW_BP = 25600
OUT_BINS = WINDOW_BP // BIN_BP  # 128
STEP_BP = 6400  # 200bp step


BASE_TO_ROW = {b: i for i, b in enumerate("ACGT")}


def fetch_onehot(chrom: str, start: int, end: int) -> np.ndarray:
    """Return (4, L) one-hot for [start,end) on GRCh38. N -> all zeros."""
    seq = genome[chrom][start:end]
    arr = np.frombuffer(seq.encode("ascii"), dtype="S1")
    onehot = np.zeros((4, end - start), dtype=np.float32)
    for b, i in BASE_TO_ROW.items():
        onehot[i] = arr == b.encode("ascii")
    return onehot


def bw_values_safe(bw, chrom, start, end):
    v = np.array(bw.values(chrom, start, end), dtype=np.float32)
    return np.nan_to_num(v, nan=0.0)


def ytrue_from_binary200bw_intervals(label_bw, chrom, bin_bp=200):
    """
    Build y_true bins using intervals() (fast for sparse peaks).
    label_bw is 0/1 at basepair coords (chrom length in bp).
    Output: (n_bins,) float32 0/1 for bins [0, n_bins*200)
    """
    L = label_bw.chroms()[chrom]
    n_bins = L // bin_bp
    y = np.zeros(n_bins, dtype=np.float32)

    iv = label_bw.intervals(chrom)
    if iv is None:
        return y

    for s, e, v in iv:
        if v is None:
            continue
        if float(v) <= 0:
            continue
        b0 = int(s) // bin_bp
        b1 = (int(e) - 1) // bin_bp
        if b0 < 0:
            b0 = 0
        if b1 >= n_bins:
            b1 = n_bins - 1
        if b0 <= b1:
            y[b0 : b1 + 1] = 1.0
    return y


def infer_chr_bins(model, chrom, chrom_len_bp, dnase_bw, avg_bw, hist_bws):
    """
    Predict per-200bp bin for a whole chromosome.

    Feature layout MUST match training (7.4):
      seq(4) + dnase(1) + avg(1) + N_histone
      => feat_in = 2 + N_histone
      => total channels = 4 + feat_in

    Slide WINDOW_BP with step=200bp.
    We average predictions for bins covered multiple times.
    Returns y_pred_bins: (n_bins,) float32
    """
    model.eval()

    n_bins = chrom_len_bp // BIN_BP
    end_bp = n_bins * BIN_BP

    pred_sum = np.zeros(n_bins, dtype=np.float32)
    pred_cnt = np.zeros(n_bins, dtype=np.float32)

    max_start = end_bp - WINDOW_BP
    if max_start < 0:
        return np.zeros(n_bins, dtype=np.float32)

    starts = np.arange(0, max_start + 1, STEP_BP, dtype=np.int64)

    n_hist = len(hist_bws)
    feat_in = 2 + n_hist
    C = 4 + feat_in  # total channels

    for st_i in tqdm(range(0, len(starts), BATCH_WIN), desc=f"Infer {chrom}", leave=False):
        batch_starts = starts[st_i : st_i + BATCH_WIN]
        B = len(batch_starts)

        X = np.zeros((B, C, WINDOW_BP), dtype=np.float32)

        for i, s in enumerate(batch_starts):
            s = int(s)
            e = s + WINDOW_BP

            # 0-3: DNA
            X[i, 0:4, :] = fetch_onehot(chrom, s, e)
            # 4: DNase
            X[i, 4, :] = bw_values_safe(dnase_bw, chrom, s, e)
            # 5: avg DNase
            X[i, 5, :] = bw_values_safe(avg_bw, chrom, s, e)
            # 6..: histones
            for h_idx, hb in enumerate(hist_bws):
                X[i, 6 + h_idx, :] = bw_values_safe(hb, chrom, s, e)

        x = torch.from_numpy(X).to(device, non_blocking=True)

        with torch.no_grad():
            out = model(x)  # expected (B,1,128) or (B,128)
            if out.ndim == 3:
                out = out.squeeze(1)
            probs = out.detach().cpu().numpy().astype(np.float32)  # (B,128)

        # accumulate onto bins; each window maps to base_bin ... base_bin+127
        for i, s in enumerate(batch_starts):
            base_bin = int(s // BIN_BP)
            b_end = min(base_bin + OUT_BINS, n_bins)
            take = b_end - base_bin
            if take > 0:
                pred_sum[base_bin:b_end] += probs[i, :take]
                pred_cnt[base_bin:b_end] += 1.0

    y_pred = np.divide(pred_sum, pred_cnt, out=np.zeros_like(pred_sum), where=pred_cnt != 0)
    return y_pred


def compute_metrics(y_true, y_pred):
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auprc = auc(recall, precision)
    auroc = auc(fpr, tpr)
    return recall, precision, fpr, tpr, auprc, auroc


def plot_and_save_curves(recall, precision, fpr, tpr, auprc, auroc, out_png):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PRC (AUPRC={auprc:.4f})")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC (AUROC={auroc:.4f})")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def evaluate(job):
    RUN_LIST = [dict(model_path=str(job.checkpoint), TF=job.target, cell=job.cell, tag="BindFormer")]
    if not os.path.exists(job.inputs.average):
        print("[FATAL] missing avg DNase bigWig:", job.inputs.average)
        return

    summary_rows = []

    for item in RUN_LIST:
        mp = item["model_path"]
        tf = item["TF"]
        cell = item["cell"]
        tag = item.get("tag", "manual")

        base = os.path.basename(mp).replace(".pth", "")
        if not os.path.exists(mp):
            print("[SKIP] model not found:", mp)
            continue

        print("\n" + "=" * 90)
        print(f"Testing: {base}")
        print(f"  TF={tf} cell={cell}")
        print(f"  model_path={mp}")

        # label bigWig
        label_bw_path = job.inputs.label
        if not os.path.exists(label_bw_path):
            print(f"[SKIP] missing label bigWig: {label_bw_path}")
            continue

        # features
        dnase_path = job.inputs.dnase
        if not os.path.exists(dnase_path):
            print(f"[SKIP] missing DNase bigWig: {dnase_path}")
            continue

        try:
            hist_paths = job.inputs.histones
        except Exception as e:
            print(f"[SKIP] histone error for cell={cell}: {repr(e)}")
            continue

        n_hist = len(hist_paths)
        feat_in = 2 + n_hist
        print("  DNase:", dnase_path)
        print("  avg  :", job.inputs.average)
        print(f"  Histones({n_hist}):")
        for hp in hist_paths:
            print("    -", os.path.basename(hp))

        # load model
        model = UNet1D(seq_in=4, feat_in=feat_in).to(device)
        state = torch.load(mp, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        # open bigwigs
        label_bw = pyBigWig.open(label_bw_path)
        dnase_bw = pyBigWig.open(dnase_path)
        avg_bw = pyBigWig.open(job.inputs.average)
        hist_bws = [pyBigWig.open(p) for p in hist_paths]

        chroms_all = label_bw.chroms()

        pred_dir = os.path.join(job.predictions, f"{tf}_{cell}_{tag}")
        os.makedirs(pred_dir, exist_ok=True)

        y_true_all, y_pred_all = [], []

        for chrom in CHR_TEST:
            if chrom not in chroms_all:
                print(f"[WARN] {chrom} not in label bigWig, skip")
                continue

            L = int(chroms_all[chrom])

            # predict
            y_pred = infer_chr_bins(model, chrom, L, dnase_bw, avg_bw, hist_bws)
            np.save(os.path.join(pred_dir, f"pred_{chrom}.npy"), y_pred.astype(np.float32))

            # true
            y_true = ytrue_from_binary200bw_intervals(label_bw, chrom, bin_bp=BIN_BP)

            m = min(len(y_true), len(y_pred))
            y_true_all.append(y_true[:m].astype(np.int32))
            y_pred_all.append(y_pred[:m].astype(np.float32))

        # close bigwigs
        label_bw.close()
        dnase_bw.close()
        avg_bw.close()
        for hb in hist_bws:
            hb.close()

        if not y_true_all:
            print("[SKIP] no chromosomes evaluated.")
            continue

        y_true_all = np.concatenate(y_true_all)
        y_pred_all = np.concatenate(y_pred_all)

        # guard
        if len(np.unique(y_true_all)) < 2:
            print("[SKIP] y_true has only one class after concatenation.")
            auprc = np.nan
            auroc = np.nan
            recall = precision = fpr = tpr = np.array([])
        else:
            recall, precision, fpr, tpr, auprc, auroc = compute_metrics(y_true_all, y_pred_all)

        pos_rate = float(y_true_all.mean()) if len(y_true_all) else float("nan")
        print(f"  => pos_rate={pos_rate:.6f}, AUPRC={auprc:.4f}, AUROC={auroc:.4f}")

        # save curves
        png_path = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_PRC_ROC.png")
        curves_npz = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_curves.npz")
        if recall.size > 0:
            plot_and_save_curves(recall, precision, fpr, tpr, auprc, auroc, png_path)
            np.savez(curves_npz, recall=recall, precision=precision, fpr=fpr, tpr=tpr)

        summary_rows.append(
            {
                "model": base,
                "model_path": mp,
                "TF": tf,
                "cell": cell,
                "n_histone": n_hist,
                "feat_in": feat_in,
                "pos_rate": pos_rate,
                "AUPRC": auprc,
                "AUROC": auroc,
                "pred_dir": pred_dir,
            }
        )

    if not summary_rows:
        raise RuntimeError("No valid evaluation data for this case.")
    summary_csv = os.path.join(job.metrics, "summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print("\nSummary saved to:", summary_csv)


def run(job):
    global genome, BATCH_WIN
    BATCH_WIN = job.test_batch
    genome = Fasta(job.inputs.fasta, as_raw=True, sequence_always_upper=True)
    try:
        evaluate(job)
    finally:
        genome.close()
