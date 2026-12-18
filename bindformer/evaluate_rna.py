"""Evaluate the rna model for one cell and target via run.py."""

import os
import gzip
import numpy as np
import torch
import pyBigWig
import pandas as pd
import matplotlib.pyplot as plt

from pyfaidx import Fasta
from tqdm import tqdm
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    auc,
    average_precision_score,
    roc_auc_score,
)

from .model import UNet1D


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Test chromosomes
CHR_TEST = [f"chr{i}" for i in range(16, 23)] + ["chrX"]

BIN_BP = 200
WINDOW_BP = 25600
OUT_BINS = WINDOW_BP // BIN_BP  # 128


STEP_BP = 6400


# region mode must match training
REGION_MODE = "gene"  # or "exon"


BASE_TO_ROW = {b: i for i, b in enumerate("ACGT")}


def fetch_onehot(chrom: str, start: int, end: int) -> np.ndarray:
    seq = genome[chrom][start:end]
    arr = np.frombuffer(seq.encode("ascii"), dtype="S1")
    onehot = np.zeros((4, end - start), dtype=np.float32)
    for b, i in BASE_TO_ROW.items():
        onehot[i] = arr == b.encode("ascii")
    return onehot


def bw_values_safe(bw, chrom, start, end):
    v = np.array(bw.values(chrom, start, end), dtype=np.float32)
    return np.nan_to_num(v, nan=0.0)


def labels_128bins_from_binary_bw(label_bw, chrom, start_bp, end_bp, out_bins=128):
    vals = label_bw.stats(chrom, start_bp, end_bp, nBins=out_bins, type="max")
    y = np.array([v if v is not None else 0.0 for v in vals], dtype=np.float32)
    y = (y > 0.5).astype(np.float32)
    return y


def read_gtf_regions(gtf_path, feature_type="gene", keep_chr=CHR_TEST):
    rows = []
    opener = gzip.open if gtf_path.endswith(".gz") else open

    with opener(gtf_path, "rt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            chrom, source, feature, start, end, score, strand, frame, attr = parts
            if feature != feature_type:
                continue
            if chrom not in keep_chr:
                continue

            start0 = int(start) - 1
            end1 = int(end)
            if end1 <= start0:
                continue

            rows.append((chrom, start0, end1))

    return pd.DataFrame(rows, columns=["Chromosome", "Start", "End"])


def merge_intervals_df(df):
    if len(df) == 0:
        return pd.DataFrame(columns=["Chromosome", "Start", "End"])

    merged_rows = []

    for chrom, sub in df.groupby("Chromosome", sort=False):
        sub = sub.sort_values(["Start", "End"]).reset_index(drop=True)
        if len(sub) == 0:
            continue

        cur_s = int(sub.loc[0, "Start"])
        cur_e = int(sub.loc[0, "End"])

        for i in range(1, len(sub)):
            s = int(sub.loc[i, "Start"])
            e = int(sub.loc[i, "End"])
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged_rows.append((chrom, cur_s, cur_e))
                cur_s, cur_e = s, e

        merged_rows.append((chrom, cur_s, cur_e))

    return pd.DataFrame(merged_rows, columns=["Chromosome", "Start", "End"])


def build_union_regions_for_test(gtf_path, feature_type="gene", keep_chr=CHR_TEST):
    region_df = read_gtf_regions(gtf_path=gtf_path, feature_type=feature_type, keep_chr=keep_chr)
    region_union = merge_intervals_df(region_df)
    region_union["Length"] = region_union["End"] - region_union["Start"]
    return region_union


def regions_df_to_dict(regions_df):
    out = {}
    for chrom, sub in regions_df.groupby("Chromosome", sort=False):
        arr = sub[["Start", "End"]].sort_values(["Start", "End"]).to_numpy()
        out[chrom] = [(int(s), int(e)) for s, e in arr]
    return out


def build_bin_mask_from_intervals(
    chrom, start, end, region_intervals_chr, bin_bp=BIN_BP, out_bins=OUT_BINS
):
    mask = np.zeros(out_bins, dtype=np.float32)

    if chrom not in region_intervals_chr:
        return mask

    intervals = region_intervals_chr[chrom]

    for i in range(out_bins):
        bs = start + i * bin_bp
        be = min(bs + bin_bp, end)

        for rs, re in intervals:
            if re <= bs:
                continue
            if rs >= be:
                break
            if max(bs, rs) < min(be, re):
                mask[i] = 1.0
                break

    return mask


def infer_chr_bins_rna_masked(
    model,
    chrom,
    chrom_len_bp,
    label_bw,
    dnase_bw,
    hist_bws,
    region_intervals_chr,
    apply_sigmoid=False,
):
    """Average the overlapping windows within the annotated regions."""
    model.eval()

    n_bins_chr = chrom_len_bp // BIN_BP
    end_bp = n_bins_chr * BIN_BP

    pred_sum = np.zeros(n_bins_chr, dtype=np.float32)
    pred_cnt = np.zeros(n_bins_chr, dtype=np.float32)

    true_sum = np.zeros(n_bins_chr, dtype=np.float32)
    true_cnt = np.zeros(n_bins_chr, dtype=np.float32)

    max_start = end_bp - WINDOW_BP
    if max_start < 0:
        return (
            np.zeros(n_bins_chr, dtype=np.float32),
            np.zeros(n_bins_chr, dtype=np.float32),
            np.zeros(n_bins_chr, dtype=bool),
        )

    starts_all = np.arange(0, max_start + 1, STEP_BP, dtype=np.int64)

    n_hist = len(hist_bws)
    feat_in = 1 + n_hist
    C = 4 + feat_in

    for st_i in tqdm(range(0, len(starts_all), BATCH_WIN), desc=f"Infer {chrom}", leave=False):
        batch_starts = starts_all[st_i : st_i + BATCH_WIN]
        B = len(batch_starts)

        X = np.zeros((B, C, WINDOW_BP), dtype=np.float32)
        Y = np.zeros((B, OUT_BINS), dtype=np.float32)
        M = np.zeros((B, OUT_BINS), dtype=np.float32)

        for i, s in enumerate(batch_starts):
            s = int(s)
            e = s + WINDOW_BP

            X[i, 0:4, :] = fetch_onehot(chrom, s, e)
            X[i, 4, :] = bw_values_safe(dnase_bw, chrom, s, e)

            for h_idx, hb in enumerate(hist_bws):
                X[i, 5 + h_idx, :] = bw_values_safe(hb, chrom, s, e)

            Y[i, :] = labels_128bins_from_binary_bw(label_bw, chrom, s, e, out_bins=OUT_BINS)
            M[i, :] = build_bin_mask_from_intervals(
                chrom=chrom,
                start=s,
                end=e,
                region_intervals_chr=region_intervals_chr,
                bin_bp=BIN_BP,
                out_bins=OUT_BINS,
            )

        x = torch.from_numpy(X).to(device, dtype=torch.float32, non_blocking=True)

        with torch.no_grad():
            out = model(x)  # (B,1,128) or (B,128)
            if apply_sigmoid:
                out = torch.sigmoid(out)

            if out.ndim == 3:
                out = out.squeeze(1)

            probs = out.detach().cpu().numpy().astype(np.float32)

        for i, s in enumerate(batch_starts):
            base_bin = int(s // BIN_BP)
            b_end = min(base_bin + OUT_BINS, n_bins_chr)
            take = b_end - base_bin
            if take <= 0:
                continue

            pred_sum[base_bin:b_end] += probs[i, :take] * M[i, :take]
            pred_cnt[base_bin:b_end] += M[i, :take]

            true_sum[base_bin:b_end] += Y[i, :take] * M[i, :take]
            true_cnt[base_bin:b_end] += M[i, :take]

    y_pred = np.divide(pred_sum, pred_cnt, out=np.zeros_like(pred_sum), where=pred_cnt != 0)
    y_true = np.divide(true_sum, true_cnt, out=np.zeros_like(true_sum), where=true_cnt != 0)
    eval_mask = pred_cnt > 0

    y_true = (y_true > 0.5).astype(np.float32)

    return y_pred, y_true, eval_mask


def compute_metrics(y_true, y_pred):
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_pred)

    auprc_curve = auc(recall, precision)
    auroc_curve = auc(fpr, tpr)

    auprc_ap = average_precision_score(y_true, y_pred)
    auroc = roc_auc_score(y_true, y_pred)

    return recall, precision, fpr, tpr, auprc_curve, auroc_curve, auprc_ap, auroc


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
    APPLY_SIGMOID_IN_TEST = False

    if not os.path.exists(job.inputs.gtf):
        print("[FATAL] missing GTF:", job.inputs.gtf)
        return

    region_union_test = build_union_regions_for_test(
        job.inputs.gtf, feature_type=REGION_MODE, keep_chr=CHR_TEST
    )
    region_intervals_chr = regions_df_to_dict(region_union_test)

    print(f"Test merged {REGION_MODE}-union regions:", len(region_union_test))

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
        print(f"  region_mode={REGION_MODE}")
        print(f"  model_path={mp}")

        label_bw_path = job.inputs.label
        if not os.path.exists(label_bw_path):
            print(f"[SKIP] missing label bigWig: {label_bw_path}")
            continue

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
        feat_in = 1 + n_hist
        print("  DNase:", dnase_path)
        print(f"  Histones({n_hist}):")
        for hp in hist_paths:
            print("    -", os.path.basename(hp))

        model = UNet1D(seq_in=4, feat_in=feat_in).to(device)
        state = torch.load(mp, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        label_bw = pyBigWig.open(label_bw_path)
        dnase_bw = pyBigWig.open(dnase_path)
        hist_bws = [pyBigWig.open(p) for p in hist_paths]

        chroms_all = label_bw.chroms()

        pred_dir = os.path.join(job.predictions, f"{tf}_{cell}_{tag}")
        os.makedirs(pred_dir, exist_ok=True)

        y_true_all, y_pred_all = [], []
        n_eval_bins_total = 0

        try:
            for chrom in CHR_TEST:
                if chrom not in chroms_all:
                    print(f"[WARN] {chrom} not in label bigWig, skip")
                    continue

                L = int(chroms_all[chrom])
                region_bp = 0
                if chrom in region_intervals_chr:
                    region_bp = int(sum(e - s for s, e in region_intervals_chr[chrom]))

                print(f"  {chrom}: {REGION_MODE}_union_bp={region_bp}, chr_bins={L // BIN_BP}")

                y_pred_chr, y_true_chr, eval_mask_chr = infer_chr_bins_rna_masked(
                    model=model,
                    chrom=chrom,
                    chrom_len_bp=L,
                    label_bw=label_bw,
                    dnase_bw=dnase_bw,
                    hist_bws=hist_bws,
                    region_intervals_chr=region_intervals_chr,
                    apply_sigmoid=APPLY_SIGMOID_IN_TEST,
                )

                np.save(os.path.join(pred_dir, f"pred_{chrom}.npy"), y_pred_chr.astype(np.float32))
                np.save(os.path.join(pred_dir, f"true_{chrom}.npy"), y_true_chr.astype(np.float32))
                np.save(os.path.join(pred_dir, f"eval_mask_{chrom}.npy"), eval_mask_chr.astype(np.uint8))

                keep = eval_mask_chr
                if keep.sum() == 0:
                    print(f"[WARN] {chrom}: no evaluated bins after masking")
                    continue

                print(f"  {chrom}: evaluated_bins={int(keep.sum())}")

                y_true_sub = y_true_chr[keep]
                y_pred_sub = y_pred_chr[keep]

                y_true_all.append(y_true_sub.astype(np.int32))
                y_pred_all.append(y_pred_sub.astype(np.float32))
                n_eval_bins_total += int(keep.sum())

        finally:
            label_bw.close()
            dnase_bw.close()
            for hb in hist_bws:
                hb.close()

        if not y_true_all:
            print("[SKIP] no chromosomes evaluated.")
            continue

        y_true_all = np.concatenate(y_true_all)
        y_pred_all = np.concatenate(y_pred_all)

        if len(np.unique(y_true_all)) < 2:
            print("[SKIP] y_true has only one class after concatenation.")
            auprc_curve = np.nan
            auroc_curve = np.nan
            auprc_ap = np.nan
            auroc = np.nan
            recall = precision = fpr = tpr = np.array([])
        else:
            recall, precision, fpr, tpr, auprc_curve, auroc_curve, auprc_ap, auroc = compute_metrics(
                y_true_all, y_pred_all
            )

        pos_rate = float(y_true_all.mean()) if len(y_true_all) else float("nan")
        print(
            f"  => evaluated_bins={n_eval_bins_total}, pos_rate={pos_rate:.6f}, "
            f"AUPRC(AP)={auprc_ap:.4f}, AUPRC(curve)={auprc_curve:.4f}, "
            f"AUROC={auroc:.4f}, AUROC(curve)={auroc_curve:.4f}"
        )

        png_path = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_PRC_ROC.png")
        curves_npz = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_curves.npz")
        if recall.size > 0:
            plot_and_save_curves(recall, precision, fpr, tpr, auprc_ap, auroc, png_path)
            np.savez(curves_npz, recall=recall, precision=precision, fpr=fpr, tpr=tpr)

        summary_rows.append(
            {
                "model": base,
                "model_path": mp,
                "TF": tf,
                "cell": cell,
                "region_mode": REGION_MODE,
                "n_histone": n_hist,
                "feat_in": feat_in,
                "evaluated_bins": n_eval_bins_total,
                "pos_rate": pos_rate,
                "AUPRC_AP": auprc_ap,
                "AUPRC_curve": auprc_curve,
                "AUROC": auroc,
                "AUROC_curve": auroc_curve,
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
