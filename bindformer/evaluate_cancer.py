"""Evaluate the cancer model for one cell and target via run.py."""

import os
import numpy as np
import torch
import pyBigWig
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    auc,
    average_precision_score,
    roc_auc_score,
)
from .model import UNet1D


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)

# hg19 chromosome lengths
CHR_ALL = [
    "chr1",
    "chr2",
    "chr3",
    "chr4",
    "chr5",
    "chr6",
    "chr7",
    "chr8",
    "chr9",
    "chr10",
    "chr11",
    "chr12",
    "chr13",
    "chr14",
    "chr15",
    "chr16",
    "chr17",
    "chr18",
    "chr19",
    "chr20",
    "chr21",
    "chr22",
    "chrX",
]
NUM_BP = np.array(
    [
        249250621,
        243199373,
        198022430,
        191154276,
        180915260,
        171115067,
        159138663,
        146364022,
        141213431,
        135534747,
        135006516,
        133851895,
        115169878,
        107349540,
        102531392,
        90354753,
        81195210,
        78077248,
        59128983,
        63025520,
        48129895,
        51304566,
        155270560,
    ]
)
CHR_LEN = dict(zip(CHR_ALL, NUM_BP))

CHR_TEST = [f"chr{i}" for i in range(16, 21)] + ["chr22", "chrX"]

# inference parameters
WINDOW_BP = 25600
BIN_BP = 200
OUT_BINS = WINDOW_BP // BIN_BP  # 128

PHASES = [0.0, 0.5]  # two tilings: 0 and half-window shift


def open_dna_bigwig(job):
    list_dna = ["A", "C", "G", "T"]
    dict_dna = {base: pyBigWig.open(job.inputs.dna[base]) for base in list_dna}
    return list_dna, dict_dna


def close_bigwigs(bws):
    for bw in bws:
        try:
            bw.close()
        except Exception:
            pass


def bw_values_safe(bw, chrom, start, end):
    vals = np.array(bw.values(chrom, int(start), int(end)), dtype=np.float32)
    return np.nan_to_num(vals, nan=0.0)


def get_safe_chr_len_bp(chrom, bp_bws):
    """
    Use the minimum chromosome length across hg19 and all bp-coordinate feature bigWigs.
    This avoids pyBigWig crashes near chromosome ends if a feature bigWig is shorter.
    """
    lengths = [int(CHR_LEN[chrom])]
    for bw in bp_bws:
        chroms = bw.chroms()
        if chrom not in chroms:
            print(f"[WARN] {chrom} missing in a feature bigWig; skip this chromosome")
            return 0
        lengths.append(int(chroms[chrom]))
    safe_len = min(lengths)
    if safe_len < CHR_LEN[chrom]:
        print(f"[INFO] {chrom}: hg19_len={CHR_LEN[chrom]}, safe_feature_len={safe_len}")
    return safe_len


def make_phase_starts(end_bp, window_bp, phase):
    """
    Make 25,600bp window starts for one phase.

    end_bp is the last evaluated coordinate after dropping the residual tail
    shorter than one 200bp bin. The final max_start window is always appended
    so the chromosome tail is covered by a complete 25,600bp window.
    """
    max_start = int(end_bp - window_bp)
    if max_start < 0:
        return []

    offset = int(window_bp * phase)
    starts = []
    if offset <= max_start:
        starts = list(range(offset, max_start + 1, window_bp))

    # Always include the final window ending at end_bp.
    # This prevents the last large tail segment from being uncovered.
    if len(starts) == 0 or starts[-1] != max_start:
        starts.append(max_start)

    return starts


def make_all_starts(end_bp):
    all_starts = []
    for phase in PHASES:
        all_starts.extend(make_phase_starts(end_bp, WINDOW_BP, phase))

    # Remove duplicate starts from different phases, then sort.
    return np.array(sorted(set(all_starts)), dtype=np.int64)


def load_true_from_tsv_label_bigwig(job, chrom):
    """
    Load one chromosome from the new cancer TSV-derived label bigWig.

    The label bigWig is compressed 50bp-coordinate:
      B = 1
      U = 0 or missing/NaN
      A = -1

    Four consecutive 50bp labels are aggregated to one 200bp label:
      if any B -> 1
      elif any A -> -1/ambiguous
      else -> 0

    Returns:
      y_binary: int32 0/1
      valid_mask: bool, excluding ambiguous bins
    """
    label_path = job.inputs.label
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Label bigWig not found: {label_path}")

    bw = pyBigWig.open(label_path)
    try:
        label_chroms = bw.chroms()
        if chrom not in label_chroms:
            raise ValueError(f"{chrom} not found in {label_path}")

        # compressed 50bp-coordinate length
        chrom_len_50 = int(label_chroms[chrom])
        n_bins_hg19 = int(CHR_LEN[chrom] // BIN_BP)
        n_bins_from_bw = int(chrom_len_50 // 4)
        n_bins = min(n_bins_hg19, n_bins_from_bw)
        n_label_points = n_bins * 4

        raw = np.array(bw.values(chrom, 0, n_label_points), dtype=np.float32)
    finally:
        bw.close()

    raw = np.nan_to_num(raw, nan=0.0)
    raw_reshaped = raw.reshape(n_bins, 4)

    y = np.where(
        (raw_reshaped == 1).any(axis=1), 1, np.where((raw_reshaped == -1).any(axis=1), -1, 0)
    ).astype(np.float32)

    valid_mask = y != -1
    y_binary = np.where(y == 1, 1, 0).astype(np.int32)
    return y_binary, valid_mask


def run_inference_for_model_all_features(job, tf, cell, list_dna, dict_dna, avg_bw):
    model_path = str(job.checkpoint)
    marks = job.inputs.marks
    feat_in = 2 + len(marks)  # DNase + DNase_avg + histones
    num_channel = 4 + feat_in

    print("\n" + "=" * 90)
    print(f"Inference all-feature model | TF={tf} | cell={cell}")
    print(f"model: {model_path}")
    print(f"feat_in={feat_in}; channels=A,C,G,T,DNase,DNase_avg,{','.join(marks)}")

    model = UNet1D(seq_in=4, feat_in=feat_in).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dnase_bw = pyBigWig.open(job.inputs.dnase)
    histone_bws = []
    for hp in job.inputs.histones:
        if not os.path.exists(hp):
            close_bigwigs([dnase_bw] + histone_bws)
            raise FileNotFoundError(f"Missing histone bigWig: {hp}")
        histone_bws.append(pyBigWig.open(hp))

    pred_dir = os.path.join(job.predictions, f"{tf}_{cell}")
    os.makedirs(pred_dir, exist_ok=True)

    feature_bws_bp = [dict_dna[b] for b in list_dna] + [dnase_bw, avg_bw] + histone_bws

    try:
        for chrom in CHR_TEST:
            safe_len = get_safe_chr_len_bp(chrom, feature_bws_bp)
            if safe_len <= WINDOW_BP:
                print(f"[WARN] {chrom}: safe length too short or missing; skip")
                continue

            # Evaluate only complete 200bp bins; discard the residual tail < 200bp.
            n_bins = safe_len // BIN_BP
            end_bp = n_bins * BIN_BP
            if end_bp < WINDOW_BP:
                print(f"[WARN] {chrom}: evaluated length too short after 200bp binning; skip")
                continue

            output_sum = np.zeros(n_bins, dtype=np.float32)
            output_cnt = np.zeros(n_bins, dtype=np.float32)

            # Make phase starts and append the final max_start window so the tail is covered.
            # The final batch can be smaller than job.test_batch and is still evaluated.
            all_starts = make_all_starts(end_bp)
            if len(all_starts) == 0:
                print(f"[WARN] {chrom}: no starts; skip")
                continue

            print(
                f"  {chrom}: safe_len={safe_len}, end_bp={end_bp}, "
                f"n_bins={n_bins}, n_windows={len(all_starts)}"
            )

            for st_i in range(0, len(all_starts), job.test_batch):
                batch_starts = all_starts[st_i : st_i + job.test_batch]
                B = len(batch_starts)
                X = np.zeros((B, num_channel, WINDOW_BP), dtype=np.float32)

                for i, start in enumerate(batch_starts):
                    start = int(start)
                    end = start + WINDOW_BP
                    ch = 0

                    for base in list_dna:
                        X[i, ch, :] = bw_values_safe(dict_dna[base], chrom, start, end)
                        ch += 1

                    X[i, ch, :] = bw_values_safe(dnase_bw, chrom, start, end)
                    ch += 1

                    X[i, ch, :] = bw_values_safe(avg_bw, chrom, start, end)
                    ch += 1

                    for hb in histone_bws:
                        X[i, ch, :] = bw_values_safe(hb, chrom, start, end)
                        ch += 1

                x = torch.from_numpy(X).to(DEVICE, dtype=torch.float32, non_blocking=True)
                with torch.no_grad():
                    out = model(x)  # expected probability, shape (B,1,128)
                    if out.ndim == 3:
                        out = out.squeeze(1)
                    probs = out.detach().cpu().numpy().astype(np.float32)

                for i, start in enumerate(batch_starts):
                    base_bin = int(start // BIN_BP)
                    b_end = min(base_bin + OUT_BINS, n_bins)
                    take = b_end - base_bin
                    if take > 0:
                        output_sum[base_bin:b_end] += probs[i, :take]
                        output_cnt[base_bin:b_end] += 1.0

            y_pred = np.divide(
                output_sum,
                output_cnt,
                out=np.zeros_like(output_sum),
                where=output_cnt != 0,
            )
            pred_mask = output_cnt != 0

            np.save(os.path.join(pred_dir, f"pred_{chrom}.npy"), y_pred.astype(np.float32))
            np.save(os.path.join(pred_dir, f"pred_mask_{chrom}.npy"), pred_mask.astype(np.uint8))

            covered = int(pred_mask.sum())
            total = int(len(pred_mask))
            cov = covered / total if total > 0 else 0.0
            print(f"  {chrom}: covered_bins={covered}/{total} ({cov:.6f})")

    finally:
        close_bigwigs([dnase_bw] + histone_bws)

    return pred_dir


def load_true_pred_for_eval(job, tf, cell, pred_dir):
    y_true_all = []
    y_pred_all = []

    for chrom in CHR_TEST:
        pred_path = os.path.join(pred_dir, f"pred_{chrom}.npy")
        pred_mask_path = os.path.join(pred_dir, f"pred_mask_{chrom}.npy")

        if not os.path.exists(pred_path):
            print(f"[WARN] prediction not found: {pred_path}, skip chrom")
            continue

        y_true, valid_label_mask = load_true_from_tsv_label_bigwig(job, chrom)
        y_pred = np.load(pred_path).flatten().astype(np.float32)

        if os.path.exists(pred_mask_path):
            pred_mask = np.load(pred_mask_path).astype(bool).flatten()
        else:
            pred_mask = np.ones_like(y_pred, dtype=bool)

        m = min(len(y_true), len(y_pred), len(valid_label_mask), len(pred_mask))
        y_true = y_true[:m]
        y_pred = y_pred[:m]
        valid_label_mask = valid_label_mask[:m]
        pred_mask = pred_mask[:m]

        keep = valid_label_mask & pred_mask
        if keep.sum() == 0:
            print(f"[WARN] {tf}-{cell}-{chrom}: no valid evaluated bins")
            continue

        y_true_all.append(y_true[keep].astype(np.int32))
        y_pred_all.append(y_pred[keep].astype(np.float32))

        print(
            f"  Eval {chrom}: kept={int(keep.sum())}, "
            f"pos={int(y_true[keep].sum())}, pos_rate={float(y_true[keep].mean()):.6f}"
        )

    if len(y_true_all) == 0:
        return None, None

    return np.concatenate(y_true_all), np.concatenate(y_pred_all)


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


def run(job):
    tf_cells = {job.target: [job.cell]}
    list_dna, dict_dna = open_dna_bigwig(job)
    avg_bw = pyBigWig.open(job.inputs.average)

    summary = []

    try:
        for tf, cells in tf_cells.items():
            for cell in cells:
                pred_dir = run_inference_for_model_all_features(job, tf, cell, list_dna, dict_dna, avg_bw)
                if pred_dir is None:
                    continue

                y_true, y_pred = load_true_pred_for_eval(job, tf, cell, pred_dir)
                if y_true is None or len(y_true) == 0:
                    print(f"[SKIP] no valid evaluation bins for {tf}-{cell}")
                    continue

                pos_rate = float(y_true.mean())

                if len(np.unique(y_true)) < 2:
                    print(f"[SKIP metric] {tf}-{cell}: only one class, pos_rate={pos_rate:.6f}")
                    auprc_curve = np.nan
                    auroc_curve = np.nan
                    auprc_ap = np.nan
                    auroc = np.nan
                    recall = precision = fpr = tpr = np.array([])
                else:
                    recall, precision, fpr, tpr, auprc_curve, auroc_curve, auprc_ap, auroc = (
                        compute_metrics(y_true, y_pred)
                    )

                tag = "BindFormer"
                png_path = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_PRC_ROC.png")
                curves_npz = os.path.join(job.metrics, f"{tf}_{cell}_{tag}_curves.npz")

                if recall.size > 0:
                    plot_and_save_curves(recall, precision, fpr, tpr, auprc_ap, auroc, png_path)
                    np.savez(
                        curves_npz,
                        recall=recall,
                        precision=precision,
                        fpr=fpr,
                        tpr=tpr,
                    )

                print(
                    f"  => [{tf}-{cell}] pos_rate={pos_rate:.6f}, "
                    f"AUPRC_AP={auprc_ap:.4f}, AUROC={auroc:.4f}, "
                    f"AUPRC_curve={auprc_curve:.4f}, AUROC_curve={auroc_curve:.4f}"
                )

                summary.append(
                    {
                        "TF": tf,
                        "cell": cell,
                        "tag": tag,
                        "model_dir": str(job.checkpoint.parent),
                        "pred_dir": pred_dir,
                        "n_eval_bins": int(len(y_true)),
                        "pos_rate": pos_rate,
                        "AUPRC_AP": auprc_ap,
                        "AUROC": auroc,
                        "AUPRC_curve": auprc_curve,
                        "AUROC_curve": auroc_curve,
                    }
                )

    finally:
        close_bigwigs(list(dict_dna.values()) + [avg_bw])

    if not summary:
        raise RuntimeError("No valid evaluation data for this case.")
    summary_csv = os.path.join(job.metrics, "summary.csv")
    pd.DataFrame(summary).to_csv(summary_csv, index=False)
    print("\nSummary saved to:", summary_csv)
