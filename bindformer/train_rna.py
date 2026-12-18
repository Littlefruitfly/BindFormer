"""Train the rna model for one cell and target via run.py."""

import os
import gzip
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pyBigWig
from pyfaidx import Fasta
from tqdm import tqdm

from .model import UNet1D


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

SIZE_BP = 25600
BIN_BP = 200
OUT_BINS = SIZE_BP // BIN_BP  # 128

TRAIN_SAMPLES = 100000
VAL_SAMPLES = 30000
BATCH_SIZE = 50
EPOCHS = 20
LR = 1e-3
LR_DROP_EPOCH = 5
LR_AFTER_DROP = 1e-4


# train: chr1-12
# val:   chr13-15
TRAIN_CHRS = [f"chr{i}" for i in range(1, 13)]
VAL_CHRS = [f"chr{i}" for i in range(13, 16)]
ALLOWED_CHRS = TRAIN_CHRS + VAL_CHRS


SAMPLING_MODE = "center_in_region"


REGION_TYPE = "gene"


BASE_TO_ROW = {b: i for i, b in enumerate("ACGT")}


def fetch_onehot(chrom, start, end, dtype=np.float32):
    seq = genome[chrom][start:end]
    arr = np.frombuffer(seq.encode("ascii"), dtype="S1")
    onehot = np.zeros((4, end - start), dtype=dtype)
    for b, i in BASE_TO_ROW.items():
        onehot[i] = arr == b.encode("ascii")
    return onehot  # (4, L)


def labels_128bins_from_binary_bw(label_bw, chrom, start_bp, end_bp, out_bins=128):
    vals = label_bw.stats(chrom, start_bp, end_bp, nBins=out_bins, type="max")
    y = np.array([v if v is not None else 0.0 for v in vals], dtype=np.float32)
    y = (y > 0.5).astype(np.float32)
    return y


def bw_values_1bp(bw, chrom, start, end):
    v = np.array(bw.values(chrom, start, end), dtype=np.float32)
    return np.nan_to_num(v, nan=0.0)


def make_chr_splits(chr_list, seed=42):
    """
    Fixed chromosome split.
    train: chr1-chr12
    val:   chr13-chr15

    seed is kept in the function signature only for compatibility.
    """
    chr_available = set(chr_list)

    chr_train = [c for c in TRAIN_CHRS if c in chr_available]
    chr_val = [c for c in VAL_CHRS if c in chr_available]

    missing_train = [c for c in TRAIN_CHRS if c not in chr_available]
    missing_val = [c for c in VAL_CHRS if c not in chr_available]

    if missing_train:
        print("[WARN] missing train chromosomes in label bigWig:", missing_train)
    if missing_val:
        print("[WARN] missing val chromosomes in label bigWig:", missing_val)

    if len(chr_train) == 0:
        raise ValueError("No training chromosomes found in label bigWig.")
    if len(chr_val) == 0:
        raise ValueError("No validation chromosomes found in label bigWig.")

    return chr_train, chr_val


def read_gtf_feature_regions(gtf_path, feature_type="gene", keep_chr=ALLOWED_CHRS):
    """
    Read rows from GTF for feature_type in {"gene", "exon"}.
    Convert GTF 1-based inclusive -> BED-like 0-based half-open.
    """
    if feature_type not in {"gene", "exon"}:
        raise ValueError(f"feature_type must be 'gene' or 'exon', got: {feature_type}")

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


def build_union_regions(gtf_path, feature_type="gene", keep_chr=ALLOWED_CHRS):
    df = read_gtf_feature_regions(gtf_path, feature_type=feature_type, keep_chr=keep_chr)
    union_df = merge_intervals_df(df)
    union_df["Length"] = union_df["End"] - union_df["Start"]
    return union_df


def split_regions_by_chr(union_df, chr_train, chr_val):
    train_regions = union_df[union_df["Chromosome"].isin(chr_train)].reset_index(drop=True)
    val_regions = union_df[union_df["Chromosome"].isin(chr_val)].reset_index(drop=True)
    return train_regions, val_regions


def add_sampling_weight(regions_df, chrom_sizes, size_bp=SIZE_BP, mode="center_in_region"):
    rows = []
    half = size_bp // 2

    for _, row in regions_df.iterrows():
        chrom = row["Chromosome"]
        s = int(row["Start"])
        e = int(row["End"])
        chrom_len = int(chrom_sizes[chrom])

        if mode == "center_in_region":
            lo = max(s, half)
            hi = min(e - 1, chrom_len - (size_bp - half))
            n_pos = hi - lo + 1
            if n_pos <= 0:
                continue
            rows.append((chrom, s, e, n_pos, lo, hi))

        elif mode == "fully_contained":
            lo = s
            hi = e - size_bp
            n_pos = hi - lo + 1
            if n_pos <= 0:
                continue
            rows.append((chrom, s, e, n_pos, lo, hi))

        else:
            raise ValueError(f"Unknown mode: {mode}")

    return pd.DataFrame(rows, columns=["Chromosome", "Start", "End", "Weight", "SampleLo", "SampleHi"])


def regions_df_to_dict(regions_df):
    out = {}
    for chrom, sub in regions_df.groupby("Chromosome", sort=False):
        arr = sub[["Start", "End"]].sort_values(["Start", "End"]).to_numpy()
        out[chrom] = [(int(s), int(e)) for s, e in arr]
    return out


def build_bin_mask_from_intervals(
    chrom, start, end, region_intervals_chr, bin_bp=BIN_BP, out_bins=OUT_BINS
):
    """Mark each bin with any overlap with a region in the union."""
    mask = np.zeros(out_bins, dtype=np.float32)

    if chrom not in region_intervals_chr:
        return mask

    intervals = region_intervals_chr[chrom]  # already sorted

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


def build_rna_sampling_regions(
    label_bw_path, gtf_path, seed=42, mode="center_in_region", region_type="gene"
):
    tmp = pyBigWig.open(label_bw_path)
    chroms_all = tmp.chroms()
    tmp.close()

    chrom_sizes = {c: int(chroms_all[c]) for c in chroms_all if c in ALLOWED_CHRS}

    chr_train, chr_val = make_chr_splits(list(chrom_sizes.keys()), seed=seed)

    union_regions = build_union_regions(
        gtf_path, feature_type=region_type, keep_chr=list(chrom_sizes.keys())
    )
    train_regions, val_regions = split_regions_by_chr(union_regions, chr_train, chr_val)

    train_regions = add_sampling_weight(train_regions, chrom_sizes, size_bp=SIZE_BP, mode=mode)
    val_regions = add_sampling_weight(val_regions, chrom_sizes, size_bp=SIZE_BP, mode=mode)

    return chrom_sizes, chr_train, chr_val, train_regions, val_regions, union_regions


def masked_bce_loss(pred, target, mask, eps=1e-8):
    if pred.dim() == 3 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if target.dim() == 3 and target.size(1) == 1:
        target = target.squeeze(1)
    if mask.dim() == 3 and mask.size(1) == 1:
        mask = mask.squeeze(1)

    per_pos_loss = F.binary_cross_entropy(pred, target, reduction="none")
    masked = per_pos_loss * mask
    denom = mask.sum().clamp_min(eps)
    return masked.sum() / denom


class RNAPoolSeqDnaseHistoneMasked(Dataset):
    """
    x:    (C, 25600)
    y:    (128,)
    mask: (128,)

    fixed_coords=False:
        on-the-fly random windows. This is used for train so each epoch samples new windows.
    fixed_coords=True:
        generate fixed coordinates once during __init__. This is used for validation so val loss is comparable across epochs.
    """

    def __init__(
        self,
        sample_size,
        if_train,
        label_train_bw,
        label_val_bw,
        dnase_train_bw,
        dnase_val_bw,
        histone_train_bws,
        histone_val_bws,
        train_regions,
        val_regions,
        chrom_sizes,
        region_mask_intervals,
        sampling_mode="center_in_region",
        max_resample=50,
        fixed_coords=False,
    ):
        self.sample_size = int(sample_size)
        self.if_train = int(if_train)

        self.label_train_bw = label_train_bw
        self.label_val_bw = label_val_bw
        self.dnase_train_bw = dnase_train_bw
        self.dnase_val_bw = dnase_val_bw
        self.histone_train_bws = histone_train_bws
        self.histone_val_bws = histone_val_bws

        self.train_regions = train_regions.reset_index(drop=True).copy()
        self.val_regions = val_regions.reset_index(drop=True).copy()
        self.chrom_sizes = chrom_sizes
        self.region_mask_intervals = region_mask_intervals
        self.sampling_mode = sampling_mode
        self.max_resample = int(max_resample)
        self.fixed_coords = bool(fixed_coords)

        self.n_hist = len(histone_train_bws)
        self.num_ch = 4 + 1 + self.n_hist

        self.rng = np.random.RandomState(SEED + (1 if if_train else 2))

        self.train_prob = self._make_prob(self.train_regions)
        self.val_prob = self._make_prob(self.val_regions)

        self.fixed_windows = None
        if self.fixed_coords:
            self.fixed_windows = self._generate_fixed_windows()
            split_name = "train" if self.if_train == 1 else "validation"
            print(f"Fixed {split_name} coordinates generated: {len(self.fixed_windows)}")

    def _make_prob(self, df):
        if len(df) == 0:
            raise ValueError("Region dataframe is empty after chromosome split and sampling filters.")
        w = df["Weight"].to_numpy(dtype=np.float64)
        if w.sum() <= 0:
            raise ValueError("Sampling weights sum to zero.")
        return w / w.sum()

    def __len__(self):
        if self.fixed_coords and self.fixed_windows is not None:
            return len(self.fixed_windows)
        return self.sample_size

    def _pick_region_and_bws(self):
        if self.if_train == 1:
            idx = self.rng.choice(len(self.train_regions), p=self.train_prob)
            row = self.train_regions.iloc[idx]
            return row, self.label_train_bw, self.dnase_train_bw, self.histone_train_bws
        else:
            idx = self.rng.choice(len(self.val_regions), p=self.val_prob)
            row = self.val_regions.iloc[idx]
            return row, self.label_val_bw, self.dnase_val_bw, self.histone_val_bws

    def _get_bws(self):
        if self.if_train == 1:
            return self.label_train_bw, self.dnase_train_bw, self.histone_train_bws
        return self.label_val_bw, self.dnase_val_bw, self.histone_val_bws

    def _sample_window_from_region(self, row):
        chrom = row["Chromosome"]
        lo = int(row["SampleLo"])
        hi = int(row["SampleHi"])
        chrom_len = int(self.chrom_sizes[chrom])

        if hi < lo:
            return None

        pos = int(self.rng.randint(lo, hi + 1))

        if self.sampling_mode == "center_in_region":
            half = SIZE_BP // 2
            start = pos - half
            end = start + SIZE_BP
        elif self.sampling_mode == "fully_contained":
            start = pos
            end = start + SIZE_BP
        else:
            raise ValueError(f"Unknown sampling mode: {self.sampling_mode}")

        if start < 0 or end > chrom_len:
            return None

        return chrom, start, end

    def _generate_fixed_windows(self):
        coords = []
        max_attempts = self.sample_size * self.max_resample
        attempts = 0

        while len(coords) < self.sample_size and attempts < max_attempts:
            attempts += 1
            row, _, _, _ = self._pick_region_and_bws()
            sampled = self._sample_window_from_region(row)
            if sampled is None:
                continue

            chrom, start, end = sampled
            mask = build_bin_mask_from_intervals(
                chrom=chrom,
                start=start,
                end=end,
                region_intervals_chr=self.region_mask_intervals,
                bin_bp=BIN_BP,
                out_bins=OUT_BINS,
            )
            if mask.sum() == 0:
                continue

            coords.append((chrom, start, end))

        if len(coords) < self.sample_size:
            print(
                f"[WARN] only generated {len(coords)} fixed windows out of requested {self.sample_size}"
            )

        return coords

    def _build_item_from_coord(self, chrom, start, end, label_bw, dnase_bw, histone_bws):
        y = labels_128bins_from_binary_bw(label_bw, chrom, start, end, out_bins=OUT_BINS)

        x = np.zeros((self.num_ch, SIZE_BP), dtype=np.float32)

        # DNA 4ch
        x[0:4, :] = fetch_onehot(chrom, start, end)

        # DNase
        x[4, :] = bw_values_1bp(dnase_bw, chrom, start, end)

        # Histones
        for i, hb in enumerate(histone_bws):
            x[5 + i, :] = bw_values_1bp(hb, chrom, start, end)

        # region mask
        mask = build_bin_mask_from_intervals(
            chrom=chrom,
            start=start,
            end=end,
            region_intervals_chr=self.region_mask_intervals,
            bin_bp=BIN_BP,
            out_bins=OUT_BINS,
        )

        if mask.sum() == 0:
            return None

        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask))

    def __getitem__(self, idx):
        # Fixed validation coordinates: same genomic windows every epoch.
        if self.fixed_coords:
            chrom, start, end = self.fixed_windows[idx]
            label_bw, dnase_bw, histone_bws = self._get_bws()
            item = self._build_item_from_coord(chrom, start, end, label_bw, dnase_bw, histone_bws)
            if item is not None:
                return item

        # Dynamic train coordinates: new random windows each epoch.
        for _ in range(self.max_resample):
            row, label_bw, dnase_bw, histone_bws = self._pick_region_and_bws()
            sampled = self._sample_window_from_region(row)
            if sampled is None:
                continue

            chrom, start, end = sampled
            item = self._build_item_from_coord(chrom, start, end, label_bw, dnase_bw, histone_bws)
            if item is not None:
                return item

        return (
            torch.zeros((self.num_ch, SIZE_BP), dtype=torch.float32),
            torch.zeros((OUT_BINS,), dtype=torch.float32),
            torch.zeros((OUT_BINS,), dtype=torch.float32),
        )


def train_one(job, tf, cell, region_type=REGION_TYPE):
    print("\n" + "=" * 80)
    print(
        f"Training BindFormer (RNA-aware; seq + dnase + histone) | TF={tf} | cell={cell} | region={region_type}"
    )

    if region_type not in {"gene", "exon"}:
        raise ValueError(f"region_type must be 'gene' or 'exon', got: {region_type}")

    if not os.path.exists(job.inputs.gtf):
        print("[FATAL] missing GTF:", job.inputs.gtf)
        return None

    label_path = job.inputs.label
    dnase_path = job.inputs.dnase

    try:
        hist_paths = job.inputs.histones
    except Exception as e:
        print("[SKIP]", e)
        return None

    if not os.path.exists(label_path):
        print("[SKIP] missing label:", label_path)
        return None
    if not os.path.exists(dnase_path):
        print("[SKIP] missing dnase:", dnase_path)
        return None

    label_train_bw = pyBigWig.open(label_path)
    label_val_bw = pyBigWig.open(label_path)
    dnase_train_bw = pyBigWig.open(dnase_path)
    dnase_val_bw = pyBigWig.open(dnase_path)
    hist_train_bws = [pyBigWig.open(p) for p in hist_paths]
    hist_val_bws = [pyBigWig.open(p) for p in hist_paths]

    print(f"  DNase: {dnase_path}")
    print(f"  histone files ({len(hist_paths)}):")
    for p in hist_paths:
        print("   -", os.path.basename(p))

    chrom_sizes, chr_train, chr_val, train_regions, val_regions, union_regions = (
        build_rna_sampling_regions(
            label_bw_path=label_path,
            gtf_path=job.inputs.gtf,
            seed=SEED,
            mode=SAMPLING_MODE,
            region_type=region_type,
        )
    )

    region_mask_intervals = regions_df_to_dict(union_regions)

    print("  train chrs:", chr_train)
    print("  val   chrs:", chr_val)
    print(f"  region type: {region_type}")
    print("  Train merged regions:", len(train_regions))
    print("  Val   merged regions:", len(val_regions))
    print("  Train total sampling weight:", int(train_regions["Weight"].sum()))
    print("  Val   total sampling weight:", int(val_regions["Weight"].sum()))

    train_ds = RNAPoolSeqDnaseHistoneMasked(
        sample_size=TRAIN_SAMPLES,
        if_train=1,
        label_train_bw=label_train_bw,
        label_val_bw=label_val_bw,
        dnase_train_bw=dnase_train_bw,
        dnase_val_bw=dnase_val_bw,
        histone_train_bws=hist_train_bws,
        histone_val_bws=hist_val_bws,
        train_regions=train_regions,
        val_regions=val_regions,
        chrom_sizes=chrom_sizes,
        region_mask_intervals=region_mask_intervals,
        sampling_mode=SAMPLING_MODE,
        max_resample=50,
        fixed_coords=False,
    )

    val_ds = RNAPoolSeqDnaseHistoneMasked(
        sample_size=VAL_SAMPLES,
        if_train=0,
        label_train_bw=label_train_bw,
        label_val_bw=label_val_bw,
        dnase_train_bw=dnase_train_bw,
        dnase_val_bw=dnase_val_bw,
        histone_train_bws=hist_train_bws,
        histone_val_bws=hist_val_bws,
        train_regions=train_regions,
        val_regions=val_regions,
        chrom_sizes=chrom_sizes,
        region_mask_intervals=region_mask_intervals,
        sampling_mode=SAMPLING_MODE,
        max_resample=50,
        fixed_coords=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    feat_in = 1 + len(hist_train_bws)  # DNase + histones
    model = UNet1D(seq_in=4, feat_in=feat_in).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model_path = str(job.checkpoint)

    best_val = float("inf")

    try:
        for epoch in range(EPOCHS):
            if epoch == LR_DROP_EPOCH:
                for pg in optimizer.param_groups:
                    pg["lr"] = LR_AFTER_DROP
                print(f"📉 LR -> {LR_AFTER_DROP:g}")

            model.train()
            tr_loss = 0.0
            tr_valid_bins = 0.0

            for x, y, mask in tqdm(
                train_loader, desc=f"[{cell}-{tf}-{region_type}] Epoch {epoch + 1}/{EPOCHS} Train"
            ):
                x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, dtype=torch.float32, non_blocking=True)
                mask = mask.to(device, dtype=torch.float32, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                out = model(x)

                if out.ndim == 2:
                    out = out.unsqueeze(1)

                y_ = y.unsqueeze(1)
                mask_ = mask.unsqueeze(1)

                loss = masked_bce_loss(out, y_, mask_)
                loss.backward()
                optimizer.step()

                tr_loss += float(loss.item())
                tr_valid_bins += float(mask.sum(dim=1).mean().item())

            tr_loss /= max(len(train_loader), 1)
            tr_valid_bins /= max(len(train_loader), 1)
            print(
                f"[{cell}-{tf}-{region_type}] Epoch {epoch + 1} Train Loss: {tr_loss:.4f} | avg valid bins: {tr_valid_bins:.2f}"
            )

            model.eval()
            va_loss = 0.0
            va_valid_bins = 0.0

            with torch.no_grad():
                for x, y, mask in val_loader:
                    x = x.to(device, dtype=torch.float32, non_blocking=True)
                    y = y.to(device, dtype=torch.float32, non_blocking=True)
                    mask = mask.to(device, dtype=torch.float32, non_blocking=True)

                    out = model(x)
                    if out.ndim == 2:
                        out = out.unsqueeze(1)

                    y_ = y.unsqueeze(1)
                    mask_ = mask.unsqueeze(1)

                    loss = masked_bce_loss(out, y_, mask_)
                    va_loss += float(loss.item())
                    va_valid_bins += float(mask.sum(dim=1).mean().item())

            va_loss /= max(len(val_loader), 1)
            va_valid_bins /= max(len(val_loader), 1)
            print(
                f"[{cell}-{tf}-{region_type}] Epoch {epoch + 1} Val Loss: {va_loss:.4f} | avg valid bins: {va_valid_bins:.2f}"
            )

            if va_loss < best_val:
                best_val = va_loss
                torch.save(model.state_dict(), model_path)
                print(f"Saved best: {model_path} (val={best_val:.4f})")

    finally:
        label_train_bw.close()
        label_val_bw.close()
        dnase_train_bw.close()
        dnase_val_bw.close()
        for hb in hist_train_bws:
            hb.close()
        for hb in hist_val_bws:
            hb.close()

    print(f"Done. Best val={best_val:.4f}")
    return model_path


def run(job):
    global genome
    genome = Fasta(job.inputs.fasta, as_raw=True, sequence_always_upper=True)
    try:
        train_one(job, job.target, job.cell)
    finally:
        genome.close()
