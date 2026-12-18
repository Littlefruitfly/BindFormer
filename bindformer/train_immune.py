"""Train the immune model for one cell and target via run.py."""

import os
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pyBigWig
from pyfaidx import Fasta
from tqdm import tqdm

from .model import crossentropy_cut, UNet1D


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# window / label resolution
SIZE_BP = 25600
BIN_BP = 200
OUT_BINS = SIZE_BP // BIN_BP  # 128

# training sampling
TRAIN_SAMPLES = 100000
VAL_SAMPLES = 30000
BATCH_SIZE = 50
EPOCHS = 20
LR = 1e-3
LR_DROP_EPOCH = 5
LR_AFTER_DROP = 1e-4


# train: chr1-chr12
# validation: chr13-chr15
TRAIN_CHRS = [f"chr{i}" for i in range(1, 13)]
VAL_CHRS = [f"chr{i}" for i in range(13, 16)]
ALLOWED_CHRS = TRAIN_CHRS + VAL_CHRS


BASE_TO_ROW = {b: i for i, b in enumerate("ACGT")}


def fetch_onehot(chrom, start, end, dtype=np.float32):
    seq = genome[chrom][start:end]
    arr = np.frombuffer(seq.encode("ascii"), dtype="S1")
    onehot = np.zeros((4, end - start), dtype=dtype)
    for b, i in BASE_TO_ROW.items():
        onehot[i] = arr == b.encode("ascii")
    return onehot  # (4, L)


def make_chr_splits(chr_len_bp: dict):
    """
    Fixed split:
      train: chr1-chr12
      val:   chr13-chr16

    chr_len_bp: {chr: bp_length}, already filtered to allowed chrs.
    Missing chromosomes are reported and ignored.
    """
    chr_train = [c for c in TRAIN_CHRS if c in chr_len_bp]
    chr_val = [c for c in VAL_CHRS if c in chr_len_bp]

    missing_train = [c for c in TRAIN_CHRS if c not in chr_len_bp]
    missing_val = [c for c in VAL_CHRS if c not in chr_len_bp]

    if missing_train:
        print("[WARN] missing train chromosomes in label bigWig:", missing_train)
    if missing_val:
        print("[WARN] missing validation chromosomes in label bigWig:", missing_val)

    if len(chr_train) == 0:
        raise ValueError("No training chromosomes found in label bigWig.")
    if len(chr_val) == 0:
        raise ValueError("No validation chromosomes found in label bigWig.")

    return chr_train, chr_val


def make_weighted_index(chr_list, chr_len_bp, total=1000, seed=42):
    """
    build an array of chromosomes repeated proportional to length
    """
    lens = np.array([chr_len_bp[c] for c in chr_list], dtype=np.float64)
    freq = np.rint(lens / lens.sum() * total).astype(int)
    arr = []
    for c, f in zip(chr_list, freq):
        arr.extend([c] * int(f))
    arr = np.array(arr, dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(arr)
    return arr


def labels_128bins_from_binary_bw(label_bw, chrom, start_bp, end_bp, out_bins=128):
    """
    label_bw: binary bigWig at bp coords (0/1)
    return y: (128,) float32 in {0,1}
    """
    vals = label_bw.stats(chrom, start_bp, end_bp, nBins=out_bins, type="max")
    y = np.array([v if v is not None else 0.0 for v in vals], dtype=np.float32)
    y = (y > 0.5).astype(np.float32)
    return y


def bw_values_1bp(bw, chrom, start, end):
    v = np.array(bw.values(chrom, start, end), dtype=np.float32)
    return np.nan_to_num(v, nan=0.0)


class GenomeRandomSeqDnaseAvgHistone(Dataset):
    """
    output:
      x: (C, 25600) where C = 4 + 2 + n_histone
         - 4 DNA
         - 2 DNase feats: [dnase, dnase_avg]
         - n_histone histones (use all found)
      y: (128,) binary labels aligned to 200bp bins

    fixed_coords=False:
      train mode. __getitem__ samples a new random window on the fly.
      Therefore every epoch sees newly sampled windows.

    fixed_coords=True:
      validation mode. Coordinates are sampled once at initialization and then fixed.
      Therefore validation loss is comparable across epochs.
    """

    def __init__(
        self,
        sample_size,
        chr_index,  # weighted chromosome array
        chr_len_bp,  # {chr: bp}
        label_bw,
        dnase_bw,
        avg_bw,
        histone_bws,
        max_resample=50,
        fixed_coords=False,
        seed=42,
    ):
        self.sample_size = int(sample_size)
        self.chr_index = np.array(chr_index, dtype=object)
        self.chr_len_bp = chr_len_bp
        self.label_bw = label_bw
        self.dnase_bw = dnase_bw
        self.avg_bw = avg_bw
        self.histone_bws = histone_bws
        self.max_resample = int(max_resample)
        self.fixed_coords = bool(fixed_coords)
        self.seed = int(seed)

        self.n_hist = len(histone_bws)
        self.num_ch = 4 + 2 + self.n_hist  # DNase + DNase_avg + histones

        self.ptr = 0
        self.rng = np.random.default_rng(self.seed)
        self.rng.shuffle(self.chr_index)

        if self.fixed_coords:
            self.coords = self._sample_fixed_coords()
        else:
            self.coords = None

    def __len__(self):
        return self.sample_size

    def _pick_chr(self):
        if self.ptr >= len(self.chr_index):
            self.ptr = 0
            self.rng.shuffle(self.chr_index)
        chrom = str(self.chr_index[self.ptr])
        self.ptr += 1
        return chrom

    def _sample_one_coord(self):
        """
        Randomly sample one valid 200-bp-aligned genomic window.
        Returns:
          (chrom, start, end)
        """
        for _ in range(self.max_resample):
            chrom = self._pick_chr()
            L = int(self.chr_len_bp[chrom])
            if L <= SIZE_BP + BIN_BP:
                continue

            # start is forced to be a multiple of 200 to align labels.
            max_start = (L - SIZE_BP) // BIN_BP
            if max_start <= 0:
                continue

            start_bin = self.rng.integers(0, max_start)
            start = int(start_bin * BIN_BP)
            end = start + SIZE_BP
            return chrom, start, end

        return None

    def _sample_fixed_coords(self):
        coords = []
        while len(coords) < self.sample_size:
            coord = self._sample_one_coord()
            if coord is not None:
                coords.append(coord)

        print(f"  Fixed validation coordinates generated: {len(coords)}")
        return coords

    def _build_xy(self, chrom, start, end):
        # labels (128 bins)
        y = labels_128bins_from_binary_bw(self.label_bw, chrom, start, end, out_bins=OUT_BINS)

        # input features
        x = np.zeros((self.num_ch, SIZE_BP), dtype=np.float32)

        # DNA 4ch
        x[0:4, :] = fetch_onehot(chrom, start, end)

        # DNase (ch=4)
        x[4, :] = bw_values_1bp(self.dnase_bw, chrom, start, end)

        # DNase-avg (ch=5)
        x[5, :] = bw_values_1bp(self.avg_bw, chrom, start, end)

        # Histone(s) start at ch=6
        for i, hb in enumerate(self.histone_bws):
            x[6 + i, :] = bw_values_1bp(hb, chrom, start, end)

        return torch.from_numpy(x), torch.from_numpy(y)

    def __getitem__(self, idx):
        if self.fixed_coords:
            chrom, start, end = self.coords[idx]
            return self._build_xy(chrom, start, end)

        # train mode: sample on the fly. Every __getitem__ call can produce a new window.
        coord = self._sample_one_coord()
        if coord is not None:
            chrom, start, end = coord
            return self._build_xy(chrom, start, end)

        # fallback
        x = torch.zeros((self.num_ch, SIZE_BP), dtype=torch.float32)
        y = torch.zeros((OUT_BINS,), dtype=torch.float32)
        return x, y


def train_one(job, tf, cell):
    print("\n" + "=" * 80)
    print(f"Training BindFormer (seq + dnase + dnase_avg + histone) | TF={tf} | cell={cell}")

    if not os.path.exists(job.inputs.average):
        print("[FATAL] missing avg bigWig:", job.inputs.average)
        return None

    # --- open bigWigs ---
    label_path = job.inputs.label
    dnase_path = job.inputs.dnase
    hist_paths = job.inputs.histones

    if not os.path.exists(label_path):
        print("[SKIP] missing label:", label_path)
        return None
    if not os.path.exists(dnase_path):
        print("[SKIP] missing dnase:", dnase_path)
        return None

    label_bw = pyBigWig.open(label_path)
    dnase_bw = pyBigWig.open(dnase_path)
    avg_bw = pyBigWig.open(job.inputs.average)
    hist_bws = [pyBigWig.open(p) for p in hist_paths]

    print(f"  DNase   : {dnase_path}")
    print(f"  DNaseAvg: {job.inputs.average}")
    print(f"  histone files ({len(hist_paths)}):")
    for p in hist_paths:
        print("   -", os.path.basename(p))

    chroms_all = label_bw.chroms()
    chr_len_bp = {c: int(chroms_all[c]) for c in chroms_all if c in ALLOWED_CHRS}

    # split train/val
    chr_train, chr_val = make_chr_splits(chr_len_bp)
    index_train = make_weighted_index(chr_train, chr_len_bp, total=1000, seed=SEED)
    index_val = make_weighted_index(chr_val, chr_len_bp, total=1000, seed=SEED)

    print("  train chrs:", chr_train)
    print("  val   chrs:", chr_val)

    # datasets
    train_ds = GenomeRandomSeqDnaseAvgHistone(
        sample_size=TRAIN_SAMPLES,
        chr_index=index_train,
        chr_len_bp=chr_len_bp,
        label_bw=label_bw,
        dnase_bw=dnase_bw,
        avg_bw=avg_bw,
        histone_bws=hist_bws,
        max_resample=50,
        fixed_coords=False,
        seed=SEED,
    )
    val_ds = GenomeRandomSeqDnaseAvgHistone(
        sample_size=VAL_SAMPLES,
        chr_index=index_val,
        chr_len_bp=chr_len_bp,
        label_bw=label_bw,
        dnase_bw=dnase_bw,
        avg_bw=avg_bw,
        histone_bws=hist_bws,
        max_resample=50,
        fixed_coords=True,
        seed=SEED + 1000,
    )

    # loaders
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # model: seq_in=4, feat_in = 2 + N_histone  (dnase + avg + histones)
    feat_in = 2 + len(hist_bws)
    model = UNet1D(seq_in=4, feat_in=feat_in).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    model_path = str(job.checkpoint)

    best_val = float("inf")

    for epoch in range(EPOCHS):
        if epoch == LR_DROP_EPOCH:
            for pg in optimizer.param_groups:
                pg["lr"] = LR_AFTER_DROP
            print(f"📉 LR -> {LR_AFTER_DROP:g}")

        model.train()
        tr_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"[{cell}-{tf}] Epoch {epoch + 1}/{EPOCHS} Train"):
            x = x.to(device, dtype=torch.float32, non_blocking=True)  # (B,C,25600)
            y = y.to(device, dtype=torch.float32, non_blocking=True)  # (B,128)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)  # (B,1,128) or (B,128)

            if out.ndim == 2:
                out = out.unsqueeze(1)  # (B,1,128)
            y_ = y.unsqueeze(1)  # (B,1,128)

            loss = crossentropy_cut(out, y_)
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item())

        tr_loss /= max(len(train_loader), 1)
        print(f"[{cell}-{tf}] Epoch {epoch + 1} Train Loss: {tr_loss:.4f}")

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, dtype=torch.float32, non_blocking=True)

                out = model(x)
                if out.ndim == 2:
                    out = out.unsqueeze(1)
                y_ = y.unsqueeze(1)

                loss = crossentropy_cut(out, y_)
                va_loss += float(loss.item())

        va_loss /= max(len(val_loader), 1)
        print(f"[{cell}-{tf}] Epoch {epoch + 1} Val Loss: {va_loss:.4f}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), model_path)
            print(f"Saved best: {model_path} (val={best_val:.4f})")

    # close bws
    label_bw.close()
    dnase_bw.close()
    avg_bw.close()
    for hb in hist_bws:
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
