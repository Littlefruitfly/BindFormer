"""Train the cancer model for one cell and target via run.py."""

import gc
import os
import random
import zlib

import numpy as np
import pyBigWig
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .model import crossentropy_cut, UNet1D


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

chr_all = [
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

num_bp = np.array(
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

chr_len = dict(zip(chr_all, num_bp))

size = 25600
batch_size = 50
TOTAL_EPOCHS = 20


NUM_WORKERS = 0
PREFETCH_FACTOR = 12
PIN_MEMORY = torch.cuda.is_available()


DEFAULT_TRAIN_SAMPLES = 100000
DEFAULT_VALI_SAMPLES = 30000


CHR_TRAIN = [
    "chr2",
    "chr3",
    "chr4",
    "chr5",
    "chr6",
    "chr7",
    "chr9",
    "chr10",
    "chr11",
    "chr12",
]

CHR_VAL = ["chr13", "chr14", "chr15"]


seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


list_dna = ["A", "C", "G", "T"]


def build_index_set(chr_set):
    """Weight the chromosome sampler by sequence length."""
    lengths = np.array([chr_len[chrom] for chrom in chr_set], dtype=np.float64)
    freq = np.rint(lengths / lengths.sum() * 1000).astype(int)
    index_set = np.concatenate([np.repeat(chrom, n) for chrom, n in zip(chr_set, freq) if n > 0])
    return index_set.astype(str)


index_set_train = build_index_set(CHR_TRAIN)
index_set_val = build_index_set(CHR_VAL)

print("Fixed training chromosomes:", CHR_TRAIN)
print("Fixed validation chromosomes:", CHR_VAL)


def make_coords(sample_size, index_set, rng_seed):
    """Generate the window coordinates without loading tracks."""
    rng = np.random.default_rng(rng_seed)
    chromosome_index = index_set.copy()
    rng.shuffle(chromosome_index)

    coords = []
    chromosome_position = 0

    for _ in range(sample_size):
        if chromosome_position == len(chromosome_index):
            chromosome_position = 0
            rng.shuffle(chromosome_index)

        chrom = str(chromosome_index[chromosome_position])
        chromosome_position += 1

        start = int(rng.integers(0, chr_len[chrom] - size))
        coords.append((chrom, start))

    return coords


def require_files(paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        msg = "Missing input files:\n" + "\n".join(missing[:20])
        if len(missing) > 20:
            msg += f"\n... and {len(missing) - 20} more"
        raise FileNotFoundError(msg)


class BigWigWindowDataset(Dataset):
    """Open independent bigWig handles in each data loader worker."""

    def __init__(
        self,
        coords,
        dna_paths,
        dnase_path,
        avg_dnase_path,
        histone_paths,
        label_path,
        size=25600,
    ):
        self.coords = coords
        self.dna_paths = dna_paths
        self.dnase_path = dnase_path
        self.avg_dnase_path = avg_dnase_path
        self.histone_paths = histone_paths
        self.label_path = label_path
        self.size = size
        self.num_histone = len(histone_paths)
        self.num_channel = 4 + 2 + self.num_histone

        self._opened = False
        self._dna_bws = None
        self._dnase_bw = None
        self._avg_dnase_bw = None
        self._histone_bws = None
        self._label_bw = None

    def __len__(self):
        return len(self.coords)

    def __getstate__(self):
        """Only share paths and coordinates between processes."""
        state = self.__dict__.copy()
        state["_opened"] = False
        state["_dna_bws"] = None
        state["_dnase_bw"] = None
        state["_avg_dnase_bw"] = None
        state["_histone_bws"] = None
        state["_label_bw"] = None
        return state

    def _open_bws(self):
        if self._opened:
            return
        self._dna_bws = {base: pyBigWig.open(self.dna_paths[base]) for base in list_dna}
        self._dnase_bw = pyBigWig.open(self.dnase_path)
        self._avg_dnase_bw = pyBigWig.open(self.avg_dnase_path)
        self._histone_bws = [pyBigWig.open(p) for p in self.histone_paths]
        self._label_bw = pyBigWig.open(self.label_path)
        self._opened = True

    def close(self):
        if not self._opened:
            return
        for bw in self._dna_bws.values():
            bw.close()
        self._dnase_bw.close()
        self._avg_dnase_bw.close()
        for bw in self._histone_bws:
            bw.close()
        self._label_bw.close()
        self._opened = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getitem__(self, idx):
        self._open_bws()

        chrom, start = self.coords[idx]
        end = start + self.size

        label = np.asarray(
            self._label_bw.values(chrom, start // 50, end // 50),
            dtype=np.float32,
        )
        label = np.nan_to_num(label, nan=0.0)
        label_reshaped = label.reshape(128, 4)

        # Priority: B/1 > A/-1 > U/0
        label = np.where(
            (label_reshaped == 1).any(axis=1),
            1.0,
            np.where((label_reshaped == -1).any(axis=1), -1.0, 0.0),
        ).astype(np.float32)

        image = np.zeros((self.num_channel, self.size), dtype=np.float32)
        channel = 0

        for base in list_dna:
            image[channel, :] = np.nan_to_num(
                np.asarray(
                    self._dna_bws[base].values(chrom, start, end),
                    dtype=np.float32,
                ),
                nan=0.0,
            )
            channel += 1

        image[channel, :] = np.nan_to_num(
            np.asarray(self._dnase_bw.values(chrom, start, end), dtype=np.float32),
            nan=0.0,
        )
        channel += 1

        image[channel, :] = np.nan_to_num(
            np.asarray(self._avg_dnase_bw.values(chrom, start, end), dtype=np.float32),
            nan=0.0,
        )
        channel += 1

        for histone_bw in self._histone_bws:
            image[channel, :] = np.nan_to_num(
                np.asarray(histone_bw.values(chrom, start, end), dtype=np.float32),
                nan=0.0,
            )
            channel += 1

        return torch.from_numpy(image), torch.from_numpy(label)


def make_loader(dataset, batch_size, shuffle, is_train):
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=PIN_MEMORY,
        num_workers=NUM_WORKERS,
    )
    if NUM_WORKERS > 0:
        kwargs["prefetch_factor"] = PREFETCH_FACTOR

        kwargs["persistent_workers"] = not is_train
    return DataLoader(dataset, **kwargs)


def train_model(
    model,
    make_train_loader,
    val_loader,
    optimizer,
    the_tf,
    cell_train,
    device="cuda",
    save_dir="./models",
    total_epochs=TOTAL_EPOCHS,
):
    best_val_loss = float("inf")
    model.to(device)

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "best.pth")

    for epoch in range(total_epochs):
        print(
            f"\n[{cell_train}-{the_tf}] Streaming a new training coordinate set "
            f"for epoch {epoch + 1}/{total_epochs}..."
        )
        train_loader = make_train_loader(epoch)

        if epoch == 5:
            for param_group in optimizer.param_groups:
                param_group["lr"] = 1e-4
            print("Learning rate reduced to 1e-4")

        model.train()
        train_loss = 0.0

        for images, labels in tqdm(
            train_loader,
            desc=f"[{cell_train}-{the_tf}] Epoch {epoch + 1}/{total_epochs} - Training",
        ):
            images = images.to(device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device, dtype=torch.float32, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            labels = labels.unsqueeze(1)

            loss = crossentropy_cut(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f"[{cell_train}-{the_tf}] Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}")

        del train_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in tqdm(
                val_loader,
                desc=f"[{cell_train}-{the_tf}] Epoch {epoch + 1}/{total_epochs} - Validation",
            ):
                images = images.to(device, dtype=torch.float32, non_blocking=True)
                labels = labels.to(device, dtype=torch.float32, non_blocking=True)

                outputs = model(images)
                labels = labels.unsqueeze(1)
                loss = crossentropy_cut(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"[{cell_train}-{the_tf}] Epoch {epoch + 1} - Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_path)
            print(
                f"[{cell_train}-{the_tf}] Saved best model at epoch "
                f"{epoch + 1} (val loss={avg_val_loss:.4f})"
            )

    print(f"Training complete for {cell_train}-{the_tf}.")
    print(f"Best model: {model_path}")


def run(job):
    global NUM_WORKERS
    NUM_WORKERS = job.workers
    the_tf, cell_train, cell_vali = job.target, job.cell, job.cell
    train_samples, vali_samples = DEFAULT_TRAIN_SAMPLES, DEFAULT_VALI_SAMPLES
    save_dir = str(job.output)
    dna_paths = job.inputs.dna
    dnase_train_path = dnase_vali_path = job.inputs.dnase
    avg_dnase_path = job.inputs.average
    histone_train_paths = histone_vali_paths = job.inputs.histones
    histone_marks_train = job.inputs.marks
    label_train_path = label_vali_path = job.inputs.label
    require_files(job.inputs.required())

    combo_seed = seed + (zlib.adler32(f"{the_tf}_{cell_train}_{cell_vali}".encode()) % 100000)

    print(
        f"[{cell_train}-{the_tf}] Generating fixed validation coordinates ({vali_samples:,} samples)..."
    )
    val_coords = make_coords(
        sample_size=vali_samples,
        index_set=index_set_val,
        rng_seed=combo_seed + 99991,
    )
    val_dataset = BigWigWindowDataset(
        coords=val_coords,
        dna_paths=dna_paths,
        dnase_path=dnase_vali_path,
        avg_dnase_path=avg_dnase_path,
        histone_paths=histone_vali_paths,
        label_path=label_vali_path,
        size=size,
    )
    val_loader = make_loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        is_train=False,
    )

    def make_train_loader(epoch):
        train_coords = make_coords(
            sample_size=train_samples,
            index_set=index_set_train,
            rng_seed=combo_seed + epoch,
        )
        train_dataset = BigWigWindowDataset(
            coords=train_coords,
            dna_paths=dna_paths,
            dnase_path=dnase_train_path,
            avg_dnase_path=avg_dnase_path,
            histone_paths=histone_train_paths,
            label_path=label_train_path,
            size=size,
        )
        return make_loader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            is_train=True,
        )

    feat_in = 2 + len(histone_marks_train)
    model = UNet1D(seq_in=4, feat_in=feat_in).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    train_model(
        model=model,
        make_train_loader=make_train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        the_tf=the_tf,
        cell_train=cell_train,
        device=device,
        save_dir=save_dir,
        total_epochs=TOTAL_EPOCHS,
    )

    del val_loader, val_dataset, model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
