"""Run one-window inference with a published BindFormer checkpoint."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from bindformer.catalog import ROOT, find_case, verify_file
from bindformer.model import UNet1D

EXAMPLE = ROOT / "example" / "K562_chr16.npz"


def predict(row, data, device="cpu"):
    """Read one channel-labelled input. Coordinates are zero-based, half-open."""
    names = row["channels"].split("|")
    with np.load(data, allow_pickle=False) as sample:
        x = np.asarray(sample["x"], dtype=np.float32)
        if sample["channels"].tolist() != names:
            raise ValueError(f"Expected these channels in order: {names}")
        for key in ("assembly", "cell"):
            if str(sample[key].item()) != row[key]:
                raise ValueError(f"Input {key} must be {row[key]}")
        chrom = str(sample["chrom"].item())
        start = int(sample["start"].item())
    if start < 0 or x.shape != (len(names), 25600) or not np.isfinite(x).all():
        raise ValueError(f"Expected nonnegative start and finite input of shape ({len(names)}, 25600)")
    model = UNet1D(seq_in=4, feat_in=len(names) - 4)
    state = torch.load(verify_file(row), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    with torch.inference_mode():
        out = model(torch.from_numpy(x[None]).to(device)).cpu().numpy()
    if out.shape != (1, 1, 128) or not np.all((out >= 0) & (out <= 1)):
        raise RuntimeError("Unexpected probability output")
    return chrom, start, out[0, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["cancer", "immune", "rna"], default="rna")
    parser.add_argument("--cell", default="K562")
    parser.add_argument("--target", default="CTCF")
    parser.add_argument("--input", type=Path, default=EXAMPLE)
    parser.add_argument("--output", type=Path, default=Path("results/example.csv"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    row = find_case(args.task, args.cell, args.target)
    if args.output.resolve() in {
        args.input.resolve(),
        (ROOT / row["file"]).resolve(),
        (ROOT / "example/expected_output.csv").resolve(),
    }:
        parser.error("Choose a new output file outside the reference files.")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    chrom, start, probabilities = predict(row, args.input, args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["chrom", "start", "end", "probability"])
        for i, value in enumerate(probabilities):
            left = start + i * 200
            writer.writerow([chrom, left, left + 200, f"{value:.9g}"])
    print(f"Wrote {len(probabilities)} probabilities to {args.output}")


if __name__ == "__main__":
    main()
