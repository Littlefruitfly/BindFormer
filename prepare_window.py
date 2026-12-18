"""Extract one prediction input from processed signal tracks without reading labels."""

import argparse
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from bindformer.catalog import find_case
from bindformer.inputs import Inputs


def extract(row, inputs, chrom, start):
    import pyBigWig

    end = start + 25600
    channels = []
    paths = list(inputs.dna.values()) + [inputs.dnase]
    if inputs.average is not None:
        paths.append(inputs.average)
    paths.extend(inputs.histones)
    with ExitStack() as resources:
        if inputs.fasta:
            from pyfaidx import Fasta

            fa = resources.enter_context(
                closing(Fasta(inputs.fasta, as_raw=True, sequence_always_upper=True))
            )
            dna = fa[chrom][start:end]
            if len(dna) != 25600:
                raise ValueError("Window exceeds the sequence length")
            seq = np.frombuffer(dna.encode("ascii"), dtype="S1")
            channels.extend(seq == b.encode("ascii") for b in "ACGT")
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            track = resources.enter_context(closing(pyBigWig.open(path)))
            if track.chroms().get(chrom, 0) < end:
                raise ValueError(f"{path} does not cover {chrom}:{start}-{end}")
            values = np.asarray(track.values(chrom, start, end), dtype=np.float32)
            values[np.isnan(values)] = 0
            channels.append(values)
    x = np.stack(channels).astype(np.float32)
    if x.shape != (len(row["channels"].split("|")), 25600) or not np.isfinite(x).all():
        raise ValueError("Unexpected track dimensions or non-finite signal")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["cancer", "immune", "rna"], required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--chrom", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0:
        parser.error("Start must be nonnegative.")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new .npz file.")
    row = find_case(args.task, args.cell, args.target)
    x = extract(row, Inputs(args.data_root, row), args.chrom, args.start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x=x,
        channels=np.array(row["channels"].split("|")),
        cell=row["cell"],
        assembly=row["assembly"],
        chrom=args.chrom,
        start=args.start,
    )
    print(f"Saved {x.shape} to {args.output}")


if __name__ == "__main__":
    main()
