"""Utilities for sampling, quantile normalization and averaging of bigWig tracks."""

import argparse
import json
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

SIZES = Path(__file__).with_name("chrom_sizes.json")


def sample_positions(lengths):
    """Match the original per-chromosome NumPy seed and sampling with replacement."""
    for i, (chrom, size) in enumerate(lengths.items()):
        count = (size + 999) // 1000
        yield chrom, np.random.RandomState(i).randint(0, size, count)


def make_anchor(sample, reference):
    """Map sample ties to the mean of the corresponding reference ranks."""
    sample, reference = np.sort(sample), np.sort(reference)
    if (
        sample.ndim != 1
        or reference.shape != sample.shape
        or len(sample) < 10
        or not np.isfinite(sample).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Expected two finite one-dimensional samples of equal length >= 10")
    starts = np.flatnonzero(np.diff(sample)) + 1
    if not len(starts):
        raise ValueError("A constant input sample does not define a normalization map.")
    domain = np.r_[0.0, sample[starts]]
    mapped = np.zeros(len(domain))
    for i, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(sample)]), start=1):
        mapped[i] = np.mean(reference[a:b])
    extrapolate = np.poly1d(np.polyfit(sample[-10:], reference[-10:], 1))

    def transform(values):
        result = np.interp(values, domain, mapped)
        above = values > sample[-1]
        result[above] = extrapolate(values[above])
        return result

    return transform


def values(track, chrom, start, end):
    x = np.asarray(track.values(chrom, start, end), dtype=np.float64)
    x[np.isnan(x)] = 0
    return x


def subsample(tracks, lengths):
    parts = []
    for chrom, positions in sample_positions(lengths):
        part = np.zeros(len(positions))
        order = positions.argsort()
        size = lengths[chrom]
        for start in range(0, size, 1_000_000):
            end = min(start + 1_000_000, size)
            lo, hi = np.searchsorted(positions, [start, end], sorter=order)
            idx = order[lo:hi]
            for track in tracks:
                part[idx] += values(track, chrom, start, end)[positions[idx] - start]
        parts.append(part)
    return np.sort(np.concatenate(parts))


def write_track(tracks, lengths, output, transform):
    output.addHeader(list(lengths.items()), maxZooms=0)
    for chrom, size in lengths.items():
        for start in range(0, size, 250_000):
            end = min(start + 250_000, size)
            x = np.zeros(end - start)
            for track in tracks:
                x += values(track, chrom, start, end)
            edges = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
            y = transform(x[edges[:-1]])
            output.addEntries(
                [chrom] * len(y),
                (start + edges[:-1]).tolist(),
                ends=(start + edges[1:]).tolist(),
                values=y.tolist(),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sample", "normalize", "average"])
    parser.add_argument("-i", "--input", type=Path, required=True, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-rg", "--ref-genome", choices=["grch37", "grch38"], required=True)
    parser.add_argument("-s", "--sample", type=Path)
    parser.add_argument("-r", "--ref", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output path. Already exists: {args.output}")
    if args.action == "sample" and args.output.suffix != ".npy":
        parser.error("Use a .npy filename for the sample")
    if args.action == "normalize":
        if not args.sample or not args.ref:
            parser.error("Normalization requires --sample and --ref")
        transform = make_anchor(
            np.load(args.sample, allow_pickle=False), np.load(args.ref, allow_pickle=False)
        )
    elif args.sample or args.ref:
        parser.error("--sample and --ref only apply to normalize")
    else:

        def transform(x):
            return x / len(args.input)

    import pyBigWig

    lengths = json.loads(SIZES.read_text(encoding="utf-8"))[args.ref_genome]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        tracks = [stack.enter_context(closing(pyBigWig.open(str(f)))) for f in args.input]
        for f, track in zip(args.input, tracks):
            chroms = track.chroms()
            for chrom, n in lengths.items():
                if chroms.get(chrom) != n:
                    parser.error(f"{f}: expected {chrom} length {n} for {args.ref_genome}")
        if args.action == "sample":
            np.save(args.output, subsample(tracks, lengths))
        else:
            output = stack.enter_context(closing(pyBigWig.open(str(args.output), "w")))
            write_track(tracks, lengths, output, transform)


if __name__ == "__main__":
    main()
