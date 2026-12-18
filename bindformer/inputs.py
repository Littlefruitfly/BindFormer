"""File layout shared by training, evaluation and the input checker."""

from pathlib import Path


def signal(directory, name):
    """Accept common bigWig extensions and fail on ambiguous inputs."""
    paths = [directory / (name + ext) for ext in (".bigwig", ".bigWig", ".bw")]
    existing = list(dict.fromkeys(p for p in paths if p.is_file()))
    if len(existing) > 1:
        raise ValueError(f"Multiple tracks for {name}: {existing}")
    return str(existing[0] if existing else paths[0])


class Inputs:
    def __init__(self, root, row):
        root = Path(root)
        cell, target, task = row["cell"], row["target"], row["task"]
        names = [s for s in row["channels"].split("|") if s.startswith("H3")]
        self.marks = names
        self.average = None
        self.gtf = None
        self.dna = {}
        self.fasta = None
        if task == "cancer":
            self.dna = {b: str(root / "dna_bigwig" / f"{b}.bigwig") for b in "ACGT"}
            self.dnase = str(root / "dnase_bigwig" / f"{cell}.bigwig")
            self.average = str(root / "dnase_bigwig/avg.bigwig")
            self.label = str(root / "chipseq_200bp_bigwig" / f"{target}_{cell}_200bp.bigwig")
            self.histones = [
                str(root / "histone" / cell / "output" / f"{mark.replace('K', 'k')}_refer_{cell}.bigwig")
                for mark in names
            ]
        else:
            data = root / "data"
            features = root / "preprocess_bw/output"
            self.dnase = signal(features, cell)
            self.histones = [signal(features / cell, mark) for mark in names]
            if task == "immune":
                self.fasta = str(data / "genome/GRCh38.primary_assembly.genome.fa")
                self.average = str(features / "avg_5immune_cells.bigwig")
                self.label = str(data / cell / "TF_label" / f"{target}_binary_fromPeaks_200bp.bigWig")
            else:
                self.fasta = str(data / "genome/hg19.fa")
                self.gtf = str(data / "gencode.v49lift37.annotation.gtf.gz")
                labels = data / cell / "labels"
                if target in {"ELAVL1", "PABPC1"}:
                    self.label = str(labels / f"{target}_binary_fromPeaks_200bp.bigWig")
                else:
                    self.label = str(
                        labels
                        / target
                        / "replicate_consensus_peak_calling"
                        / "consensus_3of3_peaklike_200bp.bigWig"
                    )

    def required(self):
        paths = [
            *self.dna.values(),
            self.fasta,
            self.gtf,
            self.dnase,
            self.average,
            *self.histones,
            self.label,
        ]
        return [Path(p) for p in paths if p is not None]
