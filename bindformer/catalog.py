"""The input order, genome and target are properties of each checkpoint."""

import csv
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "pretrained_models" / "models.csv"


def cases():
    with CATALOG.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def find_case(task, cell, target):
    matches = [r for r in cases() if (r["task"], r["cell"], r["target"]) == (task, cell, target)]
    if len(matches) != 1:
        raise ValueError(f"Unknown case {task}/{cell}/{target}. See pretrained_models/models.csv.")
    return matches[0]


def verify_file(row):
    path = ROOT / row["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {path}")
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    return path
