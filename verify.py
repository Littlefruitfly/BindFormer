"""Check the model inventory, every checkpoint and the bundled regression example."""

import csv
import sys

import numpy as np
import torch

from bindformer.catalog import ROOT, cases, find_case, verify_file
from bindformer.model import UNet1D
from predict import EXAMPLE, predict


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = list(cases())
    if len(rows) != 48 or len({r["file"] for r in rows}) != len(rows):
        raise ValueError("Expected 48 distinct files")
    for r in rows:
        find_case(r["task"], r["cell"], r["target"])
        n = len(r["channels"].split("|"))
        model = UNet1D(seq_in=4, feat_in=n - 4)
        model.load_state_dict(
            torch.load(verify_file(r), map_location="cpu", weights_only=True), strict=True
        )
        with torch.inference_mode():
            y = model.eval()(torch.zeros((1, n, 25600)))
        if tuple(y.shape) != (1, 1, 128) or not ((y >= 0) & (y <= 1)).all():
            raise RuntimeError(f"Invalid output for {r['file']}")
    chrom, start, p = predict(find_case("rna", "K562", "CTCF"), EXAMPLE)
    with (ROOT / "example/expected_output.csv").open(encoding="utf-8", newline="") as handle:
        expected = list(csv.DictReader(handle))
    if len(expected) != 128:
        raise ValueError("The example must have 128 rows")
    for i, row in enumerate(expected):
        a = start + 200 * i
        if (row["chrom"], int(row["start"]), int(row["end"])) != (chrom, a, a + 200):
            raise ValueError(f"Unexpected coordinates in bin {i}")
    np.testing.assert_allclose(p, [float(r["probability"]) for r in expected], rtol=1e-4, atol=1e-5)
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}")
    print(f"Passed {len(rows)} checkpoint checks and all {len(expected)} example bins.")


if __name__ == "__main__":
    main()
