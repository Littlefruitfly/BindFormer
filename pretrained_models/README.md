# Model catalog

Each `.pth` is a PyTorch state dictionary with the original training weights. Only paths and filenames have been standardized. The task directory distinguishes DNA and RNA checkpoints that have the same target and cell type.

[models.csv](models.csv) records the target, cell, assembly, ordered input channels, file path relative to the repository root and SHA-256 checksum. The first four channels are A, C, G and T. For each row, construct the model with `seq_in=4` and `feat_in=len(channels) - 4` after splitting the channel string on `|`. The final activation is a sigmoid.

- **Cancer DNA** provides 34 models. Filter the catalog to `figure_3ac=yes` for the 21 TF–cell combinations in the nine-TF cancer comparison. The subset excludes H1-hESC and the targets E2F1, GABPA and NANOG.
- **Immune DNA** provides five CTCF models on GRCh38.
- **RNA** provides nine models across K562 and GM12878. These use cell-specific DNase without the averaged DNase track.

Use `python verify.py` from the repository root to check all files. A successful check establishes file integrity and model compatibility. Reproducing performance metrics requires the matching test inputs.
