# K562 CTCF RNA example

The example predicts CTCF RNA-associated binding in one 25,600 bp window on hg19 chromosome 16. It uses zero-based, half-open coordinates `[102400, 128000)`. The four nucleotide channels encode the [UCSC hg19 reference sequence](https://api.genome.ucsc.edu/getData/sequence?genome=hg19;chrom=chr16;start=102400;end=128000). The remaining channels come from processed K562 DNase and histone bigWigs. The [histone file table](../preprocessing/rna_histone_inputs.csv) records the accessions in the project sampling scripts.

From the repository root, run `python predict.py`. The reference predictions are in [expected_output.csv](expected_output.csv). The first bin is `[102400, 102600)` and the last is `[127800, 128000)`. All probabilities come directly from the model in evaluation mode. Small floating-point differences between CPUs and PyTorch builds are expected.

This example reports every bin before gene masking or averaging predictions from overlapping windows. It contains no ground-truth labels. Use the RNA evaluation command with annotations and label tracks to calculate chromosome-level metrics.

## Prepare another window

If you have the processed tracks and a reference in the [task input layout](../docs/data.md), install the full requirements and run the following command. Only the sequence and chromatin inputs are read. Labels and GTF annotations are unnecessary for this step.

```bash
python prepare_window.py --task rna --cell K562 --target CTCF --data-root data/rna --chrom chr16 --start 102400 --output results/window.npz
python predict.py --input results/window.npz --output results/window.csv
```

For an independently prepared window, save numeric data and Unicode strings in a NumPy archive with the keys below. Match the channel names and order in [models.csv](../pretrained_models/models.csv). Check the genome assembly and use the same signal processing as the selected model.

| Key | Value |
| --- | --- |
| `x` | Finite float32 array, shape `(channels, 25600)`. Each column represents one base. |
| `channels` | One-dimensional string array containing all channel names in order |
| `cell`, `assembly`, `chrom` | Scalar strings, for example `K562`, `hg19`, `chr16` |
| `start` | Integer start coordinate in bp, zero-based |

For the bundled example the order is A, C, G, T, DNase, H3K27ac, H3K36me3, H3K4me1, H3K4me3 and H3K9ac. Sequence is one-hot encoded. An unknown base has four zeros. Missing signal values are filled with zero. DNA-binding models also require the averaged DNase channel immediately after DNase.

Inspect the supplied archive from the repository root.

```python
import numpy as np

with np.load("example/K562_chr16.npz", allow_pickle=False) as window:
    print(window["channels"].tolist())
    print(window["x"].shape)  # (10, 25600)
```
