# Data and evaluation

Use one task root per dataset. The trees below are relative to the directory supplied to `--data-root`. Angle brackets denote substitutions. All paths are case-sensitive on Linux. Existing files can be linked into these directories.

## Cancer DNA · hg19

```text
dna_bigwig/{A,C,G,T}.bigwig
dnase_bigwig/<cell>.bigwig
dnase_bigwig/avg.bigwig
histone/<cell>/output/<mark>_refer_<cell>.bigwig
chipseq_200bp_bigwig/<target>_<cell>_200bp.bigwig
```

The four DNA files each hold a single nucleotide indicator. The histone filenames use a lowercase k, for example `H3k27ac_refer_K562.bigwig`. The input catalog uses standard histone names. The DNA and chromatin tracks use bp coordinates.

The cancer label file uses compressed coordinates. One stored position corresponds to 50 genomic bases. Each group of four labels defines one 200 bp bin. Any positive label gives a positive bin. Otherwise, an ambiguous label (−1) masks the bin. Remaining bins are negative. The original training sampler draws a base-level start and looks up label coordinates with integer division by 50. Evaluation uses a 200 bp grid.

## Immune DNA · GRCh38

```text
data/genome/GRCh38.primary_assembly.genome.fa
data/<cell>/TF_label/CTCF_binary_fromPeaks_200bp.bigWig
preprocess_bw/output/<cell>.bigwig
preprocess_bw/output/avg_5immune_cells.bigwig
preprocess_bw/output/<cell>/<mark>.bigwig
```

The average track is shared by the five immune cell types. CD4-positive alpha-beta T cells and natural killer cells use four histone marks. The remaining three models use five. Use cell identifiers as written in the catalog.

## RNA · hg19

```text
data/genome/hg19.fa
data/gencode.v49lift37.annotation.gtf.gz
data/<cell>/labels/<target>/replicate_consensus_peak_calling/consensus_3of3_peaklike_200bp.bigWig
data/<cell>/labels/<target>_binary_fromPeaks_200bp.bigWig
preprocess_bw/output/<cell>.bigwig
preprocess_bw/output/<cell>/<mark>.bigwig
```

Each case requires one label file. ELAVL1 and PABPC1 use the target-specific binary file directly under `labels/`. CTCF, KAT2B, RBBP5 and SUZ12 use the nested consensus file. The annotation provides gene intervals. Training samples windows centered inside gene regions and masks bins outside the gene union. Evaluation averages overlapping windows and restricts scoring to covered bins overlapping genes.

For example, to check the two RNA label layouts before evaluation, run

```bash
python run.py evaluate rna --cell K562 --target CTCF --data-root data/rna --check-inputs
python run.py evaluate rna --cell GM12878 --target ELAVL1 --data-root data/rna --check-inputs
```

For both immune and RNA inputs, binary label bigWigs use ordinary bp coordinates. DNase and histone files accept `.bigwig`, `.bigWig` or `.bw`. Use one file per signal and the exact histone stems in the [model catalog](../pretrained_models/models.csv). FASTA and bigWigs must share chromosome names with the `chr` prefix. Put a matching FASTA index alongside the reference or allow pyfaidx to create one.

## Protocol

| Task | Training chromosomes | Validation | Test | Window spacing at evaluation |
| --- | --- | --- | --- | --- |
| Cancer | 2–7, 9–12 | 13–15 | 16–20, 22, X | Two tilings with offsets 0 and 12,800 bp, including a terminal window |
| Immune | 1–12 | 13–15 | 16–22, X | 6,400 bp |
| RNA | 1–12 | 13–15 | 16–22, X | 6,400 bp |

All training scripts use 100,000 sampled windows per epoch, 30,000 fixed validation windows, 20 epochs, batch size 50, masked binary cross-entropy and Adam. The learning rate changes from 0.001 to 0.0001 after epoch 5. The initial seed is 42. The command runs one case per process. Independent restarts can change the initialization relative to a script that trains many models in sequence.

Outputs are written to `runs/<task>/<target>_<cell>/train/best.pth` or `runs/<task>/<target>_<cell>/evaluate/`. Evaluation saves chromosome predictions, curves and `metrics/summary.csv`. Cancer and RNA report average precision as `AUPRC_AP` and trapezoidal PR area as `AUPRC_curve`. Immune evaluation retains the original trapezoidal `AUPRC` and assigns zero to uncovered terminal bins. All three tasks report AUROC. Use the same definition when comparing scores.

## Inputs outside this repository

The scripts start with prepared tracks. Obtain compatible sequences, signal tracks, labels and annotations before full runs. The cancer workflow follows the processed Leopard benchmark data from ENCODE-DREAM with additional histone signals. Immune and RNA inputs use ENCODE data. The RNA gene mask uses GENCODE v49lift37. The preprocessing directory documents the available utilities and the limits of the supplied data provenance. The example requires none of these external files.
