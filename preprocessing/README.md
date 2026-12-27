# Chromatin track utilities

`tracks.py` implements the sampling, normalization and averaging operations from the supplied bigWig scripts. It reads one or more input signals and writes the explicit output path. Use `grch37` for hg19 and `grch38` for GRCh38. Input files must contain chromosomes 1–22 and X with the lengths in [chrom_sizes.json](chrom_sizes.json).

For both GM12878 and K562, we quantile-normalized each histone signal track using the processed DNase signal from the same cell line as the reference.

The following examples normalize H3K27ac in each cell line. Run the commands from the repository root after installing the full requirements and supplying the input files.

```bash
# GM12878
python preprocessing/tracks.py sample -rg grch37 -i GM12878.bigwig -o work/GM12878/dnase.npy
python preprocessing/tracks.py sample -rg grch37 -i ENCFF440GZA.bigWig -o work/GM12878/histone.npy
python preprocessing/tracks.py normalize -rg grch37 -i ENCFF440GZA.bigWig -s work/GM12878/histone.npy -r work/GM12878/dnase.npy -o work/GM12878/H3K27ac.bigwig

# K562
python preprocessing/tracks.py sample -rg grch37 -i K562.bigwig -o work/K562/dnase.npy
python preprocessing/tracks.py sample -rg grch37 -i ENCFF488FYZ.bigWig -o work/K562/histone.npy
python preprocessing/tracks.py normalize -rg grch37 -i ENCFF488FYZ.bigWig -s work/K562/histone.npy -r work/K562/dnase.npy -o work/K562/H3K27ac.bigwig
```

- **sample** draws a reproducible set of positions with replacement for each chromosome. The sample size is the chromosome length divided by 1,000 and rounded up. Multiple input tracks are summed at each position.
- **normalize** uses the sampled ranks and the reference distribution. It anchors the lowest group at zero, averages the reference ranks for ties and uses linear interpolation with an upper-tail linear fit. Use the same inputs as in the sample step.
- **average** computes the per-base arithmetic mean of the input tracks. Missing values are filled with zero. RNA models do not use an averaged DNase channel.

The [RNA histone file list](rna_histone_inputs.csv) gives the ENCODE accessions for all five marks in each cell line.

These utilities start from bigWigs. They do not perform alignment, peak calling, replicate consensus calling, or conversion of raw labels to benchmark tracks.
