# Chromatin track utilities

`tracks.py` implements the sampling, normalization and averaging operations from the supplied bigWig scripts. It reads one or more input signals and writes the explicit output path. Use `grch37` for hg19 and `grch38` for GRCh38. Input files must contain chromosomes 1–22 and X with the lengths in [chrom_sizes.json](chrom_sizes.json).

For example, the following commands map a GM12878 histone track to the distribution of the processed GM12878 DNase signal. Run them from the repository root after installing the full requirements and supplying the files.

```bash
python preprocessing/tracks.py sample -rg grch37 -i GM12878.bigwig -o work/dnase.npy
python preprocessing/tracks.py sample -rg grch37 -i ENCFF440GZA.bigWig -o work/histone.npy
python preprocessing/tracks.py normalize -rg grch37 -i ENCFF440GZA.bigWig -s work/histone.npy -r work/dnase.npy -o work/GM12878/H3K27ac.bigwig
```

- **sample** draws a reproducible set of positions with replacement for each chromosome. The sample size is the chromosome length divided by 1,000 and rounded up. Multiple input tracks are summed at each position.
- **normalize** uses the sampled ranks and the reference distribution. It anchors the lowest group at zero, averages the reference ranks for ties and uses linear interpolation with an upper-tail linear fit. Use the same inputs as in the sample step.
- **average** computes the per-base arithmetic mean of the input tracks. Missing values are filled with zero. RNA models do not use an averaged DNase channel.

The [RNA histone file list](rna_histone_inputs.csv) records the ten accessions in the sampling script. The supplied normalization commands directly document the GM12878 mapping. Verify the K562 normalization history from the original processing records before using this example to reconstruct those tracks.

These utilities start from bigWigs. They do not perform alignment, peak calling, replicate consensus calling, or conversion of raw labels to benchmark tracks.
