# BindFormer

BindFormer combines DNA sequence with chromatin signals to predict transcription factor binding and RNA-associated protein binding. A 25,600 bp input window produces 128 probabilities, one for each consecutive 200 bp bin. Each checkpoint is specific to a task, cell type and target.

## Run a prediction on CPU

Use Python 3.10 or later. From the repository root, run the following commands in a clean virtual environment.

```bash
python -m pip install -r requirements.txt
python predict.py
python verify.py
```

The example runs offline after installation. It uses the K562 CTCF **RNA** checkpoint, a real hg19 window and six processed chromatin tracks. The script writes [128 predictions](example/expected_output.csv) to `results/example.csv`. The linked file contains the reference output. `verify.py` checks each checkpoint's SHA-256 digest, parameter shapes, output shape and probability range. It also compares the example coordinates and probabilities with the reference file.

See [the example and input format](example/README.md) for a description of each channel, the reference sequence and the difference between a single prediction and chromosome-level evaluation.

## Choose a model

All 48 checkpoint files are included in [pretrained_models](https://github.com/Littlefruitfly/BindFormer/tree/main/pretrained_models). The [model catalog](pretrained_models/models.csv) lists their input channels in order. The cancer collection includes models beyond the 21 cases used for Figure 3A and 3C.

| Task | Assembly | Models | Chromatin channels |
| --- | --- | ---: | --- |
| [`cancer`](https://github.com/Littlefruitfly/BindFormer/tree/main/pretrained_models/cancer) · TF binding | hg19 | 34 | DNase, averaged DNase and 2–5 histone marks |
| [`immune`](https://github.com/Littlefruitfly/BindFormer/tree/main/pretrained_models/immune) · CTCF binding | GRCh38 | 5 | DNase, averaged DNase and 4–5 histone marks |
| [`rna`](https://github.com/Littlefruitfly/BindFormer/tree/main/pretrained_models/rna) · RNA-associated binding | hg19 | 9 | DNase and 5 histone marks |

For another case, install the full dependencies and supply the matching sequence and chromatin tracks in the [task input layout](docs/data.md). Labels are optional for a single window.

```bash
python prepare_window.py --task cancer --cell K562 --target TAF1 --data-root data/cancer --chrom chr16 --start 102400 --output my_taf1_window.npz
python predict.py --task cancer --cell K562 --target TAF1 --input my_taf1_window.npz --output results/taf1.csv
```

## Train or evaluate

Full runs require external inputs. Install the additional dependencies on Linux and follow the [data layout and evaluation protocol](docs/data.md). The optional [track processing tools](preprocessing/README.md) operate on existing bigWig signals.

```bash
python -m pip install -r requirements-full.txt
python run.py evaluate cancer --cell K562 --target TAF1 --data-root data/cancer --check-inputs
python run.py evaluate cancer --cell K562 --target TAF1 --data-root data/cancer --test-batch 32
python run.py train immune --cell B_cell --target CTCF --data-root data/immune
python run.py evaluate immune --cell B_cell --target CTCF --data-root data/immune --checkpoint runs/immune/CTCF_B_cell/train/best.pth
python run.py evaluate rna --cell K562 --target CTCF --data-root data/rna
```

Each command runs one case. `train` starts from scratch and saves the checkpoint with the lowest validation loss. `evaluate` uses the published weights unless you specify `--checkpoint`. Use `--output` to choose a different parent folder for a new run. Existing nonempty run directories are protected. Run `python run.py --help` for options.

## Repository guide

| Location | Contents |
| --- | --- |
| [bindformer/model.py](bindformer/model.py) | Original two-branch architecture and masked loss. The class name `UNet1D` is retained for compatibility. |
| [bindformer](bindformer/) | Task-specific training and evaluation, model selection and expected input paths |
| [preprocessing](preprocessing/) | Signal averaging, sampling and quantile normalization |
| [pretrained_models](https://github.com/Littlefruitfly/BindFormer/tree/main/pretrained_models) | Checkpoints and channel metadata |
| [example](example/) | One input window and expected predictions |

This repository contains the BindFormer implementation, trained weights and a small example. Whole-genome signals, binding-label tracks, full annotation files, competing models and manuscript figure scripts are outside its scope.
