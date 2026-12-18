"""Train or evaluate one BindFormer model per process."""

import argparse
from importlib import import_module
from pathlib import Path

from bindformer.catalog import ROOT, find_case, verify_file
from bindformer.inputs import Inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("task", choices=["cancer", "immune", "rna"])
    parser.add_argument("--target", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Task-specific input directory")
    parser.add_argument("--output", type=Path, default=Path("runs"), help="Parent for new runs")
    parser.add_argument(
        "--checkpoint", type=Path, help="Evaluate a local checkpoint instead of the published one"
    )
    parser.add_argument("--workers", type=int, default=0, help="Cancer training data loader workers")
    parser.add_argument("--test-batch", type=int, help="Evaluation windows per batch")
    parser.add_argument("--check-inputs", action="store_true", help="Check file presence only, then exit")
    args = parser.parse_args()
    if args.workers < 0 or (args.workers and (args.task != "cancer" or args.action != "train")):
        parser.error("--workers must be nonnegative and is only used for cancer training")
    if args.test_batch is not None and (args.test_batch < 1 or args.action != "evaluate"):
        parser.error("--test-batch requires evaluation and a positive integer")
    if args.action == "train" and args.checkpoint:
        parser.error("--checkpoint is for evaluation. Training always starts from scratch.")
    try:
        row = find_case(args.task, args.cell, args.target)
        args.inputs = Inputs(args.data_root, row)
    except ValueError as exc:
        parser.error(str(exc))
    args.output = (args.output / args.task / f"{args.target}_{args.cell}" / args.action).resolve()
    if args.output.is_relative_to((ROOT / "pretrained_models").resolve()):
        parser.error("Keep run outputs separate from published weights.")
    paths = args.inputs.required()
    if args.action == "train":
        args.checkpoint = args.output / "best.pth"
    else:
        args.checkpoint = args.checkpoint or verify_file(row)
        paths.append(args.checkpoint)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        parser.error("Missing files:\n" + "\n".join(missing))
    print("Channels:", row["channels"])
    print("Checkpoint:", args.checkpoint)
    if args.check_inputs:
        print(f"Found {len(paths)} files. Contents and coordinates have not been validated.")
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory is not empty: {args.output}. Choose another --output.")
    module = import_module(f"bindformer.{args.action}_{args.task}")
    args.output.mkdir(exist_ok=True, parents=True)
    args.predictions = str(args.output / "predictions")
    args.metrics = str(args.output / "metrics")
    if args.action == "evaluate":
        Path(args.predictions).mkdir(exist_ok=True)
        Path(args.metrics).mkdir(exist_ok=True)
        args.test_batch = args.test_batch or {"cancer": 512, "immune": 50, "rna": 32}[args.task]
    module.run(args)
    if args.action == "train" and not args.checkpoint.is_file():
        raise RuntimeError(
            "Training finished without a checkpoint. Check the labels and validation losses."
        )
    print("Output:", args.output)


if __name__ == "__main__":
    main()
