"""Initialize an isolated Valencia workspace or run one of its independent study stages."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.workspace import ENVIRONMENT, initialize, output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=os.environ.get(ENVIRONMENT),
                        help=f"experiment directory (or export {ENVIRONMENT})")
    commands = parser.add_subparsers(dest="stage", required=True)
    init = commands.add_parser("init", help="initialize an empty experiment directory")
    init.add_argument("--from-wavs", action="store_true", help="rebuild features and fits from raw WAVs")
    init.add_argument("--name", help="add an experimental arm alongside all eight published models")
    init.add_argument("--base", choices=("audio_flow", "ais_flow", "direct", "student", "fused_flow",
                                        "unadjusted_flow", "diffusion"), default="fused_flow",
                      help="input design and reference architecture for the added arm")
    init.add_argument("--model-file", type=Path, help="local Python module defining build(inputs, width)")
    init.add_argument("--start", choices=("last", "best", "scratch"), default="scratch")
    init.add_argument("--setting", choices=("32", "64", "0.001", "0.01"),
                      help="fix a scratch architecture width (or Student ridge) before testing")
    init.add_argument("--epochs", type=int, help="epoch cap, additional to the saved epoch with --start last")
    init.add_argument("--patience", type=int, help="total stale epochs before stopping, including any restored count")
    init.add_argument("--lr", type=float, help="learning rate for a new optimizer")
    gpu = ("checks", "signal-qc", "features", "fit", "predict", "score", "reconcile")
    for stage in ("status", "audit", "acquire", "freeze", *gpu, "figures", "all"):
        sub = commands.add_parser(stage)
        if stage in ("acquire", "all"):
            sub.add_argument("--audio-dir", type=Path)
            sub.add_argument("--parts-dir", type=Path)
    args = parser.parse_args()
    if not args.output_dir:
        parser.error(f"Specify --output-dir DIR before the stage or set {ENVIRONMENT}")
    try:
        path = output_directory(args.output_dir)
        if args.stage == "init":
            # Initialization always reads the checked-in release, including when the shell
            # already points at the yet-to-be-created output directory.
            os.environ.pop(ENVIRONMENT, None)
            arm = None
            if args.name:
                student_ridge = args.base == "student" and not args.model_file
                if args.setting is not None:
                    expected = ("0.001", "0.01") if student_ridge else ("32", "64")
                    if args.start != "scratch" or args.setting not in expected:
                        parser.error(f"--setting is for scratch training and must be one of {expected} for this model")
                if args.model_file and args.start != "scratch":
                    parser.error("A new model module starts from scratch. Published weights use their original architecture.")
                if args.start == "last" and args.lr is not None:
                    parser.error("Continuation restores the saved optimizer and learning rate. Use --start best for a new optimizer.")
                epochs = args.epochs if args.epochs is not None else (5 if args.start == "last" else 80)
                patience = args.patience if args.patience is not None else (15 if args.start == "last" else 10)
                lr = args.lr if args.lr is not None else .001
                if epochs <= 0 or patience <= 0 or not math.isfinite(lr) or lr <= 0:
                    parser.error("epochs, patience and learning rate must be positive")
                if args.start == "last" and patience <= 10:
                    parser.error("Every original checkpoint ended with ten stale epochs. Use --patience above 10 to continue.")
                arm = {"name": args.name, "base": args.base, "start": args.start, "epochs": epochs,
                       "patience": patience, "learning_rate": lr}
                if args.setting is not None:
                    arm["setting"] = float(args.setting) if student_ridge else int(args.setting)
            elif (args.setting is not None or args.model_file or args.start != "scratch" or args.base != "fused_flow"
                  or any(v is not None for v in (args.lr, args.epochs, args.patience))):
                parser.error("Specify --name for an experimental training recipe")
            config = initialize(path, raw=args.from_wavs, arm=arm, model_file=args.model_file)
            print(f"Initialized {path} ({config['source']} inputs, study {config['study']}).")
            return 0
        if not (path/"experiment.json").is_file():
            parser.error(f"Initialize {path} first")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    stage = "render" if args.stage == "figures" else args.stage
    command = [sys.executable]
    if stage in gpu:
        command.append(str(ROOT/"plan/on_ada.py"))
    command.extend((str(ROOT/"scripts/study.py"), stage))
    for name in ("audio_dir", "parts_dir"):
        if value := getattr(args, name, None):
            command.extend(("--"+name.replace("_", "-"), str(value.resolve())))
    return subprocess.run(command, env={**os.environ, ENVIRONMENT: str(path)}).returncode


if __name__ == "__main__":
    raise SystemExit(main())
