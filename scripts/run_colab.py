"""One seed from a Colab terminal or notebook. An optional copy target can be on mounted Drive."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--method", default="seq_fm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--copy-to", type=Path, help="Directory for a new copy of the completed run"
    )
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not args.skip_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(root)], check=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "flowdibo",
        "run",
        "--config",
        str((root / args.config).resolve()),
        "--method",
        args.method,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--output",
        str(args.output.resolve()),
    ]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)
    if args.copy_to:
        shutil.copytree(args.output, args.copy_to)


if __name__ == "__main__":
    main()
