"""Run the installed CLI with the standalone CPU fixture."""

import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
subprocess.run(
    [
        sys.executable,
        "-m",
        "cinematic_production_engine",
        str(Path(__file__).with_name("input.json")),
        "--out",
        str(args.out),
    ],
    check=True,
)
