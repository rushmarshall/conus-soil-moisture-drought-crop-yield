"""Check the archived result files against the paper's registered values.

Sebastian R.O. Marshall
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = ROOT / "data" / "check_inputs"
PUBLISHED = {
    "figure_S11/s11e_values.json": "s11e_values.json",
    "figure_S18/s18_values.json": "s18_values.json",
    "evidence_heat/heat_values.json": "s19_values.json",
}


def main(arguments):
    with tempfile.TemporaryDirectory(prefix="ch1-archived-check-") as directory:
        stage = Path(directory)
        shutil.copytree(ROOT / "code", stage / "code", ignore=shutil.ignore_patterns("__pycache__"))
        (stage / "data").mkdir()
        shutil.copy2(ROOT / "data" / "printed_values.csv", stage / "data" / "printed_values.csv")
        shutil.copytree(ARCHIVED, stage / "results")
        for target, published in PUBLISHED.items():
            destination = stage / "results" / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "data" / "results" / published, destination)
        command = [sys.executable, "-B", "code/check_values.py", "--require-all", *arguments]
        environment = {key: value for key, value in os.environ.items() if not key.startswith("CH1_")}
        return subprocess.run(command, cwd=stage, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
