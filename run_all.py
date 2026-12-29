"""Run the complete Taipei CVS site-selection data science & ML pipeline."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STEPS = [
    PROJECT_ROOT / "src" / "01_clean_data.py",
    PROJECT_ROOT / "src" / "03_spatial_features.py",
    PROJECT_ROOT / "src" / "02_eda.py",
    PROJECT_ROOT / "src" / "04_ml_experiments.py",
    PROJECT_ROOT / "src" / "05_export_web_assets.py",
]


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("Taipei Convenience Store Site Selection — Data Science & ML Pipeline")
    print("=" * 72)
    for script in STEPS:
        print(f"\n>>> Running {script.name} ...")
        s_start = time.time()
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            print(f"[ERROR] {script.name} failed with exit code {res.returncode}")
            sys.exit(res.returncode)
        print(f"    ({time.time() - s_start:.2f}s)")
    print("\n" + "=" * 72)
    print(f"All steps completed successfully in {time.time() - t0:.2f}s!")
    print("=" * 72)


if __name__ == "__main__":
    main()
