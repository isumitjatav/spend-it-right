"""One-command reproduction script for Spend It Right (EnCode · Live2.ai 2027).

Downloads/verifies the real YouNiverse dataset (CC-BY-4.0), runs the locked
calendar-date split, retrains Influencer Intel with split-conformal CQR
calibration, and runs the full Appendix evaluation & ablation harness.

Usage:
    python reproduce.py
    python reproduce.py --skip-download   # if DB already exists
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
DB_PATH = BACKEND / "data" / "spend_it_right_youniverse.db"


def run(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> ({cwd.name}) {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Spend It Right main results in one command")
    parser.add_argument("--shards", type=int, default=10, help="Number of YouNiverse yt_metadata_en shards")
    parser.add_argument("--seed", type=int, default=42, help="Locked random seed")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading if SQLite DB exists")
    args = parser.parse_args()

    if not args.skip_download or not DB_PATH.exists():
        run(
            [
                sys.executable, "-m", "src.data.download_youniverse",
                "--shards", str(args.shards),
                "--max-creators", "500",
                "--max-posts-per-creator", "300",
                "--seed", str(args.seed),
            ],
            cwd=BACKEND,
        )
    else:
        print(f"Skipping download; using existing {DB_PATH}")

    env = os.environ.copy()
    env["SPEND_IT_RIGHT_DB"] = "data/spend_it_right_youniverse.db"
    print("\n>>> (backend) python -m src.evaluate_appendix")
    res = subprocess.run([sys.executable, "-m", "src.evaluate_appendix"], cwd=str(BACKEND), env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)

    print("\nReproduction complete!")
    print(f"  - Data Note:         {ROOT / 'DATA_NOTE.md'}")
    print(f"  - Evaluation Report: {ROOT / 'EVALUATION_REPORT.md'}")
    print(f"  - Raw JSON Results:  {BACKEND / 'data' / 'appendix_eval_results.json'}")
    print(f"  - 200-Post LLM File: {BACKEND / 'data' / 'llm_baseline_sample.json'}")
    print(f"  - Trend Scout Model: {BACKEND / 'models' / 'trend_scout.pkl'}")
    print(f"  - Intel Model:       {BACKEND / 'models' / 'influencer_intel.pkl'}")
    print("\nOptional (requires an LLM API key in env):")
    print("  cd backend && python -m src.run_llm_baseline")


if __name__ == "__main__":
    main()
