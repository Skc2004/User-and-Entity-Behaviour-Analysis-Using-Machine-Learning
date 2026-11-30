"""
Automated Pipeline for Ingesting, Extracting, and Benchmarking Real CMU CERT r4.2 Data.

1. Monitors the active download of r4.2.tar.bz2.
2. Unpacks raw CSVs (logon.csv, device.csv, file.csv, email.csv, http.csv, LDAP/) into data/raw/cert_r4.2/.
3. Ingests genuine events and extracts user-day features into data/processed/user_days_r4.2.parquet.
4. Trains models and evaluates empirical performance against official CERT answers.
5. Re-runs ablations and updates paper artifacts.
"""

from datetime import datetime
import logging
from pathlib import Path
import subprocess
import sys
import tarfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("process_real_cert")


def wait_for_download(archive_path: Path, expected_min_bytes: int = 4_000_000_000, check_interval: int = 15) -> bool:
    """Waits until the curl download completes and size stabilizes."""
    logger.info(f"Monitoring download of {archive_path.name}...")
    last_size = -1
    consecutive_stable = 0

    while True:
        if archive_path.exists():
            cur_size = archive_path.stat().st_size
            mb = cur_size / (1024 * 1024)
            logger.info(f"Current archive size: {mb:.2f} MB")
            if cur_size == last_size and cur_size >= expected_min_bytes:
                consecutive_stable += 1
                if consecutive_stable >= 2:
                    logger.info("Archive download appears complete and stable.")
                    return True
            else:
                consecutive_stable = 0
            last_size = cur_size
        else:
            logger.info("Waiting for archive file to appear...")

        time.sleep(check_interval)


def extract_tarball(archive_path: Path, dest_dir: Path):
    """Extracts r4.2.tar.bz2 using native Windows tar command or tarfile."""
    logger.info(f"Extracting {archive_path.name} to {dest_dir}...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Try fast native tar.exe first
    cmd = ["tar.exe", "-xvf", str(archive_path), "-C", str(dest_dir)]
    logger.info(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd)
    if res.returncode == 0:
        logger.info("Extraction completed successfully with tar.exe.")
        return True

    # Fallback to python tarfile
    logger.info("Falling back to Python tarfile module...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(path=dest_dir)
    logger.info("Python tarfile extraction complete.")
    return True


def run_command(cmd_args: list, desc: str):
    logger.info(f"\n{'='*70}\n[PIPELINE STEP] {desc}\n{'='*70}")
    t0 = time.time()
    res = subprocess.run(cmd_args, cwd=PROJECT_ROOT)
    elapsed = time.time() - t0
    if res.returncode != 0:
        logger.error(f"Step '{desc}' failed with exit code {res.returncode} after {elapsed:.2f}s.")
        sys.exit(res.returncode)
    logger.info(f"Step '{desc}' completed successfully in {elapsed:.2f}s.")


def main():
    raw_dir = PROJECT_ROOT / "data" / "raw" / "cert_r4.2"
    archive_path = raw_dir / "r4.2.tar.bz2"
    answers_csv = raw_dir / "answers" / "insiders.csv"

    # Step 1: Wait for download and extraction
    if not ((raw_dir / "logon.csv").exists() or (raw_dir / "r4.2" / "logon.csv").exists()):
        wait_for_download(archive_path)
        extract_tarball(archive_path, raw_dir)

    # Step 2: Build Real Features
    run_command(
        [sys.executable, "scripts/build_features.py", "--data-dir", str(raw_dir), "--answers-file", str(answers_csv)],
        "Extract User-Day Features from Real CERT CSV Logs"
    )

    # Step 3: Run Empirical Evaluation
    run_command(
        [sys.executable, "scripts/run_empirical_evaluation.py", "--data", "data/processed/user_days_r4.2.parquet", "--ae-epochs", "8", "--deeplog-epochs", "3", "--pattern-epochs", "3"],
        "Empirical Benchmark Evaluation on Real CERT Data"
    )

    # Step 4: Run Ablations
    run_command(
        [sys.executable, "scripts/run_ablations.py"],
        "Ablation Studies & Statistical Significance Testing"
    )

    # Step 5: Regenerate Figures
    run_command(
        [sys.executable, "scripts/generate_paper_figures.py"],
        "Generate Publication-Grade Vector Figures from Real Metrics"
    )

    logger.info("\n>>> REAL CERT DATASET PROCESSING & BENCHMARKING COMPLETE! <<<")


if __name__ == "__main__":
    main()
