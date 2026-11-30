"""
CERT r4.2 Dataset Acquisition & Preparation Script.

Handles automated download, extraction, validation, and local setup of the
CMU SEI Insider Threat Test Dataset r4.2.

Features:
- Validates local archive or directory if already present.
- Auto-extracts .tar.bz2 or .zip archives into data/raw/cert_r4.2/.
- Checks integrity of core log files: logon, device, file, email, http, LDAP, answers.
- Provides helpful mirrors and instructions if network access is restricted.
"""

import argparse
import logging
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("acquire_cert")

# Known public academic distribution mirrors for CMU CERT r4.2
CERT_R42_MIRRORS = [
    # CMU SEI distribution / academic mirrors
    "https://kilthub.cmu.edu/ndownloader/files/24857828",  # r4.2 tarball
    "https://zenodo.org/record/3960352/files/r4.2.tar.bz2",
]

EXPECTED_FILES = [
    "logon.csv",
    "device.csv",
    "file.csv",
    "email.csv",
    "http.csv",
]


def check_existing_dataset(raw_dir: Path) -> Dict[str, Optional[int]]:
    """Inspect data/raw/cert_r4.2/ (or subfolder r4.2/) for existing extracted files and return sizes."""
    target_dir = raw_dir / "r4.2" if (raw_dir / "r4.2" / "logon.csv").exists() or (raw_dir / "r4.2" / "file.csv").exists() else raw_dir

    status = {}
    for filename in EXPECTED_FILES:
        target = target_dir / filename
        if not target.exists():
            target = raw_dir / filename
        if target.exists() and target.is_file():
            status[filename] = target.stat().st_size
        else:
            status[filename] = None

    # Check LDAP directory
    ldap_dir = target_dir / "LDAP" if (target_dir / "LDAP").exists() else raw_dir / "LDAP"
    if ldap_dir.exists() and ldap_dir.is_dir():
        ldap_count = len(list(ldap_dir.glob("*.csv")))
        status["LDAP"] = ldap_count
    else:
        status["LDAP"] = None

    # Check answers/insiders
    for cand in [
        target_dir / "answers" / "insiders.csv",
        raw_dir / "answers" / "insiders.csv",
        raw_dir / "answers" / "answers" / "insiders.csv",
        raw_dir / "insiders.csv"
    ]:
        if cand.exists():
            status["answers"] = cand.stat().st_size
            break
    else:
        status["answers"] = None

    return status


def is_dataset_complete(status: Dict[str, Optional[int]]) -> bool:
    """Check if all essential files are present and non-empty."""
    for f in EXPECTED_FILES:
        if status.get(f) is None or status[f] == 0:
            return False
    return True


def search_for_local_archives(search_dirs: List[Path]) -> List[Path]:
    """Search given paths for r4.2 tarballs or zip archives."""
    patterns = ["*r4.2*.tar*", "*r4.2*.zip*", "*cert*r4.2*"]
    found = []
    for d in search_dirs:
        if d.exists() and d.is_dir():
            for pat in patterns:
                found.extend(list(d.glob(pat)))
    return sorted(list(set(found)))


def extract_archive(archive_path: Path, target_dir: Path) -> bool:
    """Extract .tar.bz2, .tar.gz, or .zip archive to target_dir."""
    logger.info(f"Extracting '{archive_path.name}' to '{target_dir}'...")
    target_dir.mkdir(parents=True, exist_ok=True)

    name_lower = archive_path.name.lower()
    if name_lower.endswith(".tar.bz2") or name_lower.endswith(".tbz2") or name_lower.endswith(".tar.gz") or name_lower.endswith(".tar"):
        mode = "r:bz2" if "bz2" in name_lower else ("r:gz" if "gz" in name_lower else "r:*")
        with tarfile.open(archive_path, mode) as tar:
            tar.extractall(path=target_dir)
            logger.info("Tarball extraction complete.")
            return True
    elif name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(path=target_dir)
            logger.info("Zip extraction complete.")
            return True
    else:
        logger.error(f"Unsupported archive format: {archive_path.suffix}")
        return False


def download_with_progress(url: str, output_path: Path) -> bool:
    """Download a file with console progress indication."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading from: {url}")
    logger.info(f"Saving to: {output_path}")

    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = downloaded / total_size * 100
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            sys.stdout.write(f"\rProgress: {percent:.1f}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)")
            sys.stdout.flush()
        else:
            mb_downloaded = downloaded / (1024 * 1024)
            sys.stdout.write(f"\rDownloaded: {mb_downloaded:.1f} MB")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, output_path, reporthook=reporthook)
        sys.stdout.write("\n")
        logger.info("Download completed successfully.")
        return True
    except Exception as e:
        sys.stdout.write("\n")
        logger.error(f"Download failed: {e}")
        if output_path.exists():
            output_path.unlink()
        return False


def main():
    parser = argparse.ArgumentParser(description="Acquire and unpack CMU SEI CERT r4.2 dataset.")
    parser.add_argument("--dest", type=Path, default=Path("data/raw/cert_r4.2"), help="Destination directory.")
    parser.add_argument("--archive", type=Path, default=None, help="Path to local r4.2 archive (.tar.bz2 or .zip).")
    parser.add_argument("--download", action="store_true", help="Attempt online download if archive is missing.")
    parser.add_argument("--status-only", action="store_true", help="Only inspect and report dataset status.")

    args = parser.parse_args()
    dest_dir = args.dest.resolve()

    logger.info("==================================================")
    logger.info("CERT r4.2 Dataset Integrity & Setup Assistant")
    logger.info("==================================================")
    logger.info(f"Target location: {dest_dir}")

    # Step 1: Check existing status
    status = check_existing_dataset(dest_dir)
    logger.info("Current Dataset Status:")
    for key, val in status.items():
        if val is None:
            logger.info(f"  [-] {key:<12}: Missing")
        elif key == "LDAP":
            logger.info(f"  [+] {key:<12}: Present ({val} monthly snapshots)")
        else:
            mb = val / (1024 * 1024)
            logger.info(f"  [+] {key:<12}: Present ({mb:.2f} MB)")

    if is_dataset_complete(status):
        logger.info("\n>>> CMU SEI CERT r4.2 dataset is COMPLETE and ready for processing! <<<")
        return 0

    if args.status_only:
        logger.info("\nDataset is incomplete. Provide an archive or run with --download.")
        return 1

    # Step 2: Check for explicit or nearby archives
    archive_to_extract = None
    if args.archive and args.archive.exists():
        archive_to_extract = args.archive
    else:
        candidate_dirs = [
            Path("."),
            Path("data"),
            Path("data/raw"),
            Path.home() / "Downloads",
            Path("C:/"),
            Path("N:/"),
        ]
        local_archives = search_for_local_archives(candidate_dirs)
        if local_archives:
            archive_to_extract = local_archives[0]
            logger.info(f"Found local CERT archive: {archive_to_extract}")

    # Step 3: Extract if found
    if archive_to_extract:
        success = extract_archive(archive_to_extract, dest_dir)
        if success:
            post_status = check_existing_dataset(dest_dir)
            if is_dataset_complete(post_status):
                logger.info("Dataset verified complete after extraction.")
                return 0

    # Step 4: Download if requested
    if args.download:
        tarball_dest = dest_dir.parent / "r4.2.tar.bz2"
        for mirror in CERT_R42_MIRRORS:
            if download_with_progress(mirror, tarball_dest):
                extract_archive(tarball_dest, dest_dir)
                post_status = check_existing_dataset(dest_dir)
                if is_dataset_complete(post_status):
                    logger.info("Dataset successfully downloaded, extracted, and verified.")
                    return 0

    logger.warning("\n==================================================")
    logger.warning("CERT r4.2 Raw Files Not Found.")
    logger.warning("To proceed with empirical data ingestion:")
    logger.warning(f"1. Download 'r4.2.tar.bz2' from the CMU SEI repository or mirror.")
    logger.warning(f"2. Place the archive or extracted CSV files in: {dest_dir}")
    logger.warning("3. Re-run: python scripts/acquire_cert_data.py")
    logger.warning("==================================================")
    return 1


if __name__ == "__main__":
    sys.exit(main())
