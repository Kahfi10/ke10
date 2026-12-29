"""Automated OpenKBP downloader via git clone with ZIP archive fallback."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import requests

from pi_cmgt.config import safe_extract_zip

logger = logging.getLogger(__name__)

EXPECTED_SPLITS = ("train-pats", "validation-pats", "test-pats")


def _check_provided_data(root_dir: Path) -> dict[str, int]:
    provided_dir = root_dir / "provided-data"
    counts: dict[str, int] = {}
    for split_name in EXPECTED_SPLITS:
        split_dir = provided_dir / split_name
        if split_dir.exists():
            counts[split_name] = sum(1 for p in split_dir.iterdir() if p.is_dir())
        else:
            counts[split_name] = 0
    return counts


def _download_archive_fallback(archive_url: str, output_dir: Path, timeout: int = 120) -> None:
    archive_path = output_dir.parent / f"{output_dir.name}.zip"
    part_path = archive_path.with_suffix(".zip.part")
    response = requests.get(archive_url, stream=True, timeout=timeout)
    response.raise_for_status()
    with part_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1048576):
            if chunk:
                handle.write(chunk)
    part_path.replace(archive_path)

    staging_dir = output_dir.parent / f"_{output_dir.name}_extract"
    safe_extract_zip(archive_path, staging_dir)
    archive_path.unlink(missing_ok=True)

    subdirs = [p for p in staging_dir.iterdir() if p.is_dir()]
    source_root = subdirs[0] if len(subdirs) == 1 else staging_dir
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.move(str(source_root), str(output_dir))
    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)


def download_openkbp(
    output_dir: Path,
    repo_url: str,
    archive_url: str,
    dry_run: bool = False,
    timeout: int = 120,
) -> dict[str, Any]:
    """Acquire OpenKBP repository and verify provided-data directories."""
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return {
            "status": "dry_run",
            "output_dir": str(output_dir),
            "repo_url": repo_url,
            "archive_url": archive_url,
            "method": "git" if shutil.which("git") else "zip_archive",
        }

    method = "existing"
    if not (output_dir / "provided-data").exists():
        git_bin = shutil.which("git")
        cloned = False
        if git_bin:
            if output_dir.exists() and not any(output_dir.iterdir()):
                output_dir.rmdir()
            if not output_dir.exists():
                proc = subprocess.run(
                    [git_bin, "clone", "--depth", "1", repo_url, str(output_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0:
                    cloned = True
                    method = "git"
                else:
                    logger.warning("git clone failed (%s); falling back to ZIP", proc.stderr.strip())
        if not cloned:
            _download_archive_fallback(archive_url, output_dir, timeout=timeout)
            method = "zip_archive"

    split_counts = _check_provided_data(output_dir)
    has_all_splits = all((output_dir / "provided-data" / s).exists() for s in EXPECTED_SPLITS)

    return {
        "status": "completed" if has_all_splits else "incomplete",
        "output_dir": str(output_dir),
        "method": method,
        "has_all_splits": has_all_splits,
        "split_patient_counts": split_counts,
        "total_patients": sum(split_counts.values()),
    }
