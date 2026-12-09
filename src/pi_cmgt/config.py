"""Configuration loading, data root resolution, and safe archive utilities."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "datasets.yaml"


def load_dataset_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the dataset and preprocessing YAML configuration."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(f"Invalid dataset configuration structure in {target}")
    return data


def resolve_data_root(cli_data_root: str | Path | None = None) -> Path:
    """Resolve data root directory with priority: CLI > PI_CMGT_DATA_ROOT > <repo>/data."""
    if cli_data_root is not None and str(cli_data_root).strip():
        return Path(cli_data_root).expanduser().resolve()
    env_root = os.environ.get("PI_CMGT_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (REPO_ROOT / "data").resolve()


def default_computehub_data_root(cli_data_root: str | Path | None = None) -> Path:
    """Resolve data root preferring ComputeHub /persist storage when available."""
    if cli_data_root is not None and str(cli_data_root).strip():
        return Path(cli_data_root).expanduser().resolve()
    env_root = os.environ.get("PI_CMGT_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    persist_dir = Path("/persist")
    if persist_dir.exists():
        return (persist_dir / "pi_cmgt_data").resolve()
    return resolve_data_root()


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a ZIP archive into dest_dir while blocking Zip Slip traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted_paths: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            member_path = (dest_resolved / member.filename).resolve()
            if not member_path.is_relative_to(dest_resolved):
                raise ValueError(
                    f"Blocked unsafe ZIP entry outside target directory: {member.filename}"
                )
            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as src, member_path.open("wb") as dst:
                while True:
                    chunk = src.read(1048576)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted_paths.append(member_path)

    return extracted_paths
