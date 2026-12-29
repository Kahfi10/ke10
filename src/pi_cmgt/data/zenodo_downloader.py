"""Automated Zenodo downloader with MD5 verification, resumable transfers, and parallel HTTP Range support."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from pi_cmgt.config import safe_extract_zip

logger = logging.getLogger(__name__)

ZENODO_API_URL = "https://zenodo.org/api/records/{record_id}"
DEFAULT_HEADERS = {
    "User-Agent": "PI-CMGT-Research-Downloader/1.0 (+https://zenodo.org)"
}
PARALLEL_RANGE_MIN_BYTES = 5 * 1024 * 1024  # 5 MiB


def _request_with_retry(
    url: str,
    *,
    stream: bool = False,
    timeout: int = 60,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    """Perform an HTTP GET request with exponential backoff on transient failures."""
    req_headers = {**DEFAULT_HEADERS, **(headers or {})}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.get(
                url, stream=stream, timeout=timeout, headers=req_headers
            )
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_s = backoff_base ** (attempt + 1)
                logger.warning(
                    "HTTP GET failed (%s/%s) for %s: %s; retrying in %.1fs",
                    attempt + 1,
                    max_retries,
                    url,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed GET request after {max_retries} attempts: {url}") from last_exc


def fetch_zenodo_record(record_id: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch metadata JSON for a Zenodo record."""
    url = ZENODO_API_URL.format(record_id=record_id)
    response = _request_with_retry(url, stream=False, timeout=timeout)
    payload = response.json()
    if not isinstance(payload, dict) or "files" not in payload:
        raise ValueError(f"Unexpected Zenodo API response for record {record_id}")
    return payload


def compute_md5(file_path: Path, chunk_size: int = 1048576) -> str:
    """Compute hex MD5 digest of a local file."""
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_expected_md5(raw_checksum: str | None) -> str | None:
    if not raw_checksum:
        return None
    if ":" in raw_checksum:
        algo, hex_val = raw_checksum.split(":", 1)
        if algo.lower() == "md5":
            return hex_val.lower()
        return None
    return raw_checksum.lower()


def _supports_http_range(url: str, timeout: int = 30) -> bool:
    """Check whether remote endpoint advertises byte-range support."""
    try:
        resp = requests.head(
            url, headers=DEFAULT_HEADERS, allow_redirects=True, timeout=timeout
        )
        accept_ranges = str(resp.headers.get("Accept-Ranges", "")).lower()
        return resp.status_code < 400 and "bytes" in accept_ranges
    except Exception:
        return False


def _download_range_chunk(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    timeout: int,
    max_retries: int = 5,
) -> int:
    """Download a single byte range [start, end] with per-chunk retry on broken streams."""
    expected_len = end - start + 1
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = _request_with_retry(
                url,
                stream=True,
                timeout=timeout,
                headers={"Range": f"bytes={start}-{end}"},
            )
            if resp.status_code != 206:
                raise RuntimeError(
                    f"Expected HTTP 206 Partial Content for range {start}-{end}, got {resp.status_code}"
                )
            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=262144):
                if chunk:
                    buf.extend(chunk)
            if len(buf) != expected_len:
                raise IOError(
                    f"Short range read for {start}-{end}: got {len(buf)} of {expected_len} bytes"
                )
            with part_path.open("r+b") as handle:
                handle.seek(start)
                handle.write(buf)
            return len(buf)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_s = min(15.0, 1.5 ** (attempt + 1))
                logger.warning(
                    "Range %d-%d failed (%d/%d): %s; retrying in %.1fs",
                    start,
                    end,
                    attempt + 1,
                    max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
    raise RuntimeError(
        f"Failed range {start}-{end} after {max_retries} attempts"
    ) from last_exc


def _download_single_stream(
    url: str,
    part_path: Path,
    filename: str,
    expected_size: int,
    timeout: int,
) -> None:
    response = _request_with_retry(url, stream=True, timeout=timeout)
    total = expected_size or int(response.headers.get("Content-Length", 0))
    with part_path.open("wb") as handle, tqdm(
        total=total or None,
        unit="B",
        unit_scale=True,
        desc=filename,
        leave=False,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=1048576):
            if chunk:
                handle.write(chunk)
                pbar.update(len(chunk))


def _download_parallel_ranges(
    url: str,
    part_path: Path,
    filename: str,
    total_size: int,
    num_workers: int,
    timeout: int,
    chunk_size: int = 16 * 1024 * 1024,
) -> None:
    """Download a large file concurrently using fixed-size HTTP Range segments."""
    with part_path.open("wb") as handle:
        handle.truncate(total_size)

    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < total_size:
        end = min(total_size - 1, pos + chunk_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    with tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        desc=f"{filename} ({num_workers}x)",
        leave=False,
    ) as pbar:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [
                pool.submit(_download_range_chunk, url, part_path, start, end, timeout)
                for start, end in ranges
            ]
            for fut in as_completed(futures):
                pbar.update(fut.result())


def download_zenodo_dataset(
    record_id: str,
    output_dir: Path,
    dry_run: bool = False,
    extract_zips: bool = True,
    file_filter: list[str] | None = None,
    timeout: int = 120,
    num_workers: int = 8,
) -> dict[str, Any]:
    """Download, verify MD5 checksums, and optionally extract a Zenodo dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    record = fetch_zenodo_record(record_id=record_id, timeout=timeout)
    files = record.get("files", [])
    selected_files = []
    for entry in files:
        key = entry.get("key") or entry.get("filename") or ""
        if file_filter and not any(tok in key for tok in file_filter):
            continue
        selected_files.append(
            {
                "filename": key,
                "size_bytes": int(entry.get("size", 0)),
                "checksum": entry.get("checksum"),
                "md5": _parse_expected_md5(entry.get("checksum")),
                "download_url": entry.get("links", {}).get("self", ""),
            }
        )

    manifest = {
        "record_id": record_id,
        "doi": record.get("doi"),
        "title": record.get("metadata", {}).get("title"),
        "file_count": len(selected_files),
        "total_size_bytes": sum(f["size_bytes"] for f in selected_files),
        "files": selected_files,
    }
    manifest_path = output_dir / "zenodo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if dry_run:
        return {
            "status": "dry_run",
            "record_id": record_id,
            "manifest_path": str(manifest_path),
            "file_count": len(selected_files),
            "total_size_bytes": manifest["total_size_bytes"],
            "downloaded": [],
            "skipped": [],
            "extracted": [],
        }

    downloaded: list[str] = []
    skipped: list[str] = []
    extracted: list[str] = []

    for item in selected_files:
        filename = item["filename"]
        url = item["download_url"]
        expected_md5 = item["md5"]
        size_bytes = item["size_bytes"]
        if not url:
            raise ValueError(f"Missing download URL for Zenodo file: {filename}")

        target_path = (output_dir / filename).resolve()
        if not target_path.is_relative_to(output_dir.resolve()):
            raise ValueError(f"Unsafe Zenodo filename outside output_dir: {filename}")
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if target_path.exists():
            if expected_md5 is None or compute_md5(target_path) == expected_md5:
                logger.info("Skipping verified existing file: %s", target_path.name)
                skipped.append(filename)
            else:
                logger.warning("Checksum mismatch on existing %s; re-downloading", filename)
                target_path.unlink()

        if filename not in skipped:
            part_path = target_path.with_suffix(target_path.suffix + ".part")
            use_parallel = (
                num_workers > 1
                and size_bytes >= PARALLEL_RANGE_MIN_BYTES
                and _supports_http_range(url, timeout=30)
            )
            if use_parallel:
                try:
                    logger.info(
                        "Downloading %s with %d parallel range connections",
                        filename,
                        num_workers,
                    )
                    _download_parallel_ranges(
                        url, part_path, filename, size_bytes, num_workers, timeout
                    )
                except Exception as exc:
                    logger.warning(
                        "Parallel range download failed for %s (%s); falling back to single stream",
                        filename,
                        exc,
                    )
                    part_path.unlink(missing_ok=True)
                    _download_single_stream(
                        url, part_path, filename, size_bytes, timeout
                    )
            else:
                _download_single_stream(url, part_path, filename, size_bytes, timeout)

            if expected_md5 is not None:
                actual_md5 = compute_md5(part_path)
                if actual_md5 != expected_md5:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"MD5 mismatch for {filename}: expected {expected_md5}, got {actual_md5}"
                    )

            part_path.replace(target_path)
            downloaded.append(filename)

        if extract_zips and target_path.suffix.lower() == ".zip":
            extract_target = output_dir / target_path.stem
            extracted_files = safe_extract_zip(target_path, extract_target)
            extracted.extend(str(p) for p in extracted_files)

    return {
        "status": "completed",
        "record_id": record_id,
        "manifest_path": str(manifest_path),
        "file_count": len(selected_files),
        "total_size_bytes": manifest["total_size_bytes"],
        "downloaded": downloaded,
        "skipped": skipped,
        "extracted_count": len(extracted),
    }
