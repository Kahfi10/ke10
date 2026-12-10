"""Unit tests for mocked Zenodo, TCIA, and OpenKBP downloaders."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from pi_cmgt.config import safe_extract_zip
from pi_cmgt.data.openkbp_downloader import download_openkbp
from pi_cmgt.data.tcia_downloader import download_tcia_collection
from pi_cmgt.data.zenodo_downloader import download_zenodo_dataset


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_safe_extract_zip_blocks_zip_slip(tmp_path: Path) -> None:
    malicious_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("../../outside.txt", b"evil")

    with pytest.raises(ValueError, match="Blocked unsafe ZIP entry"):
        safe_extract_zip(malicious_zip, tmp_path / "extract")


def test_zenodo_dry_run_and_md5_verified_download(tmp_path: Path) -> None:
    zip_payload = _make_zip_bytes({"images/001_t2.mha": b"synthetic-mha-bytes"})
    zip_md5 = hashlib.md5(zip_payload).hexdigest()

    meta_resp = MagicMock()
    meta_resp.json.return_value = {
        "doi": "10.5281/zenodo.10159290",
        "metadata": {"title": "SPIDER"},
        "files": [
            {
                "key": "images.zip",
                "size": len(zip_payload),
                "checksum": f"md5:{zip_md5}",
                "links": {"self": "https://zenodo.org/api/files/images.zip"},
            }
        ],
    }

    file_resp = MagicMock()
    file_resp.headers = {"Content-Length": str(len(zip_payload))}
    file_resp.iter_content.return_value = [zip_payload]

    out_dir = tmp_path / "spider"
    with patch("pi_cmgt.data.zenodo_downloader.requests.get") as mock_get:
        mock_get.return_value = meta_resp
        dry_res = download_zenodo_dataset("10159290", out_dir, dry_run=True)
        assert dry_res["status"] == "dry_run"
        assert dry_res["file_count"] == 1
        assert (out_dir / "zenodo_manifest.json").exists()

    with patch("pi_cmgt.data.zenodo_downloader.requests.get") as mock_get:
        mock_get.side_effect = [meta_resp, file_resp]
        res = download_zenodo_dataset("10159290", out_dir, dry_run=False, extract_zips=True)
        assert res["status"] == "completed"
        assert res["downloaded"] == ["images.zip"]
        assert (out_dir / "images" / "images" / "001_t2.mha").exists()

    # Second run should skip verified existing file without re-downloading
    with patch("pi_cmgt.data.zenodo_downloader.requests.get") as mock_get:
        mock_get.return_value = meta_resp
        res_skip = download_zenodo_dataset("10159290", out_dir, dry_run=False, extract_zips=False)
        assert res_skip["skipped"] == ["images.zip"]
        assert res_skip["downloaded"] == []


def test_zenodo_detects_md5_mismatch(tmp_path: Path) -> None:
    payload = b"corrupted-data"
    meta_resp = MagicMock()
    meta_resp.json.return_value = {
        "doi": "10.5281/zenodo.10159290",
        "metadata": {"title": "SPIDER"},
        "files": [
            {
                "key": "overview.csv",
                "size": len(payload),
                "checksum": "md5:00000000000000000000000000000000",
                "links": {"self": "https://zenodo.org/api/files/overview.csv"},
            }
        ],
    }
    file_resp = MagicMock()
    file_resp.headers = {"Content-Length": str(len(payload))}
    file_resp.iter_content.return_value = [payload]

    with patch("pi_cmgt.data.zenodo_downloader.requests.get", side_effect=[meta_resp, file_resp]):
        with pytest.raises(ValueError, match="MD5 mismatch"):
            download_zenodo_dataset("10159290", tmp_path / "spider_bad", dry_run=False)


def test_tcia_dry_run_filter_max_series_and_download(tmp_path: Path) -> None:
    series_rows = [
        {
            "PatientID": "PAT001",
            "StudyInstanceUID": "1.2.3",
            "SeriesInstanceUID": "1.2.3.1",
            "Modality": "CT",
        },
        {
            "PatientID": "PAT001",
            "StudyInstanceUID": "1.2.3",
            "SeriesInstanceUID": "1.2.3.2",
            "Modality": "SEG",
        },
        {
            "PatientID": "PAT002",
            "StudyInstanceUID": "1.2.4",
            "SeriesInstanceUID": "1.2.4.1",
            "Modality": "CT",
        },
    ]

    meta_resp = MagicMock()
    meta_resp.json.return_value = series_rows

    out_dry = tmp_path / "tcia_dry"
    with patch("pi_cmgt.data.tcia_downloader.requests.get", return_value=meta_resp):
        dry_res = download_tcia_collection(
            "Spine-Mets-CT-SEG",
            out_dry,
            dry_run=True,
            modalities=["CT"],
            max_series=1,
        )
    assert dry_res["status"] == "dry_run"
    assert dry_res["series_count"] == 1
    assert dry_res["modality_counts"] == {"CT": 1}
    meta_df = pd.read_csv(out_dry / "series_metadata.csv")
    assert len(meta_df) == 1
    assert (out_dry / "clinical" / "README_CLINICAL.txt").exists()

    dcm_zip = _make_zip_bytes({"000001.dcm": b"DICOM-BYTES"})
    img_resp = MagicMock()
    img_resp.iter_content.return_value = [dcm_zip]

    out_dl = tmp_path / "tcia_dl"
    with patch("pi_cmgt.data.tcia_downloader.requests.get", side_effect=[meta_resp, img_resp]):
        dl_res = download_tcia_collection(
            "Spine-Mets-CT-SEG",
            out_dl,
            dry_run=False,
            modalities=["CT"],
            max_series=1,
        )
    assert dl_res["status"] == "completed"
    assert dl_res["downloaded_series"] == 1
    assert (out_dl / "PAT001" / "CT_1.2.3.1" / "000001.dcm").exists()


def test_openkbp_dry_run_and_zip_fallback(tmp_path: Path) -> None:
    dry_res = download_openkbp(
        output_dir=tmp_path / "openkbp_dry",
        repo_url="https://github.com/ababier/open-kbp.git",
        archive_url="https://example.com/openkbp.zip",
        dry_run=True,
    )
    assert dry_res["status"] == "dry_run"

    archive_bytes = _make_zip_bytes(
        {
            "open-kbp-master/provided-data/train-pats/pt_1/dose.csv": b"0,1\n",
            "open-kbp-master/provided-data/train-pats/pt_1/ct.csv": b"0,10\n",
            "open-kbp-master/provided-data/validation-pats/pt_2/dose.csv": b"0,1\n",
            "open-kbp-master/provided-data/validation-pats/pt_2/ct.csv": b"0,10\n",
            "open-kbp-master/provided-data/test-pats/pt_3/dose.csv": b"0,1\n",
            "open-kbp-master/provided-data/test-pats/pt_3/ct.csv": b"0,10\n",
        }
    )
    zip_resp = MagicMock()
    zip_resp.iter_content.return_value = [archive_bytes]

    out_dir = tmp_path / "openkbp_real"
    with patch("pi_cmgt.data.openkbp_downloader.shutil.which", return_value=None), patch(
        "pi_cmgt.data.openkbp_downloader.requests.get", return_value=zip_resp
    ):
        res = download_openkbp(
            output_dir=out_dir,
            repo_url="https://github.com/ababier/open-kbp.git",
            archive_url="https://example.com/openkbp.zip",
            dry_run=False,
        )
    assert res["status"] == "completed"
    assert res["has_all_splits"] is True
    assert res["total_patients"] == 3


def test_zenodo_parallel_range_download(tmp_path: Path, monkeypatch) -> None:
    payload = b"A" * (6 * 1024 * 1024)  # 6 MiB to trigger parallel range path
    payload_md5 = hashlib.md5(payload).hexdigest()

    meta_resp = MagicMock()
    meta_resp.json.return_value = {
        "doi": "10.5281/zenodo.10159290",
        "metadata": {"title": "SPIDER"},
        "files": [
            {
                "key": "large.bin",
                "size": len(payload),
                "checksum": f"md5:{payload_md5}",
                "links": {"self": "https://zenodo.org/api/files/large.bin"},
            }
        ],
    }

    head_resp = MagicMock()
    head_resp.status_code = 200
    head_resp.headers = {"Accept-Ranges": "bytes"}

    def fake_get(url, stream=False, timeout=60, headers=None):
        if "records/" in url:
            return meta_resp
        range_hdr = (headers or {}).get("Range", "")
        assert range_hdr.startswith("bytes=")
        start_s, end_s = range_hdr.replace("bytes=", "").split("-")
        start, end = int(start_s), int(end_s)
        chunk_resp = MagicMock()
        chunk_resp.status_code = 206
        chunk_resp.iter_content.return_value = [payload[start : end + 1]]
        return chunk_resp

    monkeypatch.setattr("pi_cmgt.data.zenodo_downloader.requests.head", lambda *a, **k: head_resp)
    monkeypatch.setattr("pi_cmgt.data.zenodo_downloader.requests.get", fake_get)

    out_dir = tmp_path / "spider_parallel"
    res = download_zenodo_dataset(
        "10159290", out_dir, dry_run=False, extract_zips=False, num_workers=2
    )
    assert res["status"] == "completed"
    assert res["downloaded"] == ["large.bin"]
    assert (out_dir / "large.bin").read_bytes() == payload
