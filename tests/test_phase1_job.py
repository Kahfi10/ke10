"""Unit tests for the CPU-only ComputeHub Phase 1 batch job runner."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch


def test_phase1_job_dry_run_calls_all_five_datasets(tmp_path: Path) -> None:
    before_mods = set(importlib.sys.modules.keys())
    job_mod = importlib.import_module("scripts.run_computehub_phase1_job")
    # Ensure script executes without importing torch
    assert "torch" not in (set(importlib.sys.modules.keys()) - before_mods)

    with patch.object(
        job_mod,
        "download_zenodo_dataset",
        return_value={"status": "dry_run", "file_count": 4},
    ) as mock_zen, patch.object(
        job_mod,
        "download_tcia_collection",
        return_value={"status": "dry_run", "series_count": 10},
    ) as mock_tcia, patch.object(
        job_mod,
        "download_openkbp",
        return_value={"status": "dry_run"},
    ) as mock_kbp:
        exit_code = job_mod.main(
            [
                "--dataset",
                "all",
                "--mode",
                "dry-run",
                "--data-root",
                str(tmp_path / "data"),
            ]
        )

    assert exit_code == 0
    assert mock_zen.call_count == 1
    assert mock_zen.call_args.kwargs["dry_run"] is True
    assert mock_tcia.call_count == 3
    assert all(c.kwargs["dry_run"] is True for c in mock_tcia.call_args_list)
    assert mock_kbp.call_count == 1
    assert mock_kbp.call_args.kwargs["dry_run"] is True


def test_phase1_job_hemat_filters_cc_modalities_and_audits(tmp_path: Path) -> None:
    job_mod = importlib.import_module("scripts.run_computehub_phase1_job")
    data_root = tmp_path / "data"
    audit_dir = tmp_path / "audit"

    with patch.object(
        job_mod,
        "download_tcia_collection",
        return_value={"status": "completed", "downloaded_series": 2},
    ) as mock_tcia:
        exit_code = job_mod.main(
            [
                "--dataset",
                "cc_tumor_heterogeneity",
                "--mode",
                "hemat",
                "--data-root",
                str(data_root),
                "--audit-dir",
                str(audit_dir),
            ]
        )

    assert exit_code == 0
    assert mock_tcia.call_count == 1
    assert mock_tcia.call_args.kwargs["modalities"] == ["MR", "RTSTRUCT", "REG"]
    assert mock_tcia.call_args.kwargs["dry_run"] is False
    assert (audit_dir / "data_audit_report.json").exists()
    assert (audit_dir / "data_audit_summary.md").exists()


def test_root_entrypoints_delegate_correctly() -> None:
    before_mods = set(importlib.sys.modules.keys())
    dry_mod = importlib.import_module("job_phase1_dryrun")
    hemat_mod = importlib.import_module("job_phase1_hemat")
    full_mod = importlib.import_module("job_phase1_full")
    job_mod = importlib.import_module("scripts.run_computehub_phase1_job")

    assert "torch" not in (set(importlib.sys.modules.keys()) - before_mods)

    with patch.object(job_mod, "main", return_value=0) as mock_main:
        assert dry_mod.run() == 0
        assert hemat_mod.run() == 0
        assert full_mod.run() == 0

    assert mock_main.call_count == 3
    assert mock_main.call_args_list[0].args[0] == ["--dataset", "all", "--mode", "dry-run"]
    assert mock_main.call_args_list[1].args[0] == [
        "--dataset",
        "all",
        "--mode",
        "hemat",
        "--cleanup-spider-zips",
    ]
    assert mock_main.call_args_list[2].args[0] == ["--dataset", "all", "--mode", "full"]


def test_default_main_entrypoint_routes_correctly(monkeypatch) -> None:
    main_mod = importlib.import_module("main")
    img_mod = importlib.import_module("job_imaging_figures")
    p4_mod = importlib.import_module("job_phase4")

    monkeypatch.delenv("PI_CMGT_ENTRYPOINT", raising=False)
    with patch.object(img_mod, "run", return_value=0) as mock_img_run:
        assert main_mod.main() == 0
    mock_img_run.assert_called_once_with()

    monkeypatch.setenv("PI_CMGT_ENTRYPOINT", "job_phase4")
    with patch.object(p4_mod, "run", return_value=0) as mock_p4_run:
        assert main_mod.main() == 0
    mock_p4_run.assert_called_once_with()

