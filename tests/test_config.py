"""Unit tests for configuration loading and data root resolution."""

from __future__ import annotations

from pathlib import Path

from pi_cmgt.config import load_dataset_config, resolve_data_root


def test_load_dataset_config_has_five_datasets() -> None:
    cfg = load_dataset_config()
    datasets = cfg["datasets"]
    assert set(datasets.keys()) == {
        "spider",
        "spine_mets_ct_seg",
        "cc_tumor_heterogeneity",
        "tcga_cesc",
        "openkbp",
    }
    assert datasets["spider"]["record_id"] == "10159290"
    assert datasets["spider"]["has_sacrum_mask"] is False
    assert datasets["spine_mets_ct_seg"]["collection"] == "Spine-Mets-CT-SEG"
    assert datasets["cc_tumor_heterogeneity"]["collection"] == "CC-Tumor-Heterogeneity"
    assert datasets["tcga_cesc"]["collection"] == "TCGA-CESC"
    assert datasets["openkbp"]["source"] == "github"


def test_resolve_data_root_priority(monkeypatch, tmp_path: Path) -> None:
    env_dir = tmp_path / "env_data"
    cli_dir = tmp_path / "cli_data"

    monkeypatch.delenv("PI_CMGT_DATA_ROOT", raising=False)
    default_root = resolve_data_root()
    assert default_root.name == "data"

    monkeypatch.setenv("PI_CMGT_DATA_ROOT", str(env_dir))
    assert resolve_data_root() == env_dir.resolve()
    assert resolve_data_root(cli_dir) == cli_dir.resolve()
