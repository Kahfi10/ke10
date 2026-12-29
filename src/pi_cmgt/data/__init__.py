"""Data acquisition, integrity auditing, and patient-level splitting modules."""

from .audit import (
    audit_all_datasets,
    audit_openkbp,
    audit_spider,
    audit_tcia_collection,
    write_audit_reports,
)
from .openkbp_downloader import download_openkbp
from .splitting import create_patient_level_splits, verify_zero_leakage
from .tcia_downloader import download_tcia_collection, query_tcia_series
from .zenodo_downloader import compute_md5, download_zenodo_dataset, fetch_zenodo_record

__all__ = [
    "audit_all_datasets",
    "audit_openkbp",
    "audit_spider",
    "audit_tcia_collection",
    "compute_md5",
    "create_patient_level_splits",
    "download_openkbp",
    "download_tcia_collection",
    "download_zenodo_dataset",
    "fetch_zenodo_record",
    "query_tcia_series",
    "verify_zero_leakage",
    "write_audit_reports",
]
