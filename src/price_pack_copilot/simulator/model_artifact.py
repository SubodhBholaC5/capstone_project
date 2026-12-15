"""Offline training and persistence for the selected common demand model."""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
import sklearn

from price_pack_copilot.simulator.evaluation import COMMON, build_common_model
from price_pack_copilot.simulator.regression import DEMAND_FEATURES, TARGET, load_history

MODEL_VERSION = "common-linear-v1"
DEFAULT_ARTIFACT_PATH = Path("models/price_volume_common_linear.joblib")
ARTIFACT_FORMAT_VERSION = 1


class _Joblib(Protocol):
    """Typed surface of the joblib operations used by this module."""

    __version__: str

    def dump(self, value: Any, filename: str | Path) -> Any: ...

    def load(self, filename: str | Path) -> Any: ...


joblib = cast(_Joblib, importlib.import_module("joblib"))


def file_sha256(path: Path) -> str:
    """Return the SHA-256 checksum for a file, reading it in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_metadata(history: pd.DataFrame, dataset_path: Path) -> dict[str, Any]:
    """Create provenance, feature, dependency, and supported-range metadata."""
    ranges: dict[str, dict[str, float]] = {}
    for product, rows in history.groupby("product_id", sort=True):
        ranges[str(product)] = {
            "min_price": float(rows.price.min()),
            "max_price": float(rows.price.max()),
            "min_demand_index": float(rows.demand_index.min()),
            "max_demand_index": float(rows.demand_index.max()),
        }
    return {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "model_version": MODEL_VERSION,
        "model_name": COMMON,
        "dataset_identifier": dataset_path.name,
        "dataset_sha256": file_sha256(dataset_path),
        "training_record_count": int(len(history)),
        "feature_names": list(DEMAND_FEATURES),
        "target_name": TARGET,
        "product_metadata_names": ["size_ml", "package_type"],
        "financial_input_names": ["unit_cost", "fixed_monthly_expenses"],
        "target_units": "original units_sold (packs)",
        "supported_ranges_by_product": ranges,
        "dependency_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }


def train_and_save(dataset_path: Path, artifact_path: Path = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Train on every validated workbook row and persist pipeline plus metadata."""
    history = load_history(dataset_path)
    model = build_common_model().fit(history[DEMAND_FEATURES], history[TARGET])
    metadata = build_metadata(history, dataset_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, artifact_path)
    return metadata


def load_model_artifact(artifact_path: Path) -> tuple[Any, dict[str, Any]]:
    """Load a trusted locally generated artifact, with clear file/format errors.

    Joblib uses pickle internally and can execute code while loading. Only load
    artifacts created by this project from a trusted local source.
    """
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact does not exist: {artifact_path}")
    try:
        bundle = joblib.load(artifact_path)
    except Exception as error:
        raise ValueError(f"Could not load model artifact {artifact_path}: {error}") from error
    if not isinstance(bundle, dict) or not {"model", "metadata"}.issubset(bundle):
        raise ValueError("Invalid model artifact: expected a bundle with model and metadata")
    metadata = bundle["metadata"]
    if not isinstance(metadata, dict) or metadata.get("artifact_format_version") != ARTIFACT_FORMAT_VERSION:
        raise ValueError("Invalid or unsupported model artifact metadata")
    return bundle["model"], metadata


def main() -> None:
    """Train from environment-configurable paths without touching API runtime."""
    import os

    dataset_path = Path(os.getenv("PPA_HISTORY_PATH", "datasets/price_volume_history_5000.xlsx"))
    artifact_path = Path(os.getenv("PPA_MODEL_ARTIFACT_PATH", str(DEFAULT_ARTIFACT_PATH)))
    metadata = train_and_save(dataset_path, artifact_path)
    print(json.dumps({"artifact_path": str(artifact_path), "metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
