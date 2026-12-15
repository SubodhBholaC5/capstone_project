"""Load validated source rows and the trusted fitted model once per API process."""

from pathlib import Path
from typing import Any

import pandas as pd

from price_pack_copilot.simulator.model_artifact import file_sha256, load_model_artifact
from price_pack_copilot.simulator.regression import load_history


def load_runtime(history_path: Path, artifact_path: Path) -> tuple[pd.DataFrame, Any]:
    """Load current dataset metadata and its matching persisted model; never fit here."""
    history = load_history(history_path)
    model, metadata = load_model_artifact(artifact_path)
    if metadata.get("dataset_sha256") is None:
        raise ValueError("Invalid model artifact: dataset checksum is missing")
    if metadata["dataset_sha256"] != file_sha256(history_path):
        raise ValueError("Model artifact checksum does not match the configured history dataset")
    if metadata.get("training_record_count") != len(history):
        raise ValueError("Model artifact record count does not match the configured history dataset")
    if metadata.get("feature_names") != ["product_id", "price", "demand_index"]:
        raise ValueError("Model artifact features are incompatible with the forecast contract")
    products = set(metadata.get("supported_ranges_by_product", {}))
    if products != set(history["product_id"]):
        raise ValueError("Model artifact products do not match the configured history dataset")
    return history, model
