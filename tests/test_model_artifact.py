from pathlib import Path

import numpy as np
import pytest

from price_pack_copilot.simulator.evaluation import build_common_model
from price_pack_copilot.simulator.model_artifact import (
    load_model_artifact,
    train_and_save,
)
from price_pack_copilot.simulator.regression import DEMAND_FEATURES, load_history

DATASET = Path("datasets/price_volume_history_5000.xlsx")


def test_saved_model_round_trip_preserves_predictions_preprocessing_and_metadata(tmp_path: Path) -> None:
    history = load_history(DATASET)
    expected = build_common_model().fit(history[DEMAND_FEATURES], history.units_sold)
    sample = history.groupby("product_id", sort=True).head(3)
    before = expected.predict(sample[DEMAND_FEATURES])
    artifact_path = tmp_path / "model.joblib"
    metadata = train_and_save(DATASET, artifact_path)
    loaded, loaded_metadata = load_model_artifact(artifact_path)
    after = loaded.predict(sample[DEMAND_FEATURES])
    assert np.allclose(before, after, rtol=1e-12, atol=1e-9)
    assert loaded_metadata == metadata
    preprocessing = loaded.named_steps["preprocessing"]
    assert list(preprocessing.named_transformers_["product"].categories_[0]) == sorted(history.product_id.unique())
    assert np.allclose(
        preprocessing.named_transformers_["numeric"].mean_,
        history[["price", "demand_index"]].mean().to_numpy(),
    )
    assert metadata["training_record_count"] == 5000
    assert metadata["feature_names"] == DEMAND_FEATURES
    assert set(metadata["supported_ranges_by_product"]) == set(history.product_id)
    assert len(loaded.predict(sample[DEMAND_FEATURES])) == 6


def test_loader_reports_missing_or_invalid_artifacts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_model_artifact(tmp_path / "missing.joblib")
    invalid_path = tmp_path / "invalid.joblib"
    invalid_path.write_text("not a joblib artifact", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not load model artifact"):
        load_model_artifact(invalid_path)
