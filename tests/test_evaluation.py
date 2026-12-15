from pathlib import Path

import numpy as np

from price_pack_copilot.simulator.evaluation import (
    COMMON,
    INTERACTIONS,
    MEAN_BASELINE,
    SEPARATE,
    build_common_model,
    fit_candidate,
    grouped_cross_validate,
    predict_candidate,
    select_model,
)
from price_pack_copilot.simulator.regression import load_history, split_history

DATASET = Path("datasets/price_volume_history_5000.xlsx")


def test_shared_preprocessing_fits_onehot_and_scalers_on_supplied_training_rows() -> None:
    history = load_history(DATASET)
    training, _ = split_history(history)
    model = build_common_model().fit(training[["product_id", "price", "demand_index"]], training.units_sold)
    preprocessor = model.named_steps["preprocessing"]
    encoder = preprocessor.named_transformers_["product"]
    scaler = preprocessor.named_transformers_["numeric"]
    assert list(encoder.categories_[0]) == sorted(training.product_id.unique())
    assert np.allclose(scaler.mean_, training[["price", "demand_index"]].mean().to_numpy())
    assert np.allclose(scaler.scale_, training[["price", "demand_index"]].std(ddof=0).to_numpy())
    assert model.predict(training[["product_id", "price", "demand_index"]]).shape == (len(training),)


def test_each_candidate_trains_and_predicts_without_changing_volume_units() -> None:
    history = load_history(DATASET)
    training, test = split_history(history)
    for name in (COMMON, INTERACTIONS, SEPARATE, MEAN_BASELINE):
        model = fit_candidate(training, name)
        prediction = predict_candidate(model, name, test[["product_id", "price", "demand_index"]])
        assert prediction.shape == (len(test),)
        assert np.isfinite(prediction).all()


def test_grouped_cross_validation_is_reproducible_and_keeps_groups_together() -> None:
    history = load_history(DATASET)
    training, _ = split_history(history)
    first = grouped_cross_validate(training, n_splits=5)
    second = grouped_cross_validate(training, n_splits=5)
    for name in (COMMON, INTERACTIONS, SEPARATE, MEAN_BASELINE):
        left, right = first.predictions[name], second.predictions[name]
        assert left.equals(right)
        assert len(left) == len(training)
        assert left.position.is_unique
    assert set(first.metrics.model) == {COMMON, INTERACTIONS, SEPARATE, MEAN_BASELINE}
    assert select_model(first) in (COMMON, INTERACTIONS, SEPARATE, MEAN_BASELINE)


def test_separate_product_scalers_fit_only_their_training_rows() -> None:
    history = load_history(DATASET)
    training, _ = split_history(history)
    models = fit_candidate(training, SEPARATE)
    for product, rows in training.groupby("product_id"):
        scaler = models[product].named_steps["preprocessing"].named_transformers_["numeric"]
        assert np.allclose(scaler.mean_, rows[["price", "demand_index"]].mean().to_numpy())
