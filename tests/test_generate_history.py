from pathlib import Path

import pytest

from price_pack_copilot.simulator.generate_history import generate_history
from price_pack_copilot.simulator.regression import load_history, train_volume_model


def test_generated_history_is_reproducible_and_trainable() -> None:
    history = load_history(Path("data/raw/price_volume_history_5000.csv"))
    assert len(history) == 5000
    assert history["product_id"].value_counts().to_dict() == {"demo_330ml_6pk": 2500, "demo_500ml_4pk": 2500}
    assert history["units_sold"].gt(0).all()
    assert generate_history(20, 7) == generate_history(20, 7)
    model = train_volume_model(history)
    assert model.predict(history.iloc[:2][["product_id", "price", "size_ml", "package_type", "demand_index"]]).min() > 0


def test_generator_rejects_odd_record_count() -> None:
    with pytest.raises(ValueError, match="even"):
        generate_history(11)
