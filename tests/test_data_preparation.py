from pathlib import Path

import pandas as pd
import pytest

from price_pack_copilot.simulator.regression import load_history, split_history

DATASET = Path("datasets/price_volume_history_5000.xlsx")


def test_load_excel_history_preserves_duplicates_and_roles() -> None:
    history = load_history(DATASET)
    assert len(history) == 5000
    assert history.duplicated().sum() == 4
    assert set(history["product_id"]) == {"demo_330ml_6pk", "demo_500ml_4pk"}
    assert {"product_id", "price", "demand_index", "units_sold"}.issubset(history.columns)


def test_loader_rejects_missing_required_column(tmp_path: Path) -> None:
    history = load_history(DATASET).drop(columns="unit_cost")
    path = tmp_path / "bad.csv"
    history.to_csv(path, index=False)
    with pytest.raises(ValueError, match="must contain columns"):
        load_history(path)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("price", 0, "must be positive"),
        ("size_ml", -5, "must be positive"),
        ("demand_index", float("inf"), "finite numerical"),
        ("units_sold", -1, "nonnegative"),
        ("unit_cost", -1, "nonnegative"),
    ],
)
def test_loader_rejects_invalid_values(tmp_path: Path, column: str, value: float, message: str) -> None:
    history = load_history(DATASET)
    history.loc[0, column] = value
    path = tmp_path / "bad.csv"
    history.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        load_history(path)


@pytest.mark.parametrize(
    ("column", "value"),
    [("size_ml", 999), ("package_type", "other"), ("unit_cost", 99), ("fixed_monthly_expenses", 99)],
)
def test_loader_rejects_inconsistent_product_metadata(tmp_path: Path, column: str, value: object) -> None:
    history = load_history(DATASET)
    history.loc[0, column] = value
    path = tmp_path / "bad.csv"
    history.to_csv(path, index=False)
    with pytest.raises(ValueError, match="consistent within product"):
        load_history(path)


def test_grouped_split_is_reproducible_and_has_no_predictor_overlap() -> None:
    history = load_history(DATASET)
    train, test = split_history(history)
    train_again, test_again = split_history(history)
    keys = ["product_id", "price", "demand_index"]
    assert train.index.tolist() == train_again.index.tolist()
    assert test.index.tolist() == test_again.index.tolist()
    assert set(train[keys].itertuples(index=False, name=None)).isdisjoint(
        set(test[keys].itertuples(index=False, name=None))
    )
    assert set(train.product_id) == set(test.product_id) == set(history.product_id)
    assert abs(len(test) / len(history) - 0.2) < 0.02


def test_split_groups_different_labels_with_identical_predictors_together() -> None:
    history = pd.DataFrame(
        {
            "product_id": ["a", "a", "a", "a", "b", "b"],
            "price": [1, 1, 2, 3, 4, 5],
            "demand_index": [1, 1, 1, 1, 1, 1],
            "units_sold": [10, 11, 12, 13, 14, 15],
        }
    )
    train, test = split_history(history, test_size=0.25, random_state=2)
    for _, group in history.groupby(["product_id", "price", "demand_index"]):
        locations = set(group.index) & (set(train.index) | set(test.index))
        assert locations <= set(train.index) or locations <= set(test.index)
