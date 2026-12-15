"""Reproducible synthetic labelled history for the demonstration model."""

import argparse
import csv
import random
from pathlib import Path

RECORD_COUNT = 5000
DEFAULT_SEED = 2026
PRICE_EFFECT_PER_CURRENCY_UNIT = -1100.0
DEMAND_EFFECT_PER_INDEX_UNIT = 12000.0
SALES_NOISE_STANDARD_DEVIATION = 60.0
PRODUCTS = (
    ("demo_330ml_6pk", 330, "can_6", 10.0, 10000.0, 6.0, 20000.0, 8.5, 11.0),
    ("demo_500ml_4pk", 500, "bottle_4", 12.0, 7000.0, 7.0, 15000.0, 10.8, 13.2),
)
FIELD_NAMES = (
    "product_id",
    "price",
    "size_ml",
    "package_type",
    "demand_index",
    "units_sold",
    "unit_cost",
    "fixed_monthly_expenses",
)


def generate_history(record_count: int = RECORD_COUNT, seed: int = DEFAULT_SEED) -> list[dict[str, str | int | float]]:
    """Create labelled observations with price, demand and bounded random variation."""
    if record_count < len(PRODUCTS) or record_count % len(PRODUCTS):
        raise ValueError("Record count must be even and at least two")
    rng = random.Random(seed)
    rows: list[dict[str, str | int | float]] = []
    for (
        product_id,
        size_ml,
        package_type,
        reference_price,
        reference_units,
        unit_cost,
        fixed_cost,
        low,
        high,
    ) in PRODUCTS:
        for index in range(record_count // len(PRODUCTS)):
            price = reference_price if index == 0 else round(rng.uniform(low, high), 2)
            demand_index = 1.0 if index == 0 else round(rng.uniform(0.9, 1.1), 2)
            noise = 0.0 if index == 0 else rng.gauss(0, SALES_NOISE_STANDARD_DEVIATION)
            units_sold = round(
                reference_units
                + PRICE_EFFECT_PER_CURRENCY_UNIT * (price - reference_price)
                + DEMAND_EFFECT_PER_INDEX_UNIT * (demand_index - 1.0)
                + noise
            )
            rows.append(
                {
                    "product_id": product_id,
                    "price": price,
                    "size_ml": size_ml,
                    "package_type": package_type,
                    "demand_index": demand_index,
                    "units_sold": units_sold,
                    "unit_cost": unit_cost,
                    "fixed_monthly_expenses": fixed_cost,
                }
            )
    rng.shuffle(rows)
    return rows


def write_history(path: Path, record_count: int = RECORD_COUNT, seed: int = DEFAULT_SEED) -> None:
    """Write the reproducible synthetic history to a CSV file."""
    rows = generate_history(record_count, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELD_NAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Generate the default labelled dataset from the command line."""
    parser = argparse.ArgumentParser(description="Generate synthetic price and volume history")
    parser.add_argument("--output", type=Path, default=Path("data/raw/price_volume_history_5000.csv"))
    parser.add_argument("--records", type=int, default=RECORD_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    write_history(arguments.output, arguments.records, arguments.seed)


if __name__ == "__main__":
    main()
