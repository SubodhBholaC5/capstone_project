"""Load historical data and fit the serving model once per process."""

from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from price_pack_copilot.simulator.regression import load_history, train_volume_model


def load_runtime(path: Path) -> tuple[pd.DataFrame, Pipeline]:
    """Validate labelled history and fit the volume model."""
    history = load_history(path)
    return history, train_volume_model(history)
