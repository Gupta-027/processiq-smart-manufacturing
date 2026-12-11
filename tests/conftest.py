"""Small, deterministic model fixture shared by integration tests."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate_data import generate_dataset
from train import train_models


@pytest.fixture(scope="session")
def historical_data():
    return generate_dataset(n_cycles=1800, seed=42)


@pytest.fixture(scope="session")
def trained_bundle(historical_data):
    return train_models(data=historical_data, save=False)
