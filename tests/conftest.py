from pathlib import Path

import pytest
import torch

from flowdibo.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def pytest_sessionstart(session):
    torch.set_num_threads(1)


@pytest.fixture
def smoke_config():
    def create(method, *overrides, **kwargs):
        return load_config(ROOT / "configs/smoke.yaml", list(overrides), method=method, **kwargs)

    return create
