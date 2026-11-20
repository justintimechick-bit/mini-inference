import pytest

from mini_inference.model import ModelConfig, load_model

# Small enough that tests run in seconds on a laptop CPU.
SMALL = ModelConfig(d_model=64, n_heads=4, n_layers=2, max_seq_len=256, seed=0)


@pytest.fixture
def small_cfg():
    return SMALL


@pytest.fixture
def model():
    return load_model(SMALL)
