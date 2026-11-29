"""Session-wide fixtures."""

from __future__ import annotations

import pytest
from helpers import FakeTokenizer, make_engine, tiny_config, tiny_engine_config


@pytest.fixture(scope="session")
def model_config():
    return tiny_config()


@pytest.fixture(scope="session")
def engine_config():
    return tiny_engine_config()


@pytest.fixture()
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


@pytest.fixture()
def engine(model_config, engine_config):
    """A started engine over a tiny random model, stopped on teardown."""
    instance = make_engine(config=model_config, engine_config=engine_config, seed=11, start=True)
    try:
        yield instance
    finally:
        instance.stop()
