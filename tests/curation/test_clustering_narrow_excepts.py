"""The clustering helpers catch the failures they document and let any other one surface."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from src.services.curation.clustering import embedding_reduce, umap_state


class _Handle:
    def read(self) -> bytes:
        return b'blob'


class _Store:
    def exists(self, key: str) -> bool:
        return True

    @contextmanager
    def open_read(self, key: str) -> Any:
        yield _Handle()


def _load_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> Any:
    def boom(blob: bytes) -> Any:
        raise error

    monkeypatch.setattr(umap_state, '_store', lambda: _Store())
    monkeypatch.setattr(umap_state, '_deserialize_reducer', boom)
    return umap_state.load_reducer(state_id='x')


def test_a_damaged_reducer_blob_means_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _load_with(monkeypatch, EOFError('truncated')) is None


def test_an_unexpected_failure_loading_the_reducer_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError):
        _load_with(monkeypatch, RuntimeError('not a blob problem'))


class _Device:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def get(self) -> Any:
        raise self._error

    def to_numpy(self) -> Any:
        return [1.0, 2.0]


def test_a_failed_conversion_moves_to_the_next_method() -> None:
    out = embedding_reduce._to_numpy_float32(_Device(RuntimeError('device fault')))
    assert out.dtype == np.float32
    assert out.tolist() == [1.0, 2.0]


def test_an_unexpected_conversion_error_surfaces() -> None:
    with pytest.raises(KeyError):
        embedding_reduce._to_numpy_float32(_Device(KeyError('bug')))
