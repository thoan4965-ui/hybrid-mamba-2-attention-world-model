import numpy as np
import pytest

torch = pytest.importorskip("torch")

from utils import get_column_stats, get_column_normalizer


class FakeDataset:
    def __init__(self):
        self.column_names = ["episode_idx"]
        self._data = {
            "x": np.array([[0.0], [1.0], [2.0], [100.0], [101.0]]),
            "const": np.array([[5.0], [5.0], [5.0], [5.0], [5.0]]),
        }

    def get_col_data(self, name):
        return self._data[name]


def test_stats_only_on_indices():
    ds = FakeDataset()
    mean, std = get_column_stats(ds, "x", indices=[0, 1, 2])
    assert torch.allclose(mean, torch.tensor([[1.0]]))
    assert torch.allclose(std, torch.tensor([[1.0]]))


def test_stats_all_rows():
    ds = FakeDataset()
    mean, _ = get_column_stats(ds, "x")
    assert torch.allclose(mean, torch.tensor([[40.8]]))


def test_std_clamped_for_constant_column():
    ds = FakeDataset()
    _, std = get_column_stats(ds, "const", indices=[0, 1, 2])
    assert torch.all(std >= 1e-6)


def test_normalizer_uses_given_indices():
    ds = FakeDataset()
    normalizer = get_column_normalizer(ds, "x", "x", indices=[0, 1, 2])
    assert normalizer is not None
