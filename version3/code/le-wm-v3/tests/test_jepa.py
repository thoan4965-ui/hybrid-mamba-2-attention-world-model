import pytest

torch = pytest.importorskip("torch")
from torch import nn

from jepa import JEPA


def test_get_cost_without_action_key():
    # Module có tham số để `next(self.parameters())` hoạt động.
    dummy = nn.Linear(1, 1)
    jepa = JEPA(encoder=dummy, predictor=dummy, action_encoder=dummy)

    def fake_encode(info):
        info["emb"] = torch.zeros(1, 1, 1)
        return info

    def fake_rollout(info, actions, **kwargs):
        info["predicted_emb"] = torch.zeros(1, 1, 1, 1)
        return info

    def fake_criterion(info):
        return torch.zeros(1, 1)

    jepa.encode = fake_encode
    jepa.rollout = fake_rollout
    jepa.criterion = fake_criterion

    info = {
        "goal": torch.zeros(1, 1, 1),
        "pixels": torch.zeros(1, 1, 1),
    }
    actions = torch.zeros(1, 1, 1)

    # Không có key "action" — không được KeyError.
    cost = jepa.get_cost(info, actions)
    assert cost.shape == (1, 1)
