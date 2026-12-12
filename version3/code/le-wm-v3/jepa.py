"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from module import build_chunk_causal_mask

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        pixels = info['pixels'].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb, attn_mask=None):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        attn_mask: (T, T) bool hoặc None — mask attention cục bộ
        """
        if attn_mask is None:
            preds = self.predictor(emb, act_emb)
        else:
            preds = self.predictor(emb, act_emb, attn_mask=attn_mask)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size=None, chunk_size=None):
        """Rollout the model given an initial info dict and action sequence.

        pixels: (B, S, H, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S là số mẫu chuỗi hành động
         - T là tầm nhìn

        history_size=None: lấy từ predictor.num_frames.
        chunk_size=None: chế độ cửa sổ ngắn (legacy).
        chunk_size>0: chế độ trạng thái dài — đưa cả prefix, attention mask
        theo nhóm chunk_size, Mamba chạy xuyên suốt.
        """

        assert "pixels" in info, "pixels not in info_dict"
        info = dict(info)
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        if T < H:
            raise ValueError(
                f"action horizon T={T} nhỏ hơn history H={H}"
            )
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)

        # flatten batch and sample dimensions for rollout
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        if HS is None:
            HS = getattr(self.predictor, "num_frames", 3)
        CS = chunk_size
        if CS is None:
            CS = getattr(self.predictor, "chunk_size", None)

        def _predict_last():
            act_emb = self.action_encoder(act)
            if CS is not None:
                mask = build_chunk_causal_mask(emb.size(1), CS, emb.device)
                return self.predict(emb, act_emb, attn_mask=mask)[:, -1:]
            return self.predict(emb[:, -HS:], act_emb[:, -HS:])[:, -1:]

        # cuộn tự hồi quy
        for t in range(n_steps):
            pred_emb = _predict_last()
            emb = torch.cat([emb, pred_emb], dim=1)

            next_act = act_future[:, t : t + 1, :]
            act = torch.cat([act, next_act], dim=1)

        # dự đoán trạng thái cuối
        pred_emb = _predict_last()
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        action_candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action", None)
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)
        
        return cost
