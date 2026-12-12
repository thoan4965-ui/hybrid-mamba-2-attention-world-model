import json
import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import numpy as np
import stable_pretraining as spt
from stable_pretraining import data as dt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from download_data import ensure_dataset
from module import SIGReg, build_chunk_causal_mask
from utils import (
    SaveCkptCallback,
    ZScoreNormalizer,
    get_column_stats,
    get_img_preprocessor,
)


def _episode_column(dataset):
    for name in ("episode_idx", "ep_idx"):
        if name in dataset.column_names:
            return name
    return None


def split_train_val_indices(dataset, train_split: float, seed: int):
    """Chia train/val theo episode; fallback theo window nếu thiếu cột episode."""
    n = len(dataset)
    col = _episode_column(dataset)
    if col is None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_train = max(1, min(n - 1, int(n * train_split)))
        return np.sort(perm[:n_train]), np.sort(perm[n_train:])

    ep = np.asarray(dataset.get_col_data(col))
    episodes = np.unique(ep)
    if len(episodes) < 2:
        raise ValueError("Cần ít nhất 2 episode để chia train/val")

    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n_train = max(1, min(len(episodes) - 1, int(len(episodes) * train_split)))
    train_eps = set(episodes[:n_train].tolist())
    mask = np.isin(ep, list(train_eps))
    train_idx = np.nonzero(mask)[0]
    val_idx = np.nonzero(~mask)[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Split episode rỗng")
    return train_idx, val_idx


def lejepa_forward(self, batch, stage, cfg):
    """Encode observations, predict next states, compute losses."""
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight
    stateful = bool(cfg.get("stateful", False))
    chunk_size = int(cfg.get("chunk_size", 3))

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]

    if stateful:
        # Segment dài: Mamba chạy xuyên suốt, attention chỉ trong nhóm chunk_size.
        x = emb[:, :-n_preds]
        c = act_emb[:, :-n_preds]
        tgt_emb = emb[:, n_preds:]
        mask = build_chunk_causal_mask(x.size(1), chunk_size, x.device)
        pred_emb = self.model.predict(x, c, attn_mask=mask)
    else:
        ctx_len = cfg.history_size
        ctx_emb = emb[:, :ctx_len]
        ctx_act = act_emb[:, :ctx_len]
        tgt_emb = emb[:, n_preds:]
        pred_emb = self.model.predict(ctx_emb, ctx_act)

    # LeWM loss
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    # Tự động tải dataset từ HF nếu chưa có
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    # Map .h5 name -> task name for download_data
    task_map = {
        "tworoom.h5": "tworoom",
        "pusht_expert_train.h5": "pusht",
        "reacher.h5": "reacher",
        "cube_single_expert.h5": "cube",
    }
    if dataset_name in task_map:
        ensure_dataset(task_map[dataset_name])
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    load_kwargs = dict(dataset_cfg)
    if dataset_name.endswith((".h5", ".hdf5")):
        # stable_worldmodel mới đăng ký format tên "hdf5" (không phải "h5").
        load_kwargs.setdefault("format", "hdf5")
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **load_kwargs
    )

    # Chia theo episode trước khi tính normalizer để tránh rò rỉ train/val.
    train_idx, val_idx = split_train_val_indices(
        dataset, float(cfg.train_split), int(cfg.seed)
    )

    transforms = [
        get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)
    ]
    normalizer_stats = {}

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            mean, std = get_column_stats(dataset, col, indices=train_idx)
            transforms.append(
                dt.transforms.WrapTorchTransform(
                    ZScoreNormalizer(mean, std), source=col, target=col
                )
            )
            normalizer_stats[col] = {
                "mean": mean.flatten().tolist(),
                "std": std.flatten().tolist(),
                "ddof": 1,
            }

        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim("action")
        )

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
    )
    val = torch.utils.data.DataLoader(
        val_set, **cfg.loader, shuffle=False, drop_last=False
    )

    ##############################
    ##       model / optim      ##
    ##############################

    pl.seed_everything(cfg.seed, workers=True)
    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Lưu thống kê chuẩn hóa để eval dùng lại, không fit lại trên eval set.
    with open(run_dir / "normalizer_stats.json", "w", encoding="utf-8") as f:
        json.dump(normalizer_stats, f, indent=2, ensure_ascii=False)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name,
        cfg=cfg.model,
        run_dir=run_dir,
        epoch_interval=1,
        subdir=os.environ.get("SUB_DIR") or cfg.get("subdir") or "",
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return


if __name__ == "__main__":
    run()
