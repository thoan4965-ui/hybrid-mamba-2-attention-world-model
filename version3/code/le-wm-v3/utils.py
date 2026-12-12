import os
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_stats(dataset, source: str, indices=None):
    """Tính mean/std cho một cột, chỉ trên các dòng được chỉ định.

    indices=None: toàn bộ dataset (hành vi cũ, không khuyến nghị cho train).
    indices: mảng chỉ số dòng — dùng để fit chỉ trên train split.
    """
    col_data = dataset.get_col_data(source)
    if indices is not None:
        col_data = np.asarray(col_data)[np.asarray(indices)]
    data = torch.from_numpy(np.array(col_data)).float()
    data = data[~torch.isnan(data).any(dim=1)]
    if data.numel() == 0:
        raise ValueError(f"Không có dữ liệu hợp lệ cho cột {source!r}")
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone().clamp_min(1e-6)
    return mean, std


def get_column_normalizer(dataset, source: str, target: str, indices=None):
    """Get normalizer for a specific column in the dataset."""
    mean, std = get_column_stats(dataset, source, indices=indices)
    return dt.transforms.WrapTorchTransform(
        ZScoreNormalizer(mean, std), source=source, target=target
    )

class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, run_dir, epoch_interval=1, subdir=None):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.run_dir = run_dir
        self.epoch_interval = epoch_interval
        self.subdir = subdir or run_name

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            epoch = trainer.current_epoch + 1
            if epoch % self.epoch_interval == 0 or epoch == trainer.max_epochs:
                self._save(pl_module.model, epoch)

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )
        # Copy .pt vào run_dir/ để gom chung với .ckpt
        cache_home = os.environ.get("STABLEWM_HOME", str(Path.home() / ".stable_worldmodel"))
        src = Path(f"{cache_home}/checkpoints/{self.run_name}/weights_epoch_{epoch}.pt")
        dst = self.run_dir / f"weights_epoch_{epoch}.pt"
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(str(src), str(dst))
        self._upload_to_hf(epoch)

    def _upload_to_hf(self, epoch):
        hf_token = os.environ.get("HF_TOKEN")
        repo_id = os.environ.get("HF_REPO_ID")
        if not hf_token:
            return
        if not repo_id:
            print("⚠️ thiếu HF_REPO_ID — bỏ qua upload")
            return
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)

        base = f"checkpoints/{self.subdir}/{self.run_name}/ep_{epoch}"
        pt_path = self.run_dir / f"weights_epoch_{epoch}.pt"
        if not pt_path.exists():
            return

        cache_home = os.environ.get("STABLEWM_HOME", str(Path.home() / ".stable_worldmodel"))
        ckpt_dir = Path(cache_home) / "checkpoints" / self.run_name
        config_path = ckpt_dir / "config.json"

        try:
            api.upload_file(
                path_or_fileobj=str(pt_path),
                path_in_repo=f"{base}/weights_epoch_{epoch}.pt",
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"✅ Uploaded .pt ep{epoch}")

            if config_path.exists():
                api.upload_file(
                    path_or_fileobj=str(config_path),
                    path_in_repo=f"{base}/config.json",
                    repo_id=repo_id,
                    repo_type="model",
                )
                print(f"✅ Uploaded config.json ep{epoch}")

            ckpts = sorted(
                self.run_dir.glob("*.ckpt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if ckpts:
                api.upload_file(
                    path_or_fileobj=str(ckpts[0]),
                    path_in_repo=f"{base}/weights.ckpt",
                    repo_id=repo_id,
                    repo_type="model",
                )
                print(f"✅ Uploaded .ckpt ep{epoch}")
        except Exception as e:
            print(f"⚠️ HF upload fail ep{epoch}: {e}")
            print("   Training continues. Fix token/repo later.")