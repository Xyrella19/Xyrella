import os, argparse, importlib, re
from dataclasses import is_dataclass

import torch
import torch.optim as optim
from tqdm import tqdm

try:
    from torch import amp as torch_amp
    GradScaler = torch_amp.GradScaler
    autocast = torch_amp.autocast
except Exception:
    from torch.cuda.amp import GradScaler, autocast  # type: ignore

from models.heads import SSLModel, HeadConfig
from utils.common import set_seed, save_ckpt
from utils.lr import cosine_warmup_lr
from losses import NTXentLoss
from datasets import load as load_dataset

def _tag(name: str) -> str:
    last = name.split(".")[-1]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", last)

def _make_out_dir(base_out_dir: str, ds_tag: str, enc_tag: str) -> str:
    base = os.path.abspath(base_out_dir)
    last = os.path.basename(base)
    # 如果 out_dir 已经是某个数据集目录，就只拼接 encoder
    if last == ds_tag:
        return os.path.join(base, enc_tag)
    # 否则拼 dataset/encoder 两级
    return os.path.join(base, ds_tag, enc_tag)

def parse_args():
    p = argparse.ArgumentParser("Pretrain (dataset+encoder plugins)")
    p.add_argument("--config", type=str, default="configs.cifar10", help="TrainConfig module path")
    p.add_argument("--dataset", type=str, default="cifar10", help="Dataset plugin name, e.g. 'cifar10','fashionmnist'")
    p.add_argument("--encoder", type=str, default="resnet18_cifar", help="Encoder file name under models/encoders/")
    return p.parse_args()

def load_cfg(modname: str):
    mod = importlib.import_module(modname)
    C = getattr(mod, "TrainConfig", None)
    if C is None:
        raise RuntimeError(f"{modname} must define TrainConfig dataclass")
    cfg = C() if callable(C) else C
    if not is_dataclass(cfg):
        raise RuntimeError("TrainConfig must be a dataclass instance")
    return cfg

def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    ds_tag = _tag(args.dataset)
    enc_tag = _tag(args.encoder)
    out_dir = _make_out_dir(cfg.out_dir, ds_tag, enc_tag)
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = bool(cfg.amp and device == "cuda")
    set_seed(cfg.seed)

    dm = load_dataset(args.dataset)
    dl_pretrain, _, _ = dm.make_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)

    model = SSLModel(HeadConfig(encoder_name=args.encoder)).to(device)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = NTXentLoss(cfg.temperature)
    scaler = GradScaler(enabled=amp_enabled)

    for epoch in range(cfg.epochs):
        lr = cosine_warmup_lr(cfg.lr, epoch, cfg.epochs, cfg.warmup_epochs)
        for g in opt.param_groups: g["lr"] = lr

        model.train()
        pbar = tqdm(dl_pretrain, dynamic_ncols=True, desc=f"pretrain {epoch+1}/{cfg.epochs}")
        for x1, x2 in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", enabled=amp_enabled):
                z1 = model.forward_project(x1)
                z2 = model.forward_project(x2)
                loss = loss_fn(z1, z2)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            pbar.set_postfix(loss=float(loss.item()), lr=f"{lr:.2e}")

    ckpt_name = getattr(cfg, "ckpt_pretrain", "pretrain.pth")
    out_path = os.path.join(out_dir, ckpt_name)
    save_ckpt({"model": model.state_dict()}, out_path)
    print(f"[Pretrain] Saved -> {out_path}")

if __name__ == "__main__":
    main()
