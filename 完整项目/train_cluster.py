# train_cluster.py —— 聚类调度器：选择 clustering/<algo>.py 并调用其 train()
import os, argparse, importlib, re, json
from dataclasses import is_dataclass
import torch

from models.heads import SSLModel, HeadConfig
from utils.common import set_seed, save_ckpt, maybe_load_ckpt
from datasets import load as load_dataset
from clustering import load as load_algo  # 算法插件

# --- Plotting: English labels + safe fonts (remove SimHei to avoid warnings) ---
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans", "Noto Sans"]
import matplotlib.pyplot as plt


def _tag(name: str) -> str:
    last = name.split(".")[-1]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", last)


def _make_out_dir(base_out_dir: str, ds_tag: str, enc_tag: str) -> str:
    base = os.path.abspath(base_out_dir)
    last = os.path.basename(base)
    if last == ds_tag:
        return os.path.join(base, enc_tag)
    return os.path.join(base, ds_tag, enc_tag)


def _plot_curve(history, out_png: str, title: str = "Training Loss vs Epoch"):
    xs = list(range(1, len(history) + 1))
    plt.figure(figsize=(6, 4))
    plt.plot(xs, history, linewidth=2)
    plt.xlabel("Epoch")      # English
    plt.ylabel("Loss")       # English
    plt.title(title)         # English
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _normalize_history(history):
    """
    Normalize possible history formats to List[float]:
    - list/tuple
    - dict: pick 'history' | 'loss' | 'total_loss' | 'train_loss' | 'loss_total'
    - else: return None
    """
    if history is None:
        return None
    if isinstance(history, (list, tuple)):
        return [float(x) for x in history]
    if isinstance(history, dict):
        for k in ["history", "loss", "total_loss", "train_loss", "loss_total"]:
            if k in history:
                v = history[k]
                if isinstance(v, (list, tuple)):
                    return [float(x) for x in v]
    return None


def _save_and_plot_history(history, out_dir: str,
                           json_name="loss_history.json",
                           png_name="loss_curve.png",
                           title="Training Loss vs Epoch"):
    hist = _normalize_history(history)
    if not hist:
        return
    os.makedirs(out_dir, exist_ok=True)
    # save json
    try:
        with open(os.path.join(out_dir, json_name), "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] Failed to save {json_name}: {e}")
    # plot
    try:
        _plot_curve(hist, os.path.join(out_dir, png_name), title=title)
        print(f"[Cluster] Saved loss curve -> {os.path.join(out_dir, png_name)}")
    except Exception as e:
        print(f"[WARN] Failed to plot loss curve: {e}")


def parse_args():
    p = argparse.ArgumentParser("Cluster (algorithm plugins)")
    p.add_argument("--config",  type=str, default="configs.cifar10",   help="TrainConfig module path")
    p.add_argument("--dataset", type=str, default="cifar10",           help="Dataset plugin name")
    p.add_argument("--encoder", type=str, default="resnet18_cifar",    help="Encoder file under models/encoders/")
    p.add_argument("--algo",    type=str, default="dec",               help="clustering algorithm under clustering/, e.g. dec, proto_cc")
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

    ds_tag  = _tag(args.dataset)
    enc_tag = _tag(args.encoder)
    algo_tag= _tag(args.algo)
    base_dir = _make_out_dir(cfg.out_dir, ds_tag, enc_tag)               # pretrain dir
    out_dir  = os.path.join(base_dir, algo_tag) if algo_tag else base_dir  # clustering dir
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg.seed)

    # data
    dm = load_dataset(args.dataset)
    dl_pretrain, _, _ = dm.make_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)

    # model
    model = SSLModel(HeadConfig(encoder_name=args.encoder)).to(device)
    model.set_num_prototypes(cfg.num_classes)

    # load pretrain (without algo subdir)
    pretrain_name = getattr(cfg, "ckpt_pretrain", "pretrain.pth")
    pretrain_path = os.path.join(base_dir, pretrain_name)
    if os.path.isfile(pretrain_path):
        try:
            maybe_load_ckpt(model, pretrain_path, strict=False)
            print(f"[Cluster] Loaded pretrain: {pretrain_path}")
        except Exception as e:
            print(f"[WARN] Failed to load pretrain ({pretrain_path}): {e}")

    # select & train algorithm
    algo = load_algo(args.algo)
    print(f"[Cluster] algo={args.algo} | dataset={args.dataset} | encoder={args.encoder}")

    # compatible returns: model or (model, history) or {'model':..., 'history':...}
    ret = algo.train(model=model, dl_pretrain=dl_pretrain, cfg=cfg, device=device,
                     out_dir=out_dir, base_dir=base_dir)

    history = None
    if isinstance(ret, tuple):
        model = ret[0]
        if len(ret) > 1:
            history = ret[1]
    elif isinstance(ret, dict):
        model = ret.get("model", model)
        history = ret.get("history") or ret.get("loss") or ret.get("total_loss")
    else:
        model = ret
        # also read from attributes if provided
        history = getattr(algo, "history", None) or getattr(model, "history", None)

    # save/plot training loss (English)
    _save_and_plot_history(history, out_dir=out_dir,
                           json_name="loss_history.json",
                           png_name="loss_curve.png",
                           title="Training Loss vs Epoch")

    # save checkpoint
    ckpt_name = getattr(cfg, "ckpt_cluster", "cluster.pth")
    out_path = os.path.join(out_dir, ckpt_name)
    save_ckpt({"model": model.state_dict()}, out_path)
    print(f"[Cluster] Saved -> {out_path}")

    # (optional) if pretrain loss exists in base_dir, also draw pretrain curve (English)
    for cand in ["pretrain_history.json", "loss_history_pretrain.json", "pretrain_loss.json", "history_pretrain.json"]:
        p = os.path.join(base_dir, cand)
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                hist = obj if isinstance(obj, list) else obj.get("history") or obj.get("loss") or obj.get("total_loss")
                hist = _normalize_history(hist if isinstance(obj, dict) else obj)
                if hist:
                    _save_and_plot_history(hist, out_dir=base_dir,
                                           json_name="pretrain_history.json",
                                           png_name="pretrain_loss_curve.png",
                                           title="Pretrain Loss vs Epoch")
            except Exception:
                pass
            break


if __name__ == "__main__":
    main()
