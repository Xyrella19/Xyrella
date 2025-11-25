
# eval_cluster_acc.py —— 评估聚类ACC/NMI/ARI，并在有历史时画“总损失 vs. Epoch”曲线（SimHei）
import os, argparse, importlib, re, json
from dataclasses import is_dataclass
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

# --- 画图：中文使用 SimHei（若系统无该字体，仍可正常作图） ---
import matplotlib
     # 中文黑体
matplotlib.rcParams["axes.unicode_minus"] = False       # 负号正常显示
import matplotlib.pyplot as plt

from models.heads import SSLModel, HeadConfig
from datasets import load as load_dataset


def _tag(name: str) -> str:
    last = name.split(".")[-1]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", last)


def _make_out_dir(base_out_dir: str, ds_tag: str, enc_tag: str) -> str:
    base = os.path.abspath(base_out_dir)
    last = os.path.basename(base)
    if last == ds_tag:
        return os.path.join(base, enc_tag)
    return os.path.join(base, ds_tag, enc_tag)


def parse_args():
    p = argparse.ArgumentParser("Evaluate clustering (algo-aware)")
    p.add_argument("--config",  type=str, default="configs.cifar10", help="TrainConfig module path")
    p.add_argument("--dataset", type=str, default="cifar10",        help="Dataset plugin name")
    p.add_argument("--encoder", type=str, default="resnet18_cifar", help="Encoder plugin name")
    p.add_argument("--algo",    type=str, default="dec",            help="clustering algo name (folder under results)")
    p.add_argument("--ckpt",    type=str, default="",               help="explicit checkpoint path")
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


def cluster_accuracy(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    r, c = linear_sum_assignment(w.max() - w)
    return w[r, c].sum() / y_pred.size


def _resolve_ckpt(cfg, dataset_name: str, encoder_name: str, algo: str, user_ckpt: str) -> str:
    if user_ckpt:
        return user_ckpt
    ds_tag  = _tag(dataset_name)
    enc_tag = _tag(encoder_name)
    algo_tag= _tag(algo) if algo else ""
    ck = getattr(cfg, "ckpt_cluster", "cluster.pth")

    base_dir = _make_out_dir(cfg.out_dir, ds_tag, enc_tag)
    candidates = []
    if algo_tag:
        candidates.append(os.path.join(base_dir, algo_tag, ck))  # 优先：算法子目录
    candidates += [
        os.path.join(base_dir, ck),                              # 兼容：无 algo
        os.path.join(cfg.out_dir, ds_tag, enc_tag, ck),          # 历史兜底
        os.path.join(cfg.out_dir, enc_tag, ck),
        os.path.join(cfg.out_dir, ck),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not find checkpoint. Tried:\n  - " + "\n  - ".join(candidates))


def _algo_out_dir(cfg, dataset_name: str, encoder_name: str, algo: str, ckpt_path: str) -> str:
    """根据 ckpt 或 (cfg,ds,enc,algo) 推断聚类结果目录（用于放图/读历史）"""
    if ckpt_path:  # 显式给了 ckpt，则以其所在目录为准
        return os.path.dirname(os.path.abspath(ckpt_path))
    ds_tag  = _tag(dataset_name)
    enc_tag = _tag(encoder_name)
    algo_tag= _tag(algo) if algo else ""
    base_dir = _make_out_dir(cfg.out_dir, ds_tag, enc_tag)
    return os.path.join(base_dir, algo_tag) if algo_tag else base_dir


def _maybe_plot_loss_curve(out_dir: str, png_name="loss_curve.png", title="Loss vs. Epoch"):
    """在 out_dir 中寻找 loss 历史并画图：
    支持 loss_history.json / history.json；格式可为 [loss...] 或 {'history'| 'loss'| 'total_loss': [...]}。
    """
    cand = [os.path.join(out_dir, "loss_history.json"),
            os.path.join(out_dir, "history.json")]
    hist = None
    src = None
    for fp in cand:
        if os.path.isfile(fp):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, list):
                    hist = obj
                elif isinstance(obj, dict):
                    for k in ["history", "loss", "total_loss"]:
                        if k in obj:
                            hist = obj[k]
                            break
                if hist is not None and len(hist) > 0:
                    src = fp
                    break
            except Exception:
                pass
    if hist is None:  # 没有历史就跳过
        return
    # 画图（SimHei）
    try:
        xs = list(range(1, len(hist) + 1))
        plt.figure(figsize=(6, 4))
        plt.plot(xs, hist, linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        out_png = os.path.join(out_dir, png_name)
        plt.savefig(out_png, dpi=200)
        plt.close()
        print(f"[Eval] Saved loss curve -> {out_png} (from {os.path.basename(src)})")
    except Exception as e:
        print(f"[WARN] Failed to plot loss curve: {e}")


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dm = load_dataset(args.dataset)
    _, _, dl_test = dm.make_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)

    model = SSLModel(HeadConfig(encoder_name=args.encoder)).to(device).eval()
    model.set_num_prototypes(cfg.num_classes)

    ckpt_path = _resolve_ckpt(cfg, args.dataset, args.encoder, args.algo, args.ckpt)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state.get("model", state), strict=False)

    # 画训练曲线（若有历史文件）
    out_dir = _algo_out_dir(cfg, args.dataset, args.encoder, args.algo, args.ckpt)
    os.makedirs(out_dir, exist_ok=True)
    _maybe_plot_loss_curve(out_dir, png_name="loss_curve.png", title="loss vs. Epoch")

    # （可选）如果基础目录存在预训练历史，也画一张预训练曲线
    base_dir = os.path.dirname(out_dir) if os.path.basename(out_dir) == _tag(args.algo) else out_dir
    _maybe_plot_loss_curve(base_dir, png_name="pretrain_loss_curve.png", title="Pretrain Loss vs. Epoch")

    # --- 计算聚类指标 ---
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in dl_test:
            x = x.to(device, non_blocking=True)
            z = model.forward_project(x)
            logits = model.forward_prototypes(z, cfg.proto_temperature)
            all_logits.append(logits.cpu())
            all_labels.append(y)
    logits = torch.cat(all_logits, 0)
    y_true = torch.cat(all_labels, 0).numpy()
    y_pred = logits.argmax(dim=1).numpy()

    acc = cluster_accuracy(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")
    ari = adjusted_rand_score(y_true, y_pred)

    print(f"[Eval] dataset={_tag(args.dataset)} | encoder={_tag(args.encoder)} | algo={_tag(args.algo)}")
    print(f"[Eval] ckpt={ckpt_path}")
    print(f"ACC (Hungarian): {acc:.4f}")
    print(f"NMI:            {nmi:.4f}")
    print(f"ARI:            {ari:.4f}")

    # 顺手把指标存盘
    try:
        with open(os.path.join(out_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"ACC": float(acc), "NMI": float(nmi), "ARI": float(ari)}, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


if __name__ == "__main__":
    main()
