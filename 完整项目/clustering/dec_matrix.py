# DEC + Cross-View Assignment + 概率一致性约束（带损失历史记录与可视化）
import os, math, json
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch import no_grad
from tqdm import tqdm

try:
    from torch import amp as torch_amp
    GradScaler = torch_amp.GradScaler
    autocast = torch_amp.autocast
except Exception:
    from torch.cuda.amp import GradScaler, autocast  # type: ignore

from losses import DecKLLoss, CrossViewAssignment
from utils.lr import cosine_warmup_lr

# ---- 中文可视化（SimHei） ----
import matplotlib

import matplotlib.pyplot as plt

def _save_history_and_plot(loss_history, out_dir: str,
                           json_name="loss_history.json",
                           png_name="loss_curve.png",
                           title="聚类训练总损失曲线"):
    if not loss_history:
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, json_name), "w", encoding="utf-8") as f:
        json.dump([float(x) for x in loss_history], f, indent=2, ensure_ascii=False)
    xs = list(range(1, len(loss_history) + 1))
    plt.figure(figsize=(6, 4))
    plt.plot(xs, loss_history, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, png_name), dpi=200)
    plt.close()
    print(f"[dec_cc_prob] Saved loss curve -> {os.path.join(out_dir, png_name)}")

# -------- KMeans prototypes init --------
@no_grad()
def _kmeans_init_prototypes(model, dl, cfg, device):
    if not bool(getattr(cfg, "kmeans_init", True)):
        return
    K = int(getattr(cfg, "num_classes", 0) or getattr(cfg, "num_prototypes", 0))
    assert K > 0
    N = int(getattr(cfg, "kmeans_init_samples", 8192))
    iters = int(getattr(cfg, "kmeans_init_iters", 10))

    was_train = model.training
    model.eval()
    feats = []
    n = 0
    for x1, _ in dl:
        z = F.normalize(model.forward_project(x1.to(device, non_blocking=True)), dim=1)
        feats.append(z.detach())
        n += z.size(0)
        if n >= N:
            break
    X = torch.cat(feats, 0)[:N]
    if was_train:
        model.train()

    idx = torch.randperm(X.size(0), device=device)[:K]
    C = F.normalize(X[idx].clone(), dim=1)

    for _ in range(max(1, iters)):
        a = (X @ C.t()).argmax(1)
        Cn = torch.zeros_like(C)
        for k in range(K):
            sel = (a == k)
            Cn[k] = X[sel].mean(0) if sel.any() else X[torch.randint(0, X.size(0), (1,), device=device)]
        C = F.normalize(Cn, dim=1)

    # write back
    if hasattr(model, "prototypes") and hasattr(model.prototypes, "weight") and model.prototypes.weight.shape == C.shape:
        model.prototypes.weight.data.copy_(C)
    elif hasattr(model, "head") and hasattr(model.head, "prototypes") and hasattr(model.head.prototypes, "weight") and model.head.prototypes.weight.shape == C.shape:
        model.head.prototypes.weight.data.copy_(C)
    else:
        for n, p in model.named_parameters():
            if "prototypes" in n and p.data.dim() == 2 and p.data.shape == C.shape:
                p.data.copy_(C)
                break
    print(f"[dec_cc_prob] KMeans init: N={X.size(0)}, K={K}, iters={iters})")

# -------- 聚类均衡性正则化 --------
def _cluster_regularization_loss(logits, temperature=0.1, eps=1e-8):
    B, K = logits.shape
    P = F.softmax(logits / temperature, dim=1)
    marginal = (P.mean(dim=0) + eps)
    entropy = -(marginal * torch.log(marginal)).sum()
    reg_loss = torch.log(torch.tensor(K, dtype=torch.float32, device=logits.device)) - entropy
    return reg_loss

# -------- 概率一致性损失（使用软掩码） --------
def _prob_consistency_loss(
    logits1, logits2,
    tau_threshold=0.5,
    temperature=0.1,
    sigma_temperature=0.35,
    min_active_ratio=0.05,
    beta=12.0,
    use_soft_mask=True,
    eps=1e-6
):
    B, K = logits1.shape
    device = logits1.device
    P1_conf = F.softmax(logits1 / temperature, dim=1)
    P2_conf = F.softmax(logits2 / temperature, dim=1)
    P1_sigma = F.softmax(logits1 / sigma_temperature, dim=1)
    P2_sigma = F.softmax(logits2 / sigma_temperature, dim=1)

    sigma1 = P1_sigma @ P1_sigma.t()
    sigma2 = P2_sigma @ P2_sigma.t()

    max_prob1, pred1 = P1_conf.max(dim=1)

    same_class_mask = (pred1.unsqueeze(0) == pred1.unsqueeze(1)).float()
    if use_soft_mask:
        soft_conf_i = torch.sigmoid(beta * (max_prob1 - tau_threshold)).unsqueeze(1)
        soft_conf_j = torch.sigmoid(beta * (max_prob1 - tau_threshold)).unsqueeze(0)
        W = same_class_mask * soft_conf_i * soft_conf_j
    else:
        high_conf_i = (max_prob1 > tau_threshold).float().unsqueeze(1)
        high_conf_j = (max_prob1 > tau_threshold).float().unsqueeze(0)
        W = same_class_mask * high_conf_i * high_conf_j

    W = W * (1 - torch.eye(B, device=device))
    num_active = W.sum()
    min_required = B * B * min_active_ratio

    if num_active < min_required:
        fallback_tau = tau_threshold * 0.85
        if use_soft_mask:
            soft_conf_i = torch.sigmoid(beta * (max_prob1 - fallback_tau)).unsqueeze(1)
            soft_conf_j = torch.sigmoid(beta * (max_prob1 - fallback_tau)).unsqueeze(0)
            W = same_class_mask * soft_conf_i * soft_conf_j
        else:
            high_conf_i = (max_prob1 > fallback_tau).float().unsqueeze(1)
            high_conf_j = (max_prob1 > fallback_tau).float().unsqueeze(0)
            W = same_class_mask * high_conf_i * high_conf_j
        W = W * (1 - torch.eye(B, device=device))
        num_active = W.sum()

    if num_active < eps:
        return torch.tensor(0.0, device=device)

    diff = sigma1 - sigma2
    masked_diff = W * diff
    loss = (masked_diff ** 2).sum() / max(1.0, num_active.item())
    return loss

# -------- 训练主函数（新增：记录并返回每个epoch的loss） --------
def train(model, dl_pretrain, cfg, device, out_dir, base_dir):
    amp_enabled = bool(getattr(cfg, "amp", False) and device == "cuda")
    T = float(getattr(cfg, "proto_temperature", 0.1))

    dec = DecKLLoss(T)
    cc = CrossViewAssignment()
    cc_w = float(getattr(cfg, "cc_weight", 1.0))

    opt = optim.AdamW(
        model.parameters(),
        lr=float(getattr(cfg, "lr", 3e-4)),
        weight_decay=float(getattr(cfg, "weight_decay", 1e-4))
    )
    scaler = GradScaler(enabled=amp_enabled)

    for p in model.encoder.parameters():
        p.requires_grad = True

    epochs = int(getattr(cfg, "epochs", 40))
    warm   = int(max(1, getattr(cfg, "warmup_epochs", 5) // 2))

    _kmeans_init_prototypes(model, dl_pretrain, cfg, device)

    # Moderate策略调度
    prob_w_end   = float(getattr(cfg, "prob_consistency_weight", 1.2))
    prob_w_start = float(getattr(cfg, "prob_consistency_weight_start", 0.6))
    prob_start_epoch = int(getattr(cfg, "prob_consistency_start_epoch", 0))
    prob_ramp_epochs = int(getattr(cfg, "prob_consistency_ramp_epochs", max(1, int(0.6 * epochs))))

    def prob_weight(e):
        if prob_w_end <= 0:
            return 0.0
        if e < prob_start_epoch:
            return prob_w_start
        progress = min(1.0, (e - prob_start_epoch) / max(1, prob_ramp_epochs))
        return prob_w_start + (prob_w_end - prob_w_start) * 0.5 * (1 - math.cos(math.pi * progress))

    tau_start = float(getattr(cfg, "tau_threshold_start", 0.5))
    tau_end   = float(getattr(cfg, "tau_threshold_end", 0.3))
    tau_decay_epochs = int(getattr(cfg, "tau_decay_epochs", max(1, int(0.7 * epochs))))
    def tau_schedule(e):
        if e >= tau_decay_epochs:
            return tau_end
        progress = e / tau_decay_epochs
        return tau_start * (tau_end / tau_start) ** progress

    reg_w_start   = float(getattr(cfg, "cluster_reg_weight_start", 0.5))
    reg_w_end     = float(getattr(cfg, "cluster_reg_weight", 1.0))
    reg_ramp_epochs = int(getattr(cfg, "reg_ramp_epochs", max(1, int(0.3 * epochs))))
    def reg_weight(e):
        if e >= reg_ramp_epochs:
            return reg_w_end
        progress = e / reg_ramp_epochs
        return reg_w_start + (reg_w_end - reg_w_start) * progress

    # -------- 新增：损失历史 --------
    loss_history = []

    for e in range(epochs):
        # lr 调度
        lr = cosine_warmup_lr(float(getattr(cfg, "lr", 3e-4)), e, epochs, warm)
        for g in opt.param_groups:
            g["lr"] = lr

        w_prob = prob_weight(e)
        tau_current = tau_schedule(e)
        reg_w = reg_weight(e)

        model.train()
        pbar = tqdm(dl_pretrain, dynamic_ncols=True, desc=f"[dec_cc_prob_soft] {e+1}/{epochs}")

        # --- 统计本epoch平均损失（按样本数加权） ---
        ep_sum, ep_cnt = 0.0, 0

        for x1, x2 in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", enabled=amp_enabled):
                z1 = model.forward_project(x1)
                z2 = model.forward_project(x2)
                l1 = model.forward_prototypes(z1, T)
                l2 = model.forward_prototypes(z2, T)

                loss = dec(l1) + dec(l2) + cc_w * cc(l1, l2)
                reg_loss = _cluster_regularization_loss(l1, temperature=T)
                loss = loss + reg_w * reg_loss

                if w_prob > 0.0:
                    prob_loss = _prob_consistency_loss(
                        l1, l2,
                        tau_threshold=tau_current,
                        temperature=T,
                        sigma_temperature=float(getattr(cfg, "sigma_temperature", 0.35)),
                        min_active_ratio=float(getattr(cfg, "min_active_ratio", 0.05)),
                        beta=float(getattr(cfg, "soft_mask_beta", 12.0)),
                        use_soft_mask=bool(getattr(cfg, "use_soft_mask", True))
                    )
                    loss = loss + w_prob * prob_loss

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            # —— 更新统计
            bs = int(x1.size(0))
            ep_sum += float(loss.item()) * bs
            ep_cnt += bs

            pbar.set_postfix(
                loss=float(ep_sum / max(1, ep_cnt)),
                prob_w=f"{w_prob:.3f}",
                reg_w=f"{reg_w:.2f}",
                tau=f"{tau_current:.2f}",
                lr=f"{lr:.2e}"
            )

        # 记录本epoch平均损失
        avg = ep_sum / max(1, ep_cnt)
        loss_history.append(avg)
        print(f"[dec_cc_prob] epoch {e+1}/{epochs} | avg_loss {avg:.6f}")

    # 训练结束：保存历史并出图（以及返回给上层）
    if out_dir:
        _save_history_and_plot(loss_history, out_dir,
                               json_name="loss_history.json",
                               png_name="loss_curve.png",
                               title="聚类训练总损失曲线")

    return {"model": model, "history": loss_history}
