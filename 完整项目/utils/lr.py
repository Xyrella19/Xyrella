import math

def cosine_warmup_lr(base_lr: float, epoch: int, total_epochs: int, warmup_epochs: int):
    if epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))
