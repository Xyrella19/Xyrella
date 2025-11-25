from dataclasses import dataclass

@dataclass
class TrainConfig:
    # IO / misc
    data_dir: str = "./data/cifar10"
    out_dir: str = "./outputs/cifar10"
    seed: int = 42
    log_interval: int = 50
    amp: bool = True

    # Data
    num_workers: int = 8
    batch_size: int = 256
    num_classes: int = 10

    # Model
    feature_dim: int = 512
    proj_hidden: int = 2048

    # Train schedule
    epochs: int = 200
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 10

    # Checkpoints
    ckpt_pretrain: str = "pretrain.ckpt"
    ckpt_cluster: str = "cluster.ckpt"

    # -------- Pretrain (SimCLR / NT-Xent) --------
    temperature: float = 0.2

    # -------- Clustering / Prototypes --------
    proto_temperature: float = 0.4
    use_cc: bool = True
    cc_weight: float = 1.0

    # -------- Core-contrast (if enabled) --------
    core_weight: float = 1.0
    core_tau: float = 0.2
    core_top_ratio: float = 0.2
    core_min_per_class: int = 2
    core_start_epoch: int = 16
    core_symmetric: bool = True
