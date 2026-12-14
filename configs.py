"""The two training configurations compared in the thesis."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ClusterDRO:
    num_clusters: int = 4
    dro_lambda: float = 0.35          # weight of the cluster loss
    eta: float = 3e-4                 # step size of the q update
    q_floor: float = 0.03
    q_warmup_epochs: int = 3
    uncertainty_lambda: float = 0.03
    hybrid_alpha: float = 0.5         # loss vs difficulty in the q update
    size_adj_c: float = 0.01
    score_ema: float = 0.95
    score_eps: float = 1e-8
    label_weight: float = 0.1
    grad_weight: float = 0.1
    grad_proj_dim: int = 128
    bank_size: int = 4096
    refresh_every: int = 2            # epochs
    refresh_min_steps: int = 313
    kmeans_batch_size: int = 2048


@dataclass(frozen=True)
class Config:
    name: str
    amp: bool
    monitor: str                      # validation metric for the best checkpoint: "avg" or "worst"
    cluster_dro: Optional[ClusterDRO] = None
    train_attacks: tuple = ("pgd20_ce", "ddn_l2")
    epochs: int = 50
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    milestones: tuple = (30, 40)
    grad_clip: float = 1.0
    val_ratio: float = 0.2


CONFIGS = {
    "attackdro_pp": Config("attackdro_pp", amp=True, monitor="avg", cluster_dro=ClusterDRO()),
    "multi_at": Config("multi_at", amp=False, monitor="worst"),
}

# Seeds of the 20 paired runs reported in the thesis.
SEEDS = (7, 13, 21, 42, 73, 101, 123, 202, 314, 456, 512, 789, 999,
         1024, 1337, 2048, 4096, 7777, 12345, 202405)
