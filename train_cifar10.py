"""Train AttackDRO++ or the Multi-AT baseline on CIFAR-10 with ResNet-18.

The checkpoint with the best validation metric (average robust accuracy for
AttackDRO++, worst for Multi-AT) is evaluated on the test set at the end.
"""
import argparse
import json
import os

import torch

from cluster_dro import ClusterDRO
from configs import CONFIGS
from dataset import cifar10_loaders
from evaluate import evaluate
from models import build_resnet18
from train_utils import seed_everything, train_one_epoch, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS, default="attackdro_pp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default="./data")
    parser.add_argument("--out", default="./checkpoints")
    args = parser.parse_args()

    cfg = CONFIGS[args.config]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    train_loader, val_loader, test_loader = cifar10_loaders(args.data, cfg.batch_size, cfg.val_ratio, args.seed)
    model = build_resnet18().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                                weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(cfg.milestones), gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    dro = ClusterDRO(cfg.cluster_dro, 10, device, args.seed) if cfg.cluster_dro else None

    os.makedirs(args.out, exist_ok=True)
    run = os.path.join(args.out, f"{cfg.name}_seed{args.seed}")
    best = -1.0
    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, train_loader, optimizer, scaler, cfg, epoch, dro)
        val = validate(model, val_loader, cfg.train_attacks)
        scheduler.step()
        print(f"epoch {epoch:2d}  loss {loss:.4f}  val clean {val['clean']:.4f}  "
              f"avg {val['avg']:.4f}  worst {val['worst']:.4f}")
        if val[cfg.monitor] > best:
            best = val[cfg.monitor]
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, run + "_best.pt")

    model.load_state_dict(torch.load(run + "_best.pt", map_location=device)["model_state"])
    results = evaluate(model, test_loader)
    print(json.dumps(results, indent=2))
    with open(run + "_test.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
