"""Test-set evaluation of a trained checkpoint.

Mean(8) and Worst(8) are taken over the eight attacks in MEAN8. AutoAttack is
reported separately and, as in the thesis, runs on the first 512 test images.
"""
import argparse
import json

import numpy as np
import torch

from dataset import cifar10_loaders
from models import build_resnet18
from train_utils import accuracy, seed_everything

# Evaluation order of the original runs; it fixes the random starts.
ATTACK_ORDER = ("fgsm_rs", "pgd20_ce", "tpgd", "cw_l2", "mifgsm", "deepfool_l2",
                "autoattack_linf", "ddn_l2", "pgd_l2")
MEAN8 = tuple(a for a in ATTACK_ORDER if a != "autoattack_linf")
AUTOATTACK_IMAGES = 512


def evaluate(model, loader):
    acc = {"clean": accuracy(model, loader)}
    for name in ATTACK_ORDER:
        limit = AUTOATTACK_IMAGES if name == "autoattack_linf" else None
        acc[name] = accuracy(model, loader, name, limit=limit)
    acc["mean8"] = float(np.mean([acc[a] for a in MEAN8]))
    acc["worst8"] = min(acc[a] for a in MEAN8)
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="./data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    test_loader = cifar10_loaders(args.data, 128, 0.2, args.seed)[2]
    model = build_resnet18().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model_state"])
    print(json.dumps(evaluate(model, test_loader), indent=2))


if __name__ == "__main__":
    main()
