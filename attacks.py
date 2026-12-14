"""Attacks by name. Inputs and outputs are normalized images; attacks run in pixel space."""
import torch
import torch.nn as nn
import torchattacks
from adv_lib.attacks import ddn
from autoattack import AutoAttack

from dataset import MEAN, STD

EPS_LINF = 8 / 255
EPS_L2 = 0.5

# name -> (norm, constructor on the pixel-space model)
ATTACKS = {
    "fgsm_rs": ("linf", lambda m: torchattacks.RFGSM(m, eps=EPS_LINF, alpha=EPS_LINF, steps=1)),
    "pgd20_ce": ("linf", lambda m: torchattacks.PGD(m, eps=EPS_LINF, alpha=2 / 255, steps=20)),
    "tpgd": ("linf", lambda m: torchattacks.TPGD(m, eps=EPS_LINF, alpha=2 / 255, steps=10)),
    "mifgsm": ("linf", lambda m: torchattacks.MIFGSM(m, eps=EPS_LINF, alpha=2 / 255, steps=10, decay=1.0)),
    "pgd_l2": ("l2", lambda m: torchattacks.PGDL2(m, eps=EPS_L2, alpha=EPS_L2 / 10, steps=10)),
    "cw_l2": ("l2", lambda m: torchattacks.CW(m, c=1, kappa=0, steps=200, lr=0.01)),
    "deepfool_l2": ("l2", lambda m: torchattacks.DeepFool(m, steps=50, overshoot=0.02)),
    "ddn_l2": ("l2", lambda m: lambda x, y: ddn(m, x, y, targeted=False, steps=20).clamp(0, 1)),
    "autoattack_linf": ("linf", lambda m: lambda x, y: AutoAttack(
        m, norm="Linf", eps=EPS_LINF, version="standard", device=x.device
    ).run_standard_evaluation(x, y, bs=min(64, x.size(0)))),
}


class PixelModel(nn.Module):
    """Takes images in [0, 1] and normalizes them before the classifier."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def project_l2(x_adv, x, eps):
    delta = (x_adv - x).flatten(1)
    delta = delta * torch.clamp(eps / delta.norm(dim=1, keepdim=True).clamp_min(1e-12), max=1.0)
    return (x + delta.view_as(x)).clamp(0, 1)


def attack(model, x, y, name):
    """Adversarial version of the normalized batch x, computed with the model in eval mode."""
    norm, make = ATTACKS[name]
    was_training = model.training
    model.eval()
    try:
        pixel_model = PixelModel(model).to(x.device)
        mean, std = pixel_model.mean, pixel_model.std
        x_pix = (x.float() * std + mean).clamp(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            x_adv = make(pixel_model)(x_pix, y)
            if norm == "l2":
                x_adv = project_l2(x_adv, x_pix, EPS_L2)
        x_adv = torch.nan_to_num(x_adv, nan=0.0).clamp(0, 1)
        return ((x_adv - mean) / std).detach()
    finally:
        model.train(was_training)


def mixed_attack(model, x, y, names):
    """Split the batch at random into equal parts, one per attack."""
    perm = torch.randperm(x.size(0), device=x.device)
    x_adv = x.clone()
    for i, name in enumerate(names):
        idx = perm[i::len(names)]
        x_adv[idx] = attack(model, x[idx], y[idx], name)
    return x_adv
