"""Seeding, one training epoch, and accuracy under attack."""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from attacks import attack, mixed_attack


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, optimizer, scaler, cfg, epoch, dro=None):
    """Adversarial training on mixed batches; Multi-AT when dro is None, AttackDRO++ otherwise."""
    model.train()
    device = next(model.parameters()).device
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        x_adv = mixed_attack(model, x, y, cfg.train_attacks)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            if dro is None:
                loss = F.cross_entropy(model(x_adv), y)
            else:
                loss, _ = dro.loss(model, x_adv, y, epoch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    if dro is not None:
        dro.end_epoch(epoch)
    return total / n


def accuracy(model, loader, attack_name=None, limit=None):
    """Accuracy on clean images, or under one attack; limit keeps only the first images."""
    model.eval()
    device = next(model.parameters()).device
    correct, n = 0, 0
    for x, y in loader:
        if limit is not None and n >= limit:
            break
        x, y = x.to(device), y.to(device)
        if limit is not None:
            x, y = x[:limit - n], y[:limit - n]
        if attack_name is not None:
            x = attack(model, x, y, attack_name)
        with torch.no_grad():
            correct += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return correct / n


def validate(model, loader, attack_names):
    """Clean accuracy and the average and worst accuracy over the training attacks."""
    robust = [accuracy(model, loader, name) for name in attack_names]
    return {"clean": accuracy(model, loader), "avg": float(np.mean(robust)), "worst": min(robust)}
