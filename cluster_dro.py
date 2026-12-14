"""Cluster-based Group DRO, the training objective of AttackDRO++.

Each adversarial example is assigned to one of K clusters by k-means on its
normalized penultimate features, its label and a projected last-layer
gradient. The cluster weights q are updated online and the loss mixes the
plain adversarial cross-entropy with the q-weighted cluster loss.
"""
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans

from models import features_and_logits


def normalize_q(q, floor):
    q = torch.clamp(q.float(), min=floor)
    return q / q.sum().clamp_min(1e-12)


def unit_rows(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def difficulty(logits, y):
    """d_i = softplus(-m_i / std(z_i)), with m_i the margin of the true class."""
    z = logits.float()
    rows = torch.arange(len(y), device=y.device)
    others = z.clone()
    others[rows, y] = float("-inf")
    margin = z[rows, y] - others.max(1).values
    scale = logits.detach().float().std(dim=1, unbiased=False).clamp_min(1e-6)
    return F.softplus(-(margin / scale)).detach()


@torch.no_grad()
def gradient_fingerprint(logits, feats, y, proj):
    """Last-layer cross-entropy gradient g_i = (softmax(z_i) - e_y) h_i^T, normalized and projected."""
    p = F.softmax(logits.detach().float(), dim=1).clamp(1e-8, 1.0)
    delta = p - F.one_hot(y, p.size(1)).float()
    h = torch.nan_to_num(feats.detach().float(), nan=0.0, posinf=1.0, neginf=-1.0)
    g = torch.bmm(delta.unsqueeze(2), h.unsqueeze(1)).flatten(1)
    g = unit_rows(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return unit_rows(torch.nan_to_num(g @ proj, nan=0.0, posinf=0.0, neginf=0.0))


class ClusterDRO:
    def __init__(self, cfg, num_classes, device, seed):
        self.cfg = cfg
        self.num_classes = num_classes
        self.device = device
        self.seed = seed
        k = cfg.num_clusters
        self.q = torch.full((k,), 1 / k, device=device)
        self.reset_scores()
        self.proj = None
        self.kmeans = None
        self.bank = deque()
        self.cache = []
        self.step = 0

    def reset_scores(self):
        k = self.cfg.num_clusters
        self.score_mean = torch.zeros(k, device=self.device)
        self.score_var = torch.ones(k, device=self.device)
        self.score_seen = [0] * k

    def update_score(self, k, raw):
        """EMA z-score of the cluster difficulty; 0 the first time a cluster is seen."""
        c = self.cfg
        raw = raw.detach().float()
        mean, var = self.score_mean[k].clone(), self.score_var[k].clone()
        if self.score_seen[k] == 0:
            used, new_mean, new_var = torch.zeros_like(raw), raw, torch.ones_like(raw)
        else:
            used = (raw - mean) / torch.sqrt(var + c.score_eps)
            new_mean = c.score_ema * mean + (1 - c.score_ema) * raw
            new_var = (c.score_ema * var + (1 - c.score_ema) * (raw - mean) ** 2).clamp_min(c.score_eps)
        self.score_mean[k], self.score_var[k] = new_mean, new_var
        self.score_seen[k] += 1
        return used

    def cluster_inputs(self, feats, y, grad_fp):
        h = F.normalize(feats.detach().float(), dim=1).cpu().numpy()
        label = y.cpu().numpy().astype(np.float32) / (self.num_classes - 1)
        g = grad_fp.float().cpu().numpy() * self.cfg.grad_weight
        rows = np.concatenate([h, self.cfg.label_weight * label[:, None], g], axis=1)
        return np.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)

    def add_to_bank(self, rows):
        self.bank.append(rows)
        while sum(len(r) for r in self.bank) > self.cfg.bank_size:
            self.bank.popleft()

    def loss(self, model, x_adv, y, epoch):
        c = self.cfg
        k = c.num_clusters
        feats, logits = features_and_logits(model, x_adv)
        ce = F.cross_entropy(logits, y, reduction="none")
        score = difficulty(logits, y)

        if self.proj is None:
            dim = logits.size(1) * feats.size(1)
            self.proj = F.normalize(torch.randn(dim, c.grad_proj_dim, device=logits.device), dim=0)
        rows = self.cluster_inputs(feats, y, gradient_fingerprint(logits, feats, y, self.proj))
        self.add_to_bank(rows)
        if self.kmeans is None:
            ids = torch.randint(0, k, (len(y),), device=logits.device)
        else:
            ids = torch.as_tensor(self.kmeans.predict(rows), device=logits.device, dtype=torch.long)

        robust = torch.zeros(k, device=logits.device)
        used = torch.zeros(k, device=logits.device)
        count = torch.zeros(k, device=logits.device)
        for j in ids.unique().tolist():
            mask = ids == j
            count[j] = float(mask.sum())
            # robust cluster loss: mean + lambda * std of the per-example losses
            ce_j = ce[mask]
            robust[j] = ce_j.mean() + c.uncertainty_lambda * torch.sqrt(ce_j.var(unbiased=False) + 1e-8)
            used[j] = self.update_score(j, score[mask].mean())
        present = count.nonzero().view(-1)

        # q update metric: mix of loss and difficulty, plus C / sqrt(n_k)
        metric = c.hybrid_alpha * robust + (1 - c.hybrid_alpha) * used
        metric[present] = metric[present] + c.size_adj_c / torch.sqrt(count[present].clamp_min(1.0))
        if epoch >= c.q_warmup_epochs:
            q = self.q.clone()
            q[present] *= torch.exp(c.eta * metric[present].detach().float())
            self.q = normalize_q(q, c.q_floor)
        else:
            self.q = normalize_q(self.q, c.q_floor)

        # q renormalized over the clusters present, rescaled by K / |present|
        q_present = self.q[present] / self.q[present].sum().clamp_min(1e-8)
        loss_cluster = (q_present * robust[present]).sum() * k / len(present)

        self.cache.append((rows, score.cpu()))
        self.step += 1
        return (1 - c.dro_lambda) * ce.mean() + c.dro_lambda * loss_cluster, logits

    def end_epoch(self, epoch):
        """Refit k-means every few epochs, then seed the difficulty statistics from the cached epochs."""
        c = self.cfg
        self.q = normalize_q(self.q, c.q_floor)
        if (epoch + 1) % c.refresh_every != 0 or self.step < c.refresh_min_steps:
            return
        if sum(len(r) for r in self.bank) < max(32 * c.num_clusters, 128):
            return
        x = np.concatenate(list(self.bank), axis=0)
        self.kmeans = MiniBatchKMeans(n_clusters=c.num_clusters, batch_size=min(c.kmeans_batch_size, len(x)),
                                      random_state=self.seed, n_init=10).fit(x)
        self.q = torch.full_like(self.q, 1 / c.num_clusters)
        self.reset_scores()
        self.bank.clear()

        rows = np.concatenate([r for r, _ in self.cache], axis=0)
        score = torch.cat([s for _, s in self.cache])
        ids = torch.as_tensor(self.kmeans.predict(rows))
        for j in ids.unique().tolist():
            self.update_score(j, score[ids == j].mean().to(self.device))
        self.cache = []
