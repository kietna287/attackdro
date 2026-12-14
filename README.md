# AttackDRO++: Cluster-based Group DRO for Multi-Attack Adversarial Training

Code for AttackDRO++ from the thesis *Domain Generalization for Adversarial Robustness* (HCMUT, 2026).

Multi-attack adversarial training (Multi-AT) mixes several attacks in each batch and gives every example the same weight. AttackDRO++ keeps that uniform loss as the main term and adds a Group DRO term over groups learned from the data: k-means clusters of adversarial examples, built from model features, labels and last-layer gradients.

## Overview

<p align="center"><img src="figures/overview.svg" width="100%" alt="AttackDRO++ in four steps"></p>

Multi-AT gives every adversarial example the same weight, so a group of examples that the model handles badly can stay underfit when it is small. AttackDRO++ finds such groups without labels: it clusters the adversarial examples and raises the weight of the clusters with higher loss, as Group DRO does with known groups. The uniform loss stays the main term, so training is Multi-AT with extra attention on the hard clusters.

## Method in detail

<p align="center"><img src="figures/training_step.svg" width="100%" alt="One AttackDRO++ training step"></p>

Every training batch goes through the steps in the figure. Multi-AT is the same step with $`\lambda = 0`$, so the cluster branch is what AttackDRO++ adds.

**Training loss.** For a batch of $`B`$ adversarial examples,

```math
\mathcal{L} = (1-\lambda)\,\frac{1}{B}\sum_{i=1}^{B} \ell_i \;+\; \lambda\,\frac{K}{\lvert P\rvert}\sum_{k \in P} \tilde q_k R_k,
\qquad
R_k = \mathrm{mean}_{i \in k}\,\ell_i + \gamma\,\mathrm{std}_{i \in k}\,\ell_i,
\qquad
\tilde q_k = \frac{q_k}{\sum_{j \in P} q_j},
```

where

- $`\tilde x_i`$ is the adversarial image of the clean pair $`(x_i, y_i)`$: PGD-ℓ∞ for a random half of the batch, DDN-ℓ2 for the other half;
- $`z_i = f(\tilde x_i) \in \mathbb{R}^C`$ are the logits of the ResNet-18 $`f`$, with $`C = 10`$ classes;
- $`\ell_i = \mathrm{CE}(z_i, y_i)`$ is the cross-entropy of example $`i`$;
- $`K`$ is the number of clusters, $`k(i)`$ is the cluster of example $`i`$, and $`i \in k`$ means $`k(i) = k`$;
- $`P`$ is the set of clusters that have at least one example in the batch;
- $`R_k`$ is the robust loss of cluster $`k`$: the mean of its losses plus $`\gamma`$ times their standard deviation;
- $`q_k`$ is the weight of cluster $`k`$, and $`\tilde q_k`$ is that weight renormalized over $`P`$;
- $`\lambda`$ sets how much of the loss comes from the cluster term.

**Clusters.** Example $`i`$ is clustered by k-means on

```math
u_i = \Big[\, \frac{h_i}{\lVert h_i\rVert},\ \ w_y\,\frac{y_i}{C-1},\ \ w_g\, \hat g_i \,\Big],
\qquad
\hat g_i = \mathrm{unit}\big(\Pi^\top \mathrm{unit}(g_i)\big),
\qquad
g_i = \mathrm{vec}\big((\mathrm{softmax}(z_i) - e_{y_i})\, h_i^\top\big),
```

where

- $`h_i \in \mathbb{R}^{512}`$ is the penultimate feature of $`\tilde x_i`$;
- $`g_i`$ is the gradient of $`\ell_i`$ with respect to the last-layer weights, and $`e_{y_i}`$ is the one-hot vector of the label;
- $`\Pi`$ is a fixed random Gaussian matrix with unit-norm columns that projects $`g_i`$ to 128 dimensions, and $`\mathrm{unit}(v) = v/\lVert v\rVert`$;
- $`w_y`$ and $`w_g`$ set how much the label and the gradient count against the feature.

**Cluster weights.** At every batch, from the fourth epoch on, the weight of every cluster $`k \in P`$ is updated before the loss is formed, then all weights are floored and renormalized:

```math
q_k \leftarrow q_k \exp\!\Big(\eta\,\big[\alpha R_k + (1-\alpha)\,s_k + c/\sqrt{n_k}\,\big]\Big),
\qquad
q \leftarrow \frac{\max(q, q_{\min})}{\sum_j \max(q_j, q_{\min})},
```

where

- $`n_k`$ is the number of examples of cluster $`k`$ in the batch, so $`c/\sqrt{n_k}`$ favors small clusters;
- $`s_k`$ is the z-score of the cluster difficulty $`r_k = \mathrm{mean}_{i \in k}\, d_i`$ against its running mean $`\mu_k`$ and variance $`v_k`$:

```math
s_k = \frac{r_k - \mu_k}{\sqrt{v_k + 10^{-8}}},
\qquad
\mu_k \leftarrow \beta\mu_k + (1-\beta)\,r_k,
\qquad
v_k \leftarrow \beta v_k + (1-\beta)\,(r_k - \mu_k)^2,
```

- $`d_i = \mathrm{softplus}\big(-m_i/\mathrm{std}(z_i)\big)`$ is the difficulty of example $`i`$, with $`m_i = z_{i,y_i} - \max_{c \ne y_i} z_{i,c}`$ the margin of the true class and $`\mathrm{std}(z_i)`$ the standard deviation of its $`C`$ logits; a wrong prediction has $`m_i < 0`$ and a large $`d_i`$;
- $`\mu_k`$ and $`v_k`$ are updated after $`s_k`$ is computed, with the old $`\mu_k`$; the first time a cluster is seen, $`s_k = 0`$, $`\mu_k = r_k`$ and $`v_k = 1`$;
- $`\eta`$ is the step size, $`\alpha`$ balances loss and difficulty, and $`q_{\min}`$ keeps every cluster in play.

**Schedule.**

<p align="center"><img src="figures/schedule.svg" width="85%" alt="AttackDRO++ schedule over the epochs"></p>

Before the first k-means fit, cluster ids are random. The fit is redone at the end of every second epoch on the last 4096 cluster inputs $`u_i`$. After each refit, $`q`$ is reset to uniform, and $`\mu_k, v_k`$ are restarted from the examples seen since the previous refit. The weights stay uniform for the first 3 epochs.

**Settings.** The main setting in `configs.py`:

| Symbol | Meaning | `configs.py` | Value |
|---|---|---|---:|
| $`K`$ | number of clusters | `num_clusters` | 4 |
| $`\lambda`$ | weight of the cluster term | `dro_lambda` | 0.35 |
| $`\gamma`$ | weight of the std in $`R_k`$ | `uncertainty_lambda` | 0.03 |
| $`\eta`$ | step size of the $`q`$ update | `eta` | 3e-4 |
| $`\alpha`$ | loss vs difficulty in the $`q`$ update | `hybrid_alpha` | 0.5 |
| $`c`$ | small-cluster bonus | `size_adj_c` | 0.01 |
| $`q_{\min}`$ | floor on the weights | `q_floor` | 0.03 |
| $`\beta`$ | EMA rate of $`\mu_k, v_k`$ | `score_ema` | 0.95 |
| $`w_y`$ | weight of the label in $`u_i`$ | `label_weight` | 0.1 |
| $`w_g`$ | weight of the gradient in $`u_i`$ | `grad_weight` | 0.1 |
| | size of $`\hat g_i`$ | `grad_proj_dim` | 128 |
| | memory bank for k-means | `bank_size` | 4096 |
| | epochs between refits | `refresh_every` | 2 |
| | epochs with uniform $`q`$ | `q_warmup_epochs` | 3 |

The code for each part is in `cluster_dro.py`: `ClusterDRO.loss` (loss, clusters, weight update), `ClusterDRO.end_epoch` (refit), `difficulty` ($`d_i`$) and `gradient_fingerprint` ($`\hat g_i`$).

## Code base

Python 3.10+ and PyTorch 2.x.

```
pip install -r requirements.txt
```

| File | Content |
|---|---|
| `configs.py` | AttackDRO++ and Multi-AT settings, the 20 seeds |
| `dataset.py` | CIFAR-10 loaders, seeded 80/20 train/validation split |
| `models.py` | ResNet-18 with the CIFAR stem |
| `attacks.py` | training and evaluation attacks |
| `cluster_dro.py` | the AttackDRO++ objective |
| `train_utils.py` | one training epoch, accuracy under attack |
| `train_cifar10.py` | training entry point |
| `evaluate.py` | test-set evaluation |
| `figures/` | the figures above and their TikZ source |

## Running experiments

Both methods train ResNet-18 on CIFAR-10 for 50 epochs with PGD-ℓ∞ (ε = 8/255, 20 steps) and DDN-ℓ2 (projected to ε = 0.5), each on a random half of every batch.

```
python train_cifar10.py --config attackdro_pp --seed 42
python train_cifar10.py --config multi_at --seed 42
python evaluate.py --ckpt checkpoints/attackdro_pp_seed42_best.pt
```

Evaluation reports clean accuracy, accuracy under eight attacks (FGSM-RS, PGD-ℓ∞, TPGD, MI-FGSM, CW-ℓ2, DeepFool-ℓ2, DDN-ℓ2, PGD-ℓ2; ℓ2 attacks projected to ε = 0.5), their mean and minimum, and AutoAttack-ℓ∞ on the first 512 test images.

## Results

Test accuracy (%), mean ± std over 20 paired seeds (`configs.SEEDS`):

| | Multi-AT | AttackDRO++ |
|---|---:|---:|
| Mean(8) | 62.045 ± 0.447 | 62.324 ± 0.147 |
| Worst(8) | 45.082 ± 0.281 | 45.079 ± 0.237 |

AttackDRO++ raises Mean(8) by 0.28 points (better in 14 of 20 pairs, bootstrap 95% CI [+0.11, +0.46]) and leaves Worst(8) unchanged.

## Checkpoints

The best checkpoint of each of the 40 runs (2 methods × 20 seeds) is in a [Google Drive folder](https://drive.google.com/drive/folders/1-6_u_F4VwD8QGJGd0jZM2xfrLVlOgq2l), under the names of the original runs:

| Method | Folder | File |
|---|---|---|
| AttackDRO++ | `attackdro++/` | `attackdro_pp_anchor035_gradfp_online_k4_seed{SEED}_best.pt` |
| Multi-AT | `multi_attack/` | `multi_attack_pgd_linf_ddn_l2_mb_seed{SEED}_best.pt` |

`{SEED}` runs over `configs.SEEDS`; the AttackDRO++ seed 999 file has no `_best` suffix. Each file also holds the optimizer state and training history of the original run; `evaluate.py` reads only `model_state`:

```
python evaluate.py --ckpt multi_attack_pgd_linf_ddn_l2_mb_seed42_best.pt --seed 42
```

## Notes on the original runs

The code keeps these choices of the original runs, so it reproduces them:

- Normalization is part of the data pipeline; attacks undo it and work in [0, 1] pixel space.
- Mixed precision is on for AttackDRO++ and off for Multi-AT.
- The best checkpoint is chosen by average validation robust accuracy for AttackDRO++ and by worst for Multi-AT.
- The train/validation split depends on the seed.
