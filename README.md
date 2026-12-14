# AttackDRO++: Cluster-based Group DRO for Multi-Attack Adversarial Training

Code for AttackDRO++ from the thesis *Domain Generalization for Adversarial Robustness* (HCMUT, 2026).

Multi-attack adversarial training (Multi-AT) mixes several attacks in each batch and gives every example the same weight. AttackDRO++ keeps that uniform loss as the main term and adds a Group DRO term over groups learned from the data: k-means clusters of adversarial examples, built from model features, labels and last-layer gradients.

## Method

For a batch of adversarial examples with per-example cross-entropy $\ell_i$, the training loss is

$$
\mathcal{L} = (1-\lambda)\,\frac{1}{B}\sum_{i} \ell_i \;+\; \lambda\,\frac{K}{|P|}\sum_{k \in P} \tilde q_k R_k,
\qquad
R_k = \operatorname{mean}_{i \in k}\ell_i + \gamma\,\operatorname{std}_{i \in k}\ell_i,
$$

where $P$ is the set of clusters present in the batch and $\tilde q_k = q_k / \sum_{j \in P} q_j$.

**Clusters.** Each example is clustered on $[\,h_i/\lVert h_i\rVert,\ w_y\, y_i/(C-1),\ w_g\, \hat g_i\,]$, where $h_i$ is the penultimate feature and $\hat g_i$ is the gradient of the cross-entropy with respect to the last layer, $(\operatorname{softmax}(z_i) - e_{y_i})\,h_i^\top$, normalized and randomly projected to 128 dimensions. MiniBatchKMeans is refit every 2 epochs on the last 4096 examples. Before the first fit, cluster ids are random.

**Weights.** From epoch 3 on, after each batch,

$$
q_k \leftarrow q_k \exp\!\Big(\eta\,\big[\alpha R_k + (1-\alpha)\,s_k + c/\sqrt{n_k}\,\big]\Big),
\qquad q \leftarrow \frac{\max(q, q_{\min})}{\sum_j \max(q_j, q_{\min})},
$$

where $n_k$ is the cluster size in the batch and $s_k$ is the EMA z-score of the cluster difficulty $d_i = \operatorname{softplus}\big(-m_i / \operatorname{std}(z_i)\big)$, with $m_i$ the margin of the true class. After each refit, $q$ is reset to uniform.

Main setting (`configs.py`): $K=4$, $\lambda=0.35$, $\gamma=0.03$, $\eta=3\times10^{-4}$, $\alpha=0.5$, $c=0.01$, $q_{\min}=0.03$, $w_y=w_g=0.1$.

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

## Notes on the original runs

The code keeps these choices of the original runs, so it reproduces them:

- Normalization is part of the data pipeline; attacks undo it and work in [0, 1] pixel space.
- Mixed precision is on for AttackDRO++ and off for Multi-AT.
- The best checkpoint is chosen by average validation robust accuracy for AttackDRO++ and by worst for Multi-AT.
- The train/validation split depends on the seed.
