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

Before the first k-means fit, cluster ids are random. The fit is redone at the end of every second epoch on the last 4096 cluster inputs $`u_i`$. After each refit, $`q`$ is reset to uniform; $`\mu_k`$ is set to the mean difficulty of the examples seen since the previous refit that fall in cluster $`k`$, and $`v_k`$ to 1. The weights stay uniform for the first 3 epochs.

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
| | training steps needed before the first refit | `refresh_min_steps` | 313 |
| | mini-batch size of k-means | `kmeans_batch_size` | 2048 |
| | k-means restarts per refit | set in `cluster_dro.py` | 10 |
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

The two configurations differ in two settings besides the cluster term: AttackDRO++ trains with mixed precision and keeps the checkpoint with the best average validation robust accuracy, while Multi-AT trains in full precision and keeps the one with the best worst-case accuracy. Part of the gap may come from these settings, not from the cluster term alone.

## Checkpoints

The `val_best.pt` of all 40 runs and a `SHA256SUMS` file are in one [Google Drive folder](https://drive.google.com/drive/folders/1hUKT1GMNP7a_vQDpRk74q7KHdHnDMoyv):

```
attackdro_ckpt/
  attackdro_pp/seed{S}/val_best.pt
  multi_at/seed{S}/val_best.pt
```

where `S` runs over the 20 seeds in `configs.SEEDS`. The files are the original checkpoints, so besides the weights they also hold the optimizer and scheduler state and the training history; `evaluate.py` reads only `model_state`.

```
python evaluate.py --ckpt attackdro_ckpt/multi_at/seed42/val_best.pt --seed 42
```

To check a download, run `sha256sum -c SHA256SUMS` (Linux) or `shasum -a 256 -c SHA256SUMS` (macOS) inside `attackdro_ckpt`. The expected hashes are:

| Run | sha256 of `val_best.pt` |
|---|---|
| `attackdro_pp/seed7` | `fa925165fa5b09cde631a9bfb977029c221a7ee3cccb388fd7b6c05d1670addd` |
| `attackdro_pp/seed13` | `0302bbbfb67b4d902a87694e6b141bc11f770df3269663985faa2f2b1b4c453f` |
| `attackdro_pp/seed21` | `ee7da63b90c6d9fb7237d80f0a44d352c11df9fba85f60b46dc8b95412b72f16` |
| `attackdro_pp/seed42` | `e23c0ce4ae46a54f9ab004176509d5a524331e3feb908442b624799ab211ba95` |
| `attackdro_pp/seed73` | `a27974e8e010c33c1fb47909a579276fbe42d615e803c8f50114b444f93be441` |
| `attackdro_pp/seed101` | `198177464cfdb5da93bfad61a3fe3ec01ae75900eeece7448969741c4dd80bb8` |
| `attackdro_pp/seed123` | `b7eaa844e702cd20737ef240ec5afd634a04d70cc2da62fa5f8f23a16ebedf93` |
| `attackdro_pp/seed202` | `2a8a440c8c31927bdeae354abc0b5d3cbb73af668df97c2faed208ffaf859702` |
| `attackdro_pp/seed314` | `6c16a399e9fd43e75e0dc1accaf82295f3dcad75da7a38bf9082ca2744b0ceb9` |
| `attackdro_pp/seed456` | `81ae2853da14f729be3da79c238d4222691598c214c0a13ed7b243b4a5c3e0d7` |
| `attackdro_pp/seed512` | `85531d1e7c6b671dbe5e408b9aa9da5063f50f6c9fcc956b9b2c1bf0db38c077` |
| `attackdro_pp/seed789` | `be51cb4fcb96dd9b1e1b972bfc57f00d681902a09d6cc9dbcd86bd1bf34a2f92` |
| `attackdro_pp/seed999` | `58a76b4b6d2cee735d824f76b4ee8429eb49216df13465c630bb09e017c4dd94` |
| `attackdro_pp/seed1024` | `21e98850cf5dbeb9ffae7c508ee07dc1a2679caf7de5420cab2cc65d7a248a7b` |
| `attackdro_pp/seed1337` | `f69304c9172ef4d340d55f8f47d62f518d6d8e1ae8e6f98cfd353648ed758c1f` |
| `attackdro_pp/seed2048` | `fa48eb9683e449f19a7387a96873d2ff46dc2e34f7a7fcdb81669b495ea87e75` |
| `attackdro_pp/seed4096` | `0aa5f3c5f08b34b1107396ad0c0b5e64170888cb87e9d3798d172f8dc5830299` |
| `attackdro_pp/seed7777` | `07f87d7afc3edebc263173810cfe0a70e9cff2600f4b1da41f65069b8ba9ac91` |
| `attackdro_pp/seed12345` | `90323999b93f01636685f83bb23747e3211f3fd7a8aada92f1a2025b925d4ecb` |
| `attackdro_pp/seed202405` | `02d7c4e91624285e5e213b94a80c543eb50be23682c054d2dc20fd14ae6ed985` |
| `multi_at/seed7` | `1b603abe2cfcdc0666dad4a22f9cb2aec9425105659aa8c604b4fbb0f5dfd148` |
| `multi_at/seed13` | `799e780e0c905e4b3d244fcb55206c1f386cafcd2c790bcb4d846a13f28d0e89` |
| `multi_at/seed21` | `4682acf5b6460d49b5e7f851d32ebca147c0fc79e39f5334909fe90d49144105` |
| `multi_at/seed42` | `72eb217f47f99edcefd523dbf8cc1cfc5d5680b37d7198d65234b78d34c2f4cc` |
| `multi_at/seed73` | `d4b7f2a1ad6b1ce565d0559f6d8dff8074296236e6f7170ff94b2612142b12ed` |
| `multi_at/seed101` | `33ff1b93b3ecfa1ffa42978d7a312dd21f196218a16c2066808382922add3e83` |
| `multi_at/seed123` | `70dec8c2d1abf410cca235840806d89d630cdde4dd2394e1195c72416592060c` |
| `multi_at/seed202` | `a1c17ae6b4d81b88bac83180a51e4d5c283f49e9e050375f2389f24c9b375cd3` |
| `multi_at/seed314` | `4a9cda876fdb39b1543c9c1ff448376181a1358cd1a97b5e089421d6e10fb637` |
| `multi_at/seed456` | `2eda32b8fc0f13cf18893d13ef98d209f0cc9f2ecdd873b37efb347d12e0985b` |
| `multi_at/seed512` | `565a133141e4b47401b958cb0405b7ed559b98ad14b31f56d32e24cb47d6e914` |
| `multi_at/seed789` | `545e26b8411bb38903a4294a2f205a076dc0daac4fd1b8cbb7a5151f2c17964a` |
| `multi_at/seed999` | `fad78333a22d5c25f9eb19d9ff537ab3bca51e29cfe599d69ab62484d58e0493` |
| `multi_at/seed1024` | `8a911f2eb311d475b2e62403b9f27090d06c2feb6086439ee25959ddc7b161fa` |
| `multi_at/seed1337` | `5a14c408ad9b7b538213e2b3cad7d9c22bbfddec7672d55c87435fadad62c8f2` |
| `multi_at/seed2048` | `42b6a6084665c3731af7dc8a46f2bfe4dfa3e4655665f3dd65352a2b376910cc` |
| `multi_at/seed4096` | `4131b4c26b8c83d091436ba4568dc612a1101b5672124c48a551b42c009b665c` |
| `multi_at/seed7777` | `792f39b34a4c8334185c16bb73ab9ba2559c99e1ccd95273880406ff1885ac28` |
| `multi_at/seed12345` | `db110665d706c71df9fa1c0da8cd0f94763ae5e06ba91677a890ddde191b0e2d` |
| `multi_at/seed202405` | `047a57ff6272b76be138d1a5a13bfaf230a04bf928976aae31f65de74439a720` |

## Notes on the original runs

The code keeps these choices of the original runs, so it reproduces them:

- Normalization is part of the data pipeline; attacks undo it and work in [0, 1] pixel space.
- Mixed precision is on for AttackDRO++ and off for Multi-AT.
- The best checkpoint is chosen by average validation robust accuracy for AttackDRO++ and by worst for Multi-AT.
- The train/validation split depends on the seed.
