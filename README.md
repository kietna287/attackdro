# AttackDRO++: Cluster-based Group DRO for Multi-Attack Adversarial Training

**Status: completed undergraduate thesis.** Code and checkpoints from the thesis *Domain Generalization for Adversarial Robustness* (HCMUT, 2026). The result is a small average-case gain with no change in worst-case robustness.

## Idea
Multi-attack adversarial training (Multi-AT) mixes several attacks in each batch and gives every example the same weight, so a small group of examples the model handles badly can stay underfit. AttackDRO++ treats these groups as latent domains: it clusters the adversarial examples without labels and gives more weight to clusters with higher loss, as Group DRO does with known groups. The uniform Multi-AT loss stays the main term.

[FIGURE]

## Method (short)

```math
\mathcal{L} = (1-\lambda)\,\frac{1}{B}\sum_{i=1}^{B} \ell_i \;+\; \lambda \sum_{k} \tilde q_k R_k
```

- $`\ell_i`$: cross-entropy of adversarial example $`i`$ (PGD-ℓ∞ or DDN-ℓ2, half of the batch each).
- $`R_k`$: robust loss of cluster $`k`$ (mean plus a small multiple of the std of its losses).
- $`\tilde q_k`$: cluster weight, updated each batch by an exponentiated step on cluster loss and difficulty, with a floor so no cluster is dropped.
- Clusters: k-means (K = 4) on penultimate features, labels and a random projection of last-layer gradients, refit every two epochs.
- Multi-AT is the same loss with $`\lambda = 0`$.

Full details are in `cluster_dro.py` and the thesis.

## Results
ResNet-18 on CIFAR-10, 50 epochs, 20 paired seeds unless noted. Robust accuracy (%) under eight attacks; "held-out" attacks were not used in training.

| Metric | PGD-AT | DDN-AT | Multi-AT | AttackDRO++ |
|---|---:|---:|---:|---:|
| Mean(8) | 60.50 | 56.23 | 62.05 | **62.32** |
| Held-out attack mean | 62.27 | 59.63 | 64.08 | **64.40** |
| Held-out ℓ∞ mean | **62.52** | 51.59 | 60.92 | 61.15 |
| Held-out ℓ2 mean | 62.02 | **67.66** | 67.25 | 67.65 |
| Worst(8) | **49.66** | 25.96 | 45.08 | 45.08 |

**Against Multi-AT (main baseline).** AttackDRO++ raises Mean(8) by 0.28 pp (14 of 20 pairs, Wilcoxon p = 0.014 on the pre-specified primary endpoint) and is significant after Benjamini–Hochberg correction on three average-case metrics and on 5 of the 8 attacks, including all four ℓ2 attacks. Worst(8) and AutoAttack-ℓ∞ are unchanged.

**Stability.** Seed-to-seed standard deviation of Mean(8) drops from 0.45 to 0.15 pp (3× lower), and by 2.5–3.3× on the held-out metrics.

**Per class (5 seeds).** The gain is spread out rather than concentrated: 67 of 80 attack-by-class cells improve over Multi-AT, and the 10 weakest cells of Multi-AT also improve slightly (+0.28 pp), so the average gain is not bought at the cost of the hard tail (cat, deer, bird under strong ℓ∞ attacks).

**Graybox transfer (5 × 5 seeds × 8 attacks).** Attacks crafted on one method's model and applied to another's, compared in both directions over 200 paired triples: AttackDRO++ stays more robust than Multi-AT (+0.55 pp, p ≈ 10⁻⁸) and PGD-AT (+4.4 pp).

**Single-attack specialists.** PGD-AT is best on ℓ∞ and Worst(8); DDN-AT is best on held-out ℓ2 but collapses on ℓ∞ (its 10 weakest cells average 15.6%, which AttackDRO++ raises by 15.7 pp). AttackDRO++ gives the best balance across both families.

**Ablations (3 runs each).** Number of clusters (K = 2, 4, 6, 10), anchor strength (λ = 0.20, 0.35, 0.50) and refit interval (1 or 2 epochs) all stay within 0.2 pp on Mean(8); K = 4 and λ = 0.35 are the defaults.

This repository reproduces the Multi-AT and AttackDRO++ runs and the whitebox evaluation. The single-attack baselines, per-class, graybox and ablation analyses are reported from the thesis.
## Code
```bash
pip install -r requirements.txt
python train_cifar10.py --config attackdro_pp --seed 42
python train_cifar10.py --config multi_at --seed 42
python evaluate.py --ckpt checkpoints/attackdro_pp_seed42_best.pt
```

## Checkpoints
`val_best.pt` of all 40 runs and a `SHA256SUMS` file: [Google Drive folder](https://drive.google.com/drive/folders/1hUKT1GMNP7a_vQDpRk74q7KHdHnDMoyv). Check a download with `sha256sum -c SHA256SUMS` inside the folder.
