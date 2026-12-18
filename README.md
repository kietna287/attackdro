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
ResNet-18, CIFAR-10, 50 epochs. Test accuracy (%) under eight attacks (ℓ∞ and ℓ2, six of them not used in training), mean ± std over 20 paired seeds:

| | Multi-AT | AttackDRO++ |
|---|---:|---:|
| Mean of 8 attacks | 62.05 ± 0.45 | 62.32 ± 0.15 |
| Worst of 8 attacks | 45.08 ± 0.28 | 45.08 ± 0.24 |

AttackDRO++ raises the mean by 0.28 points (14 of 20 pairs, bootstrap 95% CI [+0.11, +0.46]) and leaves the worst case unchanged.

**Limitations.** The two methods were not trained under identical settings: mixed precision was on only for AttackDRO++, and the best checkpoint was chosen by average validation robustness for AttackDRO++ but by worst-case for Multi-AT. Either difference could account for part of the mean gain, so the gain should not be read as an effect of the cluster term alone.

## Code
```bash
pip install -r requirements.txt
python train_cifar10.py --config attackdro_pp --seed 42
python train_cifar10.py --config multi_at --seed 42
python evaluate.py --ckpt checkpoints/attackdro_pp_seed42_best.pt
```

## Checkpoints
`val_best.pt` of all 40 runs and a `SHA256SUMS` file: [Google Drive folder](https://drive.google.com/drive/folders/1hUKT1GMNP7a_vQDpRk74q7KHdHnDMoyv). Check a download with `sha256sum -c SHA256SUMS` inside the folder.
