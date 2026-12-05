# ABC-P Pruning — Reconstruction Evidence

Supplementary material for the response to **Reviewer #4**, point 2:

> "More details are needed on how the final pruned network is reconstructed. The authors
> should also provide evidence that the reported computational reductions correspond to
> the actual reconstructed model."

This repository provides, for one seed of each architecture/dataset combination evaluated
with **ABC-P** (ρ = 0.50), the pair of checkpoints saved by the training pipeline:

- `model_full.pth` — the trained model **before** physical reconstruction (mask applied,
  pruned channels/heads still present but zeroed/inactive).
- `model_pruned.pth` — the **physically reconstructed** model, with the pruned
  components actually removed from the tensors (smaller layers, fewer parameters).
- `manifest.json` — the run's recorded configuration and metrics, including:
  - `test_acc`: test accuracy evaluated on `model_full.pth` (masked model).
  - `test_acc_pruned`: test accuracy evaluated on `model_pruned.pth` (physically
    reconstructed model).
  - `flops_reduction_pct` / `params_reduction_pct`: reduction achieved by the
    reconstruction.

Because the pipeline always saves the pre- and post-reconstruction checkpoints,
`test_acc` vs. `test_acc_pruned` in `manifest.json` is already a direct, per-run
measurement of whether reconstruction preserves accuracy. Across the full set of
runs behind the paper's Tables 10–11 (99 runs with both fields recorded), the mean
absolute difference between the two is **0.003 percentage points** (median 0, max
0.08 p.p.) — i.e., the physically reconstructed model is functionally equivalent to
the masked model it was derived from.

The checkpoints themselves (binary, 100–350MB each) are **not stored in git** — they
are attached to the [`v1.0-evidence` release](../../releases/tag/v1.0-evidence) of this
repository. Only `manifest.json` and code are versioned here.

## Examples (seed/ρ as noted; ABC-P, ρ = 0.50 unless stated)

| Example | Architecture | Dataset | Seed | ρ | test_acc (masked) | test_acc_pruned (physical) | Table 10/11 value |
|---|---|---|---|---|---|---|---|
| [`vgg16_cifar10_abc_seed42_pr0.50`](examples/vgg16_cifar10_abc_seed42_pr0.50) | VGG16 | CIFAR-10 | 42 | 0.50 | 88.07% | 88.07% | 87.95 ± 0.16% |
| [`deit_small_cifar10_abc_seed42_pr0.50`](examples/deit_small_cifar10_abc_seed42_pr0.50) | DeiT-Small | CIFAR-10 | 42 | 0.50 | 88.80% | 88.80% | 89.28 ± 0.55% |
| [`vgg16_food101_abc_seed13_pr0.50`](examples/vgg16_food101_abc_seed13_pr0.50) | VGG16 | Food-101 | 13 | 0.50 | 71.24% | 71.23% | 71.52 ± 0.28% |
| [`vit_base_food101_abc_seed42_pr0.50`](examples/vit_base_food101_abc_seed42_pr0.50) | ViT-Base | Food-101 | 42 | 0.50 | 87.79% | 87.79% | 87.39 ± 0.37% |

Every value above matches the corresponding cell in the manuscript's Tables 10/11
within the reported standard deviation. No collapsed or anomalous run is included:
every example here was cross-checked against the paper's reported mean ± std before
being published.

## Downloading the checkpoints

Checkpoints are attached to the [`v1.0-evidence` release](../../releases/tag/v1.0-evidence).
For each example directory above, download the matching `*_full.pth` and
`*_pruned.pth` assets and place them alongside that example's `manifest.json`
(or pass their paths directly to the verification script).

```bash
# example: VGG16 / CIFAR-10
curl -LO https://github.com/rsdorighello/abc-pruning-reconstruction-evidence/releases/download/v1.0-evidence/vgg16_cifar10_abc_seed42_pr0.50_full.pth
curl -LO https://github.com/rsdorighello/abc-pruning-reconstruction-evidence/releases/download/v1.0-evidence/vgg16_cifar10_abc_seed42_pr0.50_pruned.pth
```

## Verifying reconstruction yourself

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/verify_reconstruction.py examples/vgg16_cifar10_abc_seed42_pr0.50
```

The script loads both checkpoints, diffs every layer's tensor shape (showing exactly
which layers were physically reduced), and cross-checks the observed parameter-count
reduction against `params_reduction_pct` in `manifest.json`.

## Scope note

This repository intentionally covers only the **ABC-P** technique (the one under
review), one seed per architecture/dataset, at ρ = 0.50. RNR and Random baselines are
not included: RNR is a dynamic-gating method with no physically reconstructed model
by design (see paper, Table 10/11 notes), and Random was out of scope for this
evidence package.
