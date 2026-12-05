# ABC-P Pruning — Reconstruction Evidence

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
runs behind the paper's Tables 10–11, the mean absolute difference between the two is
**0.003 percentage points** (median 0, max 0.08 p.p.) — i.e., the physically reconstructed model is functionally equivalent to
the masked model it was derived from.

The checkpoints themselves (binary, 100–350MB each) are **not stored in git** — they
are attached to the [`v1.0-evidence` release](../../releases/tag/v1.0-evidence) of this
repository. Only `manifest.json` and code are versioned here.

## Examples (ABC-P, ρ = 0.50)

Each row below is a single example run — one seed per architecture/dataset, picked
from the runs behind the paper's Tables 10–11 (the seed itself is not the point;
it is one concrete, inspectable instance of the pruning pipeline's output). The
exact seed used is recorded in that example's `manifest.json`.

| Example | Architecture | Dataset | ρ | test_acc (masked) | test_acc_pruned (physical) | Size masked (`model_full.pth`) | Size pruned (`model_pruned.pth`) |
|---|---|---|---|---|---|---|---|
| [`vgg16_cifar10_abc_seed42_pr0.50`](examples/vgg16_cifar10_abc_seed42_pr0.50) | VGG16 | CIFAR-10 | 0.50 | 88.07% | 88.07% | 110.3 MB | 38.3 MB |
| [`deit_small_cifar10_abc_seed42_pr0.50`](examples/deit_small_cifar10_abc_seed42_pr0.50) | DeiT-Small | CIFAR-10 | 0.50 | 88.80% | 88.80% | 86.8 MB | 72.6 MB |
| [`vgg16_food101_abc_seed13_pr0.50`](examples/vgg16_food101_abc_seed13_pr0.50) | VGG16 | Food-101 | 0.50 | 71.24% | 71.23% | 162.0 MB | 58.8 MB |
| [`vit_base_food101_abc_seed42_pr0.50`](examples/vit_base_food101_abc_seed42_pr0.50) | ViT-Base | Food-101 | 0.50 | 87.79% | 87.79% | 343.6 MB | 287.0 MB |

None of the runs above is collapsed or anomalous: each was checked individually
before being published here (a single-seed accuracy is not directly compared to
Tables 10/11, since those report a mean over 3 seeds — but every value above is a
plausible, non-degenerate result for its architecture/dataset/ρ).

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
