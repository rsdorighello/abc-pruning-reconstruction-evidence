# ABC-P Pruning — Reconstruction Evidence

This repository provides, for one seed of each architecture/dataset combination evaluated
with **ABC-P**, the pair of checkpoints saved by the training pipeline (two pruning ratios
are included for VGG16 and ViT-Base, and three for DeiT-Small — including ρ = 0.90, the
most aggressive ratio reported in the paper — to show reconstruction holds across ratios
too, even under heavy pruning). Following the
paper (Tables 10–11), the pruning unit differs by architecture: for **VGG16** (CNN) only
convolutional **kernels** are pruned; for **DeiT-Small** and **ViT-Base** (Transformers),
both **attention heads and FFN/MLP units** are pruned (`prune_mlp: true` in `manifest.json`).
Each checkpoint pair below is:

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

## Examples

Each row below is a single example run, picked from the runs behind the paper's
Tables 10–11 (the seed itself is not the point; it is one concrete, inspectable
instance of the pruning pipeline's output). The exact seed used is recorded in
that example's `manifest.json`. **VGG16** (both datasets) is included at **two
pruning ratios, ρ = 0.35 and ρ = 0.50**, to show reconstruction holds across
ratios, not just at one operating point. **DeiT-Small** is included at **ρ = 0.35
and ρ = 0.50**: the original ρ = 0.50 run never retained a complete checkpoint
pair, so this row comes from a later rerun with the same seed and configuration
(see that example's `manifest.json`, `run_name` timestamped 2026-12-08). It is also
included at **ρ = 0.90**: at this ratio the paper's own table (ρ = 0.90, ABC-P row)
already shows a large accuracy drop (74.32% ± 3.17%, vs. 89.28% at ρ = 0.50), so this
example demonstrates that reconstruction remains exact even when the pruning itself is
aggressive enough to remove whole encoder blocks. **ViT-Base** is included at **ρ = 0.50 and
ρ = 0.70** (it has no ρ = 0.35 row because the paper itself does not report that
ratio for ViT-Base — Table 11 only covers ρ = 0.50 and 0.70).

| Example | Architecture | Dataset | Pruned units | ρ | FLOPs reduction | test_acc (masked) | test_acc_pruned (physical) | Size masked (`model_full.pth`) | Size pruned (`model_pruned.pth`) |
|---|---|---|---|---|---|---|---|---|---|
| [`vgg16_cifar10_abc_seed42_pr0.50`](examples/vgg16_cifar10_abc_seed42_pr0.50) | VGG16 | CIFAR-10 | kernels | 0.50 | 73.40% | 88.07% | 88.07% | 110.3 MB | 38.3 MB |
| [`vgg16_cifar10_abc_seed42_pr0.35`](examples/vgg16_cifar10_abc_seed42_pr0.35) | VGG16 | CIFAR-10 | kernels | 0.35 | 56.40% | 92.92% | 92.92% | 110.3 MB | 55.6 MB |
| [`deit_small_cifar10_abc_seed42_pr0.35`](examples/deit_small_cifar10_abc_seed42_pr0.35) | DeiT-Small | CIFAR-10 | attention heads + FFN | 0.35 | 34.38% | 85.28% | 85.28% | 86.8 MB | 57.1 MB |
| [`deit_small_cifar10_abc_seed42_pr0.50`](examples/deit_small_cifar10_abc_seed42_pr0.50) | DeiT-Small | CIFAR-10 | attention heads + FFN | 0.50 | 49.27% | 88.88% | 88.88% | 86.8 MB | 44.2 MB |
| [`deit_small_cifar10_abc_seed42_pr0.90`](examples/deit_small_cifar10_abc_seed42_pr0.90) | DeiT-Small | CIFAR-10 | attention heads + FFN | 0.90 | 92.63% | 75.84% | 75.84% | 86.8 MB | 6.4 MB |
| [`vgg16_food101_abc_seed13_pr0.50`](examples/vgg16_food101_abc_seed13_pr0.50) | VGG16 | Food-101 | kernels | 0.50 | 69.50% | 71.24% | 71.23% | 162.0 MB | 58.8 MB |
| [`vgg16_food101_abc_seed42_pr0.35`](examples/vgg16_food101_abc_seed42_pr0.35) | VGG16 | Food-101 | kernels | 0.35 | 50.40% | 79.60% | 79.60% | 162.0 MB | 84.4 MB |
| [`vit_base_food101_abc_seed42_pr0.50`](examples/vit_base_food101_abc_seed42_pr0.50) | ViT-Base | Food-101 | attention heads + FFN | 0.50 | 49.62% | 87.67% | 87.67% | 343.6 MB | 173.6 MB |
| [`vit_base_food101_abc_seed7_pr0.70`](examples/vit_base_food101_abc_seed7_pr0.70) | ViT-Base | Food-101 | attention heads + FFN | 0.70 | 69.26% | 85.05% | 85.05% | 343.6 MB | 106.3 MB |

The `FLOPs reduction` column is read directly from `manifest.json`'s
`flops_reduction_pct` and matches the corresponding Table 10/11 cell closely
(VGG16 rows are within ~1 std of the paper's 3-seed average at both ρ; the five
Transformer rows, which prune attention heads **and** FFN, land within 0.3 p.p.
of the paper's 34.38%/49.27%/92.48%/49.62%/69.26% FLOPs figures for DeiT-Small
ρ = 0.35/0.50/0.90 and ViT-Base ρ = 0.50/0.70 — this is also direct evidence that
FFN pruning is actually contributing to the reported reduction, not just the
attention heads. Test accuracy is likewise consistent with the paper: the
DeiT-Small ρ = 0.50 row's 88.88% sits within 0.4 p.p. of the paper's 89.28% ± 0.55
(3-seed mean ± std, the other two seeds at 89.42%/89.75%); the DeiT-Small ρ = 0.90
row's 75.84% is itself one of the three seeds behind the paper's 74.32% ± 3.17%
mean at that ratio (the other two seeds are 76.44%/70.67%); and the ViT-Base
ρ = 0.70 row's 85.05% falls within the paper's 85.30% ± 0.57. None of the runs
above is collapsed or anomalous — even the ρ = 0.90 DeiT-Small example, despite
its large accuracy drop relative to lower ratios, reconstructs exactly
(`test_acc` == `test_acc_pruned`), confirming the drop is a pruning-severity
effect, not a reconstruction artifact.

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
review), one seed per architecture/dataset. RNR and Random baselines are not
included: RNR is a dynamic-gating method with no physically reconstructed model by
design (see paper, Table 10/11 notes), and Random was out of scope for this
evidence package.
