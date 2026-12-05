#!/usr/bin/env python3
"""
Verify that a physically-reconstructed pruned checkpoint matches its manifest.

For a given example directory (containing manifest.json, model_full.pth and
model_pruned.pth), this script:
  1. Prints the accuracy and FLOPs/params reduction recorded in manifest.json.
  2. Loads both checkpoints (state_dict or whole-module) on CPU.
  3. Compares parameter tensor shapes layer by layer, reporting which layers
     were physically reduced and by how much.
  4. Cross-checks the resulting parameter-count reduction against
     manifest.json's params_reduction_pct.

Usage:
    python scripts/verify_reconstruction.py examples/vgg16_cifar10_abc_seed42_pr0.50
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def load_state_dict(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        # looks like a raw state_dict already (dict of tensors)
        if all(hasattr(v, "shape") for v in obj.values()):
            return obj
        raise ValueError(f"Unrecognized checkpoint dict structure in {path}: keys={list(obj.keys())[:10]}")
    if hasattr(obj, "state_dict"):
        return obj.state_dict()
    raise ValueError(f"Unrecognized checkpoint type in {path}: {type(obj)}")


def count_params(sd):
    return sum(v.numel() for v in sd.values() if hasattr(v, "numel"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("example_dir", type=Path,
                     help="Directory with manifest.json, model_full.pth, model_pruned.pth")
    args = ap.parse_args()

    d = args.example_dir
    manifest_path = d / "manifest.json"
    full_path = d / "model_full.pth"
    pruned_path = d / "model_pruned.pth"

    for p in (manifest_path, full_path, pruned_path):
        if not p.exists():
            print(f"Missing file: {p}", file=sys.stderr)
            sys.exit(1)

    manifest = json.loads(manifest_path.read_text())

    print("=" * 70)
    print(f"Example: {d.name}")
    print("=" * 70)
    print(f"technique            : {manifest.get('technique') or manifest.get('tecnica')}")
    print(f"seed                 : {manifest.get('seed')}")
    print(f"prune_ratio          : {manifest.get('prune_ratio')}")
    print(f"test_acc (masked)    : {manifest.get('test_acc')}")
    print(f"test_acc_pruned      : {manifest.get('test_acc_pruned')}  (physically reconstructed model)")
    print(f"flops_reduction_pct  : {manifest.get('flops_reduction_pct')}")
    print(f"params_reduction_pct : {manifest.get('params_reduction_pct')} (reported in manifest)")
    print()

    sd_full = load_state_dict(full_path)
    sd_pruned = load_state_dict(pruned_path)

    common_keys = [k for k in sd_full if k in sd_pruned]
    changed = []
    for k in common_keys:
        s_full = tuple(sd_full[k].shape)
        s_pruned = tuple(sd_pruned[k].shape)
        if s_full != s_pruned:
            changed.append((k, s_full, s_pruned))

    print(f"Tensors compared     : {len(common_keys)}")
    print(f"Tensors with reduced shape (physical pruning observed): {len(changed)}")
    print()
    if changed:
        print(f"{'Layer':45s} {'full shape':20s} {'pruned shape':20s}")
        for k, s_full, s_pruned in changed:
            print(f"{k:45s} {str(s_full):20s} {str(s_pruned):20s}")
    else:
        print("No shape changes found — this checkpoint pair does not show physical "
              "structural pruning (expected for the 'No Pruning' baseline).")

    n_full = count_params(sd_full)
    n_pruned = count_params(sd_pruned)
    observed_reduction = 100.0 * (1 - n_pruned / n_full) if n_full else 0.0

    print()
    print(f"Parameters (full)    : {n_full:,}")
    print(f"Parameters (pruned)  : {n_pruned:,}")
    print(f"Observed param reduction : {observed_reduction:.2f}%")
    reported = manifest.get("params_reduction_pct")
    if reported is not None:
        diff = abs(observed_reduction - reported)
        status = "OK (matches manifest)" if diff < 1.0 else "MISMATCH vs manifest"
        print(f"Reported in manifest     : {reported:.2f}%  -> {status} (|diff|={diff:.2f} p.p.)")


if __name__ == "__main__":
    main()
