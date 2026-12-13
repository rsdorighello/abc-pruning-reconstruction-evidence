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

Note on layer naming: the masked ("full") checkpoint wraps each prunable
convolution in a masking module, so its conv weights are saved as
"<layer>.conv.weight"/"<layer>.conv.bias"; the physically reconstructed
("pruned") checkpoint saves the same layer as a plain nn.Conv2d, i.e.
"<layer>.weight"/"<layer>.bias". Keys are matched after stripping that
wrapper suffix, so these are correctly paired instead of silently skipped.

Usage:
    python scripts/verify_reconstruction.py examples/vgg16_cifar10_abc_seed42_pr0.50
"""
import argparse
import json
import re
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


_CONV_WRAPPER_RE = re.compile(r"\.conv\.(weight|bias)$")


def normalize_key(key):
    """Strip the masking wrapper's '.conv' submodule, if present, so a key
    such as 'features.0.conv.weight' (masked checkpoint) matches
    'features.0.weight' (physically reconstructed checkpoint)."""
    return _CONV_WRAPPER_RE.sub(r".\1", key)


def match_keys(sd_full, sd_pruned):
    """Pair up keys between the two state dicts: first by exact name, then
    by normalized name (see normalize_key). Returns:
      pairs         - list of (full_key, pruned_key) pairs
      only_full     - keys with no match on the pruned side
      only_pruned   - keys with no match on the full side
    """
    norm_full = {}
    for k in sd_full:
        norm_full.setdefault(normalize_key(k), []).append(k)
    norm_pruned = {}
    for k in sd_pruned:
        norm_pruned.setdefault(normalize_key(k), []).append(k)

    pairs = []
    only_full, only_pruned = [], []
    for nk, full_ks in norm_full.items():
        pruned_ks = norm_pruned.get(nk)
        if pruned_ks is None:
            only_full.extend(full_ks)
            continue
        for fk, pk in zip(full_ks, pruned_ks):
            pairs.append((fk, pk))
    for nk, pruned_ks in norm_pruned.items():
        if nk not in norm_full:
            only_pruned.extend(pruned_ks)
    return pairs, only_full, only_pruned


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

    pairs, only_full, only_pruned = match_keys(sd_full, sd_pruned)
    changed = []
    for fk, pk in pairs:
        s_full = tuple(sd_full[fk].shape)
        s_pruned = tuple(sd_pruned[pk].shape)
        if s_full != s_pruned:
            changed.append((fk, pk, s_full, s_pruned))

    print(f"Tensors compared     : {len(pairs)}  (full checkpoint has {len(sd_full)} tensors, pruned has {len(sd_pruned)})")
    print(f"Tensors with reduced shape (physical pruning observed): {len(changed)}")
    if only_full or only_pruned:
        print(f"Tensors with NO match on the other side (unpaired): "
              f"{len(only_full)} full-only, {len(only_pruned)} pruned-only")
    print()
    if changed:
        print(f"{'Layer (full)':40s} {'Layer (pruned)':30s} {'full shape':20s} {'pruned shape':20s}")
        for fk, pk, s_full, s_pruned in changed:
            label_pk = pk if pk != fk else ""
            print(f"{fk:40s} {label_pk:30s} {str(s_full):20s} {str(s_pruned):20s}")
    else:
        print("No shape changes found — this checkpoint pair does not show physical "
              "structural pruning (expected for the 'No Pruning' baseline).")
    if only_full:
        print()
        print(f"WARNING: {len(only_full)} tensor(s) present only in the full (masked) "
              f"checkpoint, with no counterpart found in the pruned checkpoint "
              f"(even after stripping the '.conv' wrapper):")
        for k in only_full:
            print(f"  - {k}  shape={tuple(sd_full[k].shape)}")
    if only_pruned:
        print()
        print(f"WARNING: {len(only_pruned)} tensor(s) present only in the pruned checkpoint, "
              f"with no counterpart found in the full checkpoint:")
        for k in only_pruned:
            print(f"  - {k}  shape={tuple(sd_pruned[k].shape)}")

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
