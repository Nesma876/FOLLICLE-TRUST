"""Interpretable multi-scale stability profiles and transparent PSSI."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from .perturbations import dilate_instances, erode_instances


def binary_dice(a, b):
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    denom = int(a.sum() + b.sum())
    return 1.0 if denom == 0 else 2.0 * int(np.logical_and(a, b).sum()) / denom


def match_iou(reference, candidate):
    rids, cids = np.unique(reference), np.unique(candidate)
    rids, cids = rids[rids > 0], cids[cids > 0]
    if not len(rids) or not len(cids): return []
    iou = np.zeros((len(rids), len(cids)))
    rmap = {int(v): i for i, v in enumerate(rids)}; cmap = {int(v): i for i, v in enumerate(cids)}
    rsizes = np.bincount(np.asarray(reference).ravel())
    csizes = np.bincount(np.asarray(candidate).ravel())
    both = (reference > 0) & (candidate > 0)
    if both.any():
        pairs, intersections = np.unique(np.stack((reference[both], candidate[both]), axis=1), axis=0, return_counts=True)
        for (rid, cid), intersection in zip(pairs, intersections):
            i, j = rmap[int(rid)], cmap[int(cid)]
            iou[i, j] = intersection / (rsizes[int(rid)] + csizes[int(cid)] - intersection)
    rr, cc = linear_sum_assignment(-iou)
    return [(int(rids[i]), int(cids[j]), float(iou[i, j])) for i, j in zip(rr, cc) if iou[i, j] > 0]


def compute_stability_profile(labels, spacing_mm, amplitudes_mm=(0.25, 0.5, 1.0)):
    labels = np.asarray(labels)
    voxel_volume = float(np.prod(spacing_mm))
    base_counts = np.bincount(labels.ravel())[1:]
    base_by_id = {i + 1: count * voxel_volume for i, count in enumerate(base_counts) if count}
    n0 = len(base_by_id)
    if n0 == 0:
        return {k: 1.0 for k in ("R_count", "R_size", "R_merge", "R_split", "R_boundary", "PSSI")}
    count_losses, size_losses, merge_losses, split_losses, boundary_losses = [], [], [], [], []
    for amp in amplitudes_mm:
        eroded = erode_instances(labels, amp, spacing_mm)
        dilated = dilate_instances(labels, amp, spacing_mm)
        ne, nd = len(np.unique(eroded)) - 1, len(np.unique(dilated)) - 1
        count_losses.append((abs(ne - n0) + abs(nd - n0)) / (2 * max(n0, 1)))
        merge_losses.append(max(0, n0 - nd) / n0)
        split_losses.append(max(0, ne - n0) / n0)
        changes = []
        eroded_counts = np.bincount(eroded.ravel())[1:]
        eroded_m = {i + 1: count * voxel_volume for i, count in enumerate(eroded_counts) if count}
        for rid, cid, _ in match_iou(labels, eroded):
            changes.append(abs(eroded_m[cid] - base_by_id[rid]) / base_by_id[rid])
        size_losses.append(np.mean(changes) if changes else 1.0)
        boundary_losses.append(1.0 - 0.5 * (binary_dice(labels, eroded) + binary_dice(labels, dilated)))
    vulnerability = lambda xs: float(np.clip(np.mean(xs), 0, 1))
    risk = {
        "R_count": vulnerability(count_losses), "R_size": vulnerability(size_losses),
        "R_merge": vulnerability(merge_losses), "R_split": vulnerability(split_losses),
        "R_boundary": vulnerability(boundary_losses),
    }
    # PSSI is stability (1 best); fixed equal weights avoid dataset fitting.
    risk["PSSI"] = float(1.0 - np.mean(list(risk.values())))
    return risk
