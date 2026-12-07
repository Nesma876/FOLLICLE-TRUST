"""Cycle 10B metrics in voxel coordinates. This module has no data entry point."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi

from .benchmark import NEIGHBORS, edges, label, paired, summarize


def audit(labels):
    if labels.ndim != 3 or labels.size == 0 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("Expected a nonempty 3-D grid of nonnegative integer labels")
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    by_label = {}
    for value, count in zip(ids, counts):
        coords = np.where(labels == value)
        region = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in coords)
        support = labels[region] == value
        by_label[int(value)] = {
            "voxels": int(count),
            "components": [int(label(support, c).max()) for c in NEIGHBORS],
            "boundary": any(s.start == 0 or s.stop == n for s, n in zip(region, labels.shape)),
        }
    contacts = {1: {}, 2: {}, 3: {}}
    for delta in product((-1, 0, 1), repeat=3):
        if next((v for v in delta if v), 0) != 1:
            continue
        a = labels[tuple(slice(max(0, -d), n - max(0, d)) for n, d in zip(labels.shape, delta))]
        b = labels[tuple(slice(max(0, d), n - max(0, -d)) for n, d in zip(labels.shape, delta))]
        hit = (a > 0) & (b > 0) & (a != b)
        pair_values = np.sort(np.column_stack((a[hit], b[hit])), axis=1)
        pairs, totals = np.unique(pair_values, axis=0, return_counts=True)
        bucket = contacts[sum(map(abs, delta))]
        for (i, j), total in zip(pairs, totals):
            key = (int(i), int(j))
            bucket[key] = bucket.get(key, 0) + int(total)
    return dict(by_label=by_label, contiguous=np.array_equal(ids, np.arange(1, len(ids) + 1)),
                disconnected=[sum(v["components"][i] > 1 for v in by_label.values()) for i in range(3)],
                labels_at_boundary=sum(v["boundary"] for v in by_label.values()),
                contacts=contacts, anatomy_status="requires provenance review")


def correspondence(original, rebuilt):
    links, sizes = edges(original, rebuilt)
    original_links, rebuilt_links = {}, {}
    for (i, j), size in zip(links, sizes):
        i, j = int(i), int(j)
        original_links.setdefault(i, {})[j] = int(size)
        rebuilt_links.setdefault(j, set()).add(i)
    groups = []
    remaining = set(original_links)
    while remaining:
        left, right = set(), set()
        frontier = {min(remaining)}
        while frontier:
            left.update(frontier)
            right.update(j for i in frontier for j in original_links[i])
            frontier = {i for j in right for i in rebuilt_links[j]} - left
        remaining.difference_update(left)
        groups.append((sorted(left), sorted(right)))
    return dict(overlap=original_links, groups=groups,
                one_to_one=sum(len(a) == len(b) == 1 for a, b in groups),
                complex_groups=sum(len(a) > 1 and len(b) > 1 for a, b in groups),
                mergers=sum(len(v) > 1 for v in rebuilt_links.values()),
                fragments=sum(len(v) > 1 for v in original_links.values()),
                exact_supports=sum(len(a) == len(b) == 1 for a, b in groups))


def native(labels):
    detail = audit(labels)
    mask = labels > 0
    counts, results = [], {}
    for c in NEIGHBORS:
        rebuilt = label(mask, c)
        if not np.array_equal(rebuilt > 0, mask):
            raise RuntimeError("Foreground changed")
        counts.append(int(rebuilt.max()))
        results[c] = dict(component_sizes=np.bincount(rebuilt.ravel())[1:].tolist(),
                          **correspondence(labels, rebuilt))
    n6, n18, n26 = counts
    if not n6 >= n18 >= n26:
        raise RuntimeError("Connectivity invariant violated")
    return dict(original_positive_labels=len(detail["by_label"]), counts=tuple(counts),
                contrasts=(n6 - n26, n6 - n18, n18 - n26),
                relative=(n6 - n26) / max(n6, 1), foreground=int(mask.sum()),
                audit=detail, by_connectivity=results)


def compare(first, second):
    a, b = first["counts"], second["counts"]
    signed = [x - y for x, y in zip(a, b, strict=True)]
    result = paired(a, b)
    return dict(**result, original_label_gap=abs(first["original_positive_labels"] - second["original_positive_labels"]),
                signed_reader_gaps=signed, absolute_interaction=abs(result["interaction"]),
                gap_magnitude_changes=len(set(map(abs, signed))) > 1,
                direction_reversal=min(signed) < 0 < max(signed))


def describe(values):
    return summarize(values, [""] * len(values), {})
