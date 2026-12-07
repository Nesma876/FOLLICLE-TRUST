"""Native-grid contact graphs and independent voxel-graph reference."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

OFFSETS = [d for d in product((-1, 0, 1), repeat=3) if next((v for v in d if v), 0) > 0]


def adjacency(a, offset):
    left = tuple(slice(max(0, -d), n - max(0, d)) for n, d in zip(a.shape, offset))
    right = tuple(slice(max(0, d), n - max(0, -d)) for n, d in zip(a.shape, offset))
    return a[left], a[right]


def graph(n, pairs):
    rows, cols = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    return connected_components(coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                                          shape=(n, n)).tocsr(), directed=False)


def voxel_graph_counts(mask):
    """Independent reference: explicit voxel adjacency and sparse graph traversal."""
    vertices = np.zeros(mask.shape, dtype=np.int32)
    count = int(mask.sum())
    vertices[mask] = np.arange(1, count + 1)
    pairs = []
    results = []
    for order in (1, 2, 3):
        for offset in OFFSETS:
            if sum(map(abs, offset)) == order:
                a, b = adjacency(vertices, offset)
                keep = (a > 0) & (b > 0)
                pairs.append(np.column_stack((a[keep] - 1, b[keep] - 1)))
        results.append(graph(count, np.concatenate(pairs))[0])
    return results


def exact_partition(reference, predicted):
    if not np.array_equal(reference > 0, predicted > 0):
        return False
    occupied = predicted > 0
    pairs = np.unique(np.column_stack((reference[occupied], predicted[occupied])), axis=0)
    if len(pairs) != len(np.unique(pairs[:, 0])) or len(pairs) != len(np.unique(pairs[:, 1])):
        return False
    lookup = np.zeros(int(predicted.max()) + 1, dtype=reference.dtype)
    lookup[pairs[:, 1]] = pairs[:, 0]
    return np.array_equal(reference, lookup[predicted])


def nearest_components(parts, objects):
    if len(objects) < 2:
        return None
    boundary = (parts > 0) & ~ndi.binary_erosion(parts > 0)
    coords = np.argwhere(boundary)
    ids = parts[boundary]
    order = np.argsort(ids, kind="stable")
    groups = np.split(coords[order], np.cumsum(np.bincount(ids)[1:])[:-1])
    starts = np.array([[s.start for s in obj] for obj in objects])
    ends = np.array([[s.stop - 1 for s in obj] for obj in objects])
    i, j = np.triu_indices(len(groups), k=1)
    gap = np.maximum(0, np.maximum(starts[i] - ends[j], starts[j] - ends[i]))
    lower = np.linalg.norm(gap, axis=1)
    trees = {}
    best = float("inf")
    for pos in np.argsort(lower):
        if lower[pos] >= best:
            break
        a, b = i[pos], j[pos]
        if len(groups[a]) > len(groups[b]):
            a, b = b, a
        if b not in trees:
            trees[b] = cKDTree(groups[b])
        best = min(best, float(trees[b].query(groups[a])[0].min()))
    return best



def measure(mask, label, reference=None, independent=False):
    shape = mask.shape
    domain_size = mask.size
    spans = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    start = [int(x[0]) if len(x) else 0 for x in spans]
    stop = [int(x[-1]) + 1 if len(x) else 1 for x in spans]
    crop = tuple(slice(a, b) for a, b in zip(start, stop))
    mask = mask[crop]
    if reference is not None:
        reference = reference[crop]
    six = label(mask, 6)
    count = int(six.max())
    objects = ndi.find_objects(six)
    sizes = np.bincount(six.ravel(), minlength=count + 1)[1:]
    parts = {6: six}
    for c in (18, 26):
        parts[c] = label(mask, c)
    counts = [int(parts[c].max()) for c in (6, 18, 26)]
    for p in parts.values():
        if not np.array_equal(p > 0, mask):
            raise ValueError("Foreground differs")
    if independent and voxel_graph_counts(mask) != counts:
        raise ValueError("Independent connectivity disagreement")
    edges = {2: set(), 3: set()}
    raw = {2: 0, 3: 0}
    for offset in OFFSETS:
        degree = sum(map(abs, offset))
        if degree == 1:
            continue
        a, b = adjacency(six, offset)
        active = (a > 0) & (b > 0) & (a != b)
        raw[degree] += int(active.sum())
        if active.any():
            pairs = np.unique(np.sort(np.column_stack((a[active] - 1, b[active] - 1)), axis=1), axis=0)
            edges[degree].update(map(tuple, pairs.tolist()))
    graphs = {}
    for c, links in ((18, edges[2]), (26, edges[2] | edges[3])):
        n, groups = graph(count, sorted(links))
        group_sizes = np.bincount(groups, minlength=n)
        merges = int(np.sum(group_sizes - 1))
        if n != counts[(18, 26).index(c) + 1] or merges != count - n:
            raise ValueError("Component contact graph invariant failed")
        graphs[c] = dict(count=n, merges=merges, groups=group_sizes.tolist(),
                         largest=int(group_sizes.max(initial=0)))
    incident = {v for pair in edges[2] | edges[3] for v in pair}
    incident_sizes = sizes[sorted(incident)]
    touching = sum(any(sl.start + a == 0 or sl.stop + a == n for sl, a, n in zip(obj, start, shape)) for obj in objects)
    foreground = int(mask.sum())
    return dict(counts=counts, foreground=foreground, fraction=foreground / domain_size,
                sizes=sizes.tolist(), incident_sizes=incident_sizes.tolist(), incident=len(incident),
                boundary_components=touching, nearest_voxel=(float(np.sqrt(2)) if edges[2] else float(np.sqrt(3)) if edges[3] else nearest_components(six, objects)),
                edge_pairs=len(edges[2]), corner_pairs=len(edges[3]), corner_only_pairs=len(edges[3]-edges[2]),
                edge_voxel_pairs=raw[2], corner_voxel_pairs=raw[3], graphs=graphs,
                exact=[exact_partition(reference, p) for p in parts.values()] if reference is not None else None)
