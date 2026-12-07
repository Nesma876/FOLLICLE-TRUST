"""Native, paired and physical endpoints for independently annotated 3-D grids."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .datasets.dicom import reconstruct_instances
from .morphometry import equivalent_diameter_mm
from .perturbations import physical_ball
from .prior_art_baselines import aggregate_instance_descriptors
from .resampling import rt

NEIGHBORS = (6, 18, 26)


def label(mask, connectivity):
    return reconstruct_instances(mask, follicle_label=1, connectivity=NEIGHBORS.index(connectivity) + 1)[0]


def sizes(labels, voxel_volume):
    counts = np.bincount(labels.ravel())[1:]
    volumes = counts * voxel_volume
    return volumes, np.array([equivalent_diameter_mm(v) for v in volumes])


def edges(reference, reconstructed):
    both = (reference > 0) & (reconstructed > 0)
    return np.unique(np.column_stack((reference[both], reconstructed[both])), axis=0, return_counts=True)


def benchmark(mask, spacing, thresholds):
    voxel_volume = float(np.prod(spacing))
    native = {c: label(mask, c) for c in NEIGHBORS}
    foreground = np.count_nonzero(mask)
    if any(np.count_nonzero(part) != foreground for part in native.values()):
        raise RuntimeError("Connectivity modified the foreground")
    native_counts = tuple(int(part.max()) for part in native.values())
    if native_counts != tuple(sorted(native_counts, reverse=True)):
        raise RuntimeError("Connectivity nesting violated")
    native_sizes = {c: sizes(part, voxel_volume) for c, part in native.items()}
    six_diameters = native_sizes[6][1]
    rows, objects, links = [], [], []
    for threshold in thresholds:
        objects.extend(
            dict(connectivity=c, component=i, volume_mm3=v, diameter_mm=d)
            for c, (volumes, diameters) in native_sizes.items()
            for i, (v, d) in enumerate(zip(volumes, diameters), 1)
            if threshold == 0
        )
        common = np.r_[False, six_diameters >= threshold][native[6]]
        common_parts = native if threshold == 0 else {c: label(common, c) for c in NEIGHBORS}
        for finer, coarser in ((6, 18), (18, 26), (6, 26)):
            pairs, overlap = edges(common_parts[finer], common_parts[coarser])
            finer_d = sizes(common_parts[finer], voxel_volume)[1]
            coarser_d = sizes(common_parts[coarser], voxel_volume)[1]
            links.extend(
                dict(threshold_mm=threshold, finer=finer, coarser=coarser,
                     source=int(i), target=int(j), overlap_voxels=int(n),
                     source_diameter_mm=finer_d[i - 1], target_diameter_mm=coarser_d[j - 1],
                     category_crossing=int(np.searchsorted([2, 5, 10], coarser_d[j - 1], side="right")
                                           > np.searchsorted([2, 5, 10], finer_d[i - 1], side="right")))
                for (i, j), n in zip(pairs, overlap)
            )
        for protocol in ("independent", "common_6"):
            counts, values = {}, {}
            for c in NEIGHBORS:
                volumes, diameters = native_sizes[c] if protocol == "independent" else sizes(common_parts[c], voxel_volume)
                keep = diameters >= threshold if protocol == "independent" else np.ones(len(diameters), bool)
                counts[c] = int(keep.sum())
                below = int((native_sizes[c][1] < threshold).sum())
                values.update({f"n{c}": counts[c], f"v{c}_mm3": float(volumes[keep].sum()),
                               f"below{c}": below, f"below_fraction{c}": below / native_counts[NEIGHBORS.index(c)]
                               if native_counts[NEIGHBORS.index(c)] else None})
            delta = counts[6] - counts[26]
            rows.append(dict(protocol=protocol, threshold_mm=threshold, delta_6_26=delta,
                             abs_delta_6_26=abs(delta), relative_delta_6_26=delta / max(counts[6], 1), **values))
    return native_counts, rows, objects, links


def paired(first, second):
    differences = [abs(a - b) for a, b in zip(first, second, strict=True)]
    range1, range2 = max(first) - min(first), max(second) - min(second)
    total_gap = sum(differences)
    contrast = 3 * (range1 + range2) - 2 * total_gap
    return dict(mean_c=(range1 + range2) / 2, mean_r=total_gap / 3, difference=contrast / 6,
                absolute_difference=abs(contrast) / 6, ratio=3 * (range1 + range2) / (2 * total_gap)
                if total_gap else None, zero_denominator=total_gap == 0,
                comparison="greater" if contrast > 0 else "lower" if contrast < 0 else "equal",
                range_r1=range1, range_r2=range2,
                interaction=(first[0] - first[2]) - (second[0] - second[2]),
                **{f"r{c}": d for c, d in zip(NEIGHBORS, differences)})


def instance_metrics(reference, rebuilt, spacing, gates):
    ref_ids, ref_sizes = np.unique(reference[reference > 0], return_counts=True)
    pred_ids, pred_sizes = np.unique(rebuilt[rebuilt > 0], return_counts=True)
    pairs, overlap = edges(reference, rebuilt)
    graph = np.zeros((len(ref_ids), len(pred_ids)), dtype=np.int64)
    graph[np.searchsorted(ref_ids, pairs[:, 0]), np.searchsorted(pred_ids, pairs[:, 1])] = overlap
    iou = graph / (ref_sizes[:, None] + pred_sizes - graph)
    voxel_volume = float(np.prod(spacing))
    for gate in gates:
        allowed = iou >= gate
        left, right = linear_sum_assignment(np.where(allowed, iou + min(iou.shape) + 1, 0), maximize=True)
        valid = allowed[left, right]
        left, right = left[valid], right[valid]
        matches = len(left)
        diff = len(pred_ids) - len(ref_ids)
        yield dict(iou_threshold=gate, n_reference=len(ref_ids), n_reconstructed=len(pred_ids),
                   count_error=diff, absolute_count_error=abs(diff),
                   relative_count_error=diff / len(ref_ids) if len(ref_ids) else None,
                   precision=matches / len(pred_ids) if len(pred_ids) else None,
                   recall=matches / len(ref_ids) if len(ref_ids) else None,
                   f1=2 * matches / (len(ref_ids) + len(pred_ids)) if len(ref_ids) + len(pred_ids) else None,
                   splits=int(((graph > 0).sum(axis=1) > 1).sum()),
                   merges=int(((graph > 0).sum(axis=0) > 1).sum()),
                   missed=len(ref_ids) - matches, spurious=len(pred_ids) - matches,
                   matches=[dict(reference=int(ref_ids[i]), reconstruction=int(pred_ids[j]),
                                 volume_error_mm3=(int(pred_sizes[j]) - int(ref_sizes[i])) * voxel_volume,
                                 diameter_error_mm=equivalent_diameter_mm(pred_sizes[j] * voxel_volume)
                                 - equivalent_diameter_mm(ref_sizes[i] * voxel_volume), iou=iou[i, j])
                            for i, j in zip(left, right)])


def robustness(mask, spacing, config):
    base = label(mask, 6)
    voxel_volume = float(np.prod(spacing))
    base_count = int(base.max())
    foreground = int(mask.sum())

    def measure(changed, **settings):
        reconstructed = label(changed, 6)
        volumes, diameters = sizes(reconstructed, voxel_volume)
        pairs, _ = edges(base, reconstructed)
        count = len(volumes)
        return dict(**settings, count=count, count_change=count - base_count,
                    volume_mm3=float(changed.sum() * voxel_volume),
                    volume_change_mm3=(int(changed.sum()) - foreground) * voxel_volume,
                    changed_voxels=int(np.count_nonzero(changed != mask)),
                    median_diameter_mm=float(np.median(diameters)) if count else None,
                    merges=int((np.unique(pairs[:, 1], return_counts=True)[1] > 1).sum()),
                    splits=int((np.unique(pairs[:, 0], return_counts=True)[1] > 1).sum()))

    for factor in config["factor"]:
        intermediate = np.rint(np.array(mask.shape) / factor).astype(int)
        if min(intermediate) < 1:
            continue
        realized = [s * (n - 1) / (m - 1) if m > 1 else None for s, n, m in zip(spacing, mask.shape, intermediate)]
        for order, thresholds in ((0, [0.5]), (1, config["linear_thresholds"])):
            restored = rt(mask.astype(float), factor, order)
            for threshold in thresholds:
                yield measure(restored >= threshold, operation="round_trip", factor=factor,
                              interpolation=("nearest", "linear")[order], binarization=threshold,
                              native_spacing_mm=list(spacing), restored_spacing_mm=list(spacing),
                              intermediate_shape=intermediate.tolist(), realized_spacing_mm=realized,
                              nominal_spacing_mm=(np.asarray(spacing) * factor).tolist())
    for radius in config["radius_mm"]:
        footprint = physical_ball(radius, spacing)
        for op in (ndi.binary_erosion, ndi.binary_dilation):
            yield measure(op(mask, structure=footprint), operation=op.__name__, radius_mm=radius,
                          footprint_voxels=int(footprint.sum()))
    box = ndi.find_objects(mask.astype(np.uint8))
    if box:
        for margin in config["crop_margin_mm"]:
            pad = np.ceil(margin / np.asarray(spacing)).astype(int)
            region = tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                           for s, p, n in zip(box[0], pad, mask.shape))
            cropped = np.zeros_like(mask)
            cropped[region] = mask[region]
            yield measure(cropped, operation="crop", margin_mm=margin,
                          crop_shape=[int(s.stop - s.start) for s in region])


def common_grid(mask, spacing, nominal=0.2):
    extent = np.asarray(mask.shape) * np.asarray(spacing)
    shape = np.maximum(1, np.rint(extent / nominal)).astype(int)
    effective = extent / shape
    result = ndi.zoom(mask, shape / np.asarray(mask.shape), order=0, mode="nearest", grid_mode=True)
    if result.shape != tuple(shape):
        raise RuntimeError("Unexpected common-grid dimensions")
    counts = [int(label(result, c).max()) for c in NEIGHBORS]
    return dict(n6=counts[0], n18=counts[1], n26=counts[2],
                shape=shape.tolist(), nominal_spacing_mm=nominal, effective_spacing_mm=effective.tolist(),
                voxel_cell_extent_mm=extent.tolist(), foreground_mm3=float(result.sum() * effective.prod()))


def summarize(values, groups, config):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0}
    if not np.all(np.isfinite(values)) or len(groups) != len(values):
        raise ValueError("Endpoint values and grouping must align")
    by_participant = all(groups)
    unique = sorted(set(groups)) if by_participant else []
    units = [values[np.array(groups) == p] for p in unique] if by_participant else [values[i:i + 1] for i in range(len(values))]
    n = len(values)
    q25, median, q75 = np.quantile(values, [.25, .5, .75])
    output = dict(n=n, participants=len(unique) if unique else None, mean=float(values.mean()),
                  sd=float(values.std(ddof=1)) if n > 1 else None, q25=q25, median=median, q75=q75,
                  q90=float(np.quantile(values, .9)), maximum=float(values.max()))
    if len(units) > 1:
        omitted = [(values.sum() - unit.sum()) / (n - len(unit)) for unit in units]
        output.update(leave_one_min=min(omitted), leave_one_max=max(omitted),
                      leave_one_unit="participant" if by_participant else "volume")
    if len(unique) > 1:
        rng = np.random.default_rng(config["seed"])
        indices = rng.integers(len(units), size=(config["bootstrap"], len(units)))
        sums = np.asarray([u.sum() for u in units])
        counts = np.asarray([len(u) for u in units])
        output["cluster_ci95"] = np.quantile(sums[indices].sum(1) / counts[indices].sum(1), [.025, .975]).tolist()
    return output
