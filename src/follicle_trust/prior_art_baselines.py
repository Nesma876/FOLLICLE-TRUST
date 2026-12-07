"""CPU baselines reproduced from MitoEM 2.0 difficulty descriptors.

The ``original`` functions follow the published 3x3x3 full-neighbourhood
definitions. Physical variants are explicit FollicleFinder adaptations and must
not be reported as the original MitoEM 2.0 metrics.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy import ndimage as ndi

from .morphometry import equivalent_diameter_mm
from .perturbations import physical_ball


FULL_3D_STRUCTURE = ndi.generate_binary_structure(3, 3)


def _validate(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be a three-dimensional integer array")
    if np.any(labels < 0):
        raise ValueError("labels must be non-negative")
    return labels


def _ids(labels: np.ndarray, instance_ids: Iterable[int] | None) -> list[int]:
    present = set(map(int, np.unique(labels[labels > 0])))
    if instance_ids is None:
        return sorted(present)
    requested = [int(i) for i in instance_ids]
    missing = set(requested) - present
    if missing:
        raise ValueError(f"instance labels not present: {sorted(missing)}")
    return requested


def _object_slice(labels: np.ndarray, iid: int, pad: tuple[int, int, int], objects):
    core = objects[iid - 1] if iid <= len(objects) else None
    if core is None:
        raise ValueError(f"instance label not present: {iid}")
    return tuple(slice(max(0, s.start - p), min(labels.shape[k], s.stop + p))
                 for k, (s, p) in enumerate(zip(core, pad)))


def _compute_dci(labels: np.ndarray, structure: np.ndarray,
                 instance_ids: Iterable[int] | None = None) -> dict[int, int]:
    labels = _validate(labels)
    radii = tuple(int(s // 2) for s in structure.shape)
    objects = ndi.find_objects(labels)
    result: dict[int, int] = {}
    for iid in _ids(labels, instance_ids):
        slc = _object_slice(labels, iid, radii, objects)
        local_labels = labels[slc]
        dilated = ndi.binary_dilation(local_labels == iid, structure=structure)
        contacts = np.unique(local_labels[dilated])
        result[iid] = int(np.count_nonzero((contacts != 0) & (contacts != iid)))
    return result


def _compute_efi(labels: np.ndarray, structure: np.ndarray,
                 instance_ids: Iterable[int] | None = None,
                 fragment_connectivity: int = 3,
                 minimum_fraction: float = 0.05) -> dict[int, int]:
    labels = _validate(labels)
    if not 0 <= minimum_fraction < 1:
        raise ValueError("minimum_fraction must be in [0, 1)")
    component_structure = ndi.generate_binary_structure(3, fragment_connectivity)
    objects = ndi.find_objects(labels)
    result: dict[int, int] = {}
    for iid in _ids(labels, instance_ids):
        slc = _object_slice(labels, iid, (0, 0, 0), objects)
        local_mask = labels[slc] == iid
        volume = int(local_mask.sum())
        eroded = ndi.binary_erosion(local_mask, structure=structure)
        fragments, count = ndi.label(eroded, structure=component_structure)
        sizes = np.bincount(fragments.ravel(), minlength=count + 1)[1:]
        surviving = int(np.count_nonzero(sizes > minimum_fraction * volume))
        # Published EFI measures additional surviving fragments. Complete
        # disappearance therefore has EFI=0 and is not an omission metric.
        result[iid] = max(0, surviving - 1)
    return result


def compute_dci_original(labels: np.ndarray,
                         instance_ids: Iterable[int] | None = None) -> dict[int, int]:
    """Published MitoEM 2.0 DCI: one-voxel 3x3x3 (26-neighbour) dilation."""
    return _compute_dci(labels, FULL_3D_STRUCTURE, instance_ids)


def compute_efi_original(labels: np.ndarray,
                         instance_ids: Iterable[int] | None = None) -> dict[int, int]:
    """Published MitoEM 2.0 EFI with 26-connected fragments and strict 5% filter."""
    return _compute_efi(labels, FULL_3D_STRUCTURE, instance_ids,
                        fragment_connectivity=3, minimum_fraction=0.05)


def compute_dci_physical(labels: np.ndarray, spacing_mm, radius_mm: float,
                         instance_ids: Iterable[int] | None = None) -> dict[int, int]:
    """Physical-space DCI adaptation using an ellipsoidal ball in millimetres."""
    if radius_mm < 0:
        raise ValueError("radius_mm must be non-negative")
    return _compute_dci(labels, physical_ball(radius_mm, spacing_mm), instance_ids)


def compute_efi_physical(labels: np.ndarray, spacing_mm, radius_mm: float,
                         instance_ids: Iterable[int] | None = None) -> dict[int, int]:
    """Physical-space EFI adaptation; fragments retain original 26-connectivity."""
    if radius_mm < 0:
        raise ValueError("radius_mm must be non-negative")
    return _compute_efi(labels, physical_ball(radius_mm, spacing_mm), instance_ids,
                        fragment_connectivity=3, minimum_fraction=0.05)


def aggregate_instance_descriptors(labels: np.ndarray, spacing_mm,
                                   physical_radii_mm=(0.25, 0.5, 1.0)) -> list[dict]:
    """Return per-instance original and physical DCI/EFI descriptors."""
    labels = _validate(labels)
    spacing = tuple(map(float, spacing_mm))
    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError("spacing_mm must contain three positive values")
    ids = _ids(labels, None)
    dci = compute_dci_original(labels, ids)
    efi = compute_efi_original(labels, ids)
    radii = tuple(map(float, physical_radii_mm))
    if any(r < 0 for r in radii):
        raise ValueError("physical radii must be non-negative")
    physical = {r: ({}, {}) for r in radii}
    objects = ndi.find_objects(labels)
    max_radius = max(radii, default=0.0)
    dci_pad = tuple(int(math.ceil(max_radius / s)) for s in spacing)
    for iid in ids:
        # One sampled distance transform supplies every physical DCI radius.
        contact_slice = _object_slice(labels, iid, dci_pad, objects)
        local_labels = labels[contact_slice]
        distance_to_instance = ndi.distance_transform_edt(local_labels != iid, sampling=spacing)
        # One interior distance transform likewise supplies every physical EFI radius.
        core = _object_slice(labels, iid, (0, 0, 0), objects)
        local_mask = np.pad(labels[core] == iid, 1)
        interior_distance = ndi.distance_transform_edt(local_mask, sampling=spacing)
        volume = int(local_mask.sum())
        for radius in radii:
            contacts = np.unique(local_labels[distance_to_instance <= radius + 1e-12])
            physical[radius][0][iid] = int(np.count_nonzero((contacts != 0) & (contacts != iid)))
            eroded = interior_distance > radius + 1e-12
            fragments, count = ndi.label(eroded, structure=FULL_3D_STRUCTURE)
            sizes = np.bincount(fragments.ravel(), minlength=count + 1)[1:]
            surviving = int(np.count_nonzero(sizes > 0.05 * volume))
            physical[radius][1][iid] = max(0, surviving - 1)
    voxel_volume = float(np.prod(spacing))
    counts = np.bincount(labels.ravel())
    rows = []
    for iid in ids:
        volume_voxels = int(counts[iid])
        volume_mm3 = volume_voxels * voxel_volume
        row = {
            "instance_id": iid,
            "volume_voxels": volume_voxels,
            "volume_mm3": volume_mm3,
            "equivalent_diameter_mm": equivalent_diameter_mm(volume_mm3),
            "dci_original": dci[iid],
            "efi_original": efi[iid],
        }
        for radius, (dci_p, efi_p) in physical.items():
            suffix = str(radius).replace(".", "p")
            row[f"dci_physical_{suffix}mm"] = dci_p[iid]
            row[f"efi_physical_{suffix}mm"] = efi_p[iid]
        rows.append(row)
    return rows
