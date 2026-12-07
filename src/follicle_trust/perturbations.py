"""Deterministic, physically parameterised mask perturbations."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def physical_ball(radius_mm, spacing_mm):
    spacing = np.asarray(spacing_mm, dtype=float)
    if radius_mm < 0 or spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("invalid radius or spacing")
    radii = np.ceil(radius_mm / spacing).astype(int)
    grids = np.ogrid[tuple(slice(-r, r + 1) for r in radii)]
    distance2 = sum((g * s) ** 2 for g, s in zip(grids, spacing))
    return distance2 <= radius_mm ** 2 + 1e-12


def erode_instances(labels, radius_mm, spacing_mm):
    mask = np.zeros_like(labels, dtype=bool)
    footprint = physical_ball(radius_mm, spacing_mm)
    for iid in np.unique(labels):
        if iid > 0:
            mask |= ndi.binary_erosion(labels == iid, structure=footprint)
    # Reconstruct after perturbation so a genuine erosion-induced split is counted.
    out, _ = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    return out.astype(np.int32)


def dilate_instances(labels, radius_mm, spacing_mm):
    """Dilate jointly and reconstruct components; collisions intentionally merge."""
    mask = ndi.binary_dilation(np.asarray(labels) > 0, structure=physical_ball(radius_mm, spacing_mm))
    out, _ = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    return out.astype(np.int32)


def boundary_jitter(labels, amplitude_mm, spacing_mm, seed=0, sigma_mm=None):
    mask = np.asarray(labels) > 0
    spacing = np.asarray(spacing_mm, dtype=float)
    rng = np.random.default_rng(seed)
    signed = ndi.distance_transform_edt(mask, sampling=spacing) - ndi.distance_transform_edt(~mask, sampling=spacing)
    sigma_mm = amplitude_mm if sigma_mm is None else sigma_mm
    noise = ndi.gaussian_filter(rng.normal(size=mask.shape), sigma=np.maximum(sigma_mm / spacing, .5))
    noise /= max(float(noise.std()), 1e-12)
    perturbed = signed + amplitude_mm * noise > 0
    out, _ = ndi.label(perturbed, structure=ndi.generate_binary_structure(3, 1))
    return out.astype(np.int32)


def fragment_instance(labels, instance_id, spacing_mm, seed=0):
    coords = np.argwhere(labels == instance_id)
    if len(coords) < 2:
        return np.asarray(labels).copy()
    physical = coords * np.asarray(spacing_mm)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=3); direction /= np.linalg.norm(direction)
    projection = (physical - physical.mean(axis=0)) @ direction
    result = np.asarray(labels).copy()
    result[labels == instance_id] = 0
    new_id = int(labels.max()) + 1
    left = coords[projection <= np.median(projection)]
    right = coords[projection > np.median(projection)]
    result[tuple(left.T)] = instance_id
    result[tuple(right.T)] = new_id
    return result


def omit_instance(labels, instance_id):
    result = np.asarray(labels).copy(); result[result == instance_id] = 0
    return result


def resample_labels(labels, spacing_mm, target_spacing_mm):
    zoom = np.asarray(spacing_mm, float) / np.asarray(target_spacing_mm, float)
    return ndi.zoom(np.asarray(labels), zoom=zoom, order=0, mode="nearest").astype(np.int32)
