"""Strict scalar legacy VTK STRUCTURED_POINTS adapter.

The documented storage family is VTK. Actual portal payloads remain unverified.
Legacy STRUCTURED_POINTS encodes axis alignment and has no direction matrix.
"""
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Grid:
    data: np.ndarray
    spacing: tuple
    origin_xyz: tuple


def vtk_scalar(path):
    raw = path.read_bytes()
    from io import BytesIO
    stream = BytesIO(raw)
    if not stream.readline().startswith(b"# vtk DataFile Version"):
        raise ValueError("Invalid VTK signature")
    stream.readline()
    mode = stream.readline().strip()
    if mode not in (b"ASCII", b"BINARY") or stream.readline().split() != [b"DATASET", b"STRUCTURED_POINTS"]:
        raise ValueError("Unsupported VTK encoding or geometry")
    header = {}
    for _ in range(5):
        key, *values = stream.readline().split()
        if key == b"SCALARS":
            scalar = values
            break
        if key in header or key not in (b"DIMENSIONS", b"ORIGIN", b"SPACING", b"POINT_DATA"):
            raise ValueError("Unsupported VTK header")
        header[key] = values
    else:
        raise ValueError("Missing scalar declaration")
    types = {b"unsigned_char": "u1", b"char": "i1", b"short": ">i2", b"unsigned_short": ">u2",
             b"int": ">i4", b"unsigned_int": ">u4", b"float": ">f4", b"double": ">f8"}
    if len(scalar) not in (2, 3) or scalar[1] not in types or scalar[2:] not in ([], [b"1"]):
        raise ValueError("Expected one supported scalar per point")
    if stream.readline().split() != [b"LOOKUP_TABLE", b"default"]:
        raise ValueError("Unsupported lookup table")
    shape = tuple(map(int, header[b"DIMENSIONS"]))[::-1]
    spacing = tuple(map(float, header[b"SPACING"]))[::-1]
    origin = tuple(map(float, header[b"ORIGIN"]))
    if len(shape) != 3 or len(spacing) != 3 or len(origin) != 3 or min(shape) < 1:
        raise ValueError("Invalid VTK geometry")
    if not np.all(np.isfinite((*spacing, *origin))) or min(spacing) <= 0:
        raise ValueError("Invalid physical coordinates")
    dtype = np.dtype(types[scalar[1]])
    count = int(np.prod(shape))
    if header[b"POINT_DATA"] != [str(count).encode()]:
        raise ValueError("Inconsistent VTK point count")
    payload = stream.read()
    if mode == b"BINARY":
        expected = count * dtype.itemsize
        if len(payload) < expected or payload[expected:].strip():
            raise ValueError("Truncated or unsupported binary VTK payload")
        data = np.frombuffer(payload[:expected], dtype=dtype)
    else:
        data = np.array(payload.split(), dtype=dtype)
    if data.size != count or not np.all(np.isfinite(data)):
        raise ValueError("Invalid VTK scalar payload")
    return Grid(data.reshape(shape), spacing, origin), sha256(raw).hexdigest()


def validate_mask(image, mask, encoding):
    if image.data.shape != mask.data.shape or not np.allclose(image.spacing, mask.spacing, rtol=0, atol=1e-7) or not np.allclose(image.origin_xyz, mask.origin_xyz, rtol=0, atol=1e-7):
        raise ValueError("Image and annotation grids disagree")
    values = np.unique(mask.data)
    if encoding not in ("semantic", "instance"):
        raise ValueError("Explicit annotation encoding required")
    if (values < 0).any() or (values != np.floor(values)).any() or values[-1] > np.iinfo(np.int32).max:
        raise ValueError("Expected nonnegative integer labels")
    if encoding == "semantic" and any(v not in (0, 1) for v in values):
        raise ValueError("Expected semantic labels 0/1")
    return mask.data.astype(np.int32), values.tolist()


def boundary_voxels(mask):
    border = np.zeros(mask.shape, dtype=bool)
    border[[0, -1], :, :] = True
    border[:, [0, -1], :] = True
    border[:, :, [0, -1]] = True
    return int(np.count_nonzero(mask & border))


def read_manifest(path, root):
    required = {"volume", "participant", "partition", "image", "r1", "r2", "ovary1", "ovary2", "encoding1", "encoding2"}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Missing manifest columns")
        seen = set()
        for row in reader:
            if row["partition"] != "train" or not row["volume"] or row["volume"] in seen:
                raise ValueError("Expected unique volume IDs from the official training partition")
            seen.add(row["volume"])
            yield row


def load_case(root, row):
    def load(field):
        relative = Path(row[field])
        source = (root / relative).resolve()
        if relative.is_absolute() or not source.is_relative_to(root.resolve()):
            raise ValueError("Source path must be relative to the authorized root")
        return vtk_scalar(source)

    image, digest = load("image")
    inventory = dict(shape=list(image.data.shape), spacing_zyx_mm=list(image.spacing),
                     origin_xyz_mm=list(image.origin_xyz), orientation="VTK axis-aligned XYZ",
                     cell_extent_zyx_mm=(np.array(image.data.shape) * image.spacing).tolist(),
                     affine_zyx_to_xyz=[[0, 0, image.spacing[2], image.origin_xyz[0]],
                                        [0, image.spacing[1], 0, image.origin_xyz[1]],
                                        [image.spacing[0], 0, 0, image.origin_xyz[2]], [0, 0, 0, 1]],
                     image_sha256=digest,
                     image_content_sha256=sha256(np.asarray(image.data, dtype="<f8").tobytes()).hexdigest())
    annotations, exclusions = [], []
    for i in (1, 2):
        rater = f"r{i}"
        try:
            mask, mask_digest = load(rater)
            encoding = row[f"encoding{i}"]
            labels, values = validate_mask(image, mask, encoding)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            exclusions.append(dict(rater=rater, reason=str(error)))
            continue
        foreground = labels > 0
        outside, ovary_digest = None, None
        if row[f"ovary{i}"]:
            try:
                ovary, ovary_digest = load(f"ovary{i}")
                ovary_labels, _ = validate_mask(image, ovary, "semantic")
                outside = int(np.count_nonzero(foreground & (ovary_labels == 0)))
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
                exclusions.append(dict(rater=rater, reason=f"Ovary QC only: {error}"))
        annotations.append((rater, labels, encoding, dict(label_values=values, empty=not foreground.any(),
                            boundary_voxels=boundary_voxels(foreground), outside_ovary_voxels=outside,
                            annotation_sha256=mask_digest, ovary_sha256=ovary_digest)))
    return image.spacing, inventory, annotations, exclusions
