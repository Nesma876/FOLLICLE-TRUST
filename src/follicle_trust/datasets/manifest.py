"""Reconstruct local FollicleFinder metadata from the archive index and CSV."""
import argparse
from collections import defaultdict
import csv
import hashlib
import hmac
import io
import math
from pathlib import Path
import secrets
import zipfile


def pseudonym(kind, value, key):
    digest = hmac.new(key, f"{kind}\0{value}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{kind}-{digest[:16]}"


def inventory(path, key):
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        metadata = [n for n in archive.namelist() if n.endswith("image_metadata.csv")]
        if len(metadata) != 1:
            raise ValueError("Expected one image_metadata.csv")
        with io.TextIOWrapper(archive.open(metadata[0]), encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    if not rows or len({r["SOPInstanceUID"] for r in rows}) != len(rows):
        raise ValueError("Empty inventory or duplicate source acquisition key")
    dates_by_patient = defaultdict(set)
    for row in rows:
        dates_by_patient[row["PatientID"]].add(row["Date"])
    visit_ord = {p: {d: i + 1 for i, d in enumerate(sorted(ds))} for p, ds in dates_by_patient.items()}
    clean, internal = [], []

    for row in rows:
        patient = row["PatientID"]
        sop = row["SOPInstanceUID"]
        participant_id = pseudonym("pt", patient, key)
        acquisition_id = pseudonym("acq", sop, key)
        spacing = [float(v) for v in row["spacing"].split(",")]
        if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
            raise ValueError("Invalid source spacing")
        filename = f"{sop}.dcm"
        raw_member = f"Data/BiCycleStudy/raw_ultrasound_images/{filename}"
        seg_member = f"Data/BiCycleStudy/validated_segmentations/{filename}"
        status = "paired" if raw_member in members and seg_member in members else "missing_member"
        clean.append({
            "acquisition_id": acquisition_id,
            "participant_id": participant_id,
            "cycle_id": f"{participant_id}-cycle-{int(row['cycle_name']):02d}",
            "visit_id": f"{participant_id}-visit-{visit_ord[patient][row['Date']]:02d}",
            "side": row["Location"], "fold": row["fold"],
            "spacing_z_mm": spacing[0], "spacing_y_mm": spacing[1], "spacing_x_mm": spacing[2],
            "image_quality": row["ImageQuality"] or "Missing",
            "complete_structure": row["CompleteStructure"] or "Missing",
            "best_series_organ_instance": row["BestSeriesOrganInstance"] or "Missing",
            "status": status,
        })
        internal.append({
            "acquisition_id": acquisition_id, "participant_id": participant_id,
            "original_patient_id": patient, "sop_instance_uid": sop,
            "raw_zip_member": raw_member, "segmentation_zip_member": seg_member,
        })

    clean.sort(key=lambda r: r["acquisition_id"])
    return clean, internal


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--init-key", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd()) or args.key_file.resolve().is_relative_to(Path.cwd()):
        parser.error("Keep manifests and key outside the checkout")
    if args.init_key and not args.key_file.exists():
        with args.key_file.open("xb") as file:
            file.write(secrets.token_bytes(32))
    key = args.key_file.read_bytes()
    if len(key) < 32:
        parser.error("The key must contain at least 32 bytes")
    metadata, mapping = inventory(args.archive, key)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "folliclefinder_metadata.csv", metadata)
    write_csv(args.output / "uid_manifest.csv", mapping)
    missing = sum(row["status"] != "paired" for row in metadata)
    print(f"Inventory: {len(metadata)} acquisitions, {missing} missing archive pairs")


if __name__ == "__main__":
    main()
