# FollicleFinder manifest generation

Run the following from the installed package checkout. The paths in brackets denote files under authorized external local storage. Create the key's parent directory first. Use a fresh output directory.

    python -m follicle_trust.datasets.manifest "<Data.zip>" "<new metadata directory>" --key-file "<local key>" --init-key
    python -m follicle_trust.selection "<metadata directory>/folliclefinder_metadata.csv" "<metadata directory>/uid_manifest.csv" "<new selection.csv>"

The inventory reads the ZIP directory and the unique image_metadata.csv member. It does not decode DICOM, HDF5 or ultrasound voxel data. The metadata schema includes source PatientID, SOPInstanceUID, Date, cycle_name, spacing, Location, fold, ImageQuality, CompleteStructure and BestSeriesOrganInstance. The historical HMAC-SHA256 namespace and 16-hex-character output are preserved. Visit ordering follows sorted source dates, cycle numbers follow cycle_name, and spacing follows the source order z/y/x. Raw and segmentation members are paired by source SOP key. The released DICOM segmentations are semantic masks; original instance IDs exist only in the distinct HDF5 annotations. Missing pairs are flagged in the metadata. For the verified archive all expected pairs exist.

The metadata CSV is keyed by local pseudonyms. Its companion UID manifest contains sensitive source identifiers and member names. Both CSVs, the selected IDs and the pseudonym key remain under controlled storage. Keep the key stable to join outputs from the same researcher. Do not copy the historical key or actual mappings into the repository.

The HDF5 supplement follows its existing archive-native reader grouping. The annotation_variability entry point checks case stems and reader coverage, excludes AppleDouble sidecars by signature, and checks equality of decoded image shape, dtype and hash across readers. A DICOM-to-HDF5 instance lineage cannot be inferred. No HDF5 scan was reopened for this task.

The selector is the original metadata merge, sorted participant grouping, rotating quality preference (Poor, Good, Missing, Bad), fallback to all acquisitions, alternating ascending and descending mean axis spacing, then ascending acquisition pseudonym. The original implementation did not separately filter by pair status; the archived cohort had no missing pairs.

Using a fresh key, the inventory matched all 533 existing metadata and UID rows after joining by source SOP key inside authorized storage. It matched 29 participants and 44 participant-cycles. With the mapped historical pseudonyms, the ordered selection matched both the archived native audit and interpolation table for all 29 rows. With a fresh key, the selected set differed. Participant pseudonym order changes quality and spacing assignments, and acquisition pseudonyms affect ties. Exact independent recovery of the published 29 acquisitions requires a separately approved historical ordering or authorized selection mapping.
