# Reproducibility

Use Python 3.12 from the repository root. Direct dependency versions are in requirements.txt. Historical runs did not all use the same recoverable environment.

## A. Software verification

    python -m pip install .
    python -m pip check
    python -m unittest discover -s tests -v
    python examples/stable_merge.py
    python -m follicle_trust.visualization examples/synthetic_figure_manifest.json synthetic-figures
    python -m follicle_trust.visualization --illustrations synthetic-figures

The fixture checks every plotting path. The illustrations mode generates the data-free workflow and synthetic merge without a manifest. These are software checks.

## B. Manuscript figures

    python -m follicle_trust.figure_manifest "<geometry aggregate.json>" "<FollicleFinder readers summary.json>" "<USOVA3D summary.json>" "<filter summaries CSV>" "<resampling object summary CSV>" "<matched resampling CSV>" "<new approved-manifest.json>"
    python -m follicle_trust.visualization "<approved-manifest.json>" "<figure-output-directory>"

The schema v1 fixture in examples/ shows the plotting input. Sensitivity rows are ordered by main corpus, three FollicleFinder readers and two USOVA3D readers. Exact supports are in 6/18/26 order. Stable-map classes are stable-inexact, stable-exact and sensitive. Paired cohorts are ordered FollicleFinder then USOVA3D. Resampling arrays are ordered by factors 1.5 and 2.0. USOVA3D fidelity curves are combined when identical. The figure command produces eight standalone PDFs. The assembler reads existing governed files and produces cohort-level values only. Input schemas require the keys accessed by figure_manifest.py, including threshold_mm, affected_acquisitions, factor, method, count_changed, spacing_factor, participant_id and delta_count_error_linear_minus_nearest. Use author-approved inputs or produce them independently with authorized data. Aggregate inputs in the article remain subject to separate redistribution terms for repository files.

Figures 1 and 4 include illustrations that can be generated without any data. The full versions of those figures and Figures 2, 3, 5, 6, S1 and S2 use cohort summaries. The full plotted set requires no acquisition-level inputs once the cohort manifest has been constructed. The paired resampling source and intermediate tables are restricted artifacts used by the local assembler.

## C. Authorized analysis

Acquire the source datasets from their custodians. Run from the checkout with new approved output locations outside it. See [Dataset manifest generation](DATASET_MANIFEST_GENERATION.md) for metadata schema, key handling and selection limitations.

    python -m follicle_trust.datasets.manifest "<FollicleFinder ZIP>" "<new metadata directory>" --key-file "<local key>" --init-key
    python -m follicle_trust.selection "<metadata directory>/folliclefinder_metadata.csv" "<metadata directory>/uid_manifest.csv" "<new selection CSV>"
    python -m follicle_trust.usova_native "<USOVA3D training ZIP>" "<new USOVA audit directory>" --authorized
    python -m follicle_trust.geometry_analysis usova "<USOVA3D training ZIP>" "<geometry directory>/usova.json" --authorized
    python -m follicle_trust.geometry_analysis folliclefinder "<FollicleFinder ZIP>" "<geometry directory>/folliclefinder.json" --manifest "<UID manifest CSV>" --authorized
    python -m follicle_trust.verify_folliclefinder "<FollicleFinder ZIP>" "<UID manifest CSV>" "<geometry directory>/folliclefinder.json" --authorized
    python -m follicle_trust.statistics "<geometry directory>" --prior-audit "<authorized USOVA audit>/private_detail.json" --metadata "<FollicleFinder metadata CSV>"
    python -m follicle_trust.annotation_variability "<FollicleFinder ZIP>" "<new reader audit directory>" --authorized
    python -m follicle_trust.physical_robustness "<FollicleFinder ZIP>" "<UID manifest CSV>" "<authorized selection CSV>" "<component correspondence CSV>" "<diagonal contacts CSV>" "<new physical output directory>" --authorized

The native USOVA3D and HDF5 workflows produce summary.json and restricted private_detail.json. Use the same geometry output directory for the two cohort JSON files. The remaining geometry entries produce independent_folliclefinder.json and aggregate.json with its companion CSV. The optional --reference-counts argument to geometry_analysis compares historical counts and requires a common historical identifier namespace.

Exact replay of the published physical subset needs approved historical ordering or the governed selection mapping. A selection made with a fresh key demonstrates the method but may choose different scans. The physical runner takes historical component and contact CSVs explicitly and writes its size and resampling subdirectories. Verified figure summaries also depend on the previously matched comparison archive. These historical intermediates and selection mapping are unavailable in the public candidate. Current authorization-enabled commands were checked through their help interfaces. No protected workflow was executed end to end for this packaging revision.
