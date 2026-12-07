# FOLLICLE-TRUST

### Computational Stability, Instance Fidelity and Annotation Variability in 3D Ovarian Ultrasound

Software accompanying a research manuscript prepared for submission to Computer Methods and Programs in Biomedicine.

*Beyond Segmentation Overlap: Computational Stability, Instance Fidelity and Annotation Variability in 3D Ovarian Ultrasound*

- Nesma Settouti, LabISEN, ISEN Ouest, Caen, France
- Mohammed El Amine Bechar, LabISEN, ISEN Ouest, Brest, France

Object counts and physical measurements depend on how masks are converted into instances. The framework evaluates three properties:

- **Computational stability** compares counts at 6, 18 and 26 neighbours on unchanged foreground and characterizes voxel contact geometry.
- **Instance reconstruction fidelity** tests exact recovery of retained annotated supports, including merges, fragments and many-to-many discrepancies.
- **Inter-annotation variability** compares computational count ranges and reader count differences on paired acquisitions.

Invariant counts can coexist with disagreement with the original instance count and failures of exact partition recovery. The endpoints concern computational behaviour and fidelity to annotations. The package also covers calibrated morphometry, size filtering, binary round-trip resampling and statistical aggregation of verified measurements.

## Install and verify

With Python 3.12 in an activated clean virtual environment, run:

```sh
python -m pip install .
python -m pip check
python -m unittest discover -s tests -v
python examples/stable_merge.py
```

The example shows two synthetic reference labels reconstructed as one component under each connectivity. The automated checks use synthetic arrays and a synthetic VTK fixture. Windows is the locally verified environment.

## Reproduce results

- **A | Software verification** runs locally with synthetic tests, including all 256 binary patterns, synthetic manifests and selection, and a figure fixture.
- **B | Figure reproduction** was verified locally for all eight manuscript figures using existing aggregate inputs. Version 1.0.0 includes the input schema, synthetic figures workflow and data-free illustrations. Real aggregate inputs must be generated locally from independently authorized data or obtained under separate authorization.
- **C | Scientific reproduction** requires independently obtained authorized datasets. The portable inventory recovers 533 FollicleFinder acquisitions. The historical 29-acquisition subset depends on the authorized original pseudonym ordering or selection mapping. A different key can change the selected acquisitions. Some physical robustness analyses require historical intermediates. Full independent end-to-end reproduction remains unverified.

See the [reproduction guide](REPRODUCIBILITY.md), [dataset access and attribution](DATASET_ACCESS.md), [manifest instructions](DATASET_MANIFEST_GENERATION.md) and [manuscript-to-code map](MANUSCRIPT_CODE_TRACEABILITY.md).

## Source layout and citation

The installable implementation is in `src/follicle_trust/`. The `configs/` directory contains the extended benchmark settings. `tests/` and `examples/` support synthetic verification. Use [CITATION.cff](CITATION.cff) for citation metadata. Software authors, in order, are Nesma Settouti and Mohammed El Amine Bechar.

FOLLICLE-TRUST software is available under the [MIT License](LICENSE). Third-party datasets retain their own terms.

Corresponding author: Nesma Settouti, LabISEN, ISEN Ouest, Caen, France. nesma.settouti@isen-ouest.yncrea.fr
