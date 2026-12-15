# Reproducing the Clean-v2 inference notebook

## What the archive establishes

The reference is [Fabio Spampinato's Kaggle notebook](https://www.kaggle.com/code/fabiospampinato/casmi26-clean-v2), associated with submission `59661080` on 10 December 2026. Viewing the original may require access. The six decoded cell sources matched the local archive when the repository was prepared. The [reference digests](../tests/source_hashes.json) are SHA-256 values of those decoded UTF-8 sources in cell order.

The builder preserves the shared Python namespace. The FragNet cell writes its source to disk before compilation so Numba has a real source path. Four large cells use the original zlib and Base64 packaging. Edit the files in [pipeline](../pipeline) rather than the generated payload. The third cell concatenates retrieval, scorers, recombination and the ranking driver in that order. Individual files are fragments of a notebook and depend on prior cells.

To check against a trusted original export, run

```sh
python build.py --compare /path/to/clean-v2.ipynb
```

The verifier checks the original cell digests, then compares Python abstract syntax trees against the current sources. It never executes the reference notebook. Comments, JSON layout and execution metadata may differ. The exact dataset revisions and remote scoring environment were not archived.

## Inputs

The [metadata template](../kaggle/kernel-metadata.template.json) records the ten Kaggle dataset references, competition slug, original Docker image and T4 setting. No download credentials are included.

| Source | Expected role |
|---|---|
| [Competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data) | Train spectra, test spectra and sample submission |
| [RDKit wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel) | Offline fallback if RDKit is unavailable |
| [Contrastive models](https://www.kaggle.com/datasets/fabiospampinato/casmi26-ctr-models) | `full_nce.pt` and `full_dec.pt` |
| [FragNet](https://www.kaggle.com/datasets/fabiospampinato/casmi26-fragnet) | Fragment simulators, variants and fingerprint resources |
| [Auxiliary scorers](https://www.kaggle.com/datasets/fabiospampinato/casmi26-clean-scorers) | v80, hires and rich model files, feature code and configs |
| [Own library](https://www.kaggle.com/datasets/fabiospampinato/casmi26-own-lib) | Indexed spectra, metadata and additional catalogue entries |
| [PubChem prior](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior) | Mass-sorted structure arrays and documentation features |
| [MassBank Harmonized](https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized) | External reference spectra |
| [GNPS library](https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full) | Source metadata and peak arrays |
| [GLACIER](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier) | Forward-scoring runner and model |
| [ICEBERG](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-iceberg) | Forward-scoring runner and model |

Obtain access from each provider. The four author-managed bundles may be private. This archive covers inference, with no complete training or dataset reconstruction pipeline. A filename match cannot prove that the weights, arrays, library sources or versions match the original run.

On a local mirror, check common file markers with

```sh
python tools/check_inputs.py /path/to/input --strict
```

The check only inspects paths. The original code discovers files recursively, so avoid duplicate bundles. In particular, keep the spectral offsets, intensities and metadata from the same build. Additional PubChem arrays and growth supplements are discovered opportunistically. Load only trusted resources as the notebook imports Python modules from the scorer and simulator bundles and loads model checkpoints.

## Running an authorized Kaggle copy

1. Build with `python build.py --owner YOUR_KAGGLE_USERNAME`. The default destination is `build/`. The generated kernel is private, has Internet disabled and uses a separate reproduction slug.
2. Review the metadata and the upstream terms before attaching inputs. Use a Kaggle GPU notebook with PyTorch, NumPy, SciPy, pandas, PyArrow, Numba, RDKit, scikit-learn, LightGBM and psutil available.
3. Import the generated notebook and attach the inputs, or use `kaggle kernels push -p build` if authorized to launch a private GPU run. A push consumes compute. The builder does not upload anything.
4. Check `/kaggle/working/clean_audit.json` alongside `submission.csv`. Inspect library coverage, loaded scorers, simulation failures, time cutoffs, network status, isomer scoring and BRICS insertions.

**Commit mode uses five query IDs for the main retrieval path.** Other rows may contain padding. A successful commit cannot validate hidden-test quality. Kaggle supplied the hidden data and rerun flag during the competition. A local build, test or ordinary Kaggle commit cannot reproduce the private score by itself.

## Test coverage

The standard-library tests check deterministic rebuilds, unpacked cell content, metadata, input inventory and score labels. The optional ranking test runs the actual final merge with a synthetic generator and checks promotion to first or second place, library protection, an untouched row, deduplication and the 25-candidate cap. It does not run neural inference.
