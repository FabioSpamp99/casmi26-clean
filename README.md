# CASMI 2026 · Clean-v2

**Ranking molecular structures from tandem mass spectra** · Fabio Spampinato · [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)

Clean-v2 turns a set of LC–MS/MS spectra into up to 25 ranked SMILES candidates per molecule. It combines reference spectra, mass-constrained search, learned fragmentation scores and fragment recombination. This repository reconstructs the six inference cells of Kaggle submission **59661080** as readable Python sources.

| Submission | Public MRR@25 | Private MRR@25 | Selected for judging |
|---|---:|---:|:---:|
| **Clean-v2** · 59661080 | 0.423 | **0.416** | No |
| Clean-v8 · 59758799 | 0.446 | 0.415 | No |
| Clean-v11b · 59815176 | 0.444 | 0.414 | No |
| OZ540 Clean Control v2 · 59862428 | **0.540** | 0.375 | Yes |
| OZ540 B Control Consensus v4 · 59869410 | **0.540** | 0.375 | Yes |

**The team's official private score was 0.375.** Kaggle revealed the 0.416 score for Clean-v2 after the selection deadline. The similarly named Clean Control belongs to the OZ540 family. Only Clean-v2 source is included here.

## Build and inspect

The build uses Python 3.10+ and the standard library. Run these commands from the repository root.

```sh
python build.py
python -m unittest discover -s tests -v
```

The build writes `build/clean-v2.ipynb` and `build/kernel-metadata.json` locally. It makes no network calls. To exercise the final ranking on synthetic molecules, install the small test dependency set first.

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

**Full inference requires external artifacts.** The original training data, model checkpoints, simulator packages and candidate indexes are excluded. Some of these resources may require private access. See the [reproduction guide](docs/reproduction.md) for the Kaggle setup, availability limits and verification steps.

## How a candidate reaches the top 25

| Step | What happens | Source |
|---|---|---|
| 1 | Identify the input spectra and choose the commit or scoring path. | [Environment](pipeline/environment.py) |
| 2 | Generate fragmentation features and compare simulated peaks with observations. | [FragNet](pipeline/fragnet.py) |
| 3 | Retrieve mass-compatible candidates, combine spectrum and structure scores, then integrate library hits. | [Retrieval](pipeline/retrieval.py) · [Scorers](pipeline/scorers.py) · [Driver](pipeline/rank.py) |
| 4 | Use related spectra and plausible mass differences to reorder the tail. | [Molecular network](pipeline/network.py) |
| 5 | Compare same-formula candidates with ICEBERG and GLACIER. | [Isomer scoring](pipeline/isomers.py) |
| 6 | Recombine fragments, compare novel candidates with catalogue entries and write the final list. | [Recombination](pipeline/recombination.py) · [Final merge](pipeline/finalize.py) |

The most consequential decision in the final merge is whether a generated candidate can take first place. A strong library hit blocks that promotion. Otherwise the gate uses the gap in spectral scores and a cosine similarity difference. [See the exact thresholds](pipeline/finalize.py#L42-L60).

## What the public score missed

All 14 Clean variants in the [score table](docs/results.csv) outscored both selected entries on the private split. The variants share code and data, so these are correlated experiments. The table cannot identify which modeling choice caused the reversal.

![Public versus private MRR at 25 for fourteen Clean variants and two selected OZ540 entries](docs/scores.svg)

The chart uses the recorded, rounded Kaggle scores. Regenerate it with `python tools/plot_scores.py`. The [experiment notes](docs/analysis.md) explain what we would change about validation and final selection.

## Attribution and scope

The inference sources retain their original Python behavior. Some comments are in Italian. The network and forward-scoring stages adapt cells from Ertuğrul Özer's public notebook. See [credits and reuse conditions](NOTICE.md) for the changes and external dependencies. The name Clean-v2 is an experiment label. It carries no certification of eligibility or independent audit of every training input.
