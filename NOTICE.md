# Credits and reuse conditions

Fabio Spampinato assembled the Clean-v2 pipeline for [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The repository contains inference source, packaging tools, tests and selected aggregate scores. It includes no competition records, spectra, structure indexes, trained checkpoints, prediction files or access tokens.

## Adapted notebook cells

The following sources were checked against Ertuğrul Özer's [CASMI26 0.517+ From Peaks to Structures](https://www.kaggle.com/code/ozertuu/casmi26-0-517-from-peaks-to-structures) using zero-based cell indices.

- [network.py](pipeline/network.py) adapts cell 14, the N-1c D-L1 molecular-network stage. The input reader respects the five-query test path when available.
- [isomers.py](pipeline/isomers.py) adapts cell 34, the exp355 ICEBERG and GLACIER integration. Clean-v2 uses the installed RDKit environment, skips site preseeding and passes the compatible runner arguments. See also [Aditya Raj's exp355 notebook](https://www.kaggle.com/code/adityaraj0612/casmi26-exp355-0511-icegl-only).

External software, models and datasets retain their respective terms. The [input list](docs/reproduction.md#inputs) links to the providers. Obtain those resources from authorized sources.

## Distribution

This private archive does not grant a blanket redistribution license. Before public release, confirm the applicable upstream notices and the license for original contributions. The [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) cover code sharing, attribution, data restrictions and publication through the competition forum or notebooks. Do not redistribute competition data with the code.
