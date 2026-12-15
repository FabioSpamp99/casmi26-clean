# What changed between leaderboards

The [results table](results.csv) contains fourteen Clean submissions and the two OZ540 submissions selected for judging. Scores come from the team's Kaggle submission history, rounded to three decimal places. They represent individual submissions. Only the two selected rows contributed to the official team score.

## Why we kept Clean-v2

Clean-v2 had the highest private score in this group at 0.416. Clean-v8 followed at 0.415. On the public leaderboard they scored 0.423 and 0.446. Both selected OZ540 submissions scored 0.540 publicly and 0.375 privately. The 0.041 gap between the best recorded Clean and the official result became visible after selection closed.

Clean-v2 and OZ540 Clean Control v2 have similar names but different starting points. Clean-v2 builds the initial ranking from candidate retrieval and then applies network, isomer and generative stages. Clean Control starts from an existing OZ ranking. Both selected submissions shared much of that ranking logic.

## Limits of this comparison

- Public and private results use different queries. The score history does not identify their class proportions.
- The Clean variants share implementation choices. Fourteen favorable comparisons do not give fourteen independent estimates.
- Selecting the best private result in hindsight overstates what we could have known at submission time. No hypothetical medal or placement is claimed.
- The archived inference code includes historical assumptions. External peak intensities are squared, external library hits and training hits use different score adjustments, and optional stages can fall back when resources are missing. Revisit these assumptions before reusing the algorithm.
- The legacy audit field `nist_free` is set at initialization. It does not verify provenance. The source filter relies on library labels. The archival audit writer may emit a Python resource warning because it opens the file without a context manager.

## A better next experiment

Hold out molecular identities across all training and reference sources. Compare catalogue recall, rank conditional on retrieval, and generated-only hits separately. Swap spectra among mass-compatible queries while keeping candidates fixed to measure reliance on non-spectral priors. Evaluate the full merge on a locked set before using a public leaderboard for selection. When two entries are allowed, measure how often their top candidates and errors coincide before choosing both.
