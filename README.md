# LineRank: a CPU baseline for line-level localisation of smart contract vulnerabilities

Code for the paper *"LineRank: A Central Processing Unit Baseline for Line-Level Localisation of Smart Contract
Vulnerabilities Against Manual Annotations"* (H. L. Ahmed, N. I. Mahmud, M. A. Suleiman, S. Y. Ibrahim and
J. C. Nwaukwa, Nile University of Nigeria).

LineRank ranks the lines of a Solidity contract so that vulnerable lines come first. It runs entirely on a CPU
and uses scikit-learn only.

## Data

Nothing is downloaded to disk. The contracts, the manually annotated vulnerable lines (eight classes) and the GPT-4o
findings are streamed over HTTPS into memory from the replication package of

> F. Salzano, L. Antenucci, S. Scalabrino, G. Rosa, R. Oliveto & R. Pareschi, Empirical Software Engineering 31 (2026) 143,
> https://doi.org/10.1007/s10664-026-10867-7 â€”
> https://github.com/fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts

## Method

Each candidate line (blank and comment-only lines are excluded) is represented by:

- its abstracted tokens;
- the tokens of the two lines above and below;
- the header of its enclosing function;
- 31 structural features, such as loop membership, position before or after an external call in the same function,
  state writes and compiler era.

For each class, a logistic regression on these features is blended with gradient-boosted trees on the structural
features.

The evaluation works as follows:

- Contracts that are near-duplicates (Jaccard similarity â‰¥ 0.8) are kept in the same group.
- Scores are cross-fitted over 5 folds of these groups, repeated for 3 fold assignments.
- Rankings are measured by Top-k accuracy, reciprocal rank, initial false alarms and Effort@20%/50% recall.
- LineRank is compared with random ranking (exact expectation), keyword rules, GPT-4o at the same line budget, and
  three ablations.
- Differences are tested with a paired bootstrap at the contract level.

## Run

```
pip install -r requirements.txt
python run.py          # full experiment, about 2 h on a 4-core laptop (LineRank alone about 30 min); NJOBS=2 for 4 GB of RAM
python by_source.py    # robustness per data source
python accounting.py   # accounting of annotated lines and of the GPT-4o subset
python check_subsampling.py  # effect of negative subsampling (600-contract subset, about 15 min)
SMOKE=1 python run.py  # quick check on 250 contracts
```

| Command | Writes |
|---|---|
| `run.py` | `results/summary.csv`, `per_contract.csv`, `effort.csv`, `paired_tests.csv`, `gpt.csv`, `top_features.csv` and `run_info.json` |
| `by_source.py` | `results/by_source.csv` |

The cross-fitted scores are checkpointed in `results/ck_*.npy`, so an interrupted run resumes where it stopped.

## Layout

```
lineloc/data.py      streaming loader (contracts, line labels, GPT-4o lines)
lineloc/features.py  line representation and structural features
lineloc/model.py     LineRank ranker, ablation variants and keyword rules
lineloc/metrics.py   Top-k, reciprocal rank, IFA, exact random expectation, effort
run.py               experiment
by_source.py         per-source analysis
```

## Licence

MIT
