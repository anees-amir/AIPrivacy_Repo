# Federated fraud detection demo

Can banks catch more fraud by sharing what their models learn, without sharing customer data?

This demo splits a public card-transaction dataset across three simulated banks, each seeing mostly a different type of fraud, and compares:

- **Local**: each bank trains only on its own data
- **Federated**: banks train together with FedAvg; only model weights are exchanged
- **Pooled**: all data in one place (an upper bound that privacy rules usually forbid)

## Results (20 random splits)

Recall at a 0.1% false-positive rate, i.e. the share of frauds caught when about 1 in 1,000 legitimate transactions is flagged.

| | Mean | 95% CI of mean | Range over single splits |
|---|---|---|---|
| Single bank (average of 3) | 80.8% | 79.5–82.0 | 75.7–84.7 |
| Federated | 84.3% | 83.1–85.4 | 79.1–88.5 |
| Pooled | 84.1% | 83.0–85.1 | 78.4–87.2 |
| Federated − single bank | +3.5 pp | 2.8–4.3 | +0.9 to +6.5 |
| Federated − pooled | +0.2 pp | −0.3 to +0.8 | −1.4 to +2.0 |
| Fewer frauds missed vs single bank | 18% | 15–22 | 5–32 |

- Federated beat the average single bank in 20/20 splits and the best single bank in 16/20.
- Federated and pooled are statistically indistinguishable.
- PR-AUC: single bank 0.741, federated 0.779, pooled 0.798.

A single split can be misleading: the test set holds only ~148 frauds, so one run can show anywhere from 5% to 32% fewer frauds missed. Report results over many splits.

## Setup

- **Data**: ULB/Kaggle credit-card fraud dataset (284,807 transactions, 492 frauds), downloaded automatically from [OpenML (id 42175)](https://www.openml.org/d/42175) on first run. The data is not included in this repository.
- **Banks**: the training set (70%) is split 55/30/15% across three banks. Frauds are clustered into three "types" with k-means, and each type goes to one bank with 80% probability, so fraud knowledge is unevenly distributed (non-IID).
- **Model**: a one-hidden-layer MLP (32 units) in plain NumPy, weighted cross-entropy (fraud weight 20), SGD.
- **Federated training**: 40 FedAvg rounds, 1 local epoch per round, weighted by bank size. Local and pooled baselines train for the same 40 epochs.
- **Evaluation**: one shared held-out test set (30%, stratified). Each seed re-draws the split, the bank assignment and the training randomness.

## Files

- `fl_fraud_multiseed.ipynb`: the full 20-split experiment and summary (about 2–3 minutes on a laptop with 6 parallel jobs)
- `fl_fraud.py`: a single run for one seed: `python fl_fraud.py . <local_epochs> <seed>` (run the notebook first to download the data; writes to `out/`)
- `out/multiseed_results.csv`: per-split results
- `out/multiseed_summary.json`: the summary table

## Run it

```bash
pip install -r requirements.txt
jupyter notebook fl_fraud_multiseed.ipynb
```

## Limitations

- The banks are simulated by partitioning one dataset. Real differences between banks (customer bases, fraud patterns, feature definitions) will be larger and messier.
- The features are PCA-anonymised, so there is no feature engineering.
- This is plain FedAvg with no secure aggregation or differential privacy. Model updates can still leak information, and a production deployment would add those protections.
