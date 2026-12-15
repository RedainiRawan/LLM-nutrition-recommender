# Automated Tag-Based Retrieval Evaluation

## Design

- Cases: 30
- Methods: generic pooled baseline and proposed condition-aware RAG
- Candidate pool: 20
- Final passages: top-5
- Embedding model: BAAI/bge-base-en-v1.5
- Reranker: BAAI/bge-reranker-v2-m3
- GPT calls: none
- Scoring source: stored domains and metadata tags

## Overall results

| Metric | Baseline | Proposed | Difference |
|---|---:|---:|---:|
| Precision@5 | 100.0% | 100.0% | +0.0 pp |
| nDCG@5 | 0.533 | 0.814 | +0.281 |
| Mean condition coverage | 21.8% | 100.0% | +78.2 pp |
| Full-coverage rate | 15.4% | 100.0% | +84.6 pp |
| General nutrition retention | 100.0% | 100.0% | +0.0 pp |
| Meal-tag match rate | 100.0% | 100.0% | +0.0 pp |
| Glucose-tag match rate | 30.7% | 20.7% | -10.0 pp |
| Repeated recommendation rate | 0.0% | 0.0% | +0.0 pp |

## Automated interpretation

The proposed method is technically better aligned with the patient context when
it improves condition coverage and full coverage without a substantial reduction
in Precision@5, nDCG@5, or general nutrition retention.

A high full-coverage result alone is not sufficient because the proposed method
contains a clinical safety-floor mechanism. Coverage should therefore be
interpreted together with relevance and retention metrics.

## Statistical outputs

Paired bootstrap 95% confidence intervals are provided in `summary_metrics.csv`.
Exact McNemar p-values are included for binary full coverage and general
nutrition retention.

## Required caution

This evaluation verifies alignment between patient requirements and the stored
domains/tags attached to retrieved passages. It does not independently verify
that the passage text is clinically correct. It should be described as an
automated technical and metadata-based retrieval evaluation, not clinical
validation.
