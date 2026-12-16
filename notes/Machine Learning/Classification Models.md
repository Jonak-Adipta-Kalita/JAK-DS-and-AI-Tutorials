# Classification Models
- [[Supervised & Unsupervised Learning|Supervised]] problem: predict a **category** (class)

- Model outputs a `probability` per class, then a `threshold` picks the class
    - e.g. $P(spam) \geq 0.5$ → `spam`
- `Decision boundary`: the line / surface separating the classes
- Example: given an email, predict `spam` / `not spam`

## Types
- *Binary*: `2` classes
- *Multi-class*: more than `2` classes, exactly `1` per input
- *Multi-label*: several classes can apply to one input (a movie tagged `action` and `comedy`)

## Confusion Matrix
| | Predicted `Positive` | Predicted `Negative` |
|---|---|---|
| Actually `Positive` | `TP` | `FN` (miss) |
| Actually `Negative` | `FP` (false alarm) | `TN` |

## Metrics
| Metric | Formula | Use when |
|---|---|---|
| Accuracy | $\frac{TP + TN}{TP + TN + FP + FN}$ | Classes are balanced |
| Precision | $\frac{TP}{TP + FP}$ | `FP` is costly (spam filter) |
| Recall | $\frac{TP}{TP + FN}$ | `FN` is costly (disease detection) |
| F1 | $2 \times \frac{P \times R}{P + R}$ | Need a balance of both |

- Precision ↔ Recall tradeoff: raising the `threshold` → higher Precision, lower Recall
- Imbalanced data: Accuracy is misleading (`99%` "not fraud" → `99%` Accuracy with `0` fraud caught), use Precision / Recall / F1

- Example: `TP = 40`, `FP = 10`, `FN = 20`, `TN = 30`
    - Accuracy = $\frac{70}{100} = 0.70$
    - Precision = $\frac{40}{50} = 0.80$
    - Recall = $\frac{40}{60} = 0.67$
    - F1 = $2 \times \frac{0.80 \times 0.67}{0.80 + 0.67} = 0.73$

## Models
- [[Logistic Regression]]
- [[K-Nearest Neighbors]]
- [[Decision Tree]] / [[Random Forest]]
- [[Support Vector Machine]]
- [[Naive Bayes]]
- [[Neural Networks]]

## How to Decide
- Which mistake is worse?
    - False alarm (`FP`) → optimize Precision
    - Miss (`FN`) → optimize Recall
    - Both matter → F1
- Is the data balanced?
    - Yes → Accuracy is fine
    - No → Precision / Recall / F1