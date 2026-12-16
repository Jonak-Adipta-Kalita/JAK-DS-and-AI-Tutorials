# Classification Models
- [[Supervised & Unsupervised Learning|Supervised]] problem, predict a **category** (`class`) from a small finite set
- Example: given an email → predict `spam` / `not spam`

- Types:
    - *Binary*: `2` classes, usually `0` / `1`
    - *Multi-class*: more than `2` classes, exactly `1` per input
    - *Multi-label*: several classes per input (a movie tagged `action` and `comedy`)

## How a Classifier Predicts
- Model outputs a probability, e.g. $P(y = 1 | x)$
- A `threshold` converts it to a class: $P \geq 0.5$ → `1`, else `0`
- Moving the threshold trades `FP` against `FN`
- `Decision boundary`: where the model switches class. For a linear model $z = w \cdot x + b$, the boundary is $z = 0$, see [[Logistic Regression#Decision Boundary]]
- Why not Linear Regression: unbounded outputs, and outliers shift the boundary. Use [[Logistic Regression]] (sigmoid, output in `(0, 1)`)

## Evaluation

| | Predicted `Positive` | Predicted `Negative` |
|---|---|---|
| Actually `Positive` | `TP` | `FN` (miss) |
| Actually `Negative` | `FP` (false alarm) | `TN` |

| Metric | Formula | Use when |
|---|---|---|
| Accuracy | $\frac{TP + TN}{TP + TN + FP + FN}$ | Classes are balanced |
| Precision | $\frac{TP}{TP + FP}$ | `FP` is costly (spam filter) |
| Recall | $\frac{TP}{TP + FN}$ | `FN` is costly (disease detection) |
| F1 | $2 \times \frac{P \times R}{P + R}$ | Need a balance of both |

- F1 is the harmonic mean of Precision and Recall
- Raising the `threshold` → higher Precision, lower Recall. Lowering it → the reverse
- Imbalanced data: Accuracy is misleading. `99%` "not fraud" → always predicting "not fraud" gives `99%` Accuracy with `0` fraud caught. Use Precision / Recall / F1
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
    - False alarm (`FP`) → Precision
    - Miss (`FN`) → Recall
    - Both matter → F1
- Balanced data? Yes → Accuracy is fine. No → Precision / Recall / F1
- `y` is a number instead of a category? → [[Regression Models]]