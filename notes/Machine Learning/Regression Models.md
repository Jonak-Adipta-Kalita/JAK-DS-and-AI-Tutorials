# Regression Models
- [[Supervised & Unsupervised Learning|Supervised]] problem, predict a **continuous** number
- Learn $f(x) = \hat{y}$ so that $\hat{y}$ is close to `y`
- Example: given `(area, location)` → predict the price of a house

## Setup

| Symbol | Meaning |
|---|---|
| `m` | number of training examples |
| $x^{(i)}$, $y^{(i)}$ | `i`-th training example (feature, target) |
| $\hat{y}^{(i)}$ | model's prediction for $x^{(i)}$ |
| $e^{(i)} = y^{(i)} - \hat{y}^{(i)}$ | error / `residual` |

- Goal: choose `parameters` that minimize the **cost function** `J` over the training set, see [[Linear Regression#Cost Function]]
- No "right / wrong", only "how far off"

## Evaluation Metrics

| Metric | Formula | Note |
|---|---|---|
| MAE | $\frac{1}{m} \sum \lvert y^{(i)} - \hat{y}^{(i)} \rvert$ | Same units as `y`, robust to outliers |
| MSE | $\frac{1}{m} \sum (y^{(i)} - \hat{y}^{(i)})^2$ | Punishes large errors, units squared |
| RMSE | $\sqrt{MSE}$ | Same units as `y`, still punishes large errors |
| R² | $1 - \frac{\sum (y^{(i)} - \hat{y}^{(i)})^2}{\sum (y^{(i)} - \bar{y})^2}$ | Fraction of variance in `y` explained |

- R²: `1` = perfect, `0` = as good as predicting the mean $\bar{y}$, negative = worse than the mean
- Example: `y = 10, 20, 30`, `ŷ = 12, 18, 33`, errors `-2, 2, -3`
    - MAE = $\frac{2 + 2 + 3}{3} = 2.33$
    - MSE = $\frac{4 + 4 + 9}{3} = 5.67$
    - RMSE = $\sqrt{5.67} = 2.38$

## Common Issues
- *Outliers*: pull the fit, worse with squared-error metrics
- *Underfitting* (high bias) / *Overfitting* (high variance), see [[Machine Learning#Overfitting & Underfitting]]
- *Extrapolation*: predictions far outside the training range are unreliable
- *Feature scaling*: gradient-based and distance-based models need similar ranges, see [[Linear Regression#Feature Scaling]]

## Models
- [[Linear Regression]]
- [[Polynomial Regression]]
- [[Ridge & Lasso Regression]]: Linear Regression + `regularization` penalty on the weights
- [[Decision Tree]] / [[Random Forest]] Regressor
- [[K-Nearest Neighbors]] Regressor

### How to Decide
- Relation between `x` and `y` is a straight line?
    - Yes → [[Linear Regression]]
    - No, a curve → [[Polynomial Regression]]
- Overfitting (many features, small data)? → [[Ridge & Lasso Regression]]
- Complex non-linear relation? → [[Decision Tree]] / [[Random Forest]]
- `y` is a category instead of a number? → [[Classification Models]]