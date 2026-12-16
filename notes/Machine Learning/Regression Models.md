# Regression Models
- [[Supervised & Unsupervised Learning|Supervised]] problem: predict a **continuous** number

- Model learns $\hat{y} = f(x)$
- Error: $y - \hat{y}$ (also called `residual`), training tries to minimize it over all data points

- Example: given `(area, location)`, predict the price of a house

## Metrics
| Metric | Formula | Note |
|---|---|---|
| MAE | $\frac{1}{n} \sum \|y_i - \hat{y}_i\|$ | Same units as `y`, all errors weighted equally |
| MSE | $\frac{1}{n} \sum (y_i - \hat{y}_i)^2$ | Punishes big errors more, units are squared |
| RMSE | $\sqrt{MSE}$ | Same units as `y`, still punishes big errors |
| R² | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | `1` is perfect, `0` is same as predicting $\bar{y}$, can be negative |

- Example: `y = 10, 20, 30`, `ŷ = 12, 18, 33`
    - Errors: `-2, 2, -3`
    - MAE = $\frac{2 + 2 + 3}{3} = 2.33$
    - MSE = $\frac{4 + 4 + 9}{3} = 5.67$
    - RMSE = $\sqrt{5.67} = 2.38$

## Models
- [[Linear Regression]]
- [[Polynomial Regression]]
- [[Ridge & Lasso Regression]]: Linear Regression + penalty to reduce `Overfitting`
- [[Decision Tree]] / [[Random Forest]] Regressor
- [[K-Nearest Neighbors]] Regressor

## How to Decide
- Is the relation between `x` and `y` a straight line?
    - Yes → [[Linear Regression]]
    - No, a curve → [[Polynomial Regression]]
- Is the model overfitting (many features, small data)?
    - Yes → [[Ridge & Lasso Regression]]
- Is the relation complex and non-linear?
    - Yes → [[Decision Tree]] / [[Random Forest]]

- Outliers affect MSE / RMSE a lot, MAE is more robust