# Regression Models
- "*A [[Supervised & Unsupervised Learning|Supervised]] Problem, where we predict a **Continuous Number***"
- Learn $f(x) = \hat{y}$, such that $\hat{y}$ is close to $y$
- **Example**: (Area, Location) -> Price of a House

- **Notation**:
    - $m$ -> Number of Training Examples
    - $x^{(i)}, y^{(i)}$ -> $i^{th}$ Training Example (Feature, Target)
    - $\hat{y}^{(i)}$ -> Model's Prediction for $x^{(i)}$
    - **Error / Residual** -> $\boxed{e^{(i)} = y^{(i)} - \hat{y}^{(i)}}$

- **Goal**: Choose Parameters that *minimize the Cost Function $J$*, see [[Linear Regression#Cost Function]]
- **\*** There is no "Right / Wrong" here, only *how far off*

## Evaluation Metrics
- **MAE**: $\boxed{\frac{1}{m}\sum |y^{(i)} - \hat{y}^{(i)}|}$
    - Same Units as $y$, *Robust to Outliers*

- **MSE**: $\boxed{\frac{1}{m}\sum (y^{(i)} - \hat{y}^{(i)})^2}$
    - *Punishes large Errors*, Units get squared

- **RMSE**: $\boxed{\sqrt{MSE}}$
    - Same Units as $y$, still punishes large Errors

- **R²**: $\boxed{1 - \frac{\sum (y^{(i)} - \hat{y}^{(i)})^2}{\sum (y^{(i)} - \bar{y})^2}}$
    - *Fraction of Variance in $y$ that is explained*
    - 1 -> Perfect | 0 -> As good as predicting the Mean $\bar{y}$ | Negative -> Worse than the Mean

- **Example**: $y = 10, 20, 30$ and $\hat{y} = 12, 18, 33$ -> Errors $= -2, 2, -3$
    - $MAE = \frac{2+2+3}{3} = 2.33$
    - $MSE = \frac{4+4+9}{3} = 5.67$
    - $RMSE = \sqrt{5.67} = 2.38$

## Common Issues
- **Outliers**: Pull the Fit, worse with Squared-Error Metrics
- **Underfitting** (High Bias) / **Overfitting** (High Variance), see [[Machine Learning#Overfitting & Underfitting]]
- **Extrapolation**: Predictions far outside the Training Range are *unreliable*
- **Feature Scaling**: Gradient and Distance based Models need similar Ranges, see [[Linear Regression#Feature Scaling]]

## How to Decide
- Straight Line relation? -> [[Linear Regression]]
- A Curve? -> [[Polynomial Regression]]
- Overfitting (many Features, small Data)? -> [[Ridge & Lasso Regression]]
- Complex Non-Linear relation? -> [[Decision Tree]] / [[Random Forest]]
- $y$ is a Category? -> [[Classification Models]]

## Map of Contents
- -> [[Linear Regression]]
- -> [[Polynomial Regression]]
- -> [[Ridge & Lasso Regression]] (Linear Regression + *Regularization* Penalty on Weights)
- -> [[Decision Tree]] / [[Random Forest]] Regressor
- -> [[K-Nearest Neighbors]] Regressor
