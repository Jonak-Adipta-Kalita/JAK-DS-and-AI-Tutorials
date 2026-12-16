# Linear Regression
- [[Regression Models|Regression]] model, fit a **straight line** (or hyperplane) through the data
- Predicts a continuous `y` as a weighted sum of the features
- Example: given `area` → predict the price of a house

## Notation

| Symbol | Meaning |
|---|---|
| `m` | number of training examples |
| `n` | number of features |
| $x^{(i)}$, $y^{(i)}$ | `i`-th training example |
| $x_j^{(i)}$ | feature `j` of the `i`-th example |
| `w`, `b` | parameters (weight, bias) |
| $f_{w,b}(x)$ | model's prediction $\hat{y}$ |
| `α` | learning rate |

## Model

$$f_{w,b}(x) = wx + b$$

- One feature (*Simple*): `w` = slope, `b` = intercept (value at $x = 0$)

$$f_{\vec{w},b}(\vec{x}) = w_1x_1 + ... + w_nx_n + b = \vec{w} \cdot \vec{x} + b$$

- Multiple features (*Multiple*, `n > 1`): $\vec{w} = [w_1, ..., w_n]$, `b` is a single number
- *Vectorization*: `f = np.dot(w, x) + b` instead of a loop, much faster (parallel hardware)

## Cost Function

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)^2$$

- Squared error cost, measures how well the line fits the training set. Goal: $\min_{w,b} J(w, b)$
- The $\frac{1}{2}$ cancels the `2` when differentiating, no effect on the minimizer
- Fitting by minimizing squared error = `Ordinary Least Squares` (OLS)
- With `b = 0`, $J(w)$ is a parabola. With both, $J$ is a bowl-shaped surface, drawn as a **contour plot** (ellipses, center = minimum)
- `J` is **convex**: one global minimum, no local minima

## Gradient Descent
- Start with some `w`, `b` (e.g. `0, 0`), repeatedly step in the direction that reduces `J` fastest. General algorithm in [[Gradient Descent]]

### Update Rule
- Repeat until convergence, **simultaneously** for all parameters:

$$w_j := w_j - \alpha \frac{\partial J}{\partial w_j} \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right) x_j^{(i)} \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)$$

- Simultaneous update: compute all gradients first, then update. Updating `w` early makes the gradient for `b` use a wrong `w`
- *Batch* gradient descent: each step uses all `m` examples

### Learning Rate and Convergence
- `α` is a hyperparameter: too small → slow, too large → overshoots, may diverge
- Near the minimum the gradient shrinks, so steps shrink even with fixed `α`
- *Learning curve*: plot `J` vs iterations. `J` must decrease on **every** iteration. Increasing → `α` too large or a bug. Flat → converged
- Try `α` values roughly `3x` apart (`0.001, 0.003, 0.01, 0.03, ...`), pick the largest that still decreases `J` steadily

## Feature Scaling
- Features with different ranges (area `300-2000`, bedrooms `0-5`) give thin elliptical contours, gradient descent zig-zags and is slow. After scaling, contours are near circles

| Method | Formula | Result range |
|---|---|---|
| Max scaling | $x_j := \frac{x_j}{\max_j}$ | `0` to `1` |
| Mean normalization | $x_j := \frac{x_j - \mu_j}{\max_j - \min_j}$ | about `-1` to `1` |
| Z-score | $x_j := \frac{x_j - \mu_j}{\sigma_j}$ | mean `0`, std `1` |

- Aim for roughly $-1 \leq x_j \leq 1$, within about `-3` to `3` is acceptable
- Apply the **same** `μ`, `σ` from the training set to new data at prediction time

## Normal Equation
- Closed form, no iterations. With `X` including a column of `1`s for the bias:

$$\vec{w} = (X^TX)^{-1}X^T\vec{y}$$

| | Gradient Descent | Normal Equation |
|---|---|---|
| `α` needed | Yes | No |
| Iterations | Many | None |
| Feature scaling | Needed | Not needed |
| Large `n` | Works well | Slow, inverse costs $\mathcal{O}(n^3)$ |
| Other models | Works for them too | Only Linear Regression |

- Fails if $X^TX$ is not invertible (duplicate / dependent features)

## Feature Engineering
- Create new features from existing ones using domain knowledge, e.g. `area = frontage × depth`
- Polynomial features, e.g. $f(x) = w_1x + w_2x^2 + b$, are still Linear Regression (linear in the **parameters**). Scaling becomes very important. See [[Polynomial Regression]]

## Worked Example
- Data: `x = 1, 2, 3`, `y = 2, 3, 5`, `m = 3`

- One gradient descent step from `w = 0`, `b = 0`, `α = 0.1`:
    - Predictions `0, 0, 0`, errors $f - y$ = `-2, -3, -5`
    - $J = \frac{4 + 9 + 25}{6} = 6.33$
    - $\frac{\partial J}{\partial w} = \frac{(-2)(1) + (-3)(2) + (-5)(3)}{3} = -7.67$
    - $\frac{\partial J}{\partial b} = \frac{-2 - 3 - 5}{3} = -3.33$
    - $w = 0 - 0.1(-7.67) = 0.767$, $b = 0 - 0.1(-3.33) = 0.333$

- Exact solution: $\bar{x} = 2$, $\bar{y} = 3.33$
    - $w = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{3}{2} = 1.5$
    - $b = \bar{y} - w\bar{x} = 0.33$
    - Predictions `1.83, 3.33, 4.83`, $J = \frac{0.0278 + 0.1111 + 0.0278}{6} = 0.028$
    - Predict `x = 4` → $1.5 \times 4 + 0.33 = 6.33$

## Interpreting Parameters
- $w_j$: change in $\hat{y}$ per `1` unit increase in $x_j$, other features fixed
- `b`: $\hat{y}$ when all features are `0` (may have no real meaning)
- Compare weights across features only after scaling

## Assumptions
- *Linearity*, *Independence* of errors, *Homoscedasticity* (constant error variance), *Normality* of errors (matters for inference, not fitting), *No multicollinearity*
- Check with a residual plot (residuals vs $\hat{y}$): random scatter around `0` is good, a curve → non-linear relation, a funnel → non-constant variance

## Evaluation
- MAE, MSE, RMSE, R², see [[Regression Models#Evaluation Metrics]]
- *Adjusted R²*: R² always rises with more features, this penalizes useless ones

$$R^2_{adj} = 1 - (1 - R^2)\frac{m - 1}{m - n - 1}$$

## How to Decide
- Relation is a straight line? Yes → Linear Regression. No, a curve → [[Polynomial Regression]]
- Overfitting (many features, small data)? → [[Ridge & Lasso Regression]]
- Output is a category? → [[Logistic Regression]]
- Outliers pull the line a lot (squared error), check them first