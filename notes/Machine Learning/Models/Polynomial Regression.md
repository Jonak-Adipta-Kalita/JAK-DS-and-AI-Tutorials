# Polynomial Regression
- "*A [[Regression Models|Regression]] Model that fits a **Curve**, by giving [[Linear Regression]] the Powers of a Feature as new Features*"
- **Example**: Area -> Price of a House, where Price doesn't rise in a Straight Line

- **Notation**:
    - $d$ -> Degree of the Polynomial (a **Hyperparameter**)
    - $\vec{\phi}(x)$ -> New Feature Vector made from $x$
    - Rest is same as [[Linear Regression]]

## Model
- **Quadratic** ($d=2$): $\boxed{f_{\vec{w},b}(x) = w_1x + w_2x^2 + b}$
- **Cubic** ($d=3$): $\boxed{f_{\vec{w},b}(x) = w_1x + w_2x^2 + w_3x^3 + b}$
- **Degree d**: $\boxed{f_{\vec{w},b}(x) = \sum_{k=1}^{d}w_kx^k + b = \vec{w}\cdot\vec{\phi}(x) + b}$ where, $\vec{\phi}(x) = (x, x^2, \ldots, x^d)$

- **Other Choices**: $f(x) = w_1x + w_2\sqrt{x} + b$ -> keeps rising but *flattens out*
    - A Quadratic with $w_2 < 0$ comes back *down*, odd for House Prices

- **\*** It is *still Linear Regression*, coz it is Linear in the **Parameters** (the Curve is only in $x$)

- **Multiple Features**: Also has *Cross Terms* -> $(x_1, x_2, x_1^2, x_1x_2, x_2^2)$ for $d=2$
    - Total Features $= \binom{n+d}{d} - 1$, grows *fast* ($n=100, d=2$ -> 5150)

## Cost Function & Gradient Descent
- Same as [[Linear Regression#Cost Function]], just replace $\vec{x}$ with $\vec{\phi}(x)$

- **Derivation**:
$$
\begin{gathered}
J(\vec{w},b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\vec{w}\cdot\vec{\phi}(x^{(i)}) + b - y^{(i)}\right)^2 \\ \\
\text{By Chain Rule, and } \frac{\partial}{\partial w_k}\left(\vec{w}\cdot\vec{\phi}(x^{(i)})\right) = (x^{(i)})^k \\ \\
\implies \boxed{\frac{\partial J}{\partial w_k} = \frac{1}{m}\sum_{i=1}^{m}\left(f_{\vec{w},b}(x^{(i)}) - y^{(i)}\right)(x^{(i)})^k} \\ \\
\boxed{\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(f_{\vec{w},b}(x^{(i)}) - y^{(i)}\right)}
\end{gathered}
$$

- [[Linear Regression#Normal Equation|Normal Equation]] also works, with rows of $X$ as $(1, x^{(i)}, \ldots, (x^{(i)})^d)$

## Feature Scaling
- **\*** *Very important* here, coz Powers blow up the Ranges
    - $x$: 1 to $10^3$ -> $x^2$: 1 to $10^6$ -> $x^3$: 1 to $10^9$
- *Make the Powers first*, then scale each Column, see [[Linear Regression#Feature Scaling]]

- **In Code**:
    - `{python}X = np.c_[x, x**2, x**3]`
    - `{python}X = (X - X.mean(axis=0)) / X.std(axis=0)`

## Choosing the Degree
- **$d$ too small** -> *Underfitting* (High Bias)
- **$d$ too large** -> *Overfitting* (High Variance), the Curve wiggles through the Noise

- **How**: Train for $d = 1, 2, 3, \ldots$ and pick the $d$ with the *lowest Validation Error*, see [[Machine Learning#Train / Validation / Test|this]]
    - Training Error *keeps falling* as $d$ grows, so never pick by it
    - Validation Error *falls, then rises*
    - Report the final Score on the *Test Set*

| | Training Error | Validation Error |
|---|---|---|
| **Underfit** | High | High |
| **Good Fit** | Low | Low |
| **Overfit** | Very Low | High |

- **If Overfitting**: Lower $d$, get *more Data*, or use [[Ridge & Lasso Regression]]

## Worked Example
- **Data**: $x = 1,2,3$ and $y = 2,5,10$, so $m=3$

- **Straight Line** ($d=1$): $f(x) = 4x - 2.33$
    - Predictions $1.67, 5.67, 9.67$ -> $J = \frac{0.11+0.44+0.11}{6} = 0.11$
- **Quadratic** ($d=2$): $f(x) = x^2 + 1$
    - Predictions $2, 5, 10$ -> $J = 0$
- For $x=4$ -> Line gives $13.67$, Quadratic gives $17$

- **\*** $J=0$ here proves nothing, coz a Quadratic can pass through *any* 3 Points with different $x$

## Common Issues
- **Extrapolation**: Curves shoot off outside the Training Range, *worse than a Line*
- **Outliers**: Bend the whole Curve
- **Multicollinearity**: $x, x^2, x^3$ are highly related -> Weights become *unstable*

## How to Decide
- Residual Plot of a Line shows a Curve? -> Polynomial Regression
- Don't know the Shape, many Features? -> [[Decision Tree]] / [[Random Forest]] / [[Neural Networks]]
- Start with *small* $d$, raise only if Validation Error improves