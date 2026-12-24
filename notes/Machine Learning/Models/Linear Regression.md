# Linear Regression
- "*A [[Regression Models|Regression]] Model that fits a **Straight Line** (or Hyperplane) through the Data*"
- Predicts $y$ as a *Weighted Sum of Features*
- **Example**: Area -> Price of a House

- **Notation**:
    - $m$ -> Number of Training Examples | $n$ -> Number of Features
    - $x^{(i)}, y^{(i)}$ -> $i^{th}$ Training Example
    - $x_j^{(i)}$ -> Feature $j$ of the $i^{th}$ Example
    - $w, b$ -> Parameters (Weight, Bias)
    - $f_{w,b}(x)$ -> Prediction $\hat{y}$
    - $\alpha$ -> Learning Rate

## Model
- **One Feature (Simple)**: $\boxed{f_{w,b}(x) = wx + b}$
    - $w$ = Slope | $b$ = Intercept (value at $x=0$)

- **Multiple Features** ($n>1$): $\boxed{f_{\vec{w},b}(\vec{x}) = w_1x_1 + \ldots + w_nx_n + b = \vec{w}\cdot\vec{x} + b}$
    - $\vec{w}$ is a Vector, $b$ is a single Number

- **Vectorization**: Use Dot Product instead of a Loop, way faster (Parallel Hardware)
    - `{python}f = np.dot(w, x) + b`

## Cost Function
    $$\boxed{J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2}$$

- *Squared Error Cost*, tells how well the Line fits -> **Goal**: $\min_{w,b} J(w,b)$
- The $\frac{1}{2}$ is only to cancel the 2 while differentiating, the Minimum stays the same
- Minimizing Squared Error = **Ordinary Least Squares (OLS)**

- **Graph**:
    - With $b=0$ -> $J(w)$ is a *Parabola*
    - With both -> *Bowl* shaped Surface, drawn as a **Contour Plot** (Ellipses, Center = Minimum)
- $J$ is **Convex** -> One Global Minimum, no Local Minima

## Gradient Descent
- Start with some $w, b$ (like 0, 0), keep stepping where $J$ *reduces fastest*

- **Update Rule** (repeat till Convergence):
$$\boxed{w_j := w_j - \alpha\frac{\partial J}{\partial w_j}} \qquad \boxed{b := b - \alpha\frac{\partial J}{\partial b}}$$
- **Derivation of Gradients** (Chain Rule):
$$
\begin{gathered}
\frac{\partial J}{\partial w_j} = \frac{1}{2m}\sum_{i=1}^{m}\frac{\partial}{\partial w_j}\left(\vec{w}\cdot\vec{x}^{(i)} + b - y^{(i)}\right)^2 = \frac{1}{2m}\sum_{i=1}^{m}2\left(\vec{w}\cdot\vec{x}^{(i)} + b - y^{(i)}\right)x_j^{(i)} \\ \\
\implies \boxed{\frac{\partial J}{\partial w_j} = \frac{1}{m}\sum_{i=1}^{m}\left(f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)}\right)x_j^{(i)}} \\ \\
\frac{\partial J}{\partial b} = \frac{1}{2m}\sum_{i=1}^{m}2\left(\vec{w}\cdot\vec{x}^{(i)} + b - y^{(i)}\right)(1) \\ \\
\implies \boxed{\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)}\right)}
\end{gathered}
$$


- **\*** Update *Simultaneously* -> Compute all Gradients first, then update. Else the Gradient of $b$ uses a wrong $w$
- **Batch** Gradient Descent: Each step uses all $m$ Examples

### Learning Rate & Convergence
- $\alpha$ is a Hyperparameter
    - Too small -> *Slow*
    - Too large -> *Overshoots*, may Diverge
- Near the Minimum the Gradient shrinks, so steps shrink even with fixed $\alpha$

- **Learning Curve**: Plot $J$ vs Iterations
    - $J$ must decrease on **every** Iteration
    - Increasing -> $\alpha$ too large, or a Bug
    - Flat -> Converged

- Try $\alpha$ roughly 3x apart (0.001, 0.003, 0.01, 0.03, ...), pick the largest which still decreases $J$ steadily

## Feature Scaling
- Different Ranges (Area 300-2000, Bedrooms 0-5) -> *Thin Elliptical Contours* -> Gradient Descent zig-zags
- After Scaling, Contours are near *Circles*

- **Max Scaling**: $\boxed{x_j := \frac{x_j}{\max_j}}$ -> 0 to 1
- **Mean Normalization**: $\boxed{x_j := \frac{x_j - \mu_j}{\max_j - \min_j}}$ -> about -1 to 1
- **Z-Score**: $\boxed{x_j := \frac{x_j - \mu_j}{\sigma_j}}$ -> Mean 0, Std. Dev. 1

- Aim for roughly $-1 \leq x_j \leq 1$ (about -3 to 3 is also okay)
- **\*** Use the **same** $\mu, \sigma$ of the Training Set on new Data

## Normal Equation
- *Closed Form*, no Iterations. $X$ has a column of 1s for the Bias
- **Derivation** (Bias $b$ is taken inside $\vec{w}$, using the column of 1s):
$$
\begin{gathered}
J(\vec{w}) = \frac{1}{2m}(X\vec{w}-\vec{y})^T(X\vec{w}-\vec{y}) = \frac{1}{2m}\left(\vec{w}^TX^TX\vec{w} - 2\vec{w}^TX^T\vec{y} + \vec{y}^T\vec{y}\right) \\ \\
\nabla_{\vec{w}}J = \frac{1}{m}\left(X^TX\vec{w} - X^T\vec{y}\right) = \vec{0} \quad \text{(at the Minimum)} \\ \\
\implies X^TX\vec{w} = X^T\vec{y} \implies \boxed{\vec{w} = (X^TX)^{-1}X^T\vec{y}}
\end{gathered}
$$

- **One Feature** (used in [[#Worked Example]]): Put both Gradients $= 0$
$$
\begin{gathered}
\frac{\partial J}{\partial b} = 0 \implies \sum\left(wx^{(i)} + b - y^{(i)}\right) = 0 \implies \boxed{b = \bar{y} - w\bar{x}} \\ \\
\frac{\partial J}{\partial w} = 0 \implies \sum\left(wx^{(i)} + b - y^{(i)}\right)x^{(i)} = 0 \\ \\
\text{Substituting } b: \quad w\sum(x^{(i)}-\bar{x})\,x^{(i)} = \sum(y^{(i)}-\bar{y})\,x^{(i)} \\ \\
\text{Since } \sum(x^{(i)}-\bar{x}) = 0 \text{ and } \sum(y^{(i)}-\bar{y}) = 0, \text{ we can write } x^{(i)} \text{ as } (x^{(i)}-\bar{x}) \\ \\
\implies \boxed{w = \frac{\sum(x^{(i)}-\bar{x})(y^{(i)}-\bar{y})}{\sum(x^{(i)}-\bar{x})^2}}
\end{gathered}
$$


- **vs Gradient Descent**:
    - No $\alpha$, no Iterations, no Feature Scaling needed
    - *Slow for large $n$*, Inverse costs $\mathcal{O}(n^3)$
    - Works *only* for Linear Regression
- **\*** Fails if $X^TX$ is not Invertible (Duplicate / Dependent Features)

## Feature Engineering
- Make new Features from existing ones, using Domain Knowledge -> Area = Frontage × Depth
- **Polynomial Features**: $f(x) = w_1x + w_2x^2 + b$ is *still Linear Regression* (Linear in the **Parameters**)
    - Scaling becomes very important here, see [[Polynomial Regression]]

## Worked Example
- **Data**: $x = 1,2,3$ and $y = 2,3,5$, so $m=3$

- **One Gradient Descent Step** from $w=0, b=0$, with $\alpha = 0.1$:
    - Predictions $0,0,0$ -> Errors $(f-y) = -2,-3,-5$
    - $J = \frac{4+9+25}{6} = 6.33$
    - $\frac{\partial J}{\partial w} = \frac{(-2)(1)+(-3)(2)+(-5)(3)}{3} = -7.67$
    - $\frac{\partial J}{\partial b} = \frac{-2-3-5}{3} = -3.33$
    - $w = 0 - 0.1(-7.67) = 0.767$ and $b = 0 - 0.1(-3.33) = 0.333$

- **Exact Solution**: $\bar{x} = 2$, $\bar{y} = 3.33$
    - $w = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sum (x_i-\bar{x})^2} = \frac{3}{2} = 1.5$
    - $b = \bar{y} - w\bar{x} = 0.33$
    - Predictions $1.83, 3.33, 4.83$ -> $J = \frac{0.0278+0.1111+0.0278}{6} = 0.028$
    - For $x=4$ -> $1.5 \times 4 + 0.33 = 6.33$

## Interpreting Parameters
- $w_j$: Change in $\hat{y}$ for 1 unit increase in $x_j$, other Features fixed
- $b$: $\hat{y}$ when all Features are 0 (may have no real meaning)
- **\*** Compare Weights only *after Scaling*

## Assumptions
- *Linearity*
- *Independence* of Errors
- *Homoscedasticity* (Constant Error Variance)
- *Normality* of Errors (matters for Inference, not Fitting)
- *No Multicollinearity*

- **Check with Residual Plot** (Residuals vs $\hat{y}$):
    - Random scatter around 0 -> Good
    - A Curve -> Non-Linear relation
    - A Funnel -> Non-Constant Variance

## Evaluation
- MAE, MSE, RMSE, R² -> see [[Regression Models#Evaluation Metrics]]
- **Adjusted R²**: R² never falls on adding Features, so this one *penalizes useless ones*
$$
\begin{gathered}
R^2 = 1 - \frac{SS_{res}}{SS_{tot}} \qquad \text{where, } SS_{res} = \sum(y^{(i)}-\hat{y}^{(i)})^2, \;\; SS_{tot} = \sum(y^{(i)}-\bar{y})^2 \\ \\
\text{Divide each by its Degrees of Freedom:} \quad R^2_{adj} = 1 - \frac{SS_{res}/(m-n-1)}{SS_{tot}/(m-1)} \\ \\
\text{and } \frac{SS_{res}}{SS_{tot}} = 1-R^2 \implies \boxed{R^2_{adj} = 1 - (1-R^2)\frac{m-1}{m-n-1}}
\end{gathered}
$$

## How to Decide
- Straight Line? -> Linear Regression | Curve? -> [[Polynomial Regression]]
- Overfitting? -> [[Ridge & Lasso Regression]]
- Output is a Category? -> [[Logistic Regression]]
- **\*** Outliers pull the Line a lot, check them first