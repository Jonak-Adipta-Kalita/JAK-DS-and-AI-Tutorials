# Ridge & Lasso Regression
- "*[[Linear Regression]] with a **Penalty** on large Weights, to reduce Overfitting*"
- **Ridge** -> **L2** Penalty (Squares) | **Lasso** -> **L1** Penalty (Absolute Values)

- **Notation**:
    - $\lambda \geq 0$ -> Regularization Strength (a **Hyperparameter**)
    - $J(\vec{w},b)$ -> [[Linear Regression#Cost Function|usual Cost]]
    - **\*** $b$ is *not* penalized

## Ridge Regression
$$\boxed{J_{ridge} = J(\vec{w},b) + \frac{\lambda}{2m}\sum_{j=1}^{n}w_j^2}$$
- Shrinks all Weights *towards* 0, but (almost) never exactly 0

- **Gradient Descent**:
$$
\begin{gathered}
w_j := w_j - \alpha\left[\frac{\partial J}{\partial w_j} + \frac{\lambda}{m}w_j\right] \\ \\
\implies \boxed{w_j := w_j\left(1 - \alpha\frac{\lambda}{m}\right) - \alpha\frac{\partial J}{\partial w_j}}
\end{gathered}
$$
    - The Weight *decays* a little every step

- **Normal Equation** ($I'$ -> Identity with 0 at the place of $b$):
$$
\begin{gathered}
\nabla J_{ridge} = \frac{1}{m}\left(X^TX\vec{w} - X^T\vec{y} + \lambda I'\vec{w}\right) = \vec{0} \\ \\
\implies \boxed{\vec{w} = (X^TX + \lambda I')^{-1}X^T\vec{y}}
\end{gathered}
$$
    - For $\lambda > 0$ it is *always invertible*, so handles Multicollinearity

## Lasso Regression
$$\boxed{J_{lasso} = J(\vec{w},b) + \frac{\lambda}{m}\sum_{j=1}^{n}|w_j|}$$
- Can make Weights *exactly 0* -> does **Feature Selection**
- $|w|$ has no Derivative at 0 -> No Normal Equation, solved by *Coordinate Descent*

- **One Feature** (Data Centered, so $b=0$):
$$
\begin{gathered}
\frac{\partial J_{lasso}}{\partial w} = \frac{1}{m}\left(w\sum x^2 - \sum xy + \lambda\,\text{sign}(w)\right) = 0 \quad (w \neq 0) \\ \\
\implies \boxed{w = \frac{\text{sign}(\rho)\max(|\rho|-\lambda,\, 0)}{\sum x^2}} \qquad \text{where, } \rho = \sum xy
\end{gathered}
$$
    - Called **Soft Thresholding**: if $|\rho| \leq \lambda$, then $w = 0$

## Why does Lasso give Zeros?
- **Ridge**: Penalty pull is $\propto w$ -> gets weaker as $w \to 0$
- **Lasso**: Pull is *constant* -> can push $w$ all the way to 0
- **Geometry**: L2 region is a *Circle*, L1 region is a *Diamond* with Corners on the Axes

## Choosing $\lambda$
- $\lambda = 0$ -> Plain Linear Regression
- $\lambda$ too large -> *Underfit* | too small -> *Overfit*
- Pick by *Validation Error*, see [[Machine Learning#Train / Validation / Test]]
- **\*** Do [[Linear Regression#Feature Scaling|Feature Scaling]] first, coz the Penalty depends on the size of $w_j$

## Worked Example
- **Data**: $x = -1,0,1$ and $y = -2,0,2$ -> $\sum x^2 = 2$, $\sum xy = 4$
- **No Penalty**: $w = \frac{4}{2} = 2$
- **Ridge** ($\lambda=4$): $w = \frac{\sum xy}{\sum x^2 + \lambda} = \frac{4}{6} = 0.67$
- **Lasso** ($\lambda=4$): $w = \frac{\max(4-4,\, 0)}{2} = 0$

## Elastic Net
- *Both* Penalties together -> useful when Features are *correlated* and you still want Selection

## In Code (scikit-learn)
- `{python}Ridge(alpha=lam)`
- `{python}Lasso(alpha=lam / m)` -> coz sklearn scales the two Costs differently

## How to Decide
- Many Features, all a bit useful? -> Ridge
- Only a few Features matter? -> Lasso
- Not sure? -> Try both, or Elastic Net