# Logistic Regression
- "*A [[Classification Models|Classification]] Model that predicts the **Probability** of a Class, by passing a Linear Model through the **Sigmoid***"
- **\*** The name says Regression, but it is used for *Classification*
- **Example**: Tumor Size -> Malignant (1) / Benign (0)

- **Notation**:
    - $y \in \{0, 1\}$ -> True Label
    - $z$ -> Output of the Linear part
    - $g(z)$ -> Sigmoid Function
    - Rest is same as [[Linear Regression]]

## Model
- **Sigmoid**: $\boxed{g(z) = \frac{1}{1+e^{-z}}}$
    - Output in $(0, 1)$ | $g(0) = 0.5$ | $z \to \infty$ gives 1, $z \to -\infty$ gives 0

- **Model**: $\boxed{f_{\vec{w},b}(\vec{x}) = g(\vec{w}\cdot\vec{x} + b)}$
    - Read as $P(y=1|\vec{x})$, so $P(y=0|\vec{x}) = 1 - f_{\vec{w},b}(\vec{x})$

## Decision Boundary
- Predict 1 if $f_{\vec{w},b}(\vec{x}) \geq 0.5$, i.e. $z \geq 0$
- **Boundary**: $\boxed{\vec{w}\cdot\vec{x} + b = 0}$

- **Linear**: $w_1 = 1, w_2 = 1, b = -3$ -> Line $x_1 + x_2 = 3$
- **Non-Linear**: With [[Polynomial Regression|Polynomial Features]], $z = x_1^2 + x_2^2 - 1$ -> Circle of Radius 1

## Cost Function
- **\*** Squared Error with a Sigmoid is *Non-Convex* -> Gradient Descent can get stuck

- **Loss** (one Example):
$$\boxed{L = -y\log(f) - (1-y)\log(1-f)} \qquad \text{where, } f = f_{\vec{w},b}(\vec{x})$$
    - $y=1$ -> $L = -\log(f)$ | $y=0$ -> $L = -\log(1-f)$
    - *Confident and Wrong* -> Loss shoots to $\infty$

- **Cost** (all Examples):
$$\boxed{J(\vec{w},b) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log f^{(i)} + (1-y^{(i)})\log(1-f^{(i)})\right]}$$
    - Called **Log Loss / Binary Cross-Entropy**, it is *Convex*

- **Derivation** (Maximum Likelihood):
$$
\begin{gathered}
P(y^{(i)}|\vec{x}^{(i)}) = (f^{(i)})^{y^{(i)}}(1-f^{(i)})^{1-y^{(i)}} \\ \\
\text{Examples are Independent:} \quad \mathcal{L}(\vec{w},b) = \prod_{i=1}^{m}(f^{(i)})^{y^{(i)}}(1-f^{(i)})^{1-y^{(i)}} \\ \\
\text{Maximizing } \mathcal{L} \text{ is same as Minimizing } -\frac{1}{m}\log\mathcal{L} \\ \\
\implies \boxed{J = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log f^{(i)} + (1-y^{(i)})\log(1-f^{(i)})\right]}
\end{gathered}
$$

## Gradient Descent
- Same **Update Rule** as [[Linear Regression#Gradient Descent]], update *Simultaneously*

- **Derivation**:
$$
\begin{gathered}
g'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = g(z)\,(1-g(z)) \\ \\
\frac{\partial L}{\partial f} = -\frac{y}{f} + \frac{1-y}{1-f} = \frac{f-y}{f(1-f)} \\ \\
\text{By Chain Rule:} \quad \frac{\partial L}{\partial w_j} = \frac{\partial L}{\partial f}\cdot\frac{\partial f}{\partial z}\cdot\frac{\partial z}{\partial w_j} = \frac{f-y}{f(1-f)}\cdot f(1-f)\cdot x_j = (f-y)\,x_j \\ \\
\implies \boxed{\frac{\partial J}{\partial w_j} = \frac{1}{m}\sum_{i=1}^{m}\left(f^{(i)} - y^{(i)}\right)x_j^{(i)}} \qquad \boxed{\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(f^{(i)} - y^{(i)}\right)}
\end{gathered}
$$

- Looks *same as Linear Regression*, but $f$ is different (it has the Sigmoid)
- No [[Linear Regression#Normal Equation|Normal Equation]] here, no Closed Form
- [[Linear Regression#Feature Scaling|Feature Scaling]] helps it converge faster

## Regularization
- *Penalizes large Weights*, to reduce Overfitting, see [[Ridge & Lasso Regression]]
$$\boxed{J_{reg} = J(\vec{w},b) + \frac{\lambda}{2m}\sum_{j=1}^{n}w_j^2}$$
- Gradient of $w_j$ gets an extra $\frac{\lambda}{m}w_j$ | $b$ is *not* penalized
- $\lambda$ too large -> *Underfit* | too small -> *Overfit*

## Worked Example
- **Data**: $x = 1,2,3,4$ and $y = 0,0,1,1$, so $m=4$

- **One Gradient Descent Step** from $w=0, b=0$, with $\alpha = 0.1$:
    - Predictions all $0.5$ -> Errors $(f-y) = 0.5, 0.5, -0.5, -0.5$
    - $J = \log 2 = 0.693$
    - $\frac{\partial J}{\partial w} = \frac{0.5+1-1.5-2}{4} = -0.5$
    - $\frac{\partial J}{\partial b} = 0$
    - $w = 0.05$, $b = 0$ -> New $J = 0.671$ (went *down*)

## Multi-Class
- **One-vs-Rest**: Train one Model per Class, pick the *highest Probability*
- **Softmax**: One Model for all Classes, Probabilities add to 1, see [[Neural Networks]]

## How to Decide
- Output is a Category, Boundary is simple? -> Logistic Regression
- Complex Boundary? -> [[Decision Tree]] / [[Support Vector Machine]] / [[Neural Networks]]
- Imbalanced Data? -> Tune the Threshold, see [[Classification Models#Evaluation]]