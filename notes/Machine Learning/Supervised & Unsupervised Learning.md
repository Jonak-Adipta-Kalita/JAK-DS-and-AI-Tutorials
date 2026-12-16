# Supervised & Unsupervised Learning
- Two main paradigms of [[Machine Learning]], split by whether the training data has **labels**
- *Supervised*: training set of `(x, y)` pairs, learn the mapping $x \rightarrow y$
- *Unsupervised*: training set of only `x`, find structure in the data

## Supervised Learning
- Every input $x^{(i)}$ comes with the correct output $y^{(i)}$ (the `label`)
- Training set: $\{(x^{(1)}, y^{(1)}), ..., (x^{(m)}, y^{(m)})\}$, `m` = number of training examples
- Model learns $f(x) = \hat{y}$, then predicts $\hat{y}$ for **unseen** `x`
- Learning signal: compare $\hat{y}$ with `y`, reduce the loss

- Problem types:
    - [[Regression Models|Regression]]: `y` is a **continuous** number, infinitely many possible outputs (price, temperature)
    - [[Classification Models|Classification]]: `y` is a **discrete** category, small finite set of outputs (spam / not spam, cat / dog / bird)

- Example: given `(area, bedrooms)` of houses with known prices → predict the price of a new house

## Unsupervised Learning
- Training set has only $x^{(i)}$, no `y`
- No "right answer", the algorithm finds patterns by itself

- Problem types:
    - [[Clustering Models|Clustering]]: group similar data points
    - Anomaly Detection: find unusual data points (fraudulent transactions)
    - [[Dimensionality Reduction]]: compress many features into fewer, keeping the important information
    - Association: find items that occur together (bread → butter)

- Example: given purchase history of customers → find groups of similar customers

## Comparison

| | Supervised | Unsupervised |
|---|---|---|
| Data | Labeled `(x, y)` | Unlabeled `x` |
| Goal | Predict the label | Find hidden structure |
| Feedback | Direct (loss against `y`) | None |
| Evaluation | Compare with true labels | Harder, no ground truth |
| Problems | Regression, Classification | Clustering, Anomaly Detection, Dimensionality Reduction |

## How to Decide
- Do I have the correct answers (labels) for my data?
    - Yes → Supervised
        - `y` is a number → [[Regression Models|Regression]]
        - `y` is a category → [[Classification Models|Classification]]
    - No → Unsupervised
        - Want groups → [[Clustering Models|Clustering]]
        - Want fewer features → [[Dimensionality Reduction]]

## Other Paradigms
- *Semi-supervised*: small labeled set + large unlabeled set, used when labeling is expensive
- *Self-supervised*: labels generated from the data itself (mask a word, predict it)
- [[Reinforcement Learning]]: `agent` takes `actions` in an `environment`, learns from `rewards` / penalties (games, robots)
- Recommender Systems: predict what a user will like from past behavior