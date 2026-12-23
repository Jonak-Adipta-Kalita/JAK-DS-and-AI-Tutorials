# Supervised & Unsupervised Learning
- The 2 main types of [[Machine Learning]], split by *whether the Training Data has **Labels***

## Supervised Learning
- "*Every Input $x^{(i)}$ comes with its correct Output $y^{(i)}$, and the Model learns the mapping $x \to y$*"

- **Training Set**: $\{(x^{(1)}, y^{(1)}), \ldots, (x^{(m)}, y^{(m)})\}$ where, $m$ = Number of Training Examples
- Learns $\boxed{\hat{y} = f(x)}$ -> then predicts for **unseen** $x$
- **Learning Signal**: Compare $\hat{y}$ with $y$, and reduce the Loss

- **Types**:
    - [[Regression Models|Regression]] -> $y$ is a *Continuous Number* (Price, Temperature)
    - [[Classification Models|Classification]] -> $y$ is a *Discrete Category* (spam / not spam, cat / dog / bird)

- **Example**: (Area, Bedrooms) of Houses with known Prices -> Predict Price of a new House

## Unsupervised Learning
- "*Only $x^{(i)}$ is given, no $y$, and the Algorithm finds Structure by itself*"
- There is *no "Right Answer"* here

- **Types**:
    - [[Clustering Models|Clustering]] -> Group similar Data Points
    - **Anomaly Detection** -> Find unusual ones (Fraud Transactions)
    - [[Dimensionality Reduction]] -> Squeeze many Features into fewer, keeping the important info
    - **Association** -> Items that occur together (bread -> butter)

- **Example**: Purchase History of Customers -> Groups of similar Customers

## Comparison
- **Data**: *Labeled* $(x, y)$ vs *Unlabeled* $x$
- **Goal**: *Predict the Label* vs *Find Hidden Structure*
- **Feedback**: *Direct* (Loss against $y$) vs *None*
- **Evaluation**: *Compare with true Labels* vs *Harder, no Ground Truth*

## How to Decide
- Do I have Labels for my Data?
    - **Yes** -> Supervised
        - $y$ is a Number -> [[Regression Models|Regression]]
        - $y$ is a Category -> [[Classification Models|Classification]]
    - **No** -> Unsupervised
        - Want Groups -> [[Clustering Models|Clustering]]
        - Want fewer Features -> [[Dimensionality Reduction]]

## Other Types
- **Semi-Supervised**: *Small Labeled* + *Large Unlabeled* Set, when Labeling is expensive
- **Self-Supervised**: Labels are made from the Data itself (hide a word, predict it)
- [[Reinforcement Learning]]: An *Agent* takes *Actions* in an *Environment*, learns from *Rewards / Penalties* (Games, Robots)
- **Recommender Systems**: Predict what a User will like, from past behavior
