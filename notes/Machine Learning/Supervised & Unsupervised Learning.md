# Supervised & Unsupervised Learning
## Supervised Learning
- Data has **labels**: every input `x` comes with the correct output `y`
- The model learns the mapping `x → y`, like a student learning with an answer key

- Two kinds of problems:
    - *Regression*: predict a **continuous** number (price, temperature, age)
    - *Classification*: predict a **category** (spam / not spam, cat / dog / bird)

- Example: given `(area, bedrooms)` of houses with known prices, predict the price of a new house

## Unsupervised Learning
- Data has **no labels**: only `x`, no `y`
- The model looks for structure on its own, like a student sorting a pile of unknown objects by similarity

- Common kinds of problems:
    - [[Clustering Models|Clustering]]: group similar data points together
    - [[Dimensionality Reduction]]: shrink many features into fewer, keeping the important information
    - Association: find items that occur together (e.g. people who buy bread also buy butter)

- Example: given purchase history of customers, find groups of similar customers

## Comparison

| | Supervised | Unsupervised |
|---|---|---|
| Data | Labeled `(x, y)` | Unlabeled `(x)` |
| Goal | Predict the label | Find hidden structure |
| Feedback | Direct (we know the right answer) | None |
| Evaluation | Easy, compare with true labels | Harder, no ground truth |
| Problems | Regression, Classification | Clustering, Dimensionality Reduction |

## How to Decide
- Do I have the correct answers for my data?
    - Yes → Supervised
        - Is the answer a number? → [[Regression Models|Regression]]
        - Is the answer a category? → [[Classification Models|Classification]]
    - No → Unsupervised

# Others
- *Semi-supervised*: a small part of the data is labeled, the rest is not

- *Reinforcement*: an `agent` takes actions in an environment and learns from `rewards` and penalties (games, robots)

- Just to know that these exist