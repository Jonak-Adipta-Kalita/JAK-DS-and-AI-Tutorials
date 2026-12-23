# Classification Models
- "*A [[Supervised & Unsupervised Learning|Supervised]] Problem, where we predict a **Category (Class)** from a small finite set*"
- **Example**: Email -> spam / not spam

- **Types**:
    - **Binary**: 2 Classes, usually 0 / 1
    - **Multi-Class**: More than 2 Classes, *exactly 1* per Input
    - **Multi-Label**: *Several* Classes per Input (a Movie tagged action *and* comedy)

## How a Classifier Predicts
- Model gives a *Probability*, $P(y=1|x)$
- A **Threshold** converts it into a Class -> $\boxed{P \geq 0.5 \implies 1, \text{ else } 0}$
- Moving the Threshold *trades FP against FN*

- **Decision Boundary**: Where the Model switches Class
    - For a Linear Model $z = w \cdot x + b$, it is $z = 0$, see [[Logistic Regression#Decision Boundary]]

- **\*** Why not Linear Regression? Unbounded Outputs, and Outliers shift the Boundary -> Use [[Logistic Regression]] (Sigmoid, Output in $(0, 1)$)

## Evaluation

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actually Positive** | TP | FN (Miss) |
| **Actually Negative** | FP (False Alarm) | TN |

- **Accuracy**: $\boxed{\frac{TP+TN}{TP+TN+FP+FN}}$ -> When Classes are *Balanced*
- **Precision**: $\boxed{\frac{TP}{TP+FP}}$ -> When *FP is costly* (Spam Filter)
- **Recall**: $\boxed{\frac{TP}{TP+FN}}$ -> When *FN is costly* (Disease Detection)
- **F1**: $\boxed{2 \times \frac{P \times R}{P+R}}$ -> When you need *both* (Harmonic Mean of P and R)

- Raise the Threshold -> *Higher Precision, Lower Recall* (and the reverse on lowering)

- **\*** For *Imbalanced Data*, Accuracy lies to you
    - 99% Data is "not fraud" -> Always saying "not fraud" gives 99% Accuracy, with *0 Frauds caught*

- **Example**: TP = 40, FP = 10, FN = 20, TN = 30
    - $\text{Accuracy} = \frac{70}{100} = 0.70$
    - $\text{Precision} = \frac{40}{50} = 0.80$
    - $\text{Recall} = \frac{40}{60} = 0.67$
    - $F1 = 2 \times \frac{0.80 \times 0.67}{0.80+0.67} = 0.73$

## How to Decide
- Which Mistake is worse?
    - False Alarm (FP) -> Precision
    - Miss (FN) -> Recall
    - Both -> F1
- Balanced Data? -> Accuracy is fine, else Precision / Recall / F1
- $y$ is a Number? -> [[Regression Models]]

## Map of Contents
- -> [[Logistic Regression]]
- -> [[K-Nearest Neighbors]]
- -> [[Decision Tree]] / [[Random Forest]]
- -> [[Support Vector Machine]]
- -> [[Naive Bayes]]
- -> [[Neural Networks]]
