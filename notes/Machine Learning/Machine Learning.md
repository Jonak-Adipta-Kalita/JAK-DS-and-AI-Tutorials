# Machine Learning
- Teaching a computer to find patterns from **data**, instead of writing the rules by hand
- Traditional Programming: `Data + Rules → Answers`
- Machine Learning: `Data + Answers → Rules` (the Rules are called the `model`)

## Key Terms
- **Feature**: an input variable, e.g. area of a house (also written as `x`)
- **Label** / **Target**: the output we want to predict, e.g. price of the house (also written as `y`)
- **Model**: the function that maps features to a prediction, $\hat{y} = f(x)$
- **Training**: adjusting the model's `parameters` so predictions get closer to the labels
- **Parameters**: values the model learns by itself (e.g. weights)
- **Hyperparameters**: values we set before training (e.g. number of clusters)
- **Loss**: a number telling how wrong the model is, training tries to make it small

## Workflow
- Collect data
- Clean it (missing values, duplicates, scaling)
- Split into Train / Validation / Test
- Pick a model and train it on the Train set
- Tune hyperparameters using the Validation set
- Evaluate once on the Test set (it must stay unseen until the end)
- Deploy

## Train / Validation / Test
- *Train* (~`70%`): the model learns from this
- *Validation* (~`15%`): used to tune and compare models
- *Test* (~`15%`): final, honest score
- If we test on the same data we trained on, the score is meaningless (the model could just memorize)

## Overfitting & Underfitting
- *Underfitting*: model is too simple, bad on Train and bad on Test
- *Overfitting*: model is too complex, great on Train but bad on Test (memorized the noise)
- *Goal*: a model that **generalizes**, i.e. does well on data it hasn't seen

- *Bias*: error from a model that is too simple (underfitting)
- *Variance*: error from a model that is too sensitive to the Train data (overfitting)
- *Bias-Variance Tradeoff*: lowering one usually raises the other

## Types of Machine Learning
- [[Supervised & Unsupervised Learning]]
- (Semi-supervised and [[Reinforcement Learning]] also exist)