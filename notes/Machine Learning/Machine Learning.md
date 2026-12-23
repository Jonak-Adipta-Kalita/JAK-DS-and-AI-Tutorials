# Machine Learning
- "*It is about making a Computer find Patterns from **Data**, instead of us writing the Rules by hand*"

- **Traditional Programming**: *Data + Rules* -> *Answers*
- **Machine Learning**: *Data + Answers* -> *Rules* (these Rules are called the **Model**)

- **Terms Related**:
    - **Feature**: An *Input Variable* $x$ (like, Area of a House)
    - **Label / Target**: The *Output* we want to predict $y$ (like, Price of that House)
    - **Model**: A Function that maps Features to a Prediction -> $\boxed{\hat{y} = f(x)}$
    - **Training**: Adjusting the Model's Parameters, so Predictions get *closer to the Labels*
    - **Parameters**: Values the Model *learns by itself* (like, Weights)
    - **Hyperparameters**: Values *we set* before Training (like, Number of Clusters)
    - **Loss**: A Number telling *how wrong* the Model is -> Training tries to make it small

## Workflow
- *Collect Data* -> *Clean it* (Missing Values, Duplicates, Scaling) -> *Split it* -> *Train* -> *Tune* -> *Test* -> *Deploy*

## Train / Validation / Test
- **Train** (~70%): The Model *learns* from this
- **Validation** (~15%): To *tune* Hyperparameters and compare Models
- **Test** (~15%): The *final, honest Score*

- **\*** Test Set must stay *unseen* till the end
- **\*** Testing on the Training Data is meaningless, coz the Model could just *memorize* it

## Overfitting & Underfitting
- **Underfitting**: Model is *too simple* -> Bad on Train, bad on Test
- **Overfitting**: Model is *too complex* -> Great on Train, bad on Test (it memorized the Noise)
- **Goal**: A Model that **Generalizes**, i.e. does well on Data it *hasn't seen*

- **Bias**: Error from a Model being *too simple* (Underfitting)
- **Variance**: Error from a Model being *too sensitive* to the Training Data (Overfitting)
- **Bias-Variance Tradeoff**: Lowering one, usually raises the other

## Map of Contents
- -> [[Supervised & Unsupervised Learning]]
- -> [[Reinforcement Learning]] (Semi-Supervised also exists)
