# student-performance-neural-network
Binary classification of student pass/fail outcomes in R using neuralnet on standardized academic and study time features, with diagnostic evaluation of small sample performance.
# Student Pass/Fail Prediction Using an Artificial Neural Network (R)

## Overview
This project builds and evaluates a binary classification model using an Artificial Neural Network (ANN) in R (`neuralnet`) to predict whether a student passes (`Pass = 1`) or fails (`Pass = 0`) a course based on four quantitative academic and study variables.

## Dataset Description
- **Dataset:** `Student_Performance.csv` (200 observations, 5 variables).
- **Input Variables (Predictors):**
  - `MathScore`: Mathematics assessment score (continuous/numeric).
  - `ReadingScore`: Reading comprehension assessment score (continuous/numeric).
  - `WritingScore`: Writing and composition assessment score (continuous/numeric).
  - `StudyHours`: Study time dedicated to course material (numeric/discrete).
    - **Data Source:**  ([Google Drive Folder](https://drive.google.com/drive/folders/1qUOQMhppetWpI-5p3EQW_PADyKZ8Mv4S?usp=sharing))
- **Target Variable:**
  - `Pass`: Binary indicator (`1` = Pass, `0` = Fail).

## Methodology & Workflow
1. **Preprocessing:** Filtered for complete cases, converted `Pass` to numeric, and standardized predictor variables using `scale()`.
2. **Train/Test Split:** Split the dataset into a 70% training set (140 observations) and a 30% testing set (60 observations) using `set.seed(123)`.
3. **Model Training:** Fit a neural network with one hidden layer of 3 neurons (`hidden = 3`, `linear.output = FALSE`) using `neuralnet()`.
4. **Prediction & Evaluation:** Generated predicted probabilities on the test set (`compute()`), classified observations using a `0.5` threshold, and evaluated performance with a confusion matrix and accuracy.

## Results & Interpretation

### Confusion Matrix & Accuracy
- **True Negatives (TN):** `9` (predicted fail, actually failed)
- **True Positives (TP):** `20` (predicted pass, actually passed)
- **False Negatives (FN):** `16` (predicted fail, actually passed — Type II error)
- **False Positives (FP):** `15` (predicted pass, actually failed — Type I error)
- **Test Accuracy:** `48.33%` (`0.4833333`)

### Statistical & Diagnostic Interpretation
- A test accuracy of `48.33%` falls slightly below a 50% baseline, showing that this simple single-hidden-layer network with 3 neurons does not establish a strong or reliable classification boundary on this dataset.
- **Small sample size:** Neural networks generally need larger datasets and iterative tuning to generalize well; training on 140 observations limits how reliably the weights generalize to unseen data.
- **Training convergence:** Training stopped at `Steps: 500` with `Error: 13.496489`, indicating limited convergence/fit under this configuration.
- **Feature relationships:** Academic pass/fail outcomes may depend on non-linear or multi-factor relationships not well captured by a small network on these four features alone.

## Network Architecture
The diagram below illustrates the 4-input, 3-hidden-neuron, 1-output network structure, connection weights, and bias terms:

<img width="1666" height="1004" alt="Rplot copy" src="https://github.com/user-attachments/assets/f06536d0-ba33-40ea-b56c-939581c54e45" />


## Limitations & Next Steps
- Compare performance against simpler statistical models (such as logistic regression) on the same train/test split.
- Explore additional features, cross-validation, and alternative model architectures or regularization.

## How to Run
1. Place `Student_Performance.csv` inside `data/`.
2. Open the project folder in R/RStudio and run `scripts/neural_network_student.R`.
