# Machine Learning from Scratch: Supervised Learning

> k-nearest neighbours, logistic regression and linear regression, implemented in NumPy without a machine learning library.

## Overview

This is the first of two projects that predict gaming addiction from a gaming and mental health dataset. It classifies the addiction level and predicts the addiction score. The [second project](https://github.com/nehachak1/predictive-modelling-toolkit-2) covers neural networks and clustering.

## Features

- **k-nearest neighbours** for classification and regression, with Euclidean or Manhattan distance
- **Logistic regression** for several classes, using softmax and gradient descent
- **Linear regression** with optional ridge (L2) regularisation
- **Evaluation** with accuracy, macro F1-score and mean squared error
- **Plots** for choosing hyperparameters

## Tech Stack

Python, NumPy, Matplotlib

## How to Run

```bash
git clone https://github.com/nehachak1/predictive-modeling-toolkit-1.git
cd predictive-modeling-toolkit-1
pip install numpy matplotlib

# k-nearest neighbours
python main.py --task classification --method knn --K 5

# Logistic regression
python main.py --task classification --method logistic_regression --lr 0.01 --max_iters 1000

# Linear regression
python main.py --task regression --method linear_regression
```

Add `--show_plots` to see the validation plots, or `--test` to train on all the training data and evaluate on the test set. Run the tests with `python test_ms1.py`.

## Project Structure

```text
├── main.py             command-line entry point
├── src/
│   ├── methods/        knn, logistic_regression and linear_regression
│   └── utils.py        metrics and normalisation
├── data/               dataset
└── test_ms1.py         tests
```

## Team

- **Neha Chakraborty:** logistic regression, data processing and the main script, including plots
- **Alexis Cazal**
- **Aurélien Néctoux**

## Course Context

Built for **CS-233 Introduction to Machine Learning** at EPFL (milestone 1).
