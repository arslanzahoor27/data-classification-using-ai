# Data Classification Using AI

A supervised machine learning pipeline built to classify tabular data using the classic Iris dataset. This project marks the transition from hardcoded heuristic rules to true algorithmic pattern recognition. The machine derives its own logic from historical data.

## What This Project Does
Instead of using `if/else` statements to guess a flower's species, this model:
* Takes raw measurements (sepal length, petal width, etc.).
* Scales the data to ensure mathematical fairness.
* Uses the K-Nearest Neighbors (KNN) algorithm to find patterns.
* Predicts the exact species of unseen data with high accuracy.

## How to Run This Project (Step-by-Step)

You can run this entire machine learning pipeline on your local machine in less than 2 minutes.

**Step 1: Clone the Repository**
Open your terminal and download the code:
`git clone https://github.com/arslanzahoor27/data-classification-using-ai.git`

**Step 2: Navigate to the Folder**
`cd data-classification-using-ai`

**Step 3: Install Required Dependencies**
The code requires Scikit-Learn and Pandas to process the data. Install them using pip:
`python -m pip install scikit-learn pandas`

**Step 4: Execute the Model**
Run the main Python file to see the model train and predict in real time:
`python classifier_model.py`

## Core Architecture
* **Data Preprocessing:** Implemented proper 80/20 Train/Test splitting to prevent model memorization (overfitting).
* **Feature Scaling:** Applied `StandardScaler`. Strict separation of `fit_transform` (on training data) and `transform` (on test data) was maintained to absolutely prevent data leakage.
* **Evaluation Metrics:** Bypassed the "accuracy mirage" by evaluating the model using a **Confusion Matrix** and **F1 Score** to guarantee precision and recall balance.

## Results Output
When you run the code, you will see a perfect classification result:
* **F1 Score:** 1.0000 
* *Note: The perfect F1 score indicates optimal pattern recognition on this specific, balanced benchmark dataset. The architecture is built to gracefully handle messier, real-world data.*
