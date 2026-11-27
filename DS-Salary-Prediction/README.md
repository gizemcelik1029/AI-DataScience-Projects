# Data Science Salary Prediction with Artificial Neural Networks (ANN)

An end-to-end machine learning and deep learning project built to analyze global data science salary trends and predict compensation using an Artificial Neural Network (ANN) regression model.

## Project Overview
This project explores the `ds_salaries[1]` dataset to uncover how factors such as experience level, company size, employment type, and remote work ratios impact salaries in the data science industry. After thorough exploratory data analysis (EDA) and feature engineering, a TensorFlow/Keras neural network is trained and serialized for future inference.

## Key Pipeline Steps
* **Data Cleaning & Preprocessing:** Handled missing values and removed extreme salary anomalies using the Interquartile Range (IQR) outlier detection method.
* **Feature Engineering:** Created location-matching features (comparing employee residence with company location) and applied ordinal/hierarchical encoding to categorical variables such as experience level and company size.
* **Exploratory Data Analysis (EDA):** Visualized salary distributions across 9 different variables using multi-plot visualization matrices (Matplotlib & Seaborn).
* **Model Architecture & Training:** Built and trained a multi-layer Artificial Neural Network (ANN) regression model using TensorFlow/Keras.
* **Model Serialization:** Exported the trained model and preprocessing artifacts using `pickle` for deployment readiness.

## Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Deep Learning:** TensorFlow / Keras
* **Environment:** Google Colab / Jupyter Notebook

## Repository Structure
```text
├── ds_salaries_model.ipynb   # Main notebook containing EDA, preprocessing, and ANN training
├── ds_salaries[1].csv           # Dataset used for training and evaluation
└── README.md                 # Project documentation