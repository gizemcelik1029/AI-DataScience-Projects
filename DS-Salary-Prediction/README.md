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

## Repository Structure ## Visualizations
```text
├── ds_salaries_model.ipynb   # Main notebook containing EDA, preprocessing, and ANN training
├── ds_salaries[1].csv           # Dataset used for training and evaluation
└── README.md                 # Project documentation
```

## Visualizations

<img width="835" height="818" alt="Ekran görüntüsü 2026-06-03 025135" src="https://github.com/user-attachments/assets/64609cf0-28b7-4c6c-88b3-1bd6511d3b60" />
<img width="750" height="298" alt="Ekran görüntüsü 2026-11-27 225036" src="https://github.com/user-attachments/assets/db1b1ef2-7bf6-40be-8174-12074704edd7" />
<img width="1071" height="599" alt="Ekran görüntüsü 2026-06-01 054547" src="https://github.com/user-attachments/assets/e7125e5e-63b8-4c5f-8264-8daa40cbb9f4" />
<img width="2752" height="1536" alt="9grafik" src="https://github.com/user-attachments/assets/3dba52a9-bca3-4f62-bb2f-386377584c01" />
<img width="738" height="672" alt="Ekran görüntüsü 2026-05-31 044301" src="https://github.com/user-attachments/assets/802bedc8-a597-4a00-a424-7e4c32b50f22" />
