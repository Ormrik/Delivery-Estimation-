# Dubai Food Delivery Time Prediction

## Overview

This project focuses on developing a machine learning regression model to predict food delivery times in Dubai. It uses delivery-related variables, including geographical area, delivery distance, traffic conditions, weather, order size and vehicle type, to estimate the time required to complete a delivery.

The primary objective is to develop a reliable predictive model while minimising Root Mean Squared Error (RMSE) and maintaining strong generalisation performance on unseen data.

## Project Objectives

- Develop a machine learning model for food delivery time prediction.
- Analyse the relationship between delivery conditions and completion times.
- Evaluate and compare multiple regression algorithms.
- Apply feature engineering to improve predictive performance.
- Optimise model hyperparameters to minimise prediction error.
- Evaluate model generalisation and identify potential overfitting.

## Dataset Description

The dataset contains delivery records with the following variables:

| Feature | Description |
|---|---|
| `area` | Geographical delivery area |
| `food_type` | Category of food ordered |
| `time_of_day` | Time of day the order was placed |
| `distance_km` | Delivery distance in kilometres |
| `items_in_order` | Number of items in the order |
| `traffic_level` | Traffic conditions during delivery |
| `weather` | Weather conditions |
| `vehicle_type` | Type of delivery vehicle |
| `delivery_time_min` | Actual delivery duration in minutes |

**Target Variable:** `delivery_time_min`

This project is structured as a supervised machine learning regression problem.

## Methodology

The project follows a structured machine learning workflow:

1. **Exploratory Data Analysis:** Examine dataset distributions, relationships, missing values, duplicates and potential outliers.
2. **Data Preprocessing:** Clean the dataset, handle missing values and encode categorical variables.
3. **Feature Engineering:** Investigate additional variables and feature interactions that may improve predictive performance.
4. **Model Development:** Train and compare multiple regression algorithms.
5. **Hyperparameter Optimisation:** Apply systematic parameter tuning and cross-validation.
6. **Model Evaluation:** Evaluate predictive performance using an independent test dataset.
7. **Model Deployment Preparation:** Save the selected model for future predictions.

## Machine Learning Algorithms

The following algorithms are investigated:

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- HistGradientBoosting Regressor
- XGBoost
- CatBoost

Models are compared to identify the most effective approach for this dataset.

## Model Evaluation

The primary evaluation metrics are:

| Metric | Description |
|---|---|
| RMSE | Measures prediction error while penalising larger errors. |
| MAE | Measures the average absolute prediction error. |
| R² | Measures the proportion of variance explained by the model. |

**Primary optimisation objective:** Minimise RMSE while maintaining generalisation performance and avoiding overfitting.

## Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Model development and evaluation |
| XGBoost | Gradient boosting |
| CatBoost | Gradient boosting with categorical feature support |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Joblib | Model serialisation |

## Project Status

**Status:** In Development

The project is currently focused on model development, performance comparison and optimisation. Final evaluation metrics and the selected model will be documented following experimentation.

## Contributors

**Ormrik — Sole Developer**

Responsible for the complete development of the project, including:

- Dataset analysis and preprocessing.
- Feature engineering.
- Machine learning implementation.
- Model training and optimisation.
- Performance evaluation and documentation.

## Project Objective

To investigate the application of machine learning techniques to real-world food delivery estimation and develop a predictive model that provides reliable delivery time estimates.
