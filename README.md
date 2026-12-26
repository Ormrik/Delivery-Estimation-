# Dubai Food Delivery Time Prediction

This project predicts food delivery time in minutes using a cleaned and
validated delivery dataset. It compares multiple regression models,
performs cross-validation and hyperparameter tuning, and provides a
Streamlit prediction interface.

## Streamlit app

Run locally:

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

For Streamlit Community Cloud, use:

- Repository: `Ormrik/Delivery-Estimation-`
- Main file path: `streamlit_app.py`
- Python dependencies: `requirements.txt`

## Dataset features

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

## Methodology

The project includes exploratory analysis, duplicate and invalid-value
handling, categorical normalization, missing-value imputation, one-hot
encoding, model comparison, cross-validation, randomized hyperparameter
tuning, feature-interaction testing and final held-out test evaluation.

The identifier `order_id` is excluded because it has no genuine predictive
value.

## Models evaluated

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- HistGradientBoosting Regressor
- XGBoost, when installed
- CatBoost, when installed

## Final model

HistGradientBoosting was selected using the lowest optimised
cross-validation RMSE.

Held-out test results:

| Metric | Result |
|---|---:|
| RMSE | 6.6376 minutes |
| MAE | 4.6778 minutes |
| R-squared | 0.6838 |

The held-out test metrics describe overall performance and should not be
interpreted as a guarantee for every individual order.

## Files

- `streamlit_app.py`: Streamlit prediction interface
- `train_delivery_models.py`: Data pipeline, model comparison and tuning
- `final_evaluation.py`: Final test evaluation and prediction function
- `best_delivery_time_model.joblib`: Saved trained model
- `dubai_food_delivery_time.csv`: Source dataset
- `requirements.txt`: Deployment dependencies
