# London Weather Mean Temperature Prediction

## Project Overview
This project aims to **predict the mean temperature in London, England** using machine learning models.  
We use multiple models including **Linear Regression**, **Decision Tree**, and **Random Forest**, and evaluate their performance using **Root Mean Squared Error (RMSE)**.  

All models, hyperparameters, and metrics are logged using **MLflow**.


## Dataset
- **File:** `london_weather.csv`
- **Description:** Daily weather data for London, including:
  - Date
  - Max/Min/Mean temperature
  - Cloud cover, Sunshine, Global radiation
  - Precipitation, Pressure, Snow depth
- **Source:** Local CSV file provided for the project.


## Project Steps

### 1. Data Preprocessing
- Converted `date` column to datetime format.
- Extracted `year` and `month` from date.
- Aggregated daily data to **monthly averages** for all weather metrics.
- Handled missing values:
  - Dropped rows with missing `mean_temp`.
  - Imputed missing feature values using **mean strategy**.
- Scaled features using **StandardScaler**.

### 2. Feature Selection
- **Input Features (X):**
  - `month`, `cloud_cover`, `sunshine`, `precipitation`, `pressure`, `global_radiation`
- **Target Variable (y):**
  - `mean_temp`

### 3. Model Training
- Split data into **training (67%)** and **testing (33%)** sets.
- Trained the following models for different `max_depth` values:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- Hyperparameter `max_depth` tested with values `[1, 2, 10]`.

### 4. Model Logging with MLflow
- Logged **each model**, **hyperparameters**, and **RMSE metrics**.
- Metrics logged:
  - `rmse_lr` → Linear Regression
  - `rmse_tr` → Decision Tree
  - `rmse_fr` → Random Forest
- Logged models can be **retrieved and tested** using MLflow.

### 5. Model Evaluation
- Calculated **RMSE** on the test set for each model.
- Best model selected based on **lowest RMSE** (goal: ≤ 3).


## How to Test / Predict
1. Find the **best `run_id`** from MLflow:

```python
experiment_results[['run_id', 'run_name', 'params.max_depth', 
                    'metrics.rmse_lr', 'metrics.rmse_tr', 'metrics.rmse_fr']]
