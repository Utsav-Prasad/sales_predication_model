# forecast_template.py
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
from math import sqrt

# ------------- Helpers -------------
def create_time_features(df, date_col='date'):
    df[date_col] = pd.to_datetime(df[date_col])
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['quarter'] = df[date_col].dt.quarter
    df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
    return df

def create_lag_roll_features(df, target='sales', lags=[1,2,3,6,12], windows=[3,6,12]):
    df = df.sort_values('date').copy()
    for lag in lags:
        df[f'{target}_lag_{lag}'] = df[target].shift(lag)
    for w in windows:
        df[f'{target}_roll_mean_{w}'] = df[target].shift(1).rolling(w).mean()
        df[f'{target}_roll_std_{w}'] = df[target].shift(1).rolling(w).std()
    return df

def train_val_split_timewise(df, train_end_idx):
    train = df.iloc[:train_end_idx].dropna()
    val = df.iloc[train_end_idx:].dropna()
    return train, val

# ------------- Load data -------------
df = pd.read_csv('sales.csv')   # columns: date, sales, promo, price, ...
df = create_time_features(df, 'date')
df = create_lag_roll_features(df, target='sales')

# optional: encode categorical features
# df = pd.get_dummies(df, columns=['quarter'], drop_first=True)

# drop rows with NA from lagging
df = df.sort_values('date').reset_index(drop=True)

# define features and target
EXCLUDE = ['date', 'sales']
features = [c for c in df.columns if c not in EXCLUDE]

# ------------- Time series CV (expanding window) -------------
tscv = TimeSeriesSplit(n_splits=5)
scores = []
models = []

X = df[features].values
y = df['sales'].values

split_i = 0
for train_index, test_index in tscv.split(X):
    split_i += 1
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # LightGBM
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        objective='regression'
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=50,
        verbose=False
    )

    y_pred = model.predict(X_test, num_iteration=model.best_iteration_)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = sqrt(mean_squared_error(y_test, y_pred))
    scores.append({'split': split_i, 'mae': mae, 'rmse': rmse})
    models.append(model)
    print(f"Split {split_i} — MAE: {mae:.2f}, RMSE: {rmse:.2f}")

print("CV scores:", pd.DataFrame(scores).describe())

# ------------- Train final model on full history -------------
final_model = lgb.LGBMRegressor(
    n_estimators=2000, learning_rate=0.05, num_leaves=31
)
# drop NA rows (due to lags)
train_full = df.dropna()
final_model.fit(train_full[features], train_full['sales'])

# ------------- Forecast future months -------------
# To forecast future months you MUST supply future external features (promo, price, etc.)
# Example: build a future dataframe for next 6 months
last_date = df['date'].max()
future = []
for m in range(1, 7):  # next 6 months
    future_date = (last_date + pd.DateOffset(months=m)).replace(day=1)
    future.append({'date': future_date})
future_df = pd.DataFrame(future)
future_df = create_time_features(future_df, 'date')

# Put placeholders for external variables (you should replace with real forecasts/scenarios)
for col in ['promo', 'price', 'ad_spend']:
    if col in df.columns:
        future_df[col] = df[col].iloc[-1]  # naive: carry last known value

# for lags & rolling features, we must create them by appending to historical df and iterating
hist_and_future = pd.concat([df, future_df], sort=False).reset_index(drop=True)
hist_and_future = create_lag_roll_features(hist_and_future, 'sales')
hist_and_future = create_time_features(hist_and_future, 'date')  # ensure consistent
# pick rows corresponding to future
future_ready = hist_and_future[hist_and_future['date'] > last_date].copy()
future_ready = future_ready.fillna(method='ffill')  # careful: validate this for your case

preds = final_model.predict(future_ready[features])
future_ready['forecast'] = preds
print(future_ready[['date','forecast']])
