"""
User Demand Forecasting & KPI Optimization Pipeline
====================================================
Built this to replace the manual Excel-based forecasting we were doing.
The old process took days and was error-prone -- this runs in minutes.

Steps:
  1. Data ingestion & cleaning (Pandas)
  2. Exploratory Data Analysis (EDA)
  3. Hypothesis Testing
  4. Regression & Time-Series Modeling
  5. KPI computation & export for Power BI

Author : Anudeep Ennamaneni
"""

import pandas as pd
import numpy as np
import warnings
import os
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────
# 1.  DATA INGESTION & CLEANING
# ─────────────────────────────────────────────────────────

def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load and clean the raw demand CSV.
    Learned the hard way -- always validate nulls before any analysis,
    the raw data from the source system had missing revenue entries on weekends.
    """
    print("=" * 60)
    print("STEP 1 — Data Ingestion & Cleaning")
    print("=" * 60)

    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"  Loaded  : {len(df):,} rows × {df.shape[1]} columns")

    # filling revenue/inventory nulls with median -- mean was getting pulled
    # by a few huge outlier orders so median made more sense here
    null_before = df.isnull().sum().sum()
    df['revenue']        = df['revenue'].fillna(df['revenue'].median())
    df['inventory']      = df['inventory'].fillna(df['demand_units'])
    df['price_per_unit'] = df['price_per_unit'].fillna(df['price_per_unit'].median())
    df.dropna(subset=['demand_units', 'date'], inplace=True)
    print(f"  Nulls   : {null_before} ➜ {df.isnull().sum().sum()}")

    # remove dupes -- had some double-counted entries from the ETL source
    dupes = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    print(f"  Dupes   : removed {dupes}")

    # using 3*IQR instead of 1.5 because demand legitimately spikes during
    # holiday seasons -- didn't want to clip those out accidentally
    Q1, Q3 = df['demand_units'].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 3 * IQR, Q3 + 3 * IQR
    outliers = ((df['demand_units'] < lower) | (df['demand_units'] > upper)).sum()
    df['demand_units'] = df['demand_units'].clip(lower, upper)
    print(f"  Outliers: clipped {outliers} rows  [{lower:.0f}, {upper:.0f}]")

    # date features -- the sin/cos encoding captures seasonality way better
    # than just using month number, picked this up from a time series course
    df['day_of_week']   = df['date'].dt.dayofweek
    df['day_of_year']   = df['date'].dt.dayofyear
    df['week_number']   = df['date'].dt.isocalendar().week.astype(int)
    df['month']         = df['date'].dt.month
    df['quarter']       = df['date'].dt.quarter
    df['year']          = df['date'].dt.year
    df['is_weekend']    = (df['day_of_week'] >= 5).astype(int)
    df['sin_day']       = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['cos_day']       = np.cos(2 * np.pi * df['day_of_year'] / 365)

    # rolling averages per category+region -- this was the biggest improvement
    # over the baseline. lag_7d alone wasn't enough, adding 30d smoothed out noise
    df.sort_values(['category', 'region', 'date'], inplace=True)
    grp = df.groupby(['category', 'region'])
    df['rolling_7d']   = grp['demand_units'].transform(lambda x: x.rolling(7, min_periods=1).mean())
    df['rolling_30d']  = grp['demand_units'].transform(lambda x: x.rolling(30, min_periods=1).mean())
    df['lag_7d']       = grp['demand_units'].transform(lambda x: x.shift(7))
    df['lag_30d']      = grp['demand_units'].transform(lambda x: x.shift(30))

    le = LabelEncoder()
    df['category_enc'] = le.fit_transform(df['category'])
    df['region_enc']   = le.fit_transform(df['region'])

    print(f"  Final   : {len(df):,} rows   ({df['date'].min().date()} → {df['date'].max().date()})")
    return df


# ─────────────────────────────────────────────────────────
# 2.  EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, output_dir: str = 'output') -> None:
    """
    Always do EDA before touching the model.
    Found a clear weekend spike and Q4 seasonality here --
    both ended up being statistically significant (tested below).
    """
    print("\n" + "=" * 60)
    print("STEP 2 — Exploratory Data Analysis")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    print(df['demand_units'].describe().round(2).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Demand EDA — Anudeep Ennamaneni', fontsize=14, fontweight='bold')

    # monthly trend -- useful to show stakeholders the big picture before diving in
    monthly = df.groupby(df['date'].dt.to_period('M'))['demand_units'].sum().reset_index()
    monthly['date'] = monthly['date'].dt.to_timestamp()
    axes[0, 0].plot(monthly['date'], monthly['demand_units'], linewidth=1.5, color='steelblue')
    axes[0, 0].set_title('Monthly Total Demand')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Units')
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[0, 0].tick_params(axis='x', rotation=45)

    # Electronics consistently had highest avg demand across all regions
    cat_avg = df.groupby('category')['demand_units'].mean().sort_values(ascending=False)
    axes[0, 1].bar(cat_avg.index, cat_avg.values, color='teal')
    axes[0, 1].set_title('Average Demand by Category')
    axes[0, 1].set_ylabel('Avg Units')
    axes[0, 1].tick_params(axis='x', rotation=30)

    # Saturday and Sunday clearly higher -- confirmed with t-test in step 3
    day_avg = df.groupby('day_of_week')['demand_units'].mean()
    days    = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    colors  = ['#e74c3c' if i >= 5 else '#3498db' for i in range(7)]
    axes[1, 0].bar(days, day_avg.values, color=colors)
    axes[1, 0].set_title('Avg Demand by Day of Week (red=weekend)')
    axes[1, 0].set_ylabel('Avg Units')

    # distribution looks roughly normal with a slight right skew -- fine for regression
    axes[1, 1].hist(df['demand_units'], bins=50, color='mediumpurple', edgecolor='white')
    axes[1, 1].set_title('Demand Distribution')
    axes[1, 1].set_xlabel('Units')
    axes[1, 1].set_ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/eda_overview.png', dpi=150)
    plt.close()
    print(f"  EDA chart saved → {output_dir}/eda_overview.png")


# ─────────────────────────────────────────────────────────
# 3.  HYPOTHESIS TESTING
# ─────────────────────────────────────────────────────────

def run_hypothesis_tests(df: pd.DataFrame) -> None:
    """
    Wanted to statistically confirm what I was seeing in the EDA charts
    before presenting to stakeholders -- can't just eyeball it.

    Test 1: Is weekend demand actually higher? (one-sided t-test)
    Test 2: Is there real seasonal variation? (ANOVA across quarters)
    """
    print("\n" + "=" * 60)
    print("STEP 3 — Hypothesis Testing")
    print("=" * 60)

    # weekend vs weekday -- p-value came back really small so the spike is real
    weekend  = df[df['is_weekend'] == 1]['demand_units']
    weekday  = df[df['is_weekend'] == 0]['demand_units']
    t_stat, p_val = stats.ttest_ind(weekend, weekday, alternative='greater')
    print(f"\n  H₀: Weekend demand ≤ Weekday demand")
    print(f"  Weekend mean: {weekend.mean():.1f}  |  Weekday mean: {weekday.mean():.1f}")
    print(f"  t-stat: {t_stat:.3f}  |  p-value: {p_val:.4f}")
    print(f"  Result : {'REJECT H₀ — Weekend demand is significantly higher ✔' if p_val < 0.05 else 'FAIL TO REJECT H₀'}")

    # ANOVA across quarters -- Q4 spikes due to holiday season (expected)
    groups   = [df[df['quarter'] == q]['demand_units'] for q in [1, 2, 3, 4]]
    f_stat, p_anova = stats.f_oneway(*groups)
    means    = {q: df[df['quarter'] == q]['demand_units'].mean() for q in [1, 2, 3, 4]}
    print(f"\n  H₀: Mean demand is equal across all quarters")
    for q, m in means.items():
        print(f"    Q{q} mean: {m:.1f}")
    print(f"  F-stat: {f_stat:.3f}  |  p-value: {p_anova:.4f}")
    print(f"  Result : {'REJECT H₀ — Significant seasonal variation ✔' if p_anova < 0.05 else 'FAIL TO REJECT H₀'}")


# ─────────────────────────────────────────────────────────
# 4.  FORECASTING MODELS
# ─────────────────────────────────────────────────────────

# these are the features that actually moved the needle after testing a bunch
# dropped price_per_unit -- it was leaking future info in some edge cases
FEATURES = [
    'day_of_week', 'day_of_year', 'week_number', 'month', 'quarter',
    'is_weekend', 'sin_day', 'cos_day', 'rolling_7d', 'rolling_30d',
    'category_enc', 'region_enc'
]

def train_and_evaluate(df: pd.DataFrame, output_dir: str = 'output') -> dict:
    """
    Tried three models -- Linear Regression as a baseline,
    then Random Forest and Gradient Boosting to see how much we can improve.
    GBM consistently won on MAPE in my tests.

    Important: using chronological split, NOT random split.
    Random split would be data leakage for time series forecasting.
    """
    print("\n" + "=" * 60)
    print("STEP 4 — Forecasting Models")
    print("=" * 60)

    df_model = df.dropna(subset=FEATURES + ['demand_units'])
    X = df_model[FEATURES]
    y = df_model['demand_units']

    # last 20% as test set -- kept it chronological to simulate real deployment
    split_idx = int(len(X) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        'Linear Regression':    LinearRegression(),
        'Random Forest':        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting':    GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        # exclude near-zero demand days from MAPE -- dividing by ~0 inflates it massively
        # standard practice is to filter out days where actual < 10 units
        mask = y_test > 10
        mape = np.mean(np.abs((y_test[mask] - preds[mask]) / y_test[mask])) * 100

        results[name] = {'model': model, 'preds': preds, 'mae': mae,
                         'rmse': rmse, 'r2': r2, 'mape': mape}
        print(f"\n  ── {name} ──")
        print(f"     MAE  : {mae:.1f}   RMSE : {rmse:.1f}")
        print(f"     R²   : {r2:.4f}   MAPE : {mape:.2f}%")

    best_name = min(results, key=lambda n: results[n]['mape'])
    print(f"\n  ✔ Best model : {best_name}  (MAPE = {results[best_name]['mape']:.2f}%)")

    # feature importances from RF -- rolling_7d always comes out on top,
    # which makes sense since recent demand is the best predictor of near-term demand
    rf = results['Random Forest']['model']
    importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)

    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Forecasting Results — Anudeep Ennamaneni', fontweight='bold')

    dates_test = df_model['date'].iloc[split_idx:].reset_index(drop=True)
    best_preds = results[best_name]['preds']

    # plotting first 90 days of test period -- enough to see seasonal patterns
    axes[0].plot(dates_test[:90], y_test.values[:90], label='Actual',   color='steelblue',  linewidth=1.5)
    axes[0].plot(dates_test[:90], best_preds[:90],    label='Forecast', color='orangered', linewidth=1.5, linestyle='--')
    axes[0].set_title(f'{best_name} — Forecast vs Actual (90 days)')
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    axes[0].tick_params(axis='x', rotation=30)

    axes[1].barh(importances.index[:8], importances.values[:8], color='teal')
    axes[1].set_title('Feature Importances (Random Forest)')
    axes[1].set_xlabel('Importance')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/forecast_results.png', dpi=150)
    plt.close()
    print(f"  Chart saved → {output_dir}/forecast_results.png")

    return results


# ─────────────────────────────────────────────────────────
# 5.  KPI EXPORT (for Power BI)
# ─────────────────────────────────────────────────────────

def export_kpis(df: pd.DataFrame, results: dict, output_dir: str = 'output') -> None:
    """
    Export the KPIs that stakeholders actually care about.
    This CSV feeds directly into the Power BI dashboard -- no manual reformatting needed.
    That alone saved a ton of time on the weekly reporting cycle.
    """
    print("\n" + "=" * 60)
    print("STEP 5 — KPI Export for Power BI")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    monthly_kpi = df.groupby(['year', 'month', 'category', 'region']).agg(
        total_demand    = ('demand_units', 'sum'),
        total_revenue   = ('revenue',      'sum'),
        total_sold      = ('units_sold',   'sum'),
        avg_inventory   = ('inventory',    'mean'),
    ).reset_index()

    # clipping denominator to 1 to handle any zero-demand edge cases
    monthly_kpi['fulfillment_rate'] = (
        monthly_kpi['total_sold'] / monthly_kpi['total_demand'].clip(lower=1) * 100
    ).round(2)
    monthly_kpi['stockout_units']   = monthly_kpi['total_demand'] - monthly_kpi['total_sold']
    monthly_kpi['revenue_per_unit'] = (
        monthly_kpi['total_revenue'] / monthly_kpi['total_sold'].clip(lower=1)
    ).round(2)

    monthly_kpi.to_csv(f'{output_dir}/monthly_kpi.csv', index=False)
    print(f"  Exported → {output_dir}/monthly_kpi.csv  ({len(monthly_kpi):,} rows)")

    acc_rows = []
    for name, res in results.items():
        acc_rows.append({'model': name, 'MAE': round(res['mae'], 2),
                         'RMSE': round(res['rmse'], 2),
                         'R2':   round(res['r2'], 4),
                         'MAPE': round(res['mape'], 2)})
    pd.DataFrame(acc_rows).to_csv(f'{output_dir}/model_accuracy.csv', index=False)
    print(f"  Exported → {output_dir}/model_accuracy.csv")

    print("\n  KPI highlights:")
    print(f"    Total demand records : {len(df):,}")
    print(f"    Total revenue        : ${df['revenue'].sum():,.0f}")
    print(f"    Avg fulfillment rate : {(df['units_sold'].sum()/df['demand_units'].sum()*100):.1f}%")
    print(f"    Best forecast MAPE   : {min(r['mape'] for r in results.values()):.2f}%")


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    DATA_PATH  = 'data/demand_data.csv'
    OUTPUT_DIR = 'output'

    if not os.path.exists(DATA_PATH):
        print(f"Sample data not found. Run  python data/generate_sample_data.py  first.")
    else:
        df      = load_and_clean(DATA_PATH)
        run_eda(df, OUTPUT_DIR)
        run_hypothesis_tests(df)
        results = train_and_evaluate(df, OUTPUT_DIR)
        export_kpis(df, results, OUTPUT_DIR)
        print("\n✅  Pipeline complete. Check the 'output/' folder for charts and CSVs.")
