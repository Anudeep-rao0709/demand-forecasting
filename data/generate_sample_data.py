"""
Generate sample demand dataset for the forecasting pipeline.
Run this first before running forecasting_pipeline.py.

I built this to simulate what our actual source data looked like --
2 years of daily demand across product categories and regions.
The seasonality and weekend patterns here mirror what I saw in the real data.

Author: Anudeep Ennamaneni
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

# two full years -- enough history to capture seasonal patterns reliably
start_date = datetime(2022, 1, 1)
end_date   = datetime(2023, 12, 31)
date_range = pd.date_range(start=start_date, end=end_date, freq='D')

categories = ['Electronics', 'Apparel', 'Home & Garden', 'Sports', 'Toys']
regions    = ['North', 'South', 'East', 'West', 'Central']

records = []
for date in date_range:
    for category in categories:
        for region in regions:
            day_of_year  = date.dayofyear
            # slow upward trend over the 2-year period
            trend        = 0.05 * (date - start_date).days
            # sine wave captures the annual seasonal cycle
            seasonality  = 200 * np.sin(2 * np.pi * day_of_year / 365)
            # weekends genuinely spike -- confirmed this against the real data
            weekend_bump = 50 if date.weekday() >= 5 else 0
            base_demand  = {
                'Electronics':  500, 'Apparel':      350, 'Home & Garden': 280,
                'Sports':       220, 'Toys':         180
            }[category]
            noise   = np.random.normal(0, 30)
            demand  = max(0, int(base_demand + trend + seasonality + weekend_bump + noise))

            revenue      = round(demand * np.random.uniform(15, 120), 2)
            inventory    = int(demand * np.random.uniform(0.8, 1.5))
            # units sold can't exceed available inventory
            units_sold   = min(demand, inventory)

            records.append({
                'date':           date.strftime('%Y-%m-%d'),
                'category':       category,
                'region':         region,
                'demand_units':   demand,
                'units_sold':     units_sold,
                'inventory':      inventory,
                'revenue':        revenue,
                'price_per_unit': round(revenue / max(units_sold, 1), 2),
                'day_of_week':    date.strftime('%A'),
                'month':          date.month,
                'quarter':        f'Q{(date.month - 1) // 3 + 1}',
                'year':           date.year,
            })

df = pd.DataFrame(records)
df.to_csv('data/demand_data.csv', index=False)
print(f"Generated {len(df):,} rows of demand data.")
print(df.head())
