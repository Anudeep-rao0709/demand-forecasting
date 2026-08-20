-- ============================================================
-- extract_demand.sql
-- Pulls 2+ years of demand data from the source DB for the forecasting model.
-- Author: Anudeep Ennamaneni
--
-- Note: had to add the rolling avg logic here in SQL because doing it
-- in Python on 5M+ rows was noticeably slow. Window functions handle it much faster.
-- ============================================================

-- base demand with date breakdowns
WITH base_demand AS (
    SELECT
        d.date,
        d.category,
        d.region,
        d.demand_units,
        d.units_sold,
        d.inventory,
        d.revenue,
        d.price_per_unit,
        EXTRACT(YEAR  FROM d.date)  AS year,
        EXTRACT(MONTH FROM d.date)  AS month,
        EXTRACT(DOW   FROM d.date)  AS day_of_week,   -- 0=Sun, 6=Sat
        EXTRACT(DOY   FROM d.date)  AS day_of_year,
        EXTRACT(WEEK  FROM d.date)  AS week_number,
        CASE
            WHEN EXTRACT(DOW FROM d.date) IN (0, 6) THEN 1
            ELSE 0
        END                          AS is_weekend,
        -- grouping into seasons for the ANOVA test downstream
        CASE
            WHEN EXTRACT(MONTH FROM d.date) IN (11, 12, 1) THEN 'Winter'
            WHEN EXTRACT(MONTH FROM d.date) IN (2, 3, 4)   THEN 'Spring'
            WHEN EXTRACT(MONTH FROM d.date) IN (5, 6, 7)   THEN 'Summer'
            ELSE 'Fall'
        END                          AS season
    FROM demand_records d
    WHERE d.date >= CURRENT_DATE - INTERVAL '2 years'
      AND d.demand_units IS NOT NULL
),

-- 7-day and 30-day rolling averages -- partitioned by category+region
-- so Electronics North doesn't bleed into Apparel South averages
rolling_avg AS (
    SELECT
        date,
        category,
        region,
        demand_units,
        AVG(demand_units) OVER (
            PARTITION BY category, region
            ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_7d,
        AVG(demand_units) OVER (
            PARTITION BY category, region
            ORDER BY date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_30d,
        -- lag features: what did demand look like 1 and 4 weeks ago?
        LAG(demand_units, 7)  OVER (PARTITION BY category, region ORDER BY date) AS demand_lag_7d,
        LAG(demand_units, 30) OVER (PARTITION BY category, region ORDER BY date) AS demand_lag_30d
    FROM base_demand
),

-- monthly rollup for trend analysis and Power BI KPI cards
monthly_agg AS (
    SELECT
        year,
        month,
        category,
        region,
        SUM(demand_units)   AS total_monthly_demand,
        SUM(revenue)        AS total_monthly_revenue,
        AVG(price_per_unit) AS avg_price,
        SUM(units_sold)     AS total_units_sold,
        AVG(inventory)      AS avg_inventory
    FROM base_demand
    GROUP BY year, month, category, region
)

-- final joined output for the Python forecasting model
SELECT
    b.*,
    r.rolling_avg_7d,
    r.rolling_avg_30d,
    r.demand_lag_7d,
    r.demand_lag_30d,
    m.total_monthly_demand,
    m.total_monthly_revenue
FROM base_demand      b
JOIN rolling_avg      r USING (date, category, region)
JOIN monthly_agg      m USING (year, month, category, region)
ORDER BY b.date, b.category, b.region;


-- ============================================================
-- KPI Summary Query -- this is what gets imported into Power BI
-- ROLLUP gives us subtotals at every level without writing 4 separate queries
-- ============================================================
SELECT
    year,
    month,
    category,
    region,
    SUM(demand_units)                                   AS total_demand,
    SUM(revenue)                                        AS total_revenue,
    SUM(units_sold)                                     AS total_sold,
    ROUND(SUM(units_sold)::NUMERIC / NULLIF(SUM(demand_units), 0) * 100, 2)
                                                        AS fulfillment_rate_pct,
    AVG(inventory)                                      AS avg_inventory,
    SUM(demand_units) - SUM(units_sold)                 AS stockout_units,
    ROUND(AVG(price_per_unit), 2)                       AS avg_price,
    SUM(revenue) / NULLIF(SUM(demand_units), 0)         AS revenue_per_unit
FROM demand_records
WHERE date >= CURRENT_DATE - INTERVAL '2 years'
GROUP BY ROLLUP (year, month, category, region)
ORDER BY year, month, category, region;
