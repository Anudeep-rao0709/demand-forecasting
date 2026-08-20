# Power BI Dashboard — Setup Notes

## Data Import (Power Query)

1. Open Power BI Desktop → **Get Data** → **Text/CSV**
2. Select `output/monthly_kpi.csv`
3. In Power Query Editor:
   - Set `year` and `month` to **Whole Number**
   - Create a Date column: `= Date.From(#date([year], [month], 1))`
   - Rename it `report_date`
4. Close & Apply

## Key DAX Measures

```dax
-- Total Revenue
Total Revenue = SUM(monthly_kpi[total_revenue])

-- Fulfillment Rate %
Fulfillment Rate % = 
DIVIDE(
    SUM(monthly_kpi[total_sold]),
    SUM(monthly_kpi[total_demand]),
    0
) * 100

-- Stockout Units
Total Stockout Units = SUM(monthly_kpi[stockout_units])

-- MoM Revenue Change
MoM Revenue % = 
VAR CurrentMonth = [Total Revenue]
VAR PriorMonth   = CALCULATE([Total Revenue], DATEADD(monthly_kpi[report_date], -1, MONTH))
RETURN DIVIDE(CurrentMonth - PriorMonth, PriorMonth, 0) * 100

-- YoY Demand Growth
YoY Demand Growth % = 
VAR CurrentYear = CALCULATE(SUM(monthly_kpi[total_demand]), YEAR(TODAY()))
VAR PriorYear   = CALCULATE(SUM(monthly_kpi[total_demand]), YEAR(TODAY()) - 1)
RETURN DIVIDE(CurrentYear - PriorYear, PriorYear, 0) * 100
```

## Recommended Visuals

| Visual | Fields |
|--------|--------|
| Line chart | Axis: report_date, Values: total_demand, Forecast |
| Clustered bar | Axis: category, Values: total_revenue |
| Matrix | Rows: region, Columns: quarter, Values: fulfillment_rate |
| KPI card | Fulfillment Rate %, MoM Revenue %, Total Stockout Units |
| Slicer | category, region, year |
