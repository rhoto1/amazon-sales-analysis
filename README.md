# Amazon E-Commerce Sales Analysis

> Uncovering revenue drivers, discount strategies, and regional buying patterns across 50,000 orders

![Monthly Revenue by Category](outputs/charts/chart01_monthly_revenue_stacked_area.png)

## Overview

Comprehensive analysis of 50,000 Amazon e-commerce transactions spanning 2022-2023. This project examines revenue decomposition across product categories and regions, evaluates discount effectiveness, analyzes price elasticity, and identifies seasonal patterns to inform data-driven pricing and marketing strategies.

## Key Findings

- Discount rates above 20% show diminishing returns on quantity sold
- Regional preferences vary significantly — Asia leads in volume, while North America leads in average order value
- Books and Fashion dominate revenue, but Sports shows the highest growth trajectory
- Payment method preferences differ by region (UPI dominant in Asia, Credit Card in Europe)
- Seasonal peaks align with major shopping events, with Q4 consistently outperforming

## Methodology: CRISP-DM Framework

| Phase | Description |
|-------|-------------|
| **Business Understanding** | Optimize pricing, discount strategy, and regional marketing allocation |
| **Data Understanding** | 50,000 orders with 13 features: pricing, discounts, quantities, ratings, regions, payment methods |
| **Data Preparation** | Date parsing, calculated field validation, discount bucketing, revenue tier segmentation |
| **Modeling** | Revenue decomposition, discount effectiveness curves, price elasticity estimation |
| **Evaluation** | Cross-category comparison, statistical significance of discount impact |
| **Deployment** | Interactive treemaps, Sankey diagrams, and exportable chart gallery |

## Visualizations

### Revenue by Region × Category
![Revenue Heatmap](outputs/charts/chart04_heatmap_region_category.png)

### Discount vs. Quantity Sold
![Discount Analysis](outputs/charts/chart03_discount_vs_quantity_faceted.png)

### Price Distributions by Category
![Violin Plots](outputs/charts/chart05_violin_price_by_category.png)

### Discount Effectiveness
![Discount Effectiveness](outputs/charts/chart_discount_effectiveness.png)

### Monthly Average Order Value
![AOV Trend](outputs/charts/chart08_monthly_avg_order_value_ci.png)

## Project Structure

```
amazon-sales-analysis/
├── 02_Amazon_Sales_Analysis.ipynb       # Main analysis notebook
├── scripts/
│   └── 02_amazon_sales.py              # Standalone pipeline script
├── data/
│   └── amazon_sales_dataset.csv        # Transaction dataset (50K × 13)
├── utils/
│   ├── __init__.py
│   ├── plotting.py
│   └── data_utils.py
├── outputs/
│   ├── charts/                         # Static visualizations (PNG)
│   └── interactive/                    # Interactive Plotly (HTML)
├── requirements.txt
└── README.md
```

## Tech Stack

`Python` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Plotly` `SciPy`

## Getting Started

```bash
git clone https://github.com/rhoto1/amazon-sales-analysis.git
cd amazon-sales-analysis
pip install -r requirements.txt
jupyter notebook 02_Amazon_Sales_Analysis.ipynb
```

## License

MIT

---

*Part of [Rufaro Hoto's Business Analyst Portfolio](https://rufarohotoanalystportfolio.vercel.app)*
