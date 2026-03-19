#!/usr/bin/env python3
"""
Auto-extracted from 02_Amazon_Sales_Analysis.ipynb
Run: python3 scripts/02_amazon_sales.py
"""
import matplotlib
matplotlib.use('Agg')


import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Core
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Statistics
from scipy import stats

# Utils - project helpers
sys.path.insert(0, '.')
from utils.plotting import (
    set_style, save_chart, save_interactive, get_plotly_template,
    PALETTE, CATEGORICAL_COLORS, SINGLE, WIDE, TALL, DASHBOARD,
)
from utils.data_utils import missing_summary, detect_outliers_iqr, winsorize_column, format_currency, format_pct

set_style()
print("All libraries loaded successfully.")

# Load data
df = pd.read_csv("amazon_sales_dataset.csv", parse_dates=["order_date"])
print(f"Shape: {df.shape}")
print(f"\nColumn dtypes:\n{df.dtypes}")
print(f"\n--- First 5 rows ---")
df.head()

# Descriptive statistics for numeric columns
df.describe().round(2)

# ── 3.1  Extract temporal features ───────────────────────────────────
df['year'] = df['order_date'].dt.year
df['month'] = df['order_date'].dt.month
df['quarter'] = df['order_date'].dt.quarter
df['day_of_week'] = df['order_date'].dt.day_name()
df['year_month'] = df['order_date'].dt.to_period('M')

print("Temporal features created:")
print(f"  Year range  : {df['year'].min()} - {df['year'].max()}")
print(f"  Months      : {df['month'].nunique()} unique")
print(f"  Quarters    : {df['quarter'].nunique()} unique")
print(f"  Days of week: {df['day_of_week'].nunique()} unique")
print(f"\nYear distribution:\n{df['year'].value_counts().sort_index()}")

# ── 3.2  Validate calculated fields ──────────────────────────────────
# Check: discounted_price ≈ price * (1 - discount_percent / 100)
df['expected_discounted_price'] = (df['price'] * (1 - df['discount_percent'] / 100)).round(2)
dp_match = np.isclose(df['discounted_price'], df['expected_discounted_price'], atol=0.02)
print(f"Discounted price validation:")
print(f"  Matching rows: {dp_match.sum():,} / {len(df):,} ({dp_match.mean():.1%})")

# Check: total_revenue ≈ discounted_price * quantity_sold
df['expected_total_revenue'] = (df['discounted_price'] * df['quantity_sold']).round(2)
tr_match = np.isclose(df['total_revenue'], df['expected_total_revenue'], atol=0.02)
print(f"\nTotal revenue validation:")
print(f"  Matching rows: {tr_match.sum():,} / {len(df):,} ({tr_match.mean():.1%})")

# Clean up temp columns
df.drop(columns=['expected_discounted_price', 'expected_total_revenue'], inplace=True)

# ── 3.3  Create discount buckets ─────────────────────────────────────
bins = [-1, 0, 10, 20, 30, 100]
labels = ['0%', '1-10%', '11-20%', '21-30%', '31%+']
df['discount_bucket'] = pd.cut(df['discount_percent'], bins=bins, labels=labels)

print("Discount bucket distribution:")
print(df['discount_bucket'].value_counts().sort_index())

# ── 3.4  Create revenue tiers ───────────────────────────────────────
p33 = df['total_revenue'].quantile(0.33)
p66 = df['total_revenue'].quantile(0.66)

df['revenue_tier'] = pd.cut(
    df['total_revenue'],
    bins=[-np.inf, p33, p66, np.inf],
    labels=['Low', 'Medium', 'High']
)

print(f"\nRevenue tier thresholds: Low < {format_currency(p33)} < Medium < {format_currency(p66)} < High")
print(df['revenue_tier'].value_counts().sort_index())

# ── 3.5  Missing data summary ────────────────────────────────────────
ms = missing_summary(df)
if len(ms) == 0:
    print("No missing values detected across all columns.")
else:
    print("Missing value summary:")
    print(ms.to_string())

# Chart 1: Stacked Area — Monthly Revenue by Category (Matplotlib)
monthly_cat = (
    df.groupby([df['order_date'].dt.to_period('M'), 'product_category'])['total_revenue']
    .sum()
    .unstack(fill_value=0)
)
# Convert PeriodIndex to timestamps for plotting
monthly_cat.index = monthly_cat.index.to_timestamp()

fig, ax = plt.subplots(figsize=WIDE)
ax.stackplot(
    monthly_cat.index,
    [monthly_cat[col] for col in monthly_cat.columns],
    labels=monthly_cat.columns,
    colors=CATEGORICAL_COLORS[:len(monthly_cat.columns)],
    alpha=0.85,
)
ax.set_title('Monthly Revenue by Product Category')
ax.set_xlabel('Month')
ax.set_ylabel('Total Revenue ($)')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), title='Category')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: format_currency(x)))
fig.tight_layout()
save_chart(fig, "chart01_monthly_revenue_stacked_area")
plt.show()

# Chart 2: Treemap — Revenue by Category & Region (Plotly)
template = get_plotly_template()

treemap_df = (
    df.groupby(['product_category', 'customer_region'])['total_revenue']
    .sum()
    .reset_index()
)

fig2 = px.treemap(
    treemap_df,
    path=['product_category', 'customer_region'],
    values='total_revenue',
    title='Revenue Distribution by Product Category & Customer Region',
    color='total_revenue',
    color_continuous_scale='Blues',
)
fig2.update_layout(**template)
fig2.update_traces(textinfo='label+value+percent parent')
save_interactive(fig2, "chart02_treemap_revenue_category_region")
fig2.show()

# Chart 3: Scatter + Regression — Discount vs Quantity Sold (Seaborn FacetGrid)
# Select top 4 categories by order count for a clean 2x2 grid
top4_cats = df['product_category'].value_counts().head(4).index.tolist()
scatter_df = df[df['product_category'].isin(top4_cats)].copy()

g = sns.FacetGrid(
    scatter_df, col='product_category', col_wrap=2,
    height=5, aspect=1.2, sharey=True, sharex=True,
)
g.map_dataframe(
    sns.regplot, x='discount_percent', y='quantity_sold',
    scatter_kws={'alpha': 0.15, 's': 15, 'color': PALETTE['primary']},
    line_kws={'color': PALETTE['danger'], 'linewidth': 2},
)
g.set_axis_labels('Discount (%)', 'Quantity Sold')
g.set_titles(col_template='{col_name}')
g.figure.suptitle('Discount Percentage vs Quantity Sold by Category',
                   fontsize=15, fontweight='bold', y=1.02)
g.figure.tight_layout()
save_chart(g.figure, "chart03_discount_vs_quantity_faceted")
plt.show()

# Chart 4: Heatmap — Revenue by Region x Category (Seaborn)
pivot_rev = df.pivot_table(
    index='customer_region', columns='product_category',
    values='total_revenue', aggfunc='sum'
)

# Create formatted annotations (use .map for pandas >= 2.1 compatibility)
annot_labels = pivot_rev.map(lambda x: format_currency(x))

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(
    pivot_rev, annot=annot_labels, fmt='', cmap='YlOrRd',
    linewidths=0.5, ax=ax,
    cbar_kws={"shrink": 0.8, "label": "Total Revenue ($)"},
)
ax.set_title('Total Revenue by Customer Region and Product Category')
ax.set_xlabel('Product Category')
ax.set_ylabel('Customer Region')
fig.tight_layout()
save_chart(fig, "chart04_heatmap_region_category")
plt.show()

# Chart 5: Violin Plots — Price Distribution by Category (Seaborn)
cat_order = df.groupby('product_category')['price'].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=WIDE)
sns.violinplot(
    data=df, x='product_category', y='price', order=cat_order,
    palette=CATEGORICAL_COLORS, inner='quartile', ax=ax,
    cut=0, linewidth=1.2,
)
ax.set_title('Price Distribution by Product Category')
ax.set_xlabel('Product Category')
ax.set_ylabel('Price ($)')
ax.tick_params(axis='x', rotation=30)
fig.tight_layout()
save_chart(fig, "chart05_violin_price_by_category")
plt.show()

# Chart 6: Waterfall — Revenue Impact of Discounting (Plotly)
gross_revenue = (df['price'] * df['quantity_sold']).sum()
net_revenue = df['total_revenue'].sum()
discount_loss = gross_revenue - net_revenue

fig6 = go.Figure(go.Waterfall(
    name="Revenue",
    orientation="v",
    measure=["absolute", "relative", "total"],
    x=["Gross Revenue", "Discount Loss", "Net Revenue"],
    y=[gross_revenue, -discount_loss, net_revenue],
    text=[format_currency(gross_revenue), f"-{format_currency(discount_loss)}", format_currency(net_revenue)],
    textposition="outside",
    connector={"line": {"color": PALETTE['neutral'], "width": 2}},
    increasing={"marker": {"color": PALETTE['success']}},
    decreasing={"marker": {"color": PALETTE['danger']}},
    totals={"marker": {"color": PALETTE['primary']}},
))

fig6.update_layout(
    title="Revenue Impact of Discounting: Gross vs Net",
    yaxis_title="Revenue ($)",
    showlegend=False,
    **template,
)
fig6.update_yaxes(tickformat="$,.0f")

print(f"Gross Revenue : {format_currency(gross_revenue)}")
print(f"Discount Loss : {format_currency(discount_loss)} ({discount_loss/gross_revenue:.1%} of gross)")
print(f"Net Revenue   : {format_currency(net_revenue)}")

save_interactive(fig6, "chart06_waterfall_discount_impact")
fig6.show()

# Chart 7: Sankey Diagram — Region → Category → Payment (Plotly)
regions = df['customer_region'].unique().tolist()
categories = df['product_category'].unique().tolist()
payments = df['payment_method'].unique().tolist()

# Build node labels: regions | categories | payments
node_labels = regions + categories + payments
node_colors = (
    [CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)] for i in range(len(regions))]
    + [CATEGORICAL_COLORS[(i + len(regions)) % len(CATEGORICAL_COLORS)] for i in range(len(categories))]
    + [CATEGORICAL_COLORS[(i + len(regions) + len(categories)) % len(CATEGORICAL_COLORS)] for i in range(len(payments))]
)

# Region → Category flows
rc_flows = df.groupby(['customer_region', 'product_category']).size().reset_index(name='count')
# Category → Payment flows
cp_flows = df.groupby(['product_category', 'payment_method']).size().reset_index(name='count')

sources, targets, values = [], [], []

for _, row in rc_flows.iterrows():
    sources.append(regions.index(row['customer_region']))
    targets.append(len(regions) + categories.index(row['product_category']))
    values.append(row['count'])

for _, row in cp_flows.iterrows():
    sources.append(len(regions) + categories.index(row['product_category']))
    targets.append(len(regions) + len(categories) + payments.index(row['payment_method']))
    values.append(row['count'])

fig7 = go.Figure(go.Sankey(
    node=dict(
        pad=20, thickness=25,
        label=node_labels,
        color=node_colors,
    ),
    link=dict(
        source=sources, target=targets, value=values,
        color='rgba(150,150,150,0.3)',
    ),
))

fig7.update_layout(
    title="Order Flow: Customer Region → Product Category → Payment Method",
    **template,
    height=600,
)
save_interactive(fig7, "chart07_sankey_region_category_payment")
fig7.show()

# Chart 8: Line + CI Bands — Monthly Avg Order Value (Matplotlib)
monthly_stats = df.set_index('order_date').resample('ME')['total_revenue'].agg(['mean', 'std', 'count'])
monthly_stats['se'] = monthly_stats['std'] / np.sqrt(monthly_stats['count'])
monthly_stats['ci_lower'] = monthly_stats['mean'] - 1.96 * monthly_stats['se']
monthly_stats['ci_upper'] = monthly_stats['mean'] + 1.96 * monthly_stats['se']

fig, ax = plt.subplots(figsize=WIDE)
ax.plot(monthly_stats.index, monthly_stats['mean'],
        color=PALETTE['primary'], linewidth=2.5, label='Mean Order Value')
ax.fill_between(
    monthly_stats.index,
    monthly_stats['ci_lower'], monthly_stats['ci_upper'],
    alpha=0.2, color=PALETTE['primary'], label='95% CI',
)
ax.set_title('Monthly Average Order Value with 95% Confidence Interval')
ax.set_xlabel('Month')
ax.set_ylabel('Average Total Revenue ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax.legend()
fig.tight_layout()
save_chart(fig, "chart08_monthly_avg_order_value_ci")
plt.show()

# ── 5.1  Discount bucket aggregation ─────────────────────────────────
discount_analysis = df.groupby('discount_bucket', observed=True).agg(
    order_count=('order_id', 'count'),
    mean_quantity=('quantity_sold', 'mean'),
    mean_rating=('rating', 'mean'),
    mean_revenue=('total_revenue', 'mean'),
    total_revenue=('total_revenue', 'sum'),
).round(2)

print("Discount Effectiveness Summary:")
print(discount_analysis.to_string())

# ── 5.2  Side-by-side bar chart ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

metrics = [
    ('mean_quantity', 'Mean Quantity Sold', PALETTE['primary']),
    ('mean_rating', 'Mean Rating', PALETTE['success']),
    ('mean_revenue', 'Mean Order Revenue ($)', PALETTE['secondary']),
]

for ax, (col, title, color) in zip(axes, metrics):
    bars = ax.bar(
        discount_analysis.index.astype(str),
        discount_analysis[col],
        color=color, edgecolor='white', linewidth=1.2,
    )
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Discount Bucket')
    ax.set_ylabel(title)
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=10)

fig.suptitle('Discount Effectiveness: Impact on Key Metrics',
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
save_chart(fig, "chart_discount_effectiveness")
plt.show()

# ── 6.1  Revenue and order count by region ───────────────────────────
regional = df.groupby('customer_region').agg(
    order_count=('order_id', 'count'),
    total_revenue=('total_revenue', 'sum'),
    avg_order_value=('total_revenue', 'mean'),
    avg_discount=('discount_percent', 'mean'),
    avg_rating=('rating', 'mean'),
).round(2).sort_values('total_revenue', ascending=False)

regional['revenue_share'] = (regional['total_revenue'] / regional['total_revenue'].sum() * 100).round(1)
regional['total_revenue_fmt'] = regional['total_revenue'].apply(format_currency)

print("Regional Performance Summary:")
print(regional.to_string())

# ── 6.2  Top category per region ────────────────────────────────────
print("\n\nTop Product Category by Revenue per Region:")
top_cat_region = (
    df.groupby(['customer_region', 'product_category'])['total_revenue']
    .sum()
    .reset_index()
    .sort_values('total_revenue', ascending=False)
    .groupby('customer_region')
    .first()
    .reset_index()
)
for _, row in top_cat_region.iterrows():
    print(f"  {row['customer_region']:20s} → {row['product_category']:20s} ({format_currency(row['total_revenue'])})")
