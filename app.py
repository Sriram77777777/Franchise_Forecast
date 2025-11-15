import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.express as px

# Page Config
st.set_page_config(page_title="Franchise Sales Forecasting & Insights", layout="wide")

st.title("🏪 Franchise Sales Forecasting and Insights Dashboard")
st.markdown("""
Analyze franchise sales data, discover business insights, and forecast future sales trends.
""")

# --- Data Upload ---
uploaded_file = st.file_uploader("📂 Upload your Franchise Sales CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # ✅ Extract Year from Date
    df['Year'] = df['Date'].dt.year

    # Sidebar Filters
    st.sidebar.header("🔍 Data Filters")
    regions = st.sidebar.multiselect("Select Region(s):", df['Region'].unique(), default=df['Region'].unique())
    categories = st.sidebar.multiselect("Select Category(ies):", df['Category'].unique(), default=df['Category'].unique())
    years = st.sidebar.multiselect("Select Year(s):", df['Year'].dropna().unique(), default=df['Year'].dropna().unique())

    # Filter dataset
    df_filtered = df[
        (df['Region'].isin(regions)) &
        (df['Category'].isin(categories)) &
        (df['Year'].isin(years))
    ]

    # --- KPIs ---
    total_sales = df_filtered['Total_Sales'].sum()
    avg_price = df_filtered['Unit_Price'].mean()
    total_units = df_filtered['Units_Sold'].sum()
    avg_rating = df_filtered['Popularity_Rating'].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("💰 Total Sales", f"${total_sales:,.2f}")
    col2.metric("📦 Units Sold", f"{total_units:,}")
    col3.metric("🏷️ Avg Unit Price", f"${avg_price:.2f}")
    col4.metric("⭐ Avg Popularity Rating", f"{avg_rating:.1f}")

    st.divider()

    # --- Time-Series Trend ---
    st.subheader("📈 Historical Sales Trend")
    time_sales = df_filtered.groupby('Date')['Total_Sales'].sum().reset_index()
    fig = px.line(time_sales, x='Date', y='Total_Sales', title="Sales Over Time", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    # --- Regional & Category Insights ---
    col1, col2 = st.columns(2)
    with col1:
        region_sales = df_filtered.groupby('Region')['Total_Sales'].sum().sort_values(ascending=False).reset_index()
        st.subheader("🌍 Regional Sales Performance")
        st.bar_chart(region_sales.set_index('Region'))

    with col2:
        category_sales = df_filtered.groupby('Category')['Total_Sales'].sum().sort_values(ascending=False).reset_index()
        st.subheader("🍽️ Category-wise Sales Distribution")
        st.bar_chart(category_sales.set_index('Category'))

    st.divider()

    # --- Top Items ---
    st.subheader("🏆 Top 10 Performing Items")
    top_items = df_filtered.groupby('Item_Name')['Total_Sales'].sum().nlargest(10).reset_index()
    fig_items = px.bar(top_items, x='Item_Name', y='Total_Sales', color='Total_Sales', title="Top Selling Items")
    st.plotly_chart(fig_items, use_container_width=True)

    # --- Price vs Sales ---
    st.subheader("💼 Unit Price vs Total Sales")
    fig_scatter = px.scatter(df_filtered, x='Unit_Price', y='Total_Sales', color='Category', size='Units_Sold',
                             hover_data=['Item_Name', 'Region'], title="Price vs Sales Relationship")
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # --- Forecasting Section ---
    st.subheader("🔮 Sales Forecasting (Next 3 Months)")

    forecast_df = time_sales.rename(columns={'Date': 'ds', 'Total_Sales': 'y'})
    model = Prophet()
    model.fit(forecast_df)

    future = model.make_future_dataframe(periods=90)
    forecast = model.predict(future)

    fig_forecast = plot_plotly(model, forecast)
    st.plotly_chart(fig_forecast, use_container_width=True)

    st.subheader("📅 Forecasted Sales Summary (Next 10 Days)")
    future_pred = forecast.tail(90)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    st.dataframe(
        future_pred.rename(columns={
            'ds': 'Date',
            'yhat': 'Predicted Sales',
            'yhat_lower': 'Lower Bound',
            'yhat_upper': 'Upper Bound'
        }).set_index('Date').head(10)
    )

else:
    st.info("👆 Upload your dataset to explore and forecast franchise sales.")
