from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="SuperStore Dashboard", page_icon="📊", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(Path(__file__).parent / "SuperStore.csv", encoding="utf-8-sig")
    df = df.drop_duplicates()
    for col in ["Order_Date", "Ship_Date"]:
        df[col] = pd.to_datetime(df[col], format="%m/%d/%Y")
    return df


@st.cache_resource
def load_model() -> dict:
    return joblib.load(Path(__file__).parent / "model.joblib")


df = load_data()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
st.sidebar.caption("Leave a dropdown empty to include everything.")


def multi_filter(data: pd.DataFrame, label: str, column: str) -> pd.DataFrame:
    chosen = st.sidebar.multiselect(label, sorted(data[column].unique()))
    return data[data[column].isin(chosen)] if chosen else data


min_date, max_date = df["Order_Date"].min().date(), df["Order_Date"].max().date()
start, end = st.sidebar.slider(
    "Order date", min_date, max_date, (min_date, max_date), format="DD MMM YYYY"
)
filtered = df[df["Order_Date"].between(pd.Timestamp(start), pd.Timestamp(end))]

# Each dropdown only offers values that survive the filters above it
filtered = multi_filter(filtered, "Region", "Region")
filtered = multi_filter(filtered, "State", "State")
filtered = multi_filter(filtered, "Segment", "Segment")
filtered = multi_filter(filtered, "Category", "Category")
filtered = multi_filter(filtered, "Sub-Category", "Sub-Category")

# ---------- Title and metric cards ----------
st.title("📊 SuperStore Sales Dashboard")
st.caption(f"{len(filtered):,} of {len(df):,} order lines shown")

if filtered.empty:
    st.warning("No data matches these filters. Widen the date range or remove a filter.")
    st.stop()

sales = filtered["Sales"].sum()
profit = filtered["Profit"].sum()
margin = profit / sales if sales else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total sales", f"${sales:,.0f}", border=True)
c2.metric("Total profit", f"${profit:,.0f}", border=True)
c3.metric("Profit margin", f"{margin:.1%}", border=True)
c4.metric("Orders", f"{filtered['Order_ID'].nunique():,}", border=True)

# ---------- Charts ----------
overview, products, preview, predict = st.tabs(
    ["Overview", "Products", "Data preview", "Profit prediction"]
)

with overview:
    metric = st.selectbox("Measure", ["Sales", "Profit", "Quantity"])

    monthly = filtered.resample("MS", on="Order_Date")[metric].sum().reset_index()
    st.plotly_chart(
        px.line(monthly, x="Order_Date", y=metric, markers=True,
                title=f"Monthly {metric.lower()}", labels={"Order_Date": "Month"}),
        width="stretch",
    )

    left, right = st.columns(2)
    by_region = filtered.groupby("Region", as_index=False)[metric].sum()
    left.plotly_chart(
        px.bar(by_region, x="Region", y=metric, title=f"{metric} by region"),
        width="stretch",
    )
    by_segment = filtered.groupby("Segment", as_index=False)["Sales"].sum()
    right.plotly_chart(
        px.pie(by_segment, names="Segment", values="Sales", hole=0.5,
               title="Sales share by segment"),
        width="stretch",
    )

with products:
    by_sub = filtered.groupby("Sub-Category", as_index=False)[["Sales", "Profit"]].sum()
    by_sub["Result"] = by_sub["Profit"].ge(0).map({True: "Profit", False: "Loss"})
    st.plotly_chart(
        px.bar(by_sub.sort_values("Profit"), x="Profit", y="Sub-Category",
               color="Result", orientation="h", title="Profit by sub-category",
               color_discrete_map={"Profit": "#2a9d8f", "Loss": "#e76f51"},
               category_orders={"Sub-Category": by_sub.sort_values("Profit", ascending=False)["Sub-Category"].tolist()},
               height=550),
        width="stretch",
    )

    top_n = st.slider("Number of top products", 5, 20, 10)
    top = (filtered.groupby("Product_Name", as_index=False)["Sales"].sum()
           .nlargest(top_n, "Sales"))
    fig = px.bar(top, x="Sales", y="Product_Name", orientation="h",
                 title=f"Top {top_n} products by sales", height=150 + 32 * len(top))
    fig.update_yaxes(autorange="reversed", title=None)
    st.plotly_chart(fig, width="stretch")

with preview:
    st.dataframe(
        filtered, width="stretch", hide_index=True,
        column_config={
            "Order_Date": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Ship_Date": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Postal_Code": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.download_button("Download filtered data (CSV)", filtered.to_csv(index=False),
                       "superstore_filtered.csv", "text/csv")

with predict:
    bundle = load_model()
    st.caption("Estimate the profit of one order line. This tab ignores the sidebar filters.")
    a, b = st.columns(2)
    row = {col: a.selectbox(col.replace("_", " "), sorted(df[col].unique()), key=f"p_{col}")
           for col in ["Sub-Category", "Region", "Segment", "Ship_Mode"]}
    row["Sales"] = b.number_input("Sales after discount ($)", 1.0, 25000.0, 200.0)
    row["Quantity"] = b.slider("Quantity", 1, int(df["Quantity"].max()), 3)
    row["Discount"] = b.slider("Discount (%)", 0, 80, 0, step=5) / 100
    estimate = bundle["model"].predict(pd.DataFrame([row])[bundle["features"]])[0]
    st.metric("Predicted profit", f"${estimate:,.2f}", border=True)
    st.caption(f"Test set: MAE ${bundle['metrics']['MAE']:,.2f}, R² {bundle['metrics']['R2']:.2f}")
