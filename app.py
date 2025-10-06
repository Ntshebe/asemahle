import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Voter Analytics", layout="wide")
st.title("🗳️ Voter Classification & Forecast Dashboard")

# Load data
df_class = pd.read_csv("classification_data.csv")
forecast = pd.read_csv("voter_growth_forecast.csv")

# Tabs
tab1, tab2 = st.tabs(["📊 Classification", "📈 Forecast"])

# ---------------------- CLASSIFICATION TAB ----------------------
with tab1:
    st.header("Predicting Winning Party")

    # Filters
    regions = df_class["region"].unique().tolist()
    selected_region = st.selectbox("Filter by Region", ["All"] + regions)
    turnout_range = st.slider("Filter by Turnout Rate", 0.0, 1.0, (0.0, 1.0))

    df_filtered = df_class.copy()
    if selected_region != "All":
        df_filtered = df_filtered[df_filtered["region"] == selected_region]
    df_filtered = df_filtered[
        (df_filtered["turnout_rate"] >= turnout_range[0]) &
        (df_filtered["turnout_rate"] <= turnout_range[1])
    ]

    st.subheader("Filtered Data")
    st.dataframe(df_filtered.head())

    # Charts
    st.subheader("Winning Party Distribution")
    fig1, ax1 = plt.subplots()
    sns.countplot(data=df_filtered, x="winning_party", ax=ax1, palette="Set2")
    st.pyplot(fig1)

    st.subheader("Turnout Rate by Winning Party")
    fig2, ax2 = plt.subplots()
    sns.boxplot(data=df_filtered, x="winning_party", y="turnout_rate", ax=ax2, palette="Set3")
    st.pyplot(fig2)

    # Live Prediction
    st.subheader("🔮 Predict Winning Party")
    st.markdown("Enter station details to predict the likely winning party:")

    input_region = st.selectbox("Region", regions)
    input_registered = st.number_input("Registered Voters", min_value=0)
    input_turnout = st.slider("Turnout Rate", 0.0, 1.0, 0.75)

    # Train model
    features = ["registered_voters", "turnout_rate", "region"]
    target = "winning_party"
    X = df_class[features]
    y = df_class[target]

    preprocessor = ColumnTransformer(
        transformers=[("region", OneHotEncoder(handle_unknown="ignore"), ["region"])],
        remainder="passthrough"
    )

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    clf.fit(X, y)

    # Predict
    input_df = pd.DataFrame([{
        "registered_voters": input_registered,
        "turnout_rate": input_turnout,
        "region": input_region
    }])
    prediction = clf.predict(input_df)[0]
    st.success(f"Predicted Winning Party: **{prediction}**")

# ---------------------- FORECAST TAB ----------------------
with tab2:
    st.header("Forecasting Voter Growth")

    st.subheader("Forecast Preview")
    st.dataframe(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())

    st.subheader("Voter Growth Forecast")
    fig3, ax3 = plt.subplots()
    ax3.plot(forecast["ds"], forecast["yhat"], label="Forecast", color="blue")
    ax3.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"], alpha=0.3)
    ax3.set_title("Predicted Voter Growth")
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Voters")
    st.pyplot(fig3)