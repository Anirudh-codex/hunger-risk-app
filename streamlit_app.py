import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Hunger Risk Classification System",
    page_icon="🌍",
    layout="wide",
)

# ----------------------------------------------------------------------
# LOAD MODEL + DATA (cached so they don't reload on every interaction)
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("hunger_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return model, scaler, label_encoder


@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    df = df.rename(columns={"2000": "y2000", "2008": "y2008", "2015": "y2015", "2023": "y2023"})
    return df


model, scaler, label_encoder = load_artifacts()
df = load_data()

RISK_COLORS = {
    "Low": "#22c55e",
    "Moderate": "#f59e0b",
    "Serious": "#f97316",
    "Alarming": "#ef4444",
}


def classify(score):
    """Same thresholds as the original script.js classify() function."""
    if score is None or pd.isna(score):
        return "Low"
    if score <= 9.9:
        return "Low"
    if score <= 19.9:
        return "Moderate"
    if score <= 34.9:
        return "Serious"
    return "Alarming"


def predict_risk(rank, y2000, y2008, y2015, y2023):
    """
    Builds the FULL 7-feature row the model was actually trained on:
    Rank, 2000, 2008, 2015, 2023, abs_change, pct_change
    (abs_change = y2023 - y2015, pct_change = abs_change / y2015 * 100)
    The original Flask app only passed 5 features here, which would have
    raised a shape-mismatch error against the scaler (it expects 7).
    """
    abs_change = y2023 - y2015
    pct_change = (abs_change / y2015 * 100) if y2015 != 0 else 0.0

    features = pd.DataFrame([{
        "Rank": rank,
        "2000": y2000,
        "2008": y2008,
        "2015": y2015,
        "2023": y2023,
        "abs_change": abs_change,
        "pct_change": pct_change,
    }])

    scaled = scaler.transform(features)
    prediction = model.predict(scaled)
    result = label_encoder.inverse_transform(prediction)[0]
    return result


# ----------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------
st.title("🌍 Hunger Risk Classification System")
st.caption("Machine Learning Based Hunger Risk Prediction using Logistic Regression")

tab_dashboard, tab_predictor = st.tabs(["📊 Dashboard", "🔍 Predictor"])

# ----------------------------------------------------------------------
# DASHBOARD TAB
# ----------------------------------------------------------------------
with tab_dashboard:
    valid = df.dropna(subset=["y2023"])

    col1, col2 = st.columns(2)
    col1.metric("Total Countries", len(valid))
    col2.metric("Average GHI (2023)", f"{valid['y2023'].mean():.2f}")

    valid = valid.copy()
    valid["risk"] = valid["y2023"].apply(classify)
    risk_counts = valid["risk"].value_counts().reindex(
        ["Low", "Moderate", "Serious", "Alarming"], fill_value=0
    )

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Hunger Risk Distribution")
        fig = go.Figure(
            data=[go.Pie(
                labels=risk_counts.index,
                values=risk_counts.values,
                marker=dict(colors=[RISK_COLORS[r] for r in risk_counts.index]),
                hole=0.35,
            )]
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=350)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("⚠️ Highest Risk Countries")
        worst = valid.sort_values("y2023", ascending=False).head(5)
        for _, row in worst.iterrows():
            st.markdown(f"**{row['Country']}** — GHI: {row['y2023']}")

        st.subheader("✅ Lowest Risk Countries")
        best = valid.sort_values("y2023", ascending=True).head(5)
        for _, row in best.iterrows():
            st.markdown(f"**{row['Country']}** — GHI: {row['y2023']}")

# ----------------------------------------------------------------------
# PREDICTOR TAB
# ----------------------------------------------------------------------
with tab_predictor:
    st.subheader("🔍 Search Country")

    search = st.text_input("Enter country name...", "")
    if search:
        matches = df[df["Country"].str.contains(search, case=False, na=False)]
    else:
        matches = df

    if matches.empty:
        st.warning("No results")
    else:
        country_name = st.selectbox("Select a country", matches["Country"].tolist())
        row = df[df["Country"] == country_name].iloc[0]

        left, right = st.columns([1, 1.2])

        with left:
            st.markdown(f"**Rank:** {row['Rank']}")
            st.markdown(f"**GHI 2000:** {row['y2000']}")
            st.markdown(f"**GHI 2008:** {row['y2008']}")
            st.markdown(f"**GHI 2015:** {row['y2015']}")
            st.markdown(f"**GHI 2023:** {row['y2023']}")

            if st.button("Predict Hunger Risk", type="primary"):
                try:
                    prediction = predict_risk(
                        row["Rank"], row["y2000"], row["y2008"], row["y2015"], row["y2023"]
                    )
                except Exception as e:
                    st.error(f"Model error: {e}")
                    prediction = classify(row["y2023"])

                color = RISK_COLORS.get(prediction, "#999999")
                st.session_state["last_prediction"] = (country_name, prediction, color)

        with right:
            st.subheader("📊 Prediction Result")
            if "last_prediction" in st.session_state and st.session_state["last_prediction"][0] == country_name:
                name, prediction, color = st.session_state["last_prediction"]
                st.markdown(
                    f"<h3 style='margin-bottom:0'>{name}</h3>"
                    f"<span style='color:{color}; font-size:22px; font-weight:600'>{prediction} Risk</span>"
                    f"<br><small>GHI 2023: {row['y2023']}</small>",
                    unsafe_allow_html=True,
                )

                years = ["2000", "2008", "2015", "2023"]
                scores = [row["y2000"], row["y2008"], row["y2015"], row["y2023"]]
                point_colors = [RISK_COLORS[classify(v)] for v in scores]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=years, y=scores, mode="lines+markers",
                    line=dict(color=color, width=3),
                    marker=dict(color=point_colors, size=10),
                    fill="tozeroy",
                    fillcolor="rgba(0,0,0,0.2)",
                ))
                fig.update_layout(
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=320,
                    yaxis_title="GHI Score",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Select a country and click **Predict Hunger Risk** to see results.")

# ----------------------------------------------------------------------
# ML PIPELINE FOOTER
# ----------------------------------------------------------------------
st.divider()
st.subheader("⚙ Machine Learning Pipeline")
steps = ["Dataset", "Preprocessing", "Label Encoding", "Feature Scaling", "Train-Test Split", "Logistic Regression", "Prediction"]
st.markdown(" ➡️ ".join(f"`{s}`" for s in steps))
