import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="AttritionIQ | Employee Workforce Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path(__file__).parent / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DROP_COLUMNS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
TARGET = "Attrition"
RANDOM_STATE = 42

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(120,130,150,.18);}
    .hero {padding: 1.35rem 1.5rem; border-radius: 16px;
           background: linear-gradient(115deg, #14213d 0%, #1d3557 55%, #315b83 100%);
           color: white; margin-bottom: 1.25rem;}
    .hero h1 {color: white; margin: 0 0 .35rem 0; font-size: 2rem;}
    .hero p {color: #dce8f5; margin: 0; font-size: 1rem;}
    .small-note {color: #687386; font-size: .85rem;}
    div[data-testid="stMetric"] {background: rgba(120,130,150,.07); padding: 14px 16px;
        border-radius: 12px; border: 1px solid rgba(120,130,150,.12);}
    .risk-low {padding: 12px 16px; border-radius: 10px; background: #e8f6ee; color: #17633a; font-weight: 650;}
    .risk-mid {padding: 12px 16px; border-radius: 10px; background: #fff4dc; color: #865800; font-weight: 650;}
    .risk-high {padding: 12px 16px; border-radius: 10px; background: #fde9e8; color: #9b2520; font-weight: 650;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    return data


@st.cache_resource
def train_model(data_frame):
    df = data_frame.copy()
    y = df[TARGET].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[TARGET] + DROP_COLUMNS, errors="ignore")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )
    pipeline = ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilities),
        "confusion": confusion_matrix(y_test, predictions),
        "report": classification_report(y_test, predictions, target_names=["Stayed", "Left"], output_dict=True, zero_division=0),
        "fpr": roc_curve(y_test, probabilities)[0],
        "tpr": roc_curve(y_test, probabilities)[1],
    }
    return pipeline, X, X_train, X_test, y_test, predictions, probabilities, metrics, numeric_features, categorical_features


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def money(value):
    return f"${value:,.0f}"


try:
    data = load_data()
except Exception as exc:
    st.error(f"Could not load the project dataset: {exc}")
    st.stop()

model, X, X_train, X_test, y_test, y_pred, y_prob, metrics, numeric_features, categorical_features = train_model(data)

with st.sidebar:
    st.markdown("# 🧠 AttritionIQ")
    st.caption(
        "Understand your workforce. "
        "Predict attrition. Discover patterns."
    )
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Predict Attrition",
            "Workforce Insights",
            "Model Performance",
            "README"
        ],
        label_visibility="visible"
    )
    
if page == "Overview":
    hero(
    "🧠 AttritionIQ",
    "Employee Attrition Prediction & Workforce Analytics"
    )
    total = len(data)
    left_count = int((data[TARGET] == "Yes").sum())
    stayed_count = total - left_count
    attrition_rate = left_count / total * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total employees", f"{total:,}")
    c2.metric("Historical attrition", f"{attrition_rate:.1f}%")
    c3.metric("Employees stayed", f"{stayed_count:,}")
    c4.metric("Employees left", f"{left_count:,}")

    st.subheader("Workforce snapshot")
    col1, col2 = st.columns([1, 1.35])
    with col1:
        counts = data[TARGET].value_counts().rename_axis("Outcome").reset_index(name="Employees")
        fig = px.pie(counts, names="Outcome", values="Employees", hole=.58,
                     color="Outcome", color_discrete_map={"No": "#3b82a0", "Yes": "#f28e6b"})
        fig.update_layout(margin=dict(t=20,b=15,l=5,r=5), legend_title_text="Attrition")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        dept = data.groupby("Department", as_index=False).agg(
            Employees=(TARGET, "size"),
            Attrition_Rate=(TARGET, lambda s: (s == "Yes").mean() * 100)
        ).sort_values("Attrition_Rate", ascending=False)
        fig = px.bar(dept, x="Department", y="Attrition_Rate", text=dept["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
                     color="Attrition_Rate", color_continuous_scale="Blues",
                     title="Attrition rate by department")
        fig.update_layout(yaxis_title="Attrition rate (%)", xaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        overtime = data.groupby("OverTime")[TARGET].apply(lambda s: (s == "Yes").mean() * 100).reset_index(name="Attrition_Rate")
        fig = px.bar(overtime, x="OverTime", y="Attrition_Rate", color="OverTime",
                     color_discrete_sequence=["#4c78a8", "#f28e6b"], title="Attrition by overtime status")
        fig.update_layout(showlegend=False, xaxis_title="Overtime", yaxis_title="Attrition rate (%)")
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        satisfaction = data.groupby("JobSatisfaction")[TARGET].apply(lambda s: (s == "Yes").mean() * 100).reset_index(name="Attrition_Rate")
        fig = px.line(satisfaction, x="JobSatisfaction", y="Attrition_Rate", markers=True,
                      title="Attrition by job satisfaction")
        fig.update_layout(xaxis_title="Job satisfaction (1–4)", yaxis_title="Attrition rate (%)")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("All dashboard charts describe patterns in the historical sample. They do not establish that a factor causes attrition.")

elif page == "Predict Attrition":
    hero("AttritionIQ Predictor", "Estimate employee attrition probability using workforce data.")
    st.info("Use this as an educational demonstration. The sample data is historical and the prediction should not be used to make employment decisions.")
    defaults = data.drop(columns=[TARGET] + DROP_COLUMNS, errors="ignore")
    with st.form("prediction_form"):
        st.subheader("Employee profile")
        values = {}
        columns = st.columns(3)
        for idx, feature in enumerate(X.columns):
            with columns[idx % 3]:
                series = defaults[feature]
                if feature in categorical_features:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    default_val = str(series.mode().iloc[0])
                    values[feature] = st.selectbox(feature.replace("_", " "), options,
                                                   index=options.index(default_val) if default_val in options else 0)
                else:
                    min_val = int(series.min())
                    max_val = int(series.max())
                    median_val = int(series.median())
                    values[feature] = st.number_input(
                        feature.replace("_", " "), min_value=min_val, max_value=max_val,
                        value=median_val, step=1
                    )
        submitted = st.form_submit_button("Estimate attrition risk", type="primary", use_container_width=True)

    if submitted:
        input_frame = pd.DataFrame([values], columns=X.columns)
        probability = float(model.predict_proba(input_frame)[0, 1])
        predicted = int(probability >= .50)
        if probability < .35:
            risk, css = "Lower", "risk-low"
        elif probability < .65:
            risk, css = "Moderate", "risk-mid"
        else:
            risk, css = "Higher", "risk-high"
        st.divider()
        st.subheader("Prediction result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated attrition probability", f"{probability:.1%}")
        r2.metric("Model classification", "Likely to leave" if predicted else "Likely to stay")
        r3.metric("Risk band", risk)
        st.markdown(f'<div class="{css}">Estimated risk category: {risk}</div>', unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=probability * 100,
            number={"suffix": "%"}, title={"text": "Estimated probability of attrition"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#315b83"},
                   "steps": [{"range": [0, 35], "color": "#e8f6ee"},
                             {"range": [35, 65], "color": "#fff4dc"},
                             {"range": [65, 100], "color": "#fde9e8"}]}
        ))
        gauge.update_layout(height=280, margin=dict(t=50,b=10,l=25,r=25))
        st.plotly_chart(gauge, use_container_width=True)
        st.caption("The 35% and 65% risk bands are illustrative presentation thresholds, not clinically or operationally validated cut-offs.")

elif page == "Workforce Insights":
    hero("Workforce Insights", "Explore how attrition varies across roles, work patterns, and employee experience.")
    dimension = st.selectbox("Compare attrition by", ["Department", "JobRole", "BusinessTravel", "MaritalStatus", "OverTime", "Gender", "EducationField"])
    grouped = data.groupby(dimension, as_index=False).agg(
        Employees=(TARGET, "size"),
        Attrition_Count=(TARGET, lambda s: (s == "Yes").sum()),
        Attrition_Rate=(TARGET, lambda s: (s == "Yes").mean() * 100)
    ).sort_values("Attrition_Rate", ascending=False)
    a, b = st.columns([1.3, 1])
    with a:
        fig = px.bar(grouped, x=dimension, y="Attrition_Rate", color="Attrition_Rate",
                     color_continuous_scale="Blues", text=grouped["Attrition_Rate"].map(lambda v: f"{v:.1f}%"))
        fig.update_layout(xaxis_title="", yaxis_title="Attrition rate (%)", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.dataframe(grouped, hide_index=True, use_container_width=True)
    st.subheader("Explore numeric employee attributes")
    numeric_choice = st.selectbox("Select a numeric attribute", ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "JobSatisfaction", "WorkLifeBalance"])
    fig = px.histogram(data, x=numeric_choice, color=TARGET, barmode="overlay", opacity=.75,
                       color_discrete_map={"No": "#3b82a0", "Yes": "#f28e6b"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("These are descriptive comparisons, not causal conclusions.")

elif page == "Model Performance":
    hero("Model Performance", "Evaluation on a stratified holdout test set that was not used during training.")
    st.caption("Split: 80% training / 20% test · random_state=42 · SMOTE applied only inside the training pipeline.")
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [
        ("Accuracy", "accuracy"), ("Precision · Quit", "precision"),
        ("Recall · Quit", "recall"), ("F1 · Quit", "f1"), ("ROC-AUC", "auc")
    ]):
        col.metric(label, f"{metrics[key]:.3f}")
    left, right = st.columns(2)
    with left:
        cm = metrics["confusion"]
        fig = px.imshow(cm, text_auto=True, x=["Predicted stayed", "Predicted left"],
                        y=["Actual stayed", "Actual left"], color_continuous_scale="Blues",
                        aspect="auto", title="Confusion matrix")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=metrics["fpr"], y=metrics["tpr"], mode="lines",
                                 name=f"Logistic Regression (AUC {metrics['auc']:.3f})"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash"), name="Random baseline"))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Classification report")
    report_df = pd.DataFrame(metrics["report"]).T
    st.dataframe(report_df.round(3), use_container_width=True)
    st.subheader("Largest Logistic Regression coefficients")
    pre = model.named_steps["preprocessor"]
    feature_names = pre.get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefficients})
    coef_df["Feature"] = coef_df["Feature"].str.replace("numeric__", "", regex=False).str.replace("categorical__", "", regex=False)
    coef_df = coef_df.reindex(coef_df["Coefficient"].abs().sort_values(ascending=False).index).head(16)
    fig = px.bar(coef_df.sort_values("Coefficient"), x="Coefficient", y="Feature", orientation="h",
                 color="Coefficient", color_continuous_scale="RdBu_r", title="Strongest model coefficients")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Coefficient (scaled model features)", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("A positive coefficient increases the model's log-odds of attrition; a negative coefficient decreases them. Coefficients are not causal effects.")

elif page == "README":
    hero("About AttritionIQ", "Project documentation and setup instructions.")

    readme_path = Path(__file__).parent / "README.md"

    if readme_path.exists():
        st.markdown(readme_path.read_text(encoding="utf-8"))
    else:
        st.error("README.md file not found.")