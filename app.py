"""Churn & Retention Planner – find who is about to leave, what it costs, and which campaign pays back.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

st.set_page_config(page_title="Churn & Retention Planner", page_icon="🏦", layout="wide")

DATA = Path(__file__).parent / "data" / "bank_customers.csv"
FEATURES = ["CreditScore", "Geography", "Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary"]  # gender deliberately excluded
LABELS = {"CreditScore": "Credit score", "Geography": "Country", "Age": "Age", "Tenure": "Years as customer",
          "Balance": "Account balance", "NumOfProducts": "Products held", "HasCrCard": "Has credit card",
          "IsActiveMember": "Active member", "EstimatedSalary": "Salary"}
def money(x: float) -> str:
    return ("−$" if x < 0 else "$") + f"{abs(x):,.0f}"


NAVY, BLUE, TEAL, AMBER, RED = "#1F3A5F", "#3C7DD9", "#2BA58F", "#E0A030", "#D9534F"

st.markdown("""<style>.block-container{padding-top:2rem;max-width:1200px}
div[data-testid="stMetricValue"]{font-size:1.8rem}</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load() -> pd.DataFrame:
    d = pd.read_csv(DATA)
    d["Age band"] = pd.cut(d["Age"], [17, 29, 39, 49, 59, 100], labels=["18–29", "30–39", "40–49", "50–59", "60+"])
    d["Balance band"] = pd.cut(d["Balance"], [-1, 0, 50_000, 100_000, 150_000, 1e9],
                               labels=["$0", "<$50K", "$50–100K", "$100–150K", "$150K+"])
    return d


def X_of(d: pd.DataFrame) -> pd.DataFrame:
    X = d[FEATURES].copy()
    X["Geography"] = X["Geography"].astype("category")
    return X


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
                                          categorical_features="from_dtype", random_state=42)


@st.cache_data(show_spinner="Scoring 10,000 customers…")
def score(d: pd.DataFrame):
    """Out-of-fold churn probabilities: every customer is scored by a model that never saw them."""
    X, y = X_of(d), d["Exited"]
    p = cross_val_predict(model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    fitted = model().fit(X, y)
    imp = permutation_importance(fitted, X, y, scoring="roc_auc", n_repeats=5, random_state=42)
    importance = pd.Series(imp.importances_mean, index=[LABELS[f] for f in FEATURES]).sort_values()
    return p, roc_auc_score(y, p), importance


d = load()
d["risk"], auc, importance = score(d)

# ---------------------------------------------------------------- sidebar: business assumptions
with st.sidebar:
    st.markdown("### 🏦 Churn & Retention Planner")
    st.caption("Who is about to leave, what it costs, and which retention campaign pays back.")
    st.markdown("**Revenue assumptions**")
    margin = st.slider("Net interest margin on balances", 0.25, 3.0, 1.0, 0.25, format="%.2f%%") / 100
    fee = st.slider("Fee revenue per product per year ($)", 0, 200, 40, 10)
    years = st.slider("Years a retained customer stays", 1, 5, 2)
    st.markdown("**Campaign assumptions**")
    cost = st.slider("Offer cost per targeted customer ($)", 10, 300, 120, 10)
    save = st.slider("Share of would-be churners the offer saves", 5, 60, 20, 5) / 100
    st.divider()
    st.caption("Data: public bank customer churn dataset (10,000 customers, Kaggle). "
               "Model: gradient boosting, scored with 5-fold cross-validation. Gender is excluded from the model.")

d["annual_revenue"] = d["Balance"] * margin + d["NumOfProducts"] * fee
churners = d[d["Exited"] == 1]
rev_lost = churners["annual_revenue"].sum()

# ---------------------------------------------------------------- header
st.title("Churn & Retention Planner")
st.markdown(f"**{len(d):,} bank customers**, **{d['Exited'].mean():.0%}** of whom left. "
            "The planner predicts who will leave next, puts a dollar value on it and finds the most profitable retention campaign.")

tab_over, tab_drivers, tab_roi, tab_list = st.tabs(["📊 Overview", "🔍 Churn drivers", "💰 Retention ROI", "🎯 At-risk customers"])

# ---------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(d):,}")
    c2.metric("Churn rate", f"{d['Exited'].mean():.1%}")
    c3.metric("Annual revenue lost to churn", f"${rev_lost / 1e6:.2f}M", help="Revenue the customers who left were generating, using the sidebar assumptions.")
    c4.metric("Model accuracy (AUC)", f"{auc:.3f}", help="Area under the ROC curve on customers the model never saw. 0.5 = coin flip, 1.0 = perfect.")

    order = np.argsort(-d["risk"].values)
    captured = np.cumsum(d["Exited"].values[order]) / d["Exited"].sum()
    share = np.arange(1, len(d) + 1) / len(d)
    top20 = captured[int(0.2 * len(d)) - 1]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("How well the model finds churners")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=share, y=captured, name="Model ranking", line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random outreach", line=dict(color="#9AA5B1", dash="dash")))
        fig.add_annotation(x=0.2, y=top20, text=f"Top 20% of customers → {top20:.0%} of churners", showarrow=True, arrowhead=2, ax=90, ay=30)
        fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), legend=dict(orientation="h", y=-0.2),
                          xaxis=dict(title="Share of customers contacted (riskiest first)", tickformat=".0%"),
                          yaxis=dict(title="Share of churners reached", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Churn by country")
        geo = d.groupby("Geography")["Exited"].mean().reset_index()
        fig = px.bar(geo, x="Geography", y="Exited", text_auto=".0%", color_discrete_sequence=[BLUE])
        fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), yaxis=dict(title="Churn rate", tickformat=".0%"), xaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- drivers
with tab_drivers:
    st.caption("What separates customers who leave from those who stay.")
    a, b = st.columns(2)
    with a:
        st.subheader("What the model relies on")
        fig = px.bar(importance.reset_index(), x=0, y="index", orientation="h", color_discrete_sequence=[NAVY])
        fig.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="Drop in AUC when shuffled", yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("Churn by age")
        g = d.groupby("Age band", observed=True)["Exited"].mean().reset_index()
        fig = px.bar(g, x="Age band", y="Exited", text_auto=".0%", color_discrete_sequence=[AMBER])
        fig.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0), yaxis=dict(title="Churn rate", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("Churn by products held")
        g = d.groupby("NumOfProducts")["Exited"].agg(["mean", "size"]).reset_index()
        fig = px.bar(g, x="NumOfProducts", y="mean", text_auto=".0%", hover_data={"size": True}, color_discrete_sequence=[TEAL])
        fig.update_layout(height=320, margin=dict(l=0, r=10, t=10, b=0), xaxis=dict(title="Products held", dtick=1), yaxis=dict(title="Churn rate", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("Churn by activity")
        g = d.assign(Status=d["IsActiveMember"].map({1: "Active", 0: "Inactive"})).groupby("Status")["Exited"].mean().reset_index()
        fig = px.bar(g, x="Status", y="Exited", text_auto=".0%", color_discrete_sequence=[RED])
        fig.update_layout(height=320, margin=dict(l=0, r=10, t=10, b=0), xaxis_title=None, yaxis=dict(title="Churn rate", tickformat=".0%"))
        st.plotly_chart(fig, width="stretch")
    one = d.loc[d["NumOfProducts"] == 1, "Exited"].mean()
    two = d.loc[d["NumOfProducts"] == 2, "Exited"].mean()
    inactive = d.loc[d["IsActiveMember"] == 0, "Exited"].mean()
    active = d.loc[d["IsActiveMember"] == 1, "Exited"].mean()
    st.info(f"**Product insights:** customers with 2 products churn at {two:.0%} vs {one:.0%} with 1 product, so a second-product "
            f"cross-sell is a retention lever. Inactive members churn at {inactive:.0%} vs {active:.0%} for active ones, so "
            "re-engagement nudges matter. 3–4 products churn the most: likely over-sold customers worth a product review.")

# ---------------------------------------------------------------- ROI
with tab_roi:
    st.caption("Contact the riskiest customers first. Each point shows the campaign's net value if you stop at that share of customers. "
               "Change the assumptions in the sidebar.")
    o = d.sort_values("risk", ascending=False).reset_index(drop=True)
    k = np.arange(1, len(o) + 1)
    benefit = np.cumsum(o["Exited"] * o["annual_revenue"] * years * save)
    spend = k * cost
    net = benefit - spend
    best = int(np.argmax(net))
    best_share = (best + 1) / len(o)
    roi = net[best] / spend[best] if spend[best] else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best campaign size", f"Top {best_share:.0%}", f"{best + 1:,} customers", delta_color="off", delta_arrow="off")
    c2.metric("Revenue saved", f"${benefit[best] / 1e3:,.0f}K")
    c3.metric("Campaign cost", f"${spend[best] / 1e3:,.0f}K")
    c4.metric("Net value", f"${net[best] / 1e3:,.0f}K", f"{roi:.0%} return on spend")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k / len(o), y=net, name="Net value", line=dict(color=NAVY, width=3)))
    fig.add_trace(go.Scatter(x=k / len(o), y=benefit, name="Revenue saved", line=dict(color=TEAL, dash="dot")))
    fig.add_trace(go.Scatter(x=k / len(o), y=spend, name="Campaign cost", line=dict(color=RED, dash="dot")))
    fig.add_vline(x=best_share, line=dict(color=AMBER, dash="dash"), annotation_text="Best stopping point")
    fig.update_layout(height=420, margin=dict(l=0, r=10, t=30, b=0), legend=dict(orientation="h", y=-0.18),
                      xaxis=dict(title="Share of customers targeted (riskiest first)", tickformat=".0%"),
                      yaxis=dict(title="Dollars", tickprefix="$"))
    st.plotly_chart(fig, width="stretch")
    blanket = (d["Exited"] * d["annual_revenue"] * years * save).sum() - len(d) * cost
    st.success(f"**Recommendation:** target the riskiest **{best_share:.0%}** of customers. That returns "
               f"**{money(net[best])}** net, versus **{money(blanket)}** for offering every customer the same deal.")

# ---------------------------------------------------------------- list
with tab_list:
    n = st.slider("Show the riskiest customers", 25, 500, 100, 25)
    top = d.sort_values("risk", ascending=False).head(n)
    view = top[["CustomerId", "risk", "annual_revenue", "Geography", "Age", "NumOfProducts", "IsActiveMember", "Balance"]].rename(columns={
        "CustomerId": "Customer ID", "risk": "Churn risk", "annual_revenue": "Annual revenue", "Geography": "Country",
        "NumOfProducts": "Products", "IsActiveMember": "Active"})
    view["Active"] = view["Active"].map({1: "Yes", 0: "No"})
    def action(r):
        if r["Products"] >= 3:
            return "Product review call"
        if r["Products"] == 1:
            return "Cross-sell a second product"
        if r["Active"] == "No":
            return "Re-engagement offer"
        return "Relationship manager call"
    view["Next best action"] = view.apply(action, axis=1)
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "Churn risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Annual revenue": st.column_config.NumberColumn(format="dollar"),
        "Balance": st.column_config.NumberColumn(format="dollar"),
        "Customer ID": st.column_config.NumberColumn(format="%d"),
    })
    st.download_button("⬇️ Download campaign list (.csv)", view.to_csv(index=False), "retention_campaign_list.csv", "text/csv")

st.divider()
st.caption("Built by Samarth Yadav · Python, scikit-learn, Streamlit · Data: public bank customer churn dataset (Kaggle)")
