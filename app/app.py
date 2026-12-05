"""
Gig income, volatility and credit risk: an interactive companion to the project.
Everything here is simulated data. Heavy computation is done in advance
(src/build_app_data.py), so the app responds instantly.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL

st.set_page_config(page_title="Gig income and credit risk", layout="wide")

DATA = Path(__file__).parent / "data"
GITHUB_URL = "https://github.com/YOUR-USERNAME/YOUR-REPO"      # <- change this to your repo
RED, NAVY, TEAL, GREY = "#c0392b", "#0f3460", "#2a9d8f", "#8d99ae"
TYPES = ["steady", "seasonal", "volatile"]
TYPE_NAME = {"steady": "Steady", "seasonal": "Seasonal", "volatile": "Volatile"}
WORLDS = {"no_trend": "No long-run trend in incomes", "with_trend": "Incomes can drift up or down"}
SCHEDULES = {"fixed": "Fixed repayments", "seasonal": "Repayments follow the seasonal pattern"}
MARGIN, LOSS = 0.10, 0.60            # used by the loan lab: profit per unit of loan principal


# ------------------------------------------------------------------ data
@st.cache_data
def load_population(world):
    z = np.load(DATA / f"population_{world}.npz")
    return z["income"].astype(float), z["kinds"], z["profile"].astype(float)


@st.cache_data
def load_predictions():
    return pd.read_csv(DATA / "predictions.csv")


# ------------------------------------------------------------------ tab 1: income lab
PRESETS = {
    "Seasonal worker": dict(swing=1800, trend=0.0, shock=1.5, noise=350),
    "Steady worker": dict(swing=400, trend=0.0, shock=1.5, noise=300),
    "Volatile worker": dict(swing=900, trend=0.0, shock=8.0, noise=400),
}


def apply_preset():
    st.session_state.update(PRESETS[st.session_state["preset"]])


for _k, _v in PRESETS["Seasonal worker"].items():
    st.session_state.setdefault(_k, _v)


def simulate_one(swing, trend, shock_pct, noise, seed, weeks=156):
    rng = np.random.default_rng(seed)
    w = np.arange(weeks)
    annual = np.sin(2 * np.pi * (w - 13) / 52)
    festival = 0.6 * np.exp(-0.5 * (((w % 52) - 43) / 4) ** 2)
    monsoon = -0.5 * np.exp(-0.5 * (((w % 52) - 26) / 5) ** 2)
    seasonal = swing * (0.4 * annual + festival + monsoon)
    hit = (rng.random(weeks) < shock_pct / 100).astype(float)
    shocks = -hit * np.clip(rng.normal(2500, 1200, weeks), 0, None)
    return np.clip(6000 + trend * w + seasonal + rng.normal(0, noise, weeks) + shocks, 0, None)


def decomposition_figure(income, res):
    w = np.arange(len(income))
    floor_level = np.percentile(income, 10)
    low = income <= floor_level
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Weekly income", "Slow trend", "Repeating seasonal pattern",
                                        "Unexplained part (what is left over)"))
    fig.add_trace(go.Scatter(x=w, y=income, mode="lines", line=dict(color=NAVY, width=1.6),
                             name="Weekly income"), 1, 1)
    fig.add_trace(go.Scatter(x=w[low], y=income[low], mode="markers",
                             marker=dict(color=RED, size=7), name="Worst 10% of weeks"), 1, 1)
    fig.add_hline(y=floor_level, line_dash="dot", line_color=RED, row=1, col=1)
    fig.add_trace(go.Scatter(x=w, y=res.trend.to_numpy(), mode="lines", line=dict(color=TEAL, width=2),
                             showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=w, y=res.seasonal.to_numpy(), mode="lines", line=dict(color=NAVY, width=2),
                             showlegend=False), 3, 1)
    fig.add_trace(go.Scatter(x=w, y=res.resid.to_numpy(), mode="lines", line=dict(color=GREY, width=1.4),
                             showlegend=False), 4, 1)
    fig.update_xaxes(title_text="Week", row=4, col=1)
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def tab_income_lab():
    st.subheader("Why income volatility is not the same as risk")
    st.write(
        "A gig worker's income swings from week to week. Some of that swing is predictable "
        "(festival weeks, monsoon dips) and some is not. Move the sliders and watch the income "
        "split into a slow trend, a repeating seasonal pattern, and what is left over. "
        "The red dots mark the worst 10% of weeks. In this project, how bad those weeks are, "
        "compared with a worker's usual income, mattered more than the size of the swings."
    )
    left, right = st.columns([1, 3])
    with left:
        st.selectbox("Start from a preset", list(PRESETS), key="preset", on_change=apply_preset)
        st.slider("Seasonal swing (income units)", 0, 3000, step=50, key="swing")
        st.slider("Income drift per week", -10.0, 10.0, step=0.5, key="trend")
        st.slider("Chance of a bad shock in any week (%)", 0.0, 15.0, step=0.5, key="shock")
        st.slider("Everyday ups and downs", 100, 800, step=25, key="noise")
        st.number_input("Random draw", 0, 9999, 7, key="seed")
    income = simulate_one(st.session_state["swing"], st.session_state["trend"], st.session_state["shock"],
                          st.session_state["noise"], st.session_state["seed"])
    res = STL(pd.Series(income), period=52, robust=True).fit()
    raw_cv = income.std() / income.mean()
    resid_cv = res.resid.std() / income.mean()
    predictable = 1 - res.resid.var() / income.var()
    floor = np.percentile(income, 10) / income.mean()
    with right:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw volatility", f"{raw_cv:.1%}", help="Standard deviation of income divided by average income")
        c2.metric("Unexplained volatility", f"{resid_cv:.1%}",
                  help="The same measure after removing trend and seasonal pattern")
        c3.metric("Share of movement that is predictable", f"{max(predictable, 0):.0%}")
        c4.metric("Income floor", f"{floor:.0%}",
                  help="Income in the 10th-percentile week as a share of average income")
        st.plotly_chart(decomposition_figure(income, res), width="stretch")
    st.caption("A seasonal worker looks very volatile on the raw measure, but most of that movement is "
               "predictable. The result of the project: predictable does not mean harmless, and the "
               "decomposition itself was not what predicted default.")


# ------------------------------------------------------------------ tab 2: loan lab
def loan_year(income, profile, schedule, living, loan, buffer, flex, slump, s_start, s_len):
    mean = income[:, :104].mean(axis=1)
    fut = income[:, 104:156].copy()
    if slump > 0 and s_len > 0:
        fut[:, s_start:s_start + s_len] *= 1 - slump
    cash = buffer * loan * mean
    dead = np.zeros(len(mean), bool)
    for w in range(52):
        pay = loan * mean if schedule == "fixed" else np.maximum(loan * mean * (1 + profile[:, w] / mean), 0)
        liv = living * mean * ((1 - flex) + flex * fut[:, w] / mean)
        cash = cash + fut[:, w] - liv - pay
        dead |= cash < 0
    return dead


def cash_path(income_row, profile_row, schedule, living, loan, buffer, flex, slump, s_start, s_len):
    mean = income_row[:104].mean()
    fut = income_row[104:156].copy()
    if slump > 0 and s_len > 0:
        fut[s_start:s_start + s_len] *= 1 - slump
    cash, path = buffer * loan * mean, []
    for w in range(52):
        pay = loan * mean if schedule == "fixed" else max(loan * mean * (1 + profile_row[w] / mean), 0)
        liv = living * mean * ((1 - flex) + flex * fut[w] / mean)
        cash += fut[w] - liv - pay
        path.append(cash / mean)
    return np.array(path)


def tab_loan_lab():
    st.subheader("The lender's lab: build a loan and see who defaults")
    st.write(
        "3,000 simulated workers each have two years of income history. They then take a one-year loan. "
        "A worker defaults if their cash buffer runs out at any point in the year. Compare repayments that "
        "are the same every week with repayments that follow each worker's own seasonal pattern "
        "(lower in their weak season, higher in their strong one, same total repaid)."
    )
    left, right = st.columns([1, 3])
    with left:
        world = st.radio("World", list(WORLDS), format_func=WORLDS.get, key="world2")
        living = st.slider("Living costs (% of average income)", 50, 90, 70, key="living") / 100
        loan = st.slider("Weekly repayment (% of average income)", 10, 40, 25, key="loan") / 100
        buffer = st.slider("Starting cash buffer (weeks of repayments)", 0, 8, 3, key="buffer")
        flex = st.slider("Share of living costs that flex with income (%)", 0, 100, 0, step=5, key="flex") / 100
        st.markdown("**Downturn**")
        slump = st.slider("Income drop during the downturn (%)", 0, 30, 0, key="slump") / 100
        s_len = st.slider("Downturn length (weeks)", 1, 26, 12, key="slump_len")
        s_start = st.slider("Downturn starts in loan week", 0, 40, 20, key="slump_start")
    income, kinds, profile = load_population(world)
    dead = {s: loan_year(income, profile, s, living, loan, buffer, flex, slump, s_start, s_len)
            for s in SCHEDULES}
    with right:
        fig = go.Figure()
        for s, colour in [("fixed", RED), ("seasonal", NAVY)]:
            rates = [dead[s][kinds == t].mean() for t in TYPES] + [dead[s].mean()]
            fig.add_bar(x=[TYPE_NAME[t] for t in TYPES] + ["All workers"], y=rates, name=SCHEDULES[s],
                        marker_color=colour, text=[f"{r:.0%}" for r in rates], textposition="outside")
        fig.update_layout(barmode="group", height=380, yaxis_title="Share of workers who default",
                          yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10),
                          legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, width="stretch")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Defaults, fixed repayments", f"{dead['fixed'].mean():.1%}")
        m2.metric("Defaults, seasonal schedule", f"{dead['seasonal'].mean():.1%}")
        for col, s in [(m3, "fixed"), (m4, "seasonal")]:
            profit = float(np.mean(np.where(dead[s], -LOSS, MARGIN)))
            col.metric(f"Profit per applicant, {'fixed' if s == 'fixed' else 'seasonal'}", f"{profit:+.3f}",
                       help="If every worker is approved. 10% margin on a repaid loan, 60% loss on a default, "
                            "as a fraction of the loan.")
        with st.expander("Follow one worker through the loan year"):
            c1, c2 = st.columns(2)
            wtype = c1.selectbox("Worker type", TYPES, format_func=TYPE_NAME.get, index=1, key="ex_type")
            k = c2.slider("Which worker", 1, 20, 1, key="ex_k")
            idx = np.where(kinds == wtype)[0][k - 1]
            fig2 = go.Figure()
            notes = []
            for s, colour in [("fixed", RED), ("seasonal", NAVY)]:
                p = cash_path(income[idx], profile[idx], s, living, loan, buffer, flex, slump, s_start, s_len)
                fig2.add_scatter(x=np.arange(52), y=p, mode="lines", name=SCHEDULES[s],
                                 line=dict(color=colour, width=2))
                neg = np.where(p < 0)[0]
                notes.append(f"{SCHEDULES[s]}: " + (f"runs out of cash in week {neg[0]}" if len(neg) else "stays solvent"))
            fig2.add_hline(y=0, line_color="black", line_width=1)
            fig2.update_layout(height=340, xaxis_title="Loan week", yaxis_title="Cash (weeks of average income)",
                               margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15, x=0))
            st.plotly_chart(fig2, width="stretch")
            st.caption(" | ".join(notes))


# ------------------------------------------------------------------ tab 3: approvals
def auc(y, p):
    r = pd.Series(p).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tab_approvals():
    st.subheader("Who gets approved? Two models, one loan")
    st.write(
        "Two models score every worker. The basic one only sees average income and raw volatility. The other "
        "sees many income features and is a gradient boosting model. A worker is approved if the model's "
        "predicted chance of default is below the lender's break-even rate. The chart shows, of the workers "
        "who would have repaid, how many each model approves."
    )
    preds = load_predictions()
    left, right = st.columns([1, 3])
    with left:
        world = st.radio("World", list(WORLDS), format_func=WORLDS.get, key="world3")
        schedule = st.radio("Loan design", list(SCHEDULES), format_func=SCHEDULES.get, key="sched3")
        margin = st.slider("Lender's margin on a repaid loan (%)", 5, 30, 10, key="margin") / 100
        loss = st.slider("Loss on a defaulted loan (%)", 20, 100, 60, key="loss") / 100
        year = st.radio("Evaluate in", ["normal", "stress"], key="year3",
                        format_func=lambda v: "A normal year" if v == "normal" else
                        "A downturn year (12-week, 10% income slump)")
    d = preds[(preds.world == world) & (preds.schedule == schedule)]
    y_real = d["y"].to_numpy() if year == "normal" else d["ys"].to_numpy()
    breakeven = margin / (margin + loss)
    models = {"Basic logistic regression": ("p_base", TEAL), "All-features gradient boosting": ("p_gb", NAVY)}
    arch = d["archetype"].to_numpy()

    def profit(ok):
        return float(np.where(ok, (1 - y_real) * margin - y_real * loss, 0.0).mean())

    with right:
        st.info(f"Break-even default rate: {breakeven:.1%}. A worker is approved if the model puts their "
                f"default chance at or below this. Approvals are always decided on a normal year, "
                f"even when the outcome shown is a downturn year.")
        fig = go.Figure()
        for name, (col, colour) in models.items():
            ok = d[col].to_numpy() <= breakeven
            shares = [ok[(arch == t) & (y_real == 0)].mean() for t in TYPES]
            fig.add_bar(x=[TYPE_NAME[t] for t in TYPES], y=shares, name=name, marker_color=colour,
                        text=[f"{s:.0%}" for s in shares], textposition="outside")
        fig.update_layout(barmode="group", height=360, yaxis_range=[0, 1.12], yaxis_tickformat=".0%",
                          yaxis_title="Share of would-repay workers approved",
                          margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, width="stretch")

        everyone = np.ones(len(d), bool)
        rows = [("Approve everyone", everyone, None)]
        for name, (col, _) in models.items():
            rows.append((name, d[col].to_numpy() <= breakeven, col))
        c1, c2 = st.columns([3, 2])
        pf = go.Figure(go.Bar(x=[r[0] for r in rows], y=[profit(r[1]) for r in rows],
                              marker_color=[GREY, TEAL, NAVY],
                              text=[f"{profit(r[1]):+.3f}" for r in rows], textposition="outside"))
        pf.update_layout(height=320, yaxis_title="Profit per applicant", margin=dict(l=10, r=10, t=30, b=10))
        c1.plotly_chart(pf, width="stretch")
        lines = []
        for name, ok, col in rows[1:]:
            pred = d[col].to_numpy()[ok].mean() if ok.any() else float("nan")
            real = y_real[ok].mean() if ok.any() else float("nan")
            lines.append(f"**{name}**: approves {ok.mean():.0%} of workers. Predicted default among those "
                         f"approved {pred:.1%}, realised {real:.1%}. "
                         f"Accuracy (AUC, normal year) {auc(d['y'].to_numpy(), d[col].to_numpy()):.2f}.")
        c2.markdown("\n\n".join(lines))
        st.caption("Switch to the downturn year to see model risk: the models were trained on normal years, "
                   "so the realised default rate among approved workers is far above what they predicted.")


# ------------------------------------------------------------------ tab 4: findings
FINAL = [
    ("Seasonal workers' default rate, fixed repayments", "23.2%", "39.1%"),
    ("Same, with repayments that follow the seasonal pattern", "10.5%", "28.8%"),
    ("Cut in seasonal workers' default rate", "54.5% [50.0, 58.9]", "26.3% [22.5, 30.1]"),
    ("Accuracy change: residual-only model vs basic model (AUC)", "-0.031 [-0.048, -0.015]", "+0.001 [-0.003, +0.004]"),
    ("Accuracy change: adding cash-flow statistics (AUC)", "+0.055 [+0.031, +0.079]", "+0.049 [+0.032, +0.065]"),
    ("Accuracy change: STL features on top of cash-flow statistics (AUC)", "-0.005 [-0.020, +0.010]", "+0.160 [+0.146, +0.174]"),
    ("Would-repay steady workers approved (boosting, fixed)", "96.1% [94.7, 97.5]", "82.3% [77.7, 87.0]"),
    ("Would-repay seasonal workers approved (boosting, fixed)", "47.7% [40.8, 54.5]", "62.3% [56.9, 67.8]"),
    ("Same, basic logistic regression", "69.0% [63.3, 74.7]", "18.7% [10.1, 27.3]"),
    ("Same, boosting, seasonal schedule", "80.3% [75.9, 84.7]", "72.1% [66.6, 77.5]"),
    ("Profit gain from scoring over approving everyone, fixed", "+0.029 [+0.025, +0.034]", "+0.141 [+0.133, +0.149]"),
    ("Same, seasonal schedule", "+0.005 [+0.001, +0.009]", "+0.114 [+0.107, +0.121]"),
    ("Downturn year: default predicted among approved (fixed)", "4.7%", "4.5%"),
    ("Downturn year: default realised among approved (fixed)", "18.8%", "13.4%"),
]


def tab_findings():
    st.subheader("What I found")
    st.markdown(
        """
1. **Volatility is not what predicts default.** The strongest signal was how bad a worker's worst weeks
   are compared with their usual income, which is the left tail measured against what they owe.
2. **Splitting income into a predictable part and an unexplained part did not help.** My original
   hypothesis was wrong. A model using only the unexplained part was no better, and with no trend it was
   worse, than one using plain volatility. A simple year-on-year change in income detected trends as well
   as the decomposition did.
3. **Fancier models barely beat simple ones.** Logistic regression, random forest and gradient boosting
   finished close together, near the ceiling set by future randomness.
4. **Who gets approved depends on the loan design, not just the model.** On fixed repayments the best
   model approves about half of the seasonal workers who would have repaid. Repayments that follow the
   seasonal pattern lift that to about 80% and cut those workers' defaults by about half.
5. **Models trained on normal years understate downturn risk.** Predicted default among approved workers
   was about 5%. In a short income slump it was 13 to 19%.
        """
    )
    st.markdown("#### The numbers")
    st.caption("Mean across 8 independent simulations per world, with 95% confidence intervals in brackets. "
               "AUC is a standard accuracy measure where 0.5 is a coin flip and 1.0 is perfect.")
    st.dataframe(pd.DataFrame(FINAL, columns=["Result", "No trend", "With trend"]),
                 hide_index=True, width="stretch")
    st.markdown("#### What this is, and is not")
    st.markdown(
        "- All data is **simulated**. Real lender data on gig workers' income and repayments is not public.\n"
        "- Default means running out of cash, which favours features that describe a worker's worst weeks.\n"
        "- The loan, the lender's margin and loss, and the simulated seasonality are my assumptions.\n"
        "- Treat the results as evidence about how these methods behave, not as claims about real borrowers."
    )
    st.markdown(f"[Code and full write-up on GitHub]({https://github.com/gaurimehrotra1623/gig-income-credit-risk})")


# ------------------------------------------------------------------ page
st.title("Gig income, volatility and credit risk")
st.caption("An interactive companion to my research project. Everything here is simulated. "
           "Use the tabs, then move the sliders.")
t1, t2, t3, t4 = st.tabs(["1. The idea", "2. The lender's lab", "3. Who gets approved", "4. Findings"])
with t1:
    tab_income_lab()
with t2:
    tab_loan_lab()
with t3:
    tab_approvals()
with t4:
    tab_findings()