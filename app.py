import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models import anomalies, clustering, data, disruptions, forecasting, neural_net, regression

st.set_page_config(page_title="Global Maritime Trade Intelligence", page_icon="🚢", layout="wide")

# ---------------------------------------------------------------- colours and full names
BLUE, NAVY, TEAL, SKY = "#1565C0", "#0B2E59", "#00897B", "#64B5F6"
px.defaults.color_discrete_sequence = [BLUE, TEAL, SKY, NAVY, "#4DB6AC", "#7E57C2", "#90A4AE", "#00ACC1",
                                       "#5C6BC0", "#A7C7E7"]

# let long metric labels and values wrap instead of being cut off with "..."
st.markdown("""<style>
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *, [data-testid="stMetricDelta"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: break-word;
}
[data-testid="stMetricValue"] { font-size: 1.7rem; }
</style>""", unsafe_allow_html=True)

COLUMN_NAMES = {
    "MAE": "Mean absolute error", "RMSE": "Root mean squared error", "R2": "R-squared",
    "Validation MAE": "Validation mean absolute error", "ISO3": "Country code",
    "portname": "Port", "portcalls": "Average daily calls", "avg daily calls": "Average daily calls",
    "portcalls_container": "Container", "portcalls_dry_bulk": "Dry bulk",
    "portcalls_general_cargo": "General cargo", "portcalls_tanker": "Tanker",
    "portcalls_roro": "Roll-on/roll-off", "label": "Group", "ports": "Ports",
}


def full_name(model):
    """Display name for a model, with acronyms written out."""
    model = str(model)
    if model == "MLP":
        return "Neural network (multi-layer perceptron)"
    if model == "Previous year TEU":
        return "Previous year throughput"
    return model.replace("ARIMA", "Autoregressive integrated moving average ")


def readable(df):
    """Copy of a table with full names, for display only."""
    df = df.copy()
    if "Model" in df:
        df["Model"] = df.Model.map(full_name)
    return df.rename(columns=COLUMN_NAMES)


# ---------------------------------------------------------------- cached loaders and models
@st.cache_data(show_spinner=False)
def seaborne():
    return data.load_seaborne()


@st.cache_data(show_spinner=False)
def chokepoints():
    return data.load_chokepoints()


@st.cache_data(show_spinner=False)
def cppi():
    return data.load_cppi()


@st.cache_data(show_spinner=False)
def cppi_long():
    return data.load_cppi_long()


@st.cache_data(show_spinner=False)
def world_teu():
    t = data.load_teu_all()
    return t[t["level"] == "world"][["Year", "TEU"]].dropna()


@st.cache_resource(show_spinner="Training the regression and neural network...")
def throughput_models():
    reg = regression.run_regression()
    return reg, neural_net.run_mlp(reg)


@st.cache_resource(show_spinner="Fitting autoregressive integrated moving average models...")
def forecast_result():
    return forecasting.run_forecast()


@st.cache_resource(show_spinner="Grouping ports with K-Means (reads the large PortWatch file)...")
def cluster_result(k):
    return clustering.run_clustering(k=k)


@st.cache_resource(show_spinner="Running the Isolation Forest (reads the large PortWatch file)...")
def anomaly_result():
    return anomalies.run_anomalies()


@st.cache_resource(show_spinner="Measuring disruption and recovery...")
def disruption_result():
    return disruptions.run_disruptions(chokepoints())


def all_scores():
    reg, nn = throughput_models()
    mlp = regression.score_table(reg.test.TEU, {"MLP": nn.predictions})
    return pd.concat([reg.scores, mlp], ignore_index=True)


# ---------------------------------------------------------------- pages
def page_overview():
    st.header("Overview")
    sb = seaborne()
    w = sb[(sb.Economy == "World") & (sb.cargo == "Total goods") & (sb.flow == "loaded")].sort_values("Year")
    teu = world_teu().sort_values("Year")
    ck = chokepoints()
    last, prev = w.iloc[-1], w.iloc[-2]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"World seaborne trade {int(last.Year)}", f"{last.Mt / 1000:,.2f} billion tonnes",
              f"{(last.Mt / prev.Mt - 1) * 100:+.1f}% versus {int(prev.Year)}", delta_color="off")
    c2.metric(f"World container throughput {int(teu.Year.iloc[-1])}", f"{teu.TEU.iloc[-1] / 1e6:,.0f} million twenty-foot equivalent units",
              f"{(teu.TEU.iloc[-1] / teu.TEU.iloc[-2] - 1) * 100:+.1f}%", delta_color="off")
    c3.metric("Ports scored (Container Port Performance Index)", f"{len(cppi()):,}")
    c4.metric("Chokepoints tracked", ck.chokepoint.nunique())

    left, right = st.columns(2)
    by_cargo = sb[(sb.Economy == "World") & (sb.flow == "loaded") & (sb.cargo != "Total goods")]
    left.plotly_chart(px.area(by_cargo, x="Year", y="Mt", color="cargo",
                              labels={"Mt": "million tonnes"},
                              title="World seaborne trade by cargo (million tonnes loaded)"), use_container_width=True)
    right.plotly_chart(px.line(teu, x="Year", y="TEU", markers=True,
                               title="World container port throughput",
                               labels={"TEU": "twenty-foot equivalent units"}),
                       use_container_width=True)

    st.subheader("Busiest chokepoints, last 12 months")
    recent = ck[ck.date > ck.date.max() - pd.Timedelta(days=365)]
    top = recent.groupby("chokepoint").n_total.mean().sort_values(ascending=False).head(10).reset_index()
    fig = px.bar(top, x="n_total", y="chokepoint", orientation="h", labels={"n_total": "average ships per day"})
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


def page_trade():
    st.header("Trade flows")
    sb = seaborne()
    cargos = sorted(sb.cargo.unique())
    with st.sidebar:
        regions = st.multiselect("Regions / groups", sorted(sb.Economy.unique()),
                                 default=[r for r in ["World", "Asia", "Europe", "Americas", "Africa"] if r in set(sb.Economy)])
        cargo = st.selectbox("Cargo type", cargos, index=cargos.index("Total goods") if "Total goods" in cargos else 0)
        flow = st.radio("Flow", ["loaded", "discharged"], horizontal=True)
        years = st.slider("Years", int(sb.Year.min()), int(sb.Year.max()), (2005, int(sb.Year.max())))

    d = sb[sb.Economy.isin(regions) & (sb.cargo == cargo) & (sb.flow == flow) & sb.Year.between(*years)]
    if d.empty:
        st.warning("No data for that selection.")
    else:
        st.plotly_chart(px.line(d, x="Year", y="Mt", color="Economy", markers=True, labels={"Mt": "million tonnes"},
                                title=f"{cargo}, {flow} (million tonnes)"), use_container_width=True)

    st.subheader("Autoregressive integrated moving average forecast of world seaborne trade")
    try:
        fr = forecast_result()
    except ImportError:
        st.error("The forecast needs the `statsmodels` package. Run `pip install -r requirements.txt`.")
        return
    for msg in fr.skipped:
        st.warning(msg)
    if fr.future.empty:
        st.info("No forecast could be made.")
        return
    cargo_fc = st.selectbox("Series", list(fr.best_orders), key="fc_cargo")
    h = fr.history[fr.history.Cargo == cargo_fc]
    f = fr.future[fr.future.Cargo == cargo_fc]
    t = fr.test_forecasts[fr.test_forecasts.Cargo == cargo_fc]
    fig = go.Figure()
    fig.add_scatter(x=h.Year, y=h.Trade_thousand_tonnes / 1000, name="actual", mode="lines", line=dict(color=BLUE))
    for i, (name, g) in enumerate(t.groupby("Model")):
        fig.add_scatter(x=g.Year, y=g.Forecast / 1000, name=f"{full_name(name)} (last 5 years test)", mode="lines",
                        line=dict(dash="dot", color=[NAVY, SKY, "#90A4AE"][i % 3]), visible="legendonly")
    fig.add_scatter(x=f.Year, y=f.Forecast / 1000, name=f"Forecast, model order {fr.best_orders[cargo_fc]}", mode="lines",
                    line=dict(dash="dash", color=TEAL))
    fig.add_scatter(x=pd.concat([f.Year, f.Year[::-1]]), y=pd.concat([f["Upper 95%"], f["Lower 95%"][::-1]]) / 1000,
                    fill="toself", line=dict(width=0, color=TEAL), opacity=0.2, name="95% interval", hoverinfo="skip")
    fig.update_layout(yaxis_title="million tonnes", xaxis_title="Year", title=f"{cargo_fc}, world",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    s = fr.scores[fr.scores.Cargo == cargo_fc].sort_values("MAE")
    st.dataframe(readable(s.round(0)), use_container_width=True, hide_index=True)
    st.caption(f"Test on the last five years, error in thousand tonnes (lower is better). Lowest error: **{full_name(s.iloc[0].Model)}**. "
               "If a simple baseline beats the autoregressive integrated moving average model, do not prefer its forecast. Trade can change sharply during disruptions.")
    with st.expander("How the autoregressive integrated moving average order was chosen"):
        st.dataframe(readable(fr.tuning[fr.tuning.Cargo == cargo_fc].round(0)), use_container_width=True, hide_index=True)


def page_ports():
    st.header("Port performance and route analysis")
    df = cppi()
    with st.sidebar:
        region = st.multiselect("Maritime region", sorted(df.Maritime_region.dropna().unique()))
        income = st.multiselect("Income group", sorted(df.Income_group.dropna().unique()))
        n = st.slider("Ports to show", 5, 30, 15)
    d = df[df.Maritime_region.isin(region)] if region else df
    d = d[d.Income_group.isin(income)] if income else d
    d = d.dropna(subset=["CPPI 2025"])

    tab1, tab2, tab3, tab4 = st.tabs(["Rankings", "Port history", "Port groups (K-Means)", "Unusual months (Isolation Forest)"])
    with tab1:
        if d.empty:
            st.warning("No ports match those filters.")
        else:
            st.subheader("Container Port Performance Index 2025")
            a, b = st.columns(2)
            top, bot = d.nlargest(n, "CPPI 2025"), d.nsmallest(n, "CPPI 2025")
            a.plotly_chart(px.bar(top, x="CPPI 2025", y="Port", orientation="h", color="Maritime_region",
                                  labels={"CPPI 2025": "Index score 2025", "Maritime_region": "Maritime region"},
                                  title=f"Top {n} ports").update_yaxes(autorange="reversed"), use_container_width=True)
            b.plotly_chart(px.bar(bot, x="CPPI 2025", y="Port", orientation="h", color="Maritime_region",
                                  labels={"CPPI 2025": "Index score 2025", "Maritime_region": "Maritime region"},
                                  title=f"Bottom {n} ports").update_yaxes(autorange="reversed"), use_container_width=True)
            avg = d.groupby("Maritime_region")["CPPI 2025"].mean().sort_values().reset_index()
            st.plotly_chart(px.bar(avg, x="CPPI 2025", y="Maritime_region", orientation="h",
                                   title="Average index score by maritime region",
                                   labels={"CPPI 2025": "Container Port Performance Index 2025",
                                           "Maritime_region": "Maritime region"}), use_container_width=True)
    with tab2:
        long = cppi_long()
        ports = st.multiselect("Ports", sorted(d.Port.unique()), default=list(d.nlargest(3, "CPPI 2025").Port) if not d.empty else [])
        if ports:
            st.plotly_chart(px.line(long[long.Port.isin(ports)], x="Year", y="CPPI", color="Port", markers=True,
                                    labels={"CPPI": "Container Port Performance Index"}),
                            use_container_width=True)
        else:
            st.info("Pick one or more ports.")
    with tab3:
        _clusters_tab()
    with tab4:
        _anomalies_tab()


def _clusters_tab():
    st.write("Ports are grouped by their average daily vessel calls and the share of calls by vessel type "
             "(International Monetary Fund PortWatch, 2025). The sample is exploratory.")
    try:
        base = cluster_result(None)
    except Exception as e:  # missing pyarrow, missing file
        st.error(f"Could not read the PortWatch file: {e}")
        return
    k = st.slider("Number of groups (K)", 2, 5, base.best_k, help=f"K={base.best_k} has the best silhouette score.")
    cr = cluster_result(k)
    st.caption(f"{len(cr.ports):,} ports with nearly a full year of data. K={cr.best_k} was chosen by silhouette score.")
    st.plotly_chart(px.scatter(cr.ports, x="pc1", y="pc2", color="Label", hover_name="portname",
                               hover_data={"portcalls": ":.2f", "pc1": False, "pc2": False},
                               labels={"pc1": "First principal component", "pc2": "Second principal component",
                                       "portcalls": "Average daily calls", "Label": "Group"},
                               title="Ports by activity profile (2-D projection)",
                               category_orders={"Label": sorted(cr.ports.Label.unique())}), use_container_width=True)
    prof = cr.profiles.rename(columns={"portcalls": "avg daily calls"}).round(3)
    st.dataframe(readable(prof), use_container_width=True)
    st.caption("Vessel columns show the average share of each port's calls.")
    with st.expander("Silhouette scores for each K"):
        st.dataframe(readable(cr.scores.round(3)), use_container_width=True, hide_index=True)
    sel = st.selectbox("Ports in a group", sorted(cr.ports.Label.unique()))
    st.dataframe(readable(cr.ports[cr.ports.Label == sel][["portname", "portcalls"]].sort_values("portcalls", ascending=False)),
                 use_container_width=True, hide_index=True)


def _anomalies_tab():
    st.write("Each port-month is compared with that port's previous 12 months. The Isolation Forest is trained on months "
             "before 2025 and flags unusually large changes afterwards.")
    try:
        an = anomaly_result()
    except Exception as e:
        st.error(f"Could not read the PortWatch file: {e}")
        return
    a, b, c = st.columns(3)
    a.metric("Months checked", f"{an.n_checked:,}")
    b.metric("Isolation Forest flags", f"{an.n_flagged:,}")
    c.metric("Simple rule flags (change > 30%)", f"{an.n_baseline:,}")
    fl = an.flagged
    months = sorted(fl.Month.dt.strftime("%Y-%m").unique())
    pick = st.multiselect("Months", months, default=[])
    q = st.text_input("Port name contains")
    if pick:
        fl = fl[fl.Month.dt.strftime("%Y-%m").isin(pick)]
    if q:
        fl = fl[fl.portname.str.contains(q, case=False, na=False)]
    st.dataframe(readable(fl[["portname", "Month", "Calls", "Expected", "Change", "Score"]].round(3).head(500)),
                 use_container_width=True, hide_index=True)
    st.caption("Showing at most 500 rows. A flagged month needs further investigation; it is not proof of a disruption. "
               "Very quiet ports can be flagged by a small absolute change.")
    port = st.selectbox("Inspect a port", sorted(an.monthly.portname.unique()))
    g = an.monthly[an.monthly.portname == port].sort_values("Month")
    flagged = an.flagged[an.flagged.portname == port]
    fig = go.Figure()
    fig.add_scatter(x=g.Month, y=g.Calls, name="calls per day", mode="lines", line=dict(color=BLUE))
    fig.add_scatter(x=g.Month, y=g.Expected, name="expected (previous 12 months)", mode="lines", line=dict(dash="dot", color=SKY))
    fig.add_scatter(x=flagged.Month, y=flagged.Calls, name="flagged", mode="markers", marker=dict(color=TEAL, size=9))
    fig.update_layout(yaxis_title="average daily calls", title=port)
    st.plotly_chart(fig, use_container_width=True)


def page_chokepoints():
    st.header("Chokepoints")
    ck = chokepoints()
    names = sorted(ck.chokepoint.unique())
    with st.sidebar:
        sel = st.multiselect("Chokepoints", names,
                             default=[n for n in ["Suez Canal", "Panama Canal", "Strait of Hormuz", "Malacca Strait"] if n in names])
        metric = st.selectbox("Measure", ["n_total", "n_container", "n_tanker", "n_dry_bulk", "capacity"],
                              format_func=lambda m: {"n_total": "All ships", "n_container": "Container ships", "n_tanker": "Tankers",
                                                     "n_dry_bulk": "Dry bulk", "capacity": "Capacity (deadweight tonnage)"}[m])
        dr = st.date_input("Date range", (ck.date.min().date(), ck.date.max().date()),
                           min_value=ck.date.min().date(), max_value=ck.date.max().date())
        smooth = st.slider("Smoothing (days)", 1, 60, 7)
    measure_names = {"n_total": "All ships per day", "n_container": "Container ships per day",
                     "n_tanker": "Tankers per day", "n_dry_bulk": "Dry bulk ships per day",
                     "capacity": "Capacity (deadweight tonnage)"}
    tab1, tab2 = st.tabs(["Traffic", "Disruption and recovery"])
    with tab1:
        if len(dr) != 2:
            st.info("Pick an end date.")
        else:
            d = ck[ck.chokepoint.isin(sel) & ck.date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]))].sort_values("date").copy()
            if d.empty:
                st.warning("Select at least one chokepoint.")
            else:
                d["value"] = d.groupby("chokepoint")[metric].transform(lambda s: s.rolling(smooth, min_periods=1).mean())
                st.plotly_chart(px.line(d, x="date", y="value", color="chokepoint", labels={"value": measure_names[metric]}),
                                use_container_width=True)
    with tab2:
        _disruption_tab()


def _disruption_tab():
    res = disruption_result()
    st.write("Traffic (30-day average) is compared with the 90 days before each analysis date. Recovery means staying at or above "
             "90% of normal for 30 consecutive days. The Cape route is a possible diversion indicator, not a recovery event.")
    st.dataframe(readable(res.table.round(2)), use_container_width=True, hide_index=True)
    for n in res.notes:
        st.warning(n)
    for route, s in res.series.items():
        sm = s["smooth"].dropna()
        fig = go.Figure()
        fig.add_scatter(x=sm.index, y=sm.values, name="30-day average", mode="lines", line=dict(color=BLUE))
        fig.add_scatter(x=[sm.index.min(), sm.index.max()], y=[s["normal"]] * 2, name="Normal traffic", mode="lines",
                        line=dict(dash="dash", color="gray"))
        fig.add_scatter(x=[s["start"]] * 2, y=[0, max(sm.max(), s["normal"])], name="Analysis date", mode="lines",
                        line=dict(color=TEAL))
        fig.update_layout(title=route, yaxis_title="ships per day")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("December 2023 and March 2026 are monthly analysis anchors from the exploratory data analysis, not verified exact event dates.")


def page_models():
    st.header("Container throughput models")
    st.write("Can a country's container throughput (twenty-foot equivalent units) be estimated from its container-ship port calls and liner shipping "
             "connectivity (Liner Shipping Connectivity Index)? The models estimate same-year throughput, not future throughput.")
    reg, nn = throughput_models()
    y = reg.years
    st.caption(f"Train {y['train'][0]}-{y['train'][-1]}, tune on {y['validation'][0]}, test {y['test'][0]}-{y['test'][-1]}. "
               f"{reg.panel.ISO3.nunique()} countries, {len(reg.panel)} country-years.")

    scores = all_scores()
    st.dataframe(readable(scores.round(3)), use_container_width=True, hide_index=True)
    best = scores.sort_values("MAE").iloc[0]
    st.caption(f"Test error in twenty-foot equivalent units (lower mean absolute error and root mean squared error is better; "
               f"R-squared closer to 1 is better). Lowest mean absolute error: **{full_name(best.Model)}**. "
               "If the previous-year baseline wins, the models have not improved on a simple estimate. "
               "These relationships do not prove causation.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Regression form")
        st.write(f"Validation mean absolute error: raw {reg.raw_mae:,.0f}, log {reg.log_mae:,.0f} twenty-foot equivalent units, so **{reg.name}** was used.")
    with c2:
        st.subheader("Neural network layers")
        t = nn.tuning.copy()
        t["Layers"] = t.Layers.astype(str)
        st.dataframe(readable(t.round(0)), use_container_width=True, hide_index=True)
        st.caption(f"Chosen: {nn.best_layers}")

    model = st.selectbox("Show test predictions for", [reg.name, "MLP", "Previous year TEU"], format_func=full_name)
    p = reg.test[["ISO3", "Year", "TEU"]].copy()
    p["predicted"] = nn.predictions if model == "MLP" else reg.predictions[model]
    fig = px.scatter(p, x="TEU", y="predicted", color="Year", hover_data=["ISO3"], log_x=True, log_y=True,
                     labels={"TEU": "actual twenty-foot equivalent units",
                             "predicted": "predicted twenty-foot equivalent units", "ISO3": "Country code"}, title="Test years: actual vs predicted")
    lo, hi = p.TEU.min(), p.TEU.max()
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="gray"), name="perfect")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Try it: estimate throughput")
    a, b = st.columns(2)
    calls = a.number_input("Container-ship port calls per year", 100, 200000, 5000, step=100)
    lsci = b.slider("Liner Shipping Connectivity Index", 1.0, 160.0, 30.0)
    r1, r2 = st.columns(2)
    r1.metric(reg.name, f"{regression.predict_teu(reg, calls, lsci):,.0f} twenty-foot equivalent units")
    r2.metric("Neural network", f"{neural_net.predict_teu(nn, calls, lsci):,.0f} twenty-foot equivalent units")
    st.caption("A rough estimate that shows association, not cause. Keep inputs inside the range seen in the data "
               f"(port calls {reg.panel.Port_Calls.min():,.0f} to {reg.panel.Port_Calls.max():,.0f}).")


# ---------------------------------------------------------------- navigation
PAGES = {
    "Overview": page_overview,
    "Trade flows": page_trade,
    "Ports & routes": page_ports,
    "Chokepoints": page_chokepoints,
    "Models": page_models,
}

st.title("Global Maritime Trade Intelligence")
page = st.sidebar.radio("Section", list(PAGES))
st.sidebar.divider()
PAGES[page]()
