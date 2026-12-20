"""
⚽ Premier League 2024/25 – Interactive Dashboard (Streamlit)

Five pages, each one combining visualization with the course techniques:
  1. League Table      -> Visualization + EDA + Data preprocessing + Feature selection
  2. Top Players       -> Visualization + Preprocessing/scaling + Feature selection + PCA + 3 ML models
  3. Attack vs Defence -> Visualization + PCA (dimensionality reduction) + K-Means clustering
  4. Club Comparison   -> Visualization + 3 ML models (match prediction) + evaluation metrics
  5. Points Race       -> Visualization + 3 ML regression models (final-points projection) + evaluation metrics

Run with:  streamlit run app.py      (matches.csv and players.csv are loaded automatically)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, silhouette_score)
from sklearn.model_selection import (GroupKFold, KFold, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

st.set_page_config(page_title="Premier League 24/25", page_icon="⚽", layout="wide")
BASE = Path(__file__).parent
SEED = 42
TPL = "plotly_white"

CLUB_MAP = {
    "Brighton & Hove Albion": "Brighton", "Ipswich Town": "Ipswich",
    "Leicester City": "Leicester", "Manchester City": "Man City",
    "Manchester United": "Man United", "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest", "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham", "Wolverhampton Wanderers": "Wolves",
}
POS_NAMES = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
COUNT_COLS = ["Goals", "Assists", "Shots", "Shots On Target", "Touches", "Passes", "Successful Passes",
              "Crosses", "Through Balls", "Progressive Carries", "Carries Ended with Shot",
              "Possession Won", "Dispossessed", "Tackles", "Interceptions", "Clearances", "Blocks",
              "Ground Duels", "Aerial Duels", "Fouls"]
P90 = [c + " /90" for c in COUNT_COLS]          # "per 90 minutes" features


# ============================================================================
# DATA LOADING + PREPROCESSING (cached)
# ============================================================================
@st.cache_data
def load_matches():
    raw = pd.read_csv(BASE / "matches.csv", encoding="utf-8-sig")
    keep = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST", "HF", "AF",
            "HC", "AC", "HY", "AY", "HR", "AR", "AvgH", "AvgD", "AvgA"]
    df = raw[keep].copy()                                    # file has ~100 betting columns we do not need
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df = df.sort_values("Date").reset_index(drop=True)
    df["TotalGoals"] = df["FTHG"] + df["FTAG"]

    def side(prefix):                                        # one row per team per match
        o = "A" if prefix == "H" else "H"
        home = prefix == "H"
        return pd.DataFrame({
            "Date": df["Date"], "Team": df["HomeTeam" if home else "AwayTeam"],
            "Opponent": df["AwayTeam" if home else "HomeTeam"], "Venue": "Home" if home else "Away",
            "GF": df[f"FT{prefix}G"], "GA": df[f"FT{o}G"], "Shots": df[f"{prefix}S"], "SOT": df[f"{prefix}ST"],
            "Corners": df[f"{prefix}C"], "Fouls": df[f"{prefix}F"],
            "Yellow": df[f"{prefix}Y"], "Red": df[f"{prefix}R"],
        })

    long = pd.concat([side("H"), side("A")])
    long["Result"] = np.select([long.GF > long.GA, long.GF == long.GA], ["W", "D"], "L")
    long["Pts"] = long["Result"].map({"W": 3, "D": 1, "L": 0})
    long["CleanSheet"] = (long["GA"] == 0).astype(int)
    long = long.sort_values(["Team", "Date"]).reset_index(drop=True)
    long["Matchweek"] = long.groupby("Team").cumcount() + 1
    return df, long, raw.shape


@st.cache_data
def load_players():
    raw = pd.read_csv(BASE / "players.csv", encoding="utf-8-sig")
    p = raw.copy()
    p["Club"] = p["Club"].replace(CLUB_MAP)
    pct_cols = []
    for c in p.columns:                                      # "89%" (text) -> 89.0 (number)
        if p[c].dtype == "object" and p[c].astype(str).str.endswith("%").any():
            p[c] = p[c].astype(str).str.replace("%", "").astype(float)
            pct_cols.append(c)
    p["Role"] = p["Position"].map(POS_NAMES)
    p["Goals+Assists"] = p["Goals"] + p["Assists"]
    p.attrs["pct_cols"] = pct_cols
    return p, raw.shape


def build_table(long_df):
    t = long_df.groupby("Team").agg(
        P=("Pts", "size"), W=("Result", lambda s: (s == "W").sum()),
        D=("Result", lambda s: (s == "D").sum()), L=("Result", lambda s: (s == "L").sum()),
        GF=("GF", "sum"), GA=("GA", "sum"), Pts=("Pts", "sum"))
    t["GD"] = t["GF"] - t["GA"]
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index()
    t.insert(0, "Pos", range(1, len(t) + 1))
    return t


matches, long, RAW_MATCH_SHAPE = load_matches()
players, RAW_PLAYER_SHAPE = load_players()
all_teams = sorted(long["Team"].unique())
full_table = build_table(long)


@st.cache_data
def team_features():
    """One row per club: per-game averages (used for EDA, feature selection, PCA)."""
    g = long.groupby("Team")
    return pd.DataFrame({
        "Goals scored /game": g.GF.mean(), "Goals conceded /game": g.GA.mean(),
        "Shots /game": g.Shots.mean(), "Shots on target /game": g.SOT.mean(),
        "Corners /game": g.Corners.mean(), "Fouls /game": g.Fouls.mean(),
        "Yellow cards /game": g.Yellow.mean(), "Red cards /game": g.Red.mean(),
        "Clean sheet rate": g.CleanSheet.mean(),
        "Shot accuracy": g.SOT.sum() / g.Shots.sum(), "Conversion rate": g.GF.sum() / g.Shots.sum(),
        "Points /game": g.Pts.mean(),
    })


@st.cache_data
def get_outfield(min_minutes):
    o = players[(players["Position"] != "GKP") & (players["Minutes"] >= min_minutes)].copy().reset_index(drop=True)
    for c in COUNT_COLS:
        o[c + " /90"] = o[c] / o["Minutes"] * 90
    return o


# ============================================================================
# HEADER + NAVIGATION
# ============================================================================
st.title("⚽ Premier League 2024/25 Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("🏆 Champions", full_table.loc[0, "Team"], f"{full_table.loc[0, 'Pts']} pts")
c2.metric("Matches played", len(matches))
c3.metric("Total goals", int(matches["TotalGoals"].sum()))
c4.metric("Goals per match", f"{matches['TotalGoals'].mean():.2f}")

st.sidebar.header("🧭 Dashboard")
page = st.sidebar.radio("Page", ["League Table", "Top Players", "Attack vs Defence", "Club Comparison", "Points Race"])
with st.sidebar.expander("🛠️ Techniques used on each page"):
    st.markdown(
        "- **League Table** – EDA, data preprocessing, feature selection\n"
        "- **Top Players** – scaling, feature selection, PCA, 3 ML models\n"
        "- **Attack vs Defence** – PCA, K-Means clustering\n"
        "- **Club Comparison** – 3 ML models + metrics\n"
        "- **Points Race** – 3 ML regression models + metrics\n\n"
        "Every page also has interactive data visualization.")
st.sidebar.caption("Data loads automatically – no upload needed.")


# ============================================================================
# PAGE 1 – LEAGUE TABLE  (+ EDA, preprocessing, feature selection)
# ============================================================================
def page_league_table():
    t1, t2, t3 = st.tabs(["📊 League table", "🔍 EDA & data preprocessing", "🎯 Feature selection"])

    with t1:
        st.subheader("League table – drag the slider to see any matchweek")
        mw = st.slider("Matchweek", 1, int(long["Matchweek"].max()), int(long["Matchweek"].max()))
        venue = st.radio("Show results from", ["All matches", "Home only", "Away only"], horizontal=True)
        d = long[long["Matchweek"] <= mw]
        if venue == "Home only":
            d = d[d["Venue"] == "Home"]
        elif venue == "Away only":
            d = d[d["Venue"] == "Away"]
        table = build_table(d)
        n = len(table)

        def colour_rows(row):
            if row["Pos"] <= 4:
                c = "background-color: #d4edda"
            elif row["Pos"] == 5:
                c = "background-color: #d1ecf1"
            elif row["Pos"] > n - 3:
                c = "background-color: #f8d7da"
            else:
                c = ""
            return [c] * len(row)

        st.dataframe(table.style.apply(colour_rows, axis=1), hide_index=True, height=740)
        st.caption("🟩 Top 4 = Champions League   🟦 5th = Europa League   🟥 Bottom 3 = Relegation")

    with t2:
        st.subheader("Step 1 – Data preprocessing")
        used_missing = int(matches.isna().sum().sum())
        pl_missing = int(players.isna().sum().sum())
        steps = pd.DataFrame([
            ["Load matches.csv", f"{RAW_MATCH_SHAPE[0]} rows × {RAW_MATCH_SHAPE[1]} columns",
             f"Kept {matches.shape[1] - 1} useful columns (the rest are betting-odds columns)"],
            ["Missing values (matches)", f"{used_missing}", "None to fix ✅" if used_missing == 0 else "Review"],
            ["Duplicate matches", f"{int(matches.duplicated(['Date', 'HomeTeam', 'AwayTeam']).sum())}", "None to remove ✅"],
            ["Date column", "text '17/08/2024'", "Converted to real dates and sorted by date"],
            ["Reshape", f"{len(matches)} matches", f"Split into {len(long)} rows (one per team per match)"],
            ["New columns", "–", "Result (W/D/L), Points, Clean sheet, Matchweek, Total goals"],
            ["Load players.csv", f"{RAW_PLAYER_SHAPE[0]} rows × {RAW_PLAYER_SHAPE[1]} columns",
             f"Missing values: {pl_missing}"],
            ["Percent columns", f"{len(players.attrs.get('pct_cols', []))} columns stored as text ('89%')", "Converted to numbers"],
            ["Club names", "Short in matches.csv, long in players.csv", f"Harmonised ({len(CLUB_MAP)} names mapped)"],
            ["Duplicate players", f"{int(players.duplicated(['Player Name', 'Club']).sum())}", "None to remove ✅"],
        ], columns=["Step", "Found", "Action"])
        st.dataframe(steps, hide_index=True)

        bad = players[(players["Position"] != "GKP") & (players["Shots"] >= 40) & (players["Goals"] == 0)]
        st.warning(f"⚠️ Data-quality issue: {len(bad)} outfield players have 40+ shots but 0 goals and "
                   f"{int(((players['Shots On Target'] > players['Shots']) & (players['Position'] != 'GKP')).sum())} "
                   "players have more shots on target than shots – probably recording errors in the player file. "
                   "We keep the rows (true values are unknown) but treat player goal-scoring results with care.")

        st.subheader("Step 2 – Exploratory Data Analysis (EDA)")
        a, b = st.columns(2)
        with a:
            stat = st.selectbox("Match statistic", ["Goals", "Shots", "Shots on target", "Corners", "Fouls", "Yellow cards"])
            col = {"Goals": "GF", "Shots": "Shots", "Shots on target": "SOT", "Corners": "Corners",
                   "Fouls": "Fouls", "Yellow cards": "Yellow"}[stat]
            fig = px.histogram(long, x=col, color="Venue", barmode="overlay", opacity=0.65, marginal="box",
                               title=f"{stat} per team per match – Home vs Away",
                               color_discrete_map={"Home": "#2e8b57", "Away": "#d9534f"})
            fig.update_layout(template=TPL, xaxis_title=stat)
            st.plotly_chart(fig)
        with b:
            r = matches["FTR"].map({"H": "Home win", "D": "Draw", "A": "Away win"}).value_counts().reset_index()
            r.columns = ["Result", "Matches"]
            fig = px.pie(r, names="Result", values="Matches", title="Match results", hole=0.4, color="Result",
                         color_discrete_map={"Home win": "#55a868", "Draw": "#8172b3", "Away win": "#c44e52"})
            st.plotly_chart(fig)
        st.info(f"🏠 Home advantage: home teams average **{matches.FTHG.mean():.2f}** goals per match vs "
                f"**{matches.FTAG.mean():.2f}** for away teams.")

        tf = team_features()
        fig = px.imshow(tf.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        aspect="auto", height=640, title="Correlation between team statistics (per game)")
        st.plotly_chart(fig)
        st.caption("Red = rise together, blue = move in opposite directions. Look at the 'Points /game' row/column.")

    with t3:
        st.subheader("Which team statistics really explain league success?")
        st.markdown("Target: **points per game**. We rank the 11 candidate features with three methods "
                    "(correlation, ANOVA F-score, Random-Forest importance) and test how many features we really need.")
        tf = team_features()
        X, y = tf.drop(columns="Points /game"), tf["Points /game"]
        corr = X.corrwith(y)
        fs = pd.Series(f_regression(X, y)[0], index=X.columns)
        rf = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(X, y)
        imp = pd.Series(rf.feature_importances_, index=X.columns)
        norm = lambda s: s / s.max()
        scores = pd.DataFrame({"Correlation |r|": norm(corr.abs()), "F-score": norm(fs), "RF importance": norm(imp)})
        scores["Average"] = scores.mean(axis=1)
        scores = scores.sort_values("Average")
        fig = px.bar(scores.drop(columns="Average").reset_index().melt(id_vars="index"), y="index", x="value",
                     color="variable", barmode="group", orientation="h", height=520,
                     labels={"index": "", "value": "Score (scaled 0–1)", "variable": "Method"})
        fig.update_layout(template=TPL)
        st.plotly_chart(fig)

        k = st.slider("Keep the top-k features", 1, X.shape[1], 3)
        selected = scores.sort_values("Average", ascending=False).head(k).index.tolist()
        st.success("✅ Selected features: " + ", ".join(selected))

        # cross-validated R² for k = 1..n (selection happens INSIDE the pipeline -> no data leakage)
        cv = KFold(5, shuffle=True, random_state=SEED)
        r2 = [cross_val_score(make_pipeline(StandardScaler(), SelectKBest(f_regression, k=i), LinearRegression()),
                              X, y, cv=cv, scoring="r2").mean() for i in range(1, X.shape[1] + 1)]
        fig = px.line(x=list(range(1, X.shape[1] + 1)), y=r2, markers=True,
                      labels={"x": "Number of features kept", "y": "Cross-validated R²"},
                      title="How many features do we need to predict points per game?")
        fig.add_vline(x=k, line_dash="dash", line_color="red")
        fig.update_layout(template=TPL)
        st.plotly_chart(fig)
        st.info("Goals conceded, goals scored, clean sheets and shots on target are the strongest signals – a few well-chosen "
                "features explain most of a team's results, and extra ones add little. (Only 20 clubs, so treat this as a pattern, not a proof.)")


# ============================================================================
# PAGE 2 – TOP PLAYERS  (+ preprocessing, feature selection, PCA, 3 ML models)
# ============================================================================
@st.cache_data
def run_position_ml(min_minutes, k, use_pca, n_comp, test_pct):
    o = get_outfield(min_minutes)
    X, y = o[P90], o["Position"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_pct / 100, stratify=y, random_state=SEED)

    def pipe(model):          # scaling -> feature selection -> (PCA) -> model, all fitted on training data only
        steps = [StandardScaler(), SelectKBest(f_classif, k=k)]
        if use_pca:
            steps.append(PCA(n_components=min(n_comp, k), random_state=SEED))
        return make_pipeline(*steps, model)

    models = {"Logistic Regression": LogisticRegression(max_iter=3000),
              "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
              "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7)}
    labels = ["DEF", "MID", "FWD"]
    rows, cms = [], {}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, m in models.items():
        p = pipe(m)
        cv_acc = cross_val_score(p, Xtr, ytr, cv=cv, scoring="accuracy").mean()
        p.fit(Xtr, ytr)
        pred = p.predict(Xte)
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred),
                     "Precision (macro)": precision_score(yte, pred, average="macro", zero_division=0),
                     "Recall (macro)": recall_score(yte, pred, average="macro", zero_division=0),
                     "F1 (macro)": f1_score(yte, pred, average="macro", zero_division=0),
                     "5-fold CV accuracy": cv_acc})
        cms[name] = confusion_matrix(yte, pred, labels=labels)
    base = (yte == ytr.mode()[0]).mean()
    return pd.DataFrame(rows).set_index("Model"), cms, labels, base, len(Xtr), len(Xte)


def page_top_players():
    t1, t2, t3, t4 = st.tabs(["📊 Top players", "⚙️ Preprocessing & feature selection", "📐 PCA", "🤖 ML models"])

    with t1:
        st.subheader("Top scorers & assist providers")
        a, b, c = st.columns(3)
        metric = a.radio("Rank players by", ["Goals", "Assists", "Goals+Assists"], horizontal=True)
        top_n = b.slider("How many players?", 5, 25, 10)
        roles = c.multiselect("Position", list(POS_NAMES.values()), default=list(POS_NAMES.values()))
        clubs = st.multiselect("Club (leave empty = all clubs)", all_teams)
        pl = players[players["Role"].isin(roles)]
        if clubs:
            pl = pl[pl["Club"].isin(clubs)]
        top = pl.nlargest(top_n, metric).sort_values(metric)
        fig = px.bar(top, x=metric, y="Player Name", color="Club", orientation="h", text=metric,
                     hover_data=["Role", "Appearances", "Minutes"], height=max(380, 34 * top_n))
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis_title="", template=TPL, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig)

    with t2:
        st.subheader("Preprocessing: fair comparison of players")
        st.markdown("1. Keep **outfield** players with enough minutes  \n"
                    "2. Convert totals to **per-90-minute** values (a player with 3000 minutes naturally has more of "
                    "everything than one with 500)  \n3. **Scale** the features so they are comparable")
        mins = st.slider("Minimum minutes played", 300, 2000, 900, step=100, key="min_pre")
        o = get_outfield(mins)
        st.caption(f"{len(o)} outfield players kept (of {len(players)} in the file).")
        cols = st.multiselect("Features to compare", P90, default=["Goals /90", "Passes /90", "Tackles /90"])
        if cols:
            mm = pd.DataFrame(MinMaxScaler().fit_transform(o[cols]), columns=cols)
            sd = pd.DataFrame(StandardScaler().fit_transform(o[cols]), columns=cols)
            fig = make_subplots(rows=1, cols=3, subplot_titles=["Original", "Normalization (Min-Max 0–1)",
                                                                "Standardization (z-score)"])
            for j, data in enumerate([o[cols], mm, sd], start=1):
                for i, c in enumerate(cols):
                    fig.add_trace(go.Box(y=data[c].values, name=c.replace(" /90", ""), showlegend=(j == 1),
                                         legendgroup=c, marker_color=px.colors.qualitative.Set2[i % 8]), row=1, col=j)
            fig.update_layout(template=TPL, height=420)
            st.plotly_chart(fig)
            st.info("Raw features live on very different scales (passes ≈ 40 vs goals ≈ 0.1 per 90), so distance-based "
                    "methods would only 'see' passes. **Normalization** squeezes into 0–1 (sensitive to outliers); "
                    "**Standardization** gives mean 0 / std 1 and copes better with star-player outliers.")

        st.subheader("Feature selection: which stats best separate DEF / MID / FWD?")
        sel = SelectKBest(f_classif, k="all").fit(StandardScaler().fit_transform(o[P90]), o["Position"])
        fs = pd.Series(sel.scores_, index=[f.replace(" /90", "") for f in P90]).sort_values()
        kk = st.slider("Keep top-k features", 3, len(P90), 10, key="k_view")
        colours = ["#2e8b57" if f in fs.index[-kk:] else "#c9c9c9" for f in fs.index]
        fig = go.Figure(go.Bar(x=fs.values, y=fs.index, orientation="h", marker_color=colours))
        fig.update_layout(template=TPL, height=560, xaxis_title="ANOVA F-score (higher = better at separating positions)",
                          title="Green = selected features")
        st.plotly_chart(fig)

    with t3:
        st.subheader("PCA – compress 20 features into a few axes")
        mins = st.slider("Minimum minutes played", 300, 2000, 900, step=100, key="min_pca")
        o = get_outfield(mins)
        feats = st.multiselect("Features used in PCA", P90, default=P90, key="pca_feats")
        scaler_name = st.radio("Scaling before PCA", ["Standardization", "Min-Max", "None (raw – see the problem!)"],
                               horizontal=True)
        if len(feats) < 3:
            st.warning("Pick at least 3 features.")
        else:
            scaler = {"Standardization": StandardScaler(), "Min-Max": MinMaxScaler()}.get(scaler_name)
            X = scaler.fit_transform(o[feats]) if scaler else o[feats].values
            full = PCA(random_state=SEED).fit(X)
            cum = np.cumsum(full.explained_variance_ratio_)
            n80 = int(np.argmax(cum >= 0.8) + 1)
            pca = PCA(n_components=2, random_state=SEED)
            pcs = pca.fit_transform(X)
            o = o.assign(PC1=pcs[:, 0], PC2=pcs[:, 1])
            l, r = st.columns(2)
            with l:
                fig = go.Figure()
                xs = list(range(1, len(cum) + 1))
                fig.add_bar(x=xs, y=full.explained_variance_ratio_ * 100, name="Per component")
                fig.add_scatter(x=xs, y=cum * 100, name="Cumulative", mode="lines+markers")
                fig.add_hline(y=80, line_dash="dash", line_color="red")
                fig.update_layout(template=TPL, title=f"Variance explained – {n80} components keep 80%",
                                  xaxis_title="Component", yaxis_title="% variance")
                st.plotly_chart(fig)
            with r:
                fig = px.scatter(o, x="PC1", y="PC2", color="Position", hover_data=["Player Name", "Club", "Goals", "Assists"],
                                 category_orders={"Position": ["DEF", "MID", "FWD"]},
                                 title=f"Players in 2-D ({pca.explained_variance_ratio_.sum() * 100:.0f}% of variance)")
                fig.update_layout(template=TPL)
                st.plotly_chart(fig)
            if scaler_name.startswith("None"):
                st.error("Without scaling, a few big-number features (passes, touches) dominate PC1.")
            load = pd.DataFrame(pca.components_.T, index=[f.replace(" /90", "") for f in feats], columns=["PC1", "PC2"])
            pc = st.radio("Show loadings of", ["PC1", "PC2"], horizontal=True)
            fig = px.bar(load[pc].sort_values(), orientation="h", title=f"{pc}: which features build this axis?")
            fig.update_layout(template=TPL, showlegend=False, xaxis_title="Loading", yaxis_title="")
            st.plotly_chart(fig)

    with t4:
        st.subheader("Can a model guess a player's position from his stats?")
        st.markdown("Three models are trained on the same data and compared. Each model sits in a pipeline: "
                    "**standardization → feature selection → (optional PCA) → model**, so nothing from the test set leaks into training.")
        a, b, c, d = st.columns(4)
        mins = a.slider("Min. minutes", 300, 2000, 900, step=100, key="min_ml")
        k = b.slider("Features kept (top-k)", 3, len(P90), 12)
        use_pca = c.checkbox("Add PCA step", value=False)
        n_comp = c.slider("PCA components", 2, 10, 5) if use_pca else 5
        test_pct = d.slider("Test set (%)", 10, 40, 25)
        res, cms, labels, base, ntr, nte = run_position_ml(mins, k, use_pca, n_comp, test_pct)
        st.caption(f"Train: {ntr} players · Test: {nte} players · Baseline (always guess the most common position): {base:.1%}")

        best = res["F1 (macro)"].idxmax()
        st.success(f"🏅 Best model by F1: **{best}** (accuracy {res.loc[best, 'Accuracy']:.1%})")
        st.dataframe(res.style.format("{:.3f}").highlight_max(axis=0, color="#d4edda"))
        m = res.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(m, x="Metric", y="Score", color="Model", barmode="group", title="Model comparison")
        fig.add_hline(y=base, line_dash="dash", line_color="red", annotation_text="baseline accuracy")
        fig.update_layout(template=TPL, yaxis_range=[0, 1])
        st.plotly_chart(fig)
        pick = st.selectbox("Confusion matrix for", list(cms), index=list(cms).index(best))
        fig = px.imshow(cms[pick], x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"), title=f"{pick} – confusion matrix", width=520, height=460)
        st.plotly_chart(fig)
        st.info("Defenders and midfielders are classified well; forwards are the hardest class – there are far fewer of them "
                "and many attacking midfielders have forward-like stats. Try changing k and switching PCA on/off "
                "to see the effect (PCA usually does not help here: the 20 stats are already informative).")


# ============================================================================
# PAGE 3 – ATTACK VS DEFENCE  (+ PCA, K-Means)
# ============================================================================
def page_attack_defence():
    t1, t2 = st.tabs(["📊 Attack vs defence", "📐 Team PCA & clustering"])

    with t1:
        st.subheader("Goals scored vs goals conceded")
        v = st.radio("Venue", ["All", "Home", "Away"], horizontal=True)
        d = long if v == "All" else long[long["Venue"] == v]
        t = d.groupby("Team").agg(Scored=("GF", "sum"), Conceded=("GA", "sum"), Matches=("GF", "size")).reset_index()
        sort_by = st.selectbox("Sort bars by", ["Scored", "Conceded"])
        t = t.sort_values(sort_by, ascending=(sort_by == "Conceded"))
        left, right = st.columns(2)
        with left:
            m = t.melt(id_vars="Team", value_vars=["Scored", "Conceded"], var_name="Type", value_name="Goals")
            fig = px.bar(m, x="Team", y="Goals", color="Type", barmode="group", title="Goals scored and conceded",
                         color_discrete_map={"Scored": "#2e8b57", "Conceded": "#d9534f"})
            fig.update_layout(template=TPL, xaxis_title="", xaxis_tickangle=-45)
            st.plotly_chart(fig)
        with right:
            fig = px.scatter(t, x="Conceded", y="Scored", text="Team", size="Matches", title="Attack vs defence map")
            fig.update_traces(textposition="top center", marker=dict(color="#1f77b4", opacity=0.7))
            fig.add_vline(x=t["Conceded"].mean(), line_dash="dash", line_color="grey")
            fig.add_hline(y=t["Scored"].mean(), line_dash="dash", line_color="grey")
            fig.update_xaxes(autorange="reversed", title="Goals conceded (fewer is better →)")
            fig.update_yaxes(title="Goals scored")
            fig.update_layout(template=TPL)
            st.plotly_chart(fig)
        st.info("💡 Teams in the **top-right** corner score a lot and concede little – the best sides.")

    with t2:
        st.subheader("Playing style of every club in one picture")
        st.markdown("Each club is described by many per-game numbers. **PCA** compresses them to 2 axes and "
                    "**K-Means** groups clubs with a similar style (all features are standardized first).")
        tf = team_features().drop(columns="Points /game")
        feats = st.multiselect("Features", list(tf.columns), default=list(tf.columns))
        k = st.slider("Number of style groups (k)", 2, 6, 4)
        if len(feats) < 3:
            st.warning("Pick at least 3 features.")
            return
        X = StandardScaler().fit_transform(tf[feats])
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        pca = PCA(n_components=2, random_state=SEED)
        pcs = pca.fit_transform(X)
        out = pd.DataFrame({"Team": tf.index, "PC1": pcs[:, 0], "PC2": pcs[:, 1], "Style group": (km.labels_ + 1).astype(str),
                            "Points /game": team_features()["Points /game"].values})
        fig = px.scatter(out, x="PC1", y="PC2", color="Style group", text="Team", size="Points /game", height=560,
                         title=f"Clubs on the PCA map – bigger bubble = more points per game "
                               f"({pca.explained_variance_ratio_.sum() * 100:.0f}% of variance shown)",
                         category_orders={"Style group": sorted(out["Style group"].unique())})
        fig.update_traces(textposition="top center")
        fig.update_layout(template=TPL)
        st.plotly_chart(fig)
        if k < len(tf):
            st.caption(f"Silhouette score of this clustering: {silhouette_score(X, km.labels_):.2f} (closer to 1 = clearer groups)")

        l, r = st.columns(2)
        with l:
            load = pd.DataFrame(pca.components_.T, index=feats, columns=["PC1", "PC2"])
            pc = st.radio("Loadings of", ["PC1", "PC2"], horizontal=True)
            fig = px.bar(load[pc].sort_values(), orientation="h", title=f"What does {pc} mean?")
            fig.update_layout(template=TPL, showlegend=False, xaxis_title="Loading", yaxis_title="")
            st.plotly_chart(fig)
        with r:
            prof = pd.DataFrame(X, columns=feats).groupby(out["Style group"].values).mean()
            fig = px.imshow(prof, text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                            title="Style-group profile (red = above average)")
            st.plotly_chart(fig)
        st.dataframe(out.sort_values("Style group")[["Style group", "Team", "Points /game"]].round(2), hide_index=True)


# ============================================================================
# PAGE 4 – CLUB COMPARISON  (+ 3 ML models for match prediction)
# ============================================================================
@st.cache_data
def build_match_ml():
    """Pre-match features only: form over each team's previous 5 games (current game excluded) + bookmaker odds."""
    l = long.sort_values(["Team", "Date"]).copy()
    g = l.groupby("Team")
    for col in ["Pts", "GF", "GA", "SOT"]:
        l[f"{col}_form"] = g[col].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    form = l[["Date", "Team", "Pts_form", "GF_form", "GA_form", "SOT_form"]]
    df = (matches.merge(form.add_prefix("H_"), left_on=["Date", "HomeTeam"], right_on=["H_Date", "H_Team"])
                 .merge(form.add_prefix("A_"), left_on=["Date", "AwayTeam"], right_on=["A_Date", "A_Team"]))
    inv = 1 / df[["AvgH", "AvgD", "AvgA"]]
    df = df.copy()
    df[["P_home", "P_draw", "P_away"]] = inv.div(inv.sum(axis=1), axis=0).values
    ff = ["H_Pts_form", "H_GF_form", "H_GA_form", "H_SOT_form", "A_Pts_form", "A_GF_form", "A_GA_form", "A_SOT_form"]
    return df.dropna(subset=ff).sort_values("Date").reset_index(drop=True), ff, ["P_home", "P_draw", "P_away"]


def make_clf(name, k):
    model = {"Logistic Regression": LogisticRegression(max_iter=1000),
             "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, random_state=SEED),
             "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                            random_state=SEED)}[name]
    return make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), model)


@st.cache_data
def run_match_ml(train_pct, use_odds, k):
    df, ff, of = build_match_ml()
    feats = ff + (of if use_odds else [])
    k = min(k, len(feats))
    split = int(len(df) * train_pct / 100)
    tr, te = df.iloc[:split], df.iloc[split:]
    rows, cms = [], {}
    for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
        p = make_clf(name, k).fit(tr[feats], tr["FTR"])
        pred, proba = p.predict(te[feats]), p.predict_proba(te[feats])
        rows.append({"Model": name, "Accuracy": accuracy_score(te["FTR"], pred),
                     "Precision (macro)": precision_score(te["FTR"], pred, average="macro", zero_division=0),
                     "Recall (macro)": recall_score(te["FTR"], pred, average="macro", zero_division=0),
                     "F1 (macro)": f1_score(te["FTR"], pred, average="macro", zero_division=0),
                     "Log loss (lower = better)": log_loss(te["FTR"], proba, labels=["A", "D", "H"])})
        cms[name] = confusion_matrix(te["FTR"], pred, labels=["A", "D", "H"])
    base = (te["FTR"] == tr["FTR"].mode()[0]).mean()
    scores = pd.Series(SelectKBest(f_classif, k="all").fit(StandardScaler().fit_transform(tr[feats]), tr["FTR"]).scores_,
                       index=feats)
    return pd.DataFrame(rows).set_index("Model"), cms, base, len(tr), len(te), scores


def page_club_comparison():
    t1, t2 = st.tabs(["📊 Compare clubs", "🤖 Head-to-head predictor (ML)"])

    with t1:
        st.subheader("Compare clubs side by side")
        picked = st.multiselect("Choose 2–4 clubs", all_teams, default=full_table["Team"].head(3).tolist(),
                                max_selections=4)
        if len(picked) < 2:
            st.warning("Please pick at least two clubs.")
        else:
            s = long.groupby("Team").agg(
                Wins=("Result", lambda x: (x == "W").sum()), Draws=("Result", lambda x: (x == "D").sum()),
                Losses=("Result", lambda x: (x == "L").sum()), Points=("Pts", "sum"), Goals=("GF", "sum"),
                Conceded=("GA", "sum"), ShotsOnTarget=("SOT", "sum"), CleanSheets=("CleanSheet", "sum"))
            score = (s - s.min()) / (s.max() - s.min()) * 100         # Min-Max normalization: 100 = best in league
            score["Conceded"] = 100 - score["Conceded"]               # fewer goals conceded is better
            cats = ["Points", "Wins", "Goals", "ShotsOnTarget", "CleanSheets", "Conceded"]
            labels = ["Points", "Wins", "Goals scored", "Shots on target", "Clean sheets", "Defence (few goals conceded)"]
            left, right = st.columns(2)
            with left:
                fig = go.Figure()
                for club in picked:
                    fig.add_trace(go.Scatterpolar(r=score.loc[club, cats].tolist() + [score.loc[club, cats[0]]],
                                                  theta=labels + [labels[0]], fill="toself", name=club, opacity=0.55))
                fig.update_layout(title="Strength radar (100 = best in league)", template=TPL,
                                  polar=dict(radialaxis=dict(range=[0, 100], visible=True)))
                st.plotly_chart(fig)
            with right:
                wdl = s.loc[picked, ["Wins", "Draws", "Losses"]].reset_index().melt(
                    id_vars="Team", var_name="Result", value_name="Matches")
                fig = px.bar(wdl, x="Team", y="Matches", color="Result", text="Matches", title="Wins, draws and losses",
                             color_discrete_map={"Wins": "#2e8b57", "Draws": "#f0ad4e", "Losses": "#d9534f"})
                fig.update_layout(template=TPL, xaxis_title="")
                st.plotly_chart(fig)
            st.dataframe(s.loc[picked].rename(columns={"ShotsOnTarget": "Shots on target", "CleanSheets": "Clean sheets",
                                                       "Goals": "Goals scored", "Conceded": "Goals conceded"}))

    with t2:
        st.subheader("Who wins when two clubs meet? Three ML models compared")
        st.markdown("Only information known **before kick-off** is used: each team's form over its previous 5 games "
                    "(current game excluded) and, optionally, bookmaker odds. The models train on the early part of the "
                    "season and are tested on the latest matches – no peeking into the future.")
        df, ff, of = build_match_ml()
        a, b, c = st.columns(3)
        use_odds = a.checkbox("Include bookmaker odds", value=False)
        train_pct = b.slider("% of season for training", 50, 90, 75)
        nfeat = len(ff) + (len(of) if use_odds else 0)
        k = c.slider("Features kept (top-k)", 2, nfeat, nfeat)
        res, cms, base, ntr, nte, scores = run_match_ml(train_pct, use_odds, k)
        st.caption(f"Train: {ntr} matches · Test: {nte} matches · Baseline (always predict the most common result): {base:.1%}")

        best = res["F1 (macro)"].idxmax()
        st.dataframe(res.style.format("{:.3f}"))
        m = res.drop(columns="Log loss (lower = better)").reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(m, x="Metric", y="Score", color="Model", barmode="group", title="Model comparison on the test matches")
        fig.add_hline(y=base, line_dash="dash", line_color="red", annotation_text="baseline accuracy")
        fig.update_layout(template=TPL, yaxis_range=[0, 1])
        st.plotly_chart(fig)

        l, r = st.columns(2)
        with l:
            pick = st.selectbox("Confusion matrix for", list(cms), index=list(cms).index(best))
            fig = px.imshow(cms[pick], x=["Away", "Draw", "Home"], y=["Away", "Draw", "Home"], text_auto=True,
                            color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"), title=pick)
            st.plotly_chart(fig)
        with r:
            fig = px.bar(scores.sort_values(), orientation="h", title="Feature selection scores (ANOVA F)")
            fig.update_layout(template=TPL, showlegend=False, xaxis_title="F-score", yaxis_title="")
            st.plotly_chart(fig)
        st.info("Football is hard to predict: draws are almost never predicted correctly, form-only models barely beat "
                "the baseline and bookmaker odds help the most. With so few test matches small differences are mostly noise.")

        st.markdown("### 🎯 Try it: predict a fixture")
        h, a_, mdl = st.columns(3)
        home = h.selectbox("Home team", all_teams, index=all_teams.index("Liverpool"))
        away = a_.selectbox("Away team", all_teams, index=all_teams.index("Arsenal"))
        model_name = mdl.selectbox("Model", list(cms), index=list(cms).index(best))
        if home == away:
            st.warning("Pick two different teams.")
            return
        last5 = long.groupby("Team").tail(5).groupby("Team")[["Pts", "GF", "GA", "SOT"]].mean()
        row = {f"H_{x}_form": last5.loc[home, x] for x in ["Pts", "GF", "GA", "SOT"]}
        row.update({f"A_{x}_form": last5.loc[away, x] for x in ["Pts", "GF", "GA", "SOT"]})
        if use_odds:
            o1, o2, o3 = st.columns(3)
            oh = o1.number_input("Odds home win", 1.01, 30.0, 2.0)
            od = o2.number_input("Odds draw", 1.01, 30.0, 3.5)
            oa = o3.number_input("Odds away win", 1.01, 30.0, 3.8)
            inv = np.array([1 / oh, 1 / od, 1 / oa])
            row.update(dict(zip(of, inv / inv.sum())))
        feats = ff + (of if use_odds else [])
        final = make_clf(model_name, min(k, len(feats))).fit(df[feats], df["FTR"])
        proba = final.predict_proba(pd.DataFrame([row])[feats])[0]
        names = {"A": f"{away} win", "D": "Draw", "H": f"{home} win"}
        pdf = pd.DataFrame({"Outcome": [names[x] for x in final.classes_], "Probability": proba})
        fig = px.bar(pdf, x="Probability", y="Outcome", orientation="h", text=pdf["Probability"].map("{:.0%}".format))
        fig.update_layout(template=TPL, xaxis_range=[0, 1], height=250, yaxis_title="")
        st.plotly_chart(fig)
        st.caption("Uses each team's last 5 league games in the dataset. For fun only – not betting advice!")


# ============================================================================
# PAGE 5 – POINTS RACE  (+ 3 ML regression models: final-points projection)
# ============================================================================
PROJ_FEATS = ["Matchweek", "PPG", "GF_pg", "GA_pg", "Last5Pts"]


@st.cache_data
def projection_data():
    l = long.sort_values(["Team", "Matchweek"]).copy()
    l["PtsSoFar"] = l.groupby("Team")["Pts"].cumsum()
    g = l.groupby("Team")
    l["PPG"] = l["PtsSoFar"] / l["Matchweek"]
    l["GF_pg"] = g["GF"].cumsum() / l["Matchweek"]
    l["GA_pg"] = g["GA"].cumsum() / l["Matchweek"]
    l["Last5Pts"] = g["Pts"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    final = l.groupby("Team")["PtsSoFar"].transform("max")
    l["FinalPts"] = final
    l["Remaining"] = final - l["PtsSoFar"]
    return l.reset_index(drop=True)


@st.cache_data
def run_projection_ml():
    """Out-of-fold predictions: every club is predicted by a model that never saw that club (GroupKFold)."""
    d = projection_data()
    d = d[(d["Matchweek"] >= 5) & (d["Matchweek"] < 38)].reset_index(drop=True)
    models = {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
              "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
              "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                            random_state=SEED)}
    out = d[["Team", "Matchweek", "PtsSoFar", "FinalPts"]].copy()
    out["Naive (points/game × 38)"] = d["PPG"] * 38
    for name, m in models.items():
        pred = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=5).split(d, groups=d["Team"]):
            pred[te] = m.fit(d.loc[tr, PROJ_FEATS], d.loc[tr, "Remaining"]).predict(d.loc[te, PROJ_FEATS])
        out[name] = d["PtsSoFar"] + pred
    return out


def page_points_race():
    t1, t2 = st.tabs(["📊 Points race", "🔮 Final-points projection (ML)"])

    with t1:
        st.subheader("Points race through the season")
        sel = st.multiselect("Clubs to show", all_teams, default=full_table["Team"].head(5).tolist())
        l = long.copy()
        l["CumPts"] = l.groupby("Team")["Pts"].cumsum()
        fig = px.line(l[l["Team"].isin(sel)], x="Matchweek", y="CumPts", color="Team", markers=True,
                      hover_data=["Opponent", "Result"], height=520)
        fig.update_layout(template=TPL, yaxis_title="Cumulative points")
        st.plotly_chart(fig)
        st.caption("Hover over a point to see the opponent and result of that matchweek.")

    with t2:
        st.subheader("How many points will each club finish with?")
        st.markdown("Pick a matchweek and the models predict the **final points total** using only what was known at that "
                    "moment: points per game, goals for/against per game, last-5 form and the matchweek. "
                    "Each club is predicted by a model trained on the *other* clubs (grouped cross-validation) – "
                    "so there is no cheating.")
        res = run_projection_ml()
        model_cols = ["Naive (points/game × 38)", "Linear Regression", "Random Forest", "Gradient Boosting"]
        mw = st.slider("Matchweek at which we predict", 5, 37, 19)

        d = res[res["Matchweek"] == mw]
        rows = []
        for name in model_cols:
            e = d[name] - d["FinalPts"]
            rows.append({"Model": name, "MAE (points)": e.abs().mean(), "RMSE (points)": float(np.sqrt((e ** 2).mean())),
                         "R²": r2_score(d["FinalPts"], d[name])})
        met = pd.DataFrame(rows).set_index("Model")
        best = met["MAE (points)"].idxmin()
        st.success(f"At matchweek {mw}, the most accurate method is **{best}** – on average it is "
                   f"{met.loc[best, 'MAE (points)']:.1f} points away from the real final total.")
        st.dataframe(met.style.format("{:.2f}").highlight_min(subset=["MAE (points)", "RMSE (points)"], color="#d4edda")
                     .highlight_max(subset=["R²"], color="#d4edda"))

        # error over the season
        err = res.assign(**{c: (res[c] - res["FinalPts"]).abs() for c in model_cols}).groupby("Matchweek")[model_cols].mean()
        fig = px.line(err.reset_index().melt(id_vars="Matchweek", var_name="Model", value_name="MAE"),
                      x="Matchweek", y="MAE", color="Model", title="Prediction error shrinks as the season goes on",
                      labels={"MAE": "Mean absolute error (points)"})
        fig.add_vline(x=mw, line_dash="dash", line_color="grey")
        fig.update_layout(template=TPL)
        st.plotly_chart(fig)

        l, r = st.columns([1, 2])
        model = l.selectbox("Show projections from", model_cols, index=model_cols.index(best))
        clubs = r.multiselect("Clubs", all_teams, default=full_table["Team"].head(6).tolist(), key="proj_clubs")
        p = d[d["Team"].isin(clubs)].copy()
        p["Projected final"] = p[model].round(1)
        fig = go.Figure()
        fig.add_bar(x=p["Team"], y=p["PtsSoFar"], name=f"Points at matchweek {mw}", marker_color="#9ecae1")
        fig.add_bar(x=p["Team"], y=p["Projected final"], name="Projected final", marker_color="#2e8b57")
        fig.add_bar(x=p["Team"], y=p["FinalPts"], name="Actual final", marker_color="#d9534f")
        fig.update_layout(template=TPL, barmode="group", title="Now vs projected vs actual final points")
        st.plotly_chart(fig)
        st.dataframe(p.assign(Error=(p["Projected final"] - p["FinalPts"]).round(1))
                     .rename(columns={"PtsSoFar": "Points now", "FinalPts": "Actual final"})
                     [["Team", "Points now", "Projected final", "Actual final", "Error"]]
                     .sort_values("Projected final", ascending=False), hide_index=True)
        st.info("Early in the season every method is rough, and the ML models (especially Linear Regression) beat the naive rule. "
                "From mid-season the simple 'points per game × 38' rule is very hard to beat – with only 20 clubs there is "
                "not enough data for ML to add much. Use the matchweek slider and the error chart to see where the lines cross.")


{"League Table": page_league_table, "Top Players": page_top_players, "Attack vs Defence": page_attack_defence,
 "Club Comparison": page_club_comparison, "Points Race": page_points_race}[page]()
 