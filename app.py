"""
BondSage: tone of RBI Monetary Policy Committee (MPC) minutes and Indian bond yields.

How to run (Anaconda Prompt):
    conda activate bondsage
    cd C:\\Users\\Bharath\\BondSage
    streamlit run app.py

Put this file in the project folder, next to bondsage.py. It reads:
    data/final_tone_table_v4.csv          meeting-level scores for all 35 meetings
    outputs/finbert_v2/final_model        the saved FinBERT model (no retraining happens here)
    data/raw_pdfs                         optional, for the "use a PDF I already have" option
    data/sentences_model_scored_v2.csv    optional, sentence scores of the first 21 meetings
"""
import os
import re
import sys
import time
import zlib
import tempfile
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

LOCAL_MODEL = BASE / "outputs" / "finbert_v2" / "final_model"
# The local folder is used if it exists
# (your laptop); otherwise the model is downloaded from Hugging Face (the deployed app).
HF_MODEL_ID = "bharathmg685/bondsage-finbert-v2"
MODEL_DIR = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else HF_MODEL_ID
TABLE_V4 = BASE / "data" / "final_tone_table_v4.csv"
TABLE_V3 = BASE / "data" / "final_tone_table_v3.csv"
SENTENCE_CSV = BASE / "data" / "sentences_model_scored_v2.csv"
PDF_DIR = BASE / "data" / "raw_pdfs"

LABELS = ["hawkish", "dovish", "neutral"]          # same output order as the saved model
PHASE_ORDER = ["Rate cut", "Hold", "Rate hike"]
PHASE_COLORS = ["#2f6f9f", "#9aa3af", "#c05621"]

# ---------------------------------------------------------------------------
# Keyword baseline: the same lists and rule as in the project notebook
# ---------------------------------------------------------------------------
hawkish_phrases = [
    'withdrawal of accommodation', 'vote for a hike', 'vote to raise', 'vote for keeping the repo rate unchanged',
    'vigilant', 'upside risk to inflation', 'inflation risk', 'tightening', 'rate hike',
    'restrictive stance', 'inflation remains above target', 'generalisation of inflation',
    'de-anchoring', 'elevated inflation', 'persistent inflation', 'second-round effect',
    'price pressures', 'overheating', 'need to act', 'inflation expectations unanchored'
]
dovish_phrases = [
    'vote for a rate cut', 'vote to cut', 'vote to reduce the policy repo rate', 'accommodative stance',
    'change in stance to accommodative', 'support growth', 'benign inflation', 'growth slowdown',
    'downside risk to growth', 'ease', 'easing', 'rate cut', 'moderate inflation', 'contained inflation',
    'growth sacrifice', 'support demand', 'stimulate', 'lower interest rates', 'space to cut'
]
hawkish_words_single = [
    'hawkish', 'overheating', 'inflationary', 'tightening', 'tighten',
    'vigilant', 'restrictive', 'elevated', 'upside', 'hike', 'hiked',
    'raise', 'raised', 'persistent', 'de-anchor', 'unanchored'
]
dovish_words_single = [
    'dovish', 'benign', 'slowdown', 'moderate', 'moderating', 'ease',
    'easing', 'accommodative', 'cut', 'cuts', 'boon', 'downside',
    'contained', 'supportive', 'stimulus', 'soften', 'softening'
]


def keyword_label(sentence):
    s = sentence.lower()
    hawk = sum(2 if p in s else 0 for p in hawkish_phrases)
    dove = sum(2 if p in s else 0 for p in dovish_phrases)
    hawk += sum(1 if w in s else 0 for w in hawkish_words_single)
    dove += sum(1 if w in s else 0 for w in dovish_words_single)
    if hawk > dove:
        return "hawkish"
    if dove > hawk:
        return "dovish"
    return "neutral"


# ---------------------------------------------------------------------------
# Reading a minutes PDF
# ---------------------------------------------------------------------------
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
MON = "|".join(m.capitalize() for m in MONTHS)


def _last_day(seg, year):
    month, last = None, None
    pattern = rf"\b({MON})\b(?=\s*\d)|\b(\d{{1,2}})(?:st|nd|rd|th)?\b"
    for mon, d in re.findall(pattern, seg, flags=re.I):
        if mon:
            month = MONTHS[mon.lower()]
        elif d and month:
            last = (month, int(d))
    if not last:
        return None
    try:
        return dt.date(year, last[0], last[1])
    except ValueError:
        return None


def extract_meeting_date(text):
    """Last day of the meeting, read from the opening sentence of the minutes."""
    head = text[:4000]
    for pat in [r"\bheld\b(.{0,200}?)\b(20\d\d)\b", r"Committee\s+Meeting,?(.{0,120}?)\b(20\d\d)\b"]:
        m = re.search(pat, head, flags=re.I | re.S)
        if m:
            d = _last_day(m.group(1), int(m.group(2)))
            if d:
                return d
    return None


def name_date(stem):
    """MPC_Apr_19_2024 -> the minutes release date written in the file name (used only to sort the list)."""
    m = re.search(r"MPC_([A-Za-z]+)_(\d{1,2})_(20\d\d)", stem)
    if not m:
        return dt.date(1900, 1, 1)
    mon = {k[:3]: v for k, v in MONTHS.items()}.get(m.group(1).lower()[:3])
    try:
        return dt.date(int(m.group(3)), mon, int(m.group(2)))
    except (TypeError, ValueError):
        return dt.date(1900, 1, 1)


def read_pdf_text(path):
    import bondsage as bs
    raw = bs.extract_text(str(path))
    if isinstance(raw, (list, tuple)):
        raw = "\n".join(map(str, raw))
    return bs.clean_text(raw)


def split_into_sentences(text):
    import bondsage as bs
    return [str(s) for s in bs.split_sentences(text)]


# ---------------------------------------------------------------------------
# Scoring with the saved FinBERT model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the FinBERT model (first time only)...")
def load_model_cached():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    return tok, model


def score_sentences(sentences, progress=None, batch_size=32):
    """Returns an array of shape (n, 3): P(hawkish), P(dovish), P(neutral)."""
    n = len(sentences)
    if os.environ.get("BONDSAGE_FAKE_MODEL") == "1":      # used only by automated tests
        out = []
        for s in sentences:
            rng = np.random.default_rng(zlib.crc32(s.encode("utf-8")))
            z = rng.normal(size=3)
            e = np.exp(z - z.max())
            out.append(e / e.sum())
        if progress:
            progress(1.0)
        return np.array(out)
    import torch
    import torch.nn.functional as F
    tok, model = load_model_cached()
    chunks = []
    for i in range(0, n, batch_size):
        batch = tok(sentences[i:i + batch_size], padding=True, truncation=True,
                    max_length=96, return_tensors="pt")
        with torch.no_grad():
            logits = model(**batch).logits
        chunks.append(F.softmax(logits, dim=-1).numpy())
        if progress:
            progress(min(i + batch_size, n) / n)
    return np.vstack(chunks)


def analyse_text(text, progress=None):
    sentences = split_into_sentences(text)
    if not sentences:
        raise ValueError("No sentences were found in this PDF. Check that it is a text PDF and not a scan.")
    probs = score_sentences(sentences, progress)
    sdf = pd.DataFrame({
        "sentence": sentences,
        "p_hawkish": probs[:, 0],
        "p_dovish": probs[:, 1],
        "p_neutral": probs[:, 2],
    })
    sdf["score"] = sdf["p_hawkish"] - sdf["p_dovish"]
    sdf["model_label"] = np.array(LABELS)[probs.argmax(axis=1)]
    sdf["keyword_label"] = [keyword_label(s) for s in sentences]
    n = len(sdf)
    summary = {
        "n_sentences": n,
        "tone_prob": float(sdf["score"].mean()),
        "tone_count": float(((sdf["model_label"] == "hawkish").sum() - (sdf["model_label"] == "dovish").sum()) / n),
        "tone_lex": float(((sdf["keyword_label"] == "hawkish").sum() - (sdf["keyword_label"] == "dovish").sum()) / n),
        "meeting_date": extract_meeting_date(text),
        "looks_like_minutes": "minutes of the monetary policy committee" in text[:1500].lower(),
    }
    return sdf, summary


# ---------------------------------------------------------------------------
# Data and statistics
# ---------------------------------------------------------------------------
def phase_from_bps(x):
    if pd.isna(x):
        return "Hold"
    if x < 0:
        return "Rate cut"
    if x > 0:
        return "Rate hike"
    return "Hold"


@st.cache_data(show_spinner=False)
def load_table(path_str, mtime):
    df = pd.read_csv(path_str, parse_dates=["meeting_date"])
    missing = [c for c in ["meeting_date", "tone_prob", "repo_change"] if c not in df.columns]
    if missing:
        raise ValueError("The meeting table is missing these columns: " + ", ".join(missing))
    for c in ["tone_count", "tone_lex", "dy_primary", "cpi_proj"]:
        if c not in df.columns:
            df[c] = np.nan
    df["phase"] = df["repo_change"].apply(phase_from_bps)
    return df.sort_values("meeting_date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_sentence_scores(path_str, mtime):
    sdf = pd.read_csv(path_str)
    needed = {"meeting_date", "sentence", "hawkish_prob", "dovish_prob"}
    if not needed.issubset(sdf.columns):
        return None
    sdf["meeting_date"] = pd.to_datetime(sdf["meeting_date"], errors="coerce")
    sdf["score"] = sdf["hawkish_prob"] - sdf["dovish_prob"]
    return sdf


def perm_corr_p(x, y, n_perm=20000, seed=42):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r0 = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(seed)
    ys = rng.permuted(np.tile(y, (n_perm, 1)), axis=1)
    xc = x - x.mean()
    yc = ys - ys.mean(axis=1, keepdims=True)
    r = (yc @ xc) / (np.sqrt((yc ** 2).sum(axis=1)) * np.sqrt((xc ** 2).sum()))
    p = (np.sum(np.abs(r) >= abs(r0) - 1e-12) + 1) / (n_perm + 1)
    return r0, p


def corr_boot_ci(x, y, n_boot=5000, seed=42):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    xs, ys = x[idx], y[idx]
    xc = xs - xs.mean(axis=1, keepdims=True)
    yc = ys - ys.mean(axis=1, keepdims=True)
    den = np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (xc * yc).sum(axis=1) / den
    r = r[np.isfinite(r)]
    return np.percentile(r, [2.5, 97.5])


def group_diff_p(x, is_group, n_perm=20000, seed=42):
    x = np.asarray(x, float)
    g = np.asarray(is_group, bool)
    k, n = int(g.sum()), len(x)
    if k == 0 or k == n:
        return np.nan, np.nan, np.nan, np.nan
    obs = x[g].mean() - x[~g].mean()
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n_perm, n)), axis=1)[:, :k]
    s = x[idx].sum(axis=1)
    stat = s / k - (x.sum() - s) / (n - k)
    p = (np.sum(np.abs(stat) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    return x[g].mean(), x[~g].mean(), obs, p


def build_stats(d):
    rows = []
    y = d.dropna(subset=["dy_primary"])
    if len(y) >= 8:
        x, yy = y["tone_prob"].to_numpy(), y["dy_primary"].to_numpy()
        r, p = perm_corr_p(x, yy)
        lo, hi = corr_boot_ci(x, yy)
        rows.append(("Tone vs yield change after the minutes (primary test)",
                     f"r = {r:+.3f}", f"p = {p:.2f}", f"n = {len(y)}; 95% interval {lo:+.2f} to {hi:+.2f}"))
    s = d[d["repo_change"] <= 0]
    mc, mh, diff, p = group_diff_p(s["tone_prob"], s["repo_change"] < 0)
    if not np.isnan(diff):
        rows.append(("Tone at rate cuts vs holds (exploratory)", f"{mc:+.3f} vs {mh:+.3f}", f"p = {p:.3f}",
                     f"{int((s['repo_change'] < 0).sum())} cuts, {int((s['repo_change'] == 0).sum())} holds"))
    s = d[d["repo_change"] >= 0]
    mc, mh, diff, p = group_diff_p(s["tone_prob"], s["repo_change"] > 0)
    if not np.isnan(diff):
        rows.append(("Tone at rate hikes vs holds (exploratory)", f"{mc:+.3f} vs {mh:+.3f}", f"p = {p:.3f}",
                     f"{int((s['repo_change'] > 0).sum())} hikes, {int((s['repo_change'] == 0).sum())} holds"))
    c = d.dropna(subset=["cpi_proj"])
    if len(c) >= 8:
        r, p = perm_corr_p(c["tone_prob"].to_numpy(), c["cpi_proj"].to_numpy())
        rows.append(("Tone vs RBI inflation projection (exploratory)", f"r = {r:+.3f}", f"p = {p:.4f}", f"n = {len(c)}"))
    return pd.DataFrame(rows, columns=["Test", "Result", "Significance", "Detail"])


def sample_options(table):
    out = {}
    for label, start in [("Primary sample, from Oct 2021", "2021-10-01"),
                         ("From Apr 2022", "2022-04-01"),
                         ("All meetings", "1900-01-01")]:
        n = int((table["meeting_date"] >= start).sum())
        out[f"{label} ({n} meetings)"] = start
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def phase_color():
    return alt.Color("phase:N", scale=alt.Scale(domain=PHASE_ORDER, range=PHASE_COLORS),
                     legend=alt.Legend(title="RBI decision"))


def history_chart(d):
    base = alt.Chart(d).encode(x=alt.X("meeting_date:T", title=None))
    line = base.mark_line(color="#c3c9d2", strokeWidth=1.5).encode(
        y=alt.Y("tone_prob:Q", title="Tone score (FinBERT)"))
    pts = base.mark_circle(size=110, opacity=0.95).encode(
        y="tone_prob:Q", color=phase_color(),
        tooltip=[alt.Tooltip("meeting_date:T", title="Meeting"),
                 alt.Tooltip("tone_prob:Q", title="Tone", format="+.3f"),
                 alt.Tooltip("phase:N", title="Decision"),
                 alt.Tooltip("repo_change:Q", title="Change (bps)")])
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#6b7280", strokeDash=[4, 4]).encode(y="y:Q")
    return (line + pts + zero).properties(height=340, width="container")


def scatter_chart(d, highlight=None):
    """highlight: None, or {"tone": ..., "dy": value or None, "label": ...} for the PDF being scored."""
    y = d.dropna(subset=["dy_primary"])
    pts = alt.Chart(y).mark_circle(size=110, opacity=0.85).encode(
        x=alt.X("tone_prob:Q", title="Tone score (FinBERT)"),
        y=alt.Y("dy_primary:Q", title="Change in Indian 10-year yield (percentage points)"),
        color=phase_color(),
        tooltip=[alt.Tooltip("meeting_date:T", title="Meeting"),
                 alt.Tooltip("tone_prob:Q", title="Tone", format="+.3f"),
                 alt.Tooltip("dy_primary:Q", title="Yield change", format="+.3f"),
                 alt.Tooltip("phase:N", title="Decision")])
    fit = alt.Chart(y).transform_regression("tone_prob", "dy_primary").mark_line(color="#111827").encode(
        x="tone_prob:Q", y="dy_primary:Q")
    layers = [pts, fit]
    if highlight is not None:
        tone = float(highlight["tone"])
        if highlight.get("dy") is not None:
            dy = float(highlight["dy"])
        else:
            slope, intercept = np.polyfit(y["tone_prob"], y["dy_primary"], 1)
            dy = float(intercept + slope * tone)
            layers.append(alt.Chart(pd.DataFrame({"tone_prob": [tone]})).mark_rule(
                color="#111827", strokeDash=[5, 4]).encode(x=alt.X("tone_prob:Q", title="Tone score (FinBERT)")))
        hp = pd.DataFrame({"tone_prob": [tone], "dy_primary": [dy], "label": [highlight["label"]]})
        layers.append(alt.Chart(hp).mark_point(shape="diamond", size=330, filled=True, color="#111827").encode(
            x=alt.X("tone_prob:Q", title="Tone score (FinBERT)"),
            y=alt.Y("dy_primary:Q", title="Change in Indian 10-year yield (percentage points)"),
            tooltip=[alt.Tooltip("label:N", title="")]))
        layers.append(alt.Chart(hp).mark_text(align="left", dx=14, dy=-14, fontWeight="bold", color="#111827").encode(
            x="tone_prob:Q", y="dy_primary:Q", text="label:N"))
    return alt.layer(*layers).properties(height=340, width="container")


def yield_summary(d):
    y = d.dropna(subset=["dy_primary"])
    if len(y) < 8:
        return None
    x, yy = y["tone_prob"].to_numpy(), y["dy_primary"].to_numpy()
    r, p = perm_corr_p(x, yy)
    lo, hi = corr_boot_ci(x, yy)
    slope, intercept = np.polyfit(x, yy, 1)
    return {"n": len(y), "r": float(r), "p": float(p), "lo": float(lo), "hi": float(hi),
            "slope": float(slope), "intercept": float(intercept), "y_sd": float(yy.std(ddof=1))}


def verdict_text(sm):
    base = (f"Across the {sm['n']} meetings, tone and the change in the 10-year G-Sec yield after the minutes have a "
            f"correlation of {sm['r']:+.2f} (permutation p = {sm['p']:.2f}; 95% interval {sm['lo']:+.2f} to {sm['hi']:+.2f}). "
            f"On the fitted line, a rise of 0.1 in tone goes with {sm['slope'] * 0.1:+.3f} percentage points in yield, "
            f"small next to the typical yield change of {sm['y_sd']:.3f} points.")
    if sm["p"] >= 0.05:
        return ("**No statistically significant relationship.** " + base +
                " This does not prove there is none: with this few meetings only a fairly strong relationship could be detected.")
    return ("**A statistically significant relationship appears in this sample.** " + base +
            " Treat it with caution: it is exploratory, and the project's primary test (32 meetings) found no significant link.")


def tone_yield_time_chart(d):
    y = d.dropna(subset=["dy_primary"])
    base = alt.Chart(y).encode(x=alt.X("meeting_date:T", title=None))
    bars = base.mark_bar(opacity=0.6, size=9).encode(
        y=alt.Y("dy_primary:Q", title="Yield change after the minutes (pp)", axis=alt.Axis(titleColor="#c05621")),
        color=alt.condition(alt.datum.dy_primary > 0, alt.value("#c05621"), alt.value("#2f6f9f")),
        tooltip=[alt.Tooltip("meeting_date:T", title="Meeting"),
                 alt.Tooltip("dy_primary:Q", title="Yield change (pp)", format="+.3f"),
                 alt.Tooltip("tone_prob:Q", title="Tone", format="+.3f")])
    line = base.mark_line(color="#111827", point=True).encode(
        y=alt.Y("tone_prob:Q", title="Tone score (FinBERT)", axis=alt.Axis(titleColor="#111827")))
    return alt.layer(bars, line).resolve_scale(y="independent").properties(height=320, width="container")


GROUP_NAMES = ["Most dovish third", "Middle third", "Most hawkish third"]


def tone_group_data(d):
    y = d.dropna(subset=["dy_primary"]).copy()
    y["group"] = pd.qcut(y["tone_prob"].rank(method="first"), 3, labels=GROUP_NAMES)
    g = y.groupby("group", observed=True)["dy_primary"].agg(["mean", "std", "count"]).reset_index()
    g["se"] = g["std"] / np.sqrt(g["count"])
    g["lo"] = g["mean"] - g["se"]
    g["hi"] = g["mean"] + g["se"]
    g["name"] = g["group"].astype(str) + " (n=" + g["count"].astype(str) + ")"
    return g


def tone_group_chart(g):
    names = GROUP_NAMES
    order = list(g["name"])
    bars = alt.Chart(g).mark_bar(size=70).encode(
        x=alt.X("name:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("mean:Q", title="Average yield change (pp)"),
        color=alt.Color("group:N", legend=None, scale=alt.Scale(domain=names, range=["#2f6f9f", "#9aa3af", "#c05621"])),
        tooltip=[alt.Tooltip("name:N", title="Group"), alt.Tooltip("mean:Q", title="Average (pp)", format="+.4f")])
    err = alt.Chart(g).mark_rule(color="#111827", strokeWidth=2).encode(
        x=alt.X("name:N", sort=order, title=None), y="lo:Q", y2="hi:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#6b7280", strokeDash=[4, 4]).encode(y="y:Q")
    return (bars + err + zero).properties(height=300, width="container")


def position_chart(table, tone):
    pts = alt.Chart(table).mark_circle(size=100, opacity=0.8).encode(
        x=alt.X("tone_prob:Q", title="Tone score (FinBERT)"),
        y=alt.Y("phase:N", sort=PHASE_ORDER, title=None),
        color=alt.Color("phase:N", scale=alt.Scale(domain=PHASE_ORDER, range=PHASE_COLORS), legend=None),
        tooltip=[alt.Tooltip("meeting_date:T", title="Meeting"),
                 alt.Tooltip("tone_prob:Q", title="Tone", format="+.3f"),
                 alt.Tooltip("phase:N", title="Decision")])
    rule = alt.Chart(pd.DataFrame({"x": [tone]})).mark_rule(color="#111827", strokeWidth=2.5).encode(x="x:Q")
    return (pts + rule).properties(height=180, width="container")


def label_counts(sdf):
    rows = []
    for lab in LABELS:
        rows.append({"Label": lab,
                     "FinBERT": int((sdf["model_label"] == lab).sum()),
                     "Keyword list": int((sdf["keyword_label"] == lab).sum())})
    return pd.DataFrame(rows)


def sentence_view(df, score_col="score", k=8, hawkish=True):
    d = df.sort_values(score_col, ascending=not hawkish).head(k).copy()
    return d


def md_escape(text):
    return re.sub(r"([\\`*_\[\]<>#$~|])", r"\\\1", text)


def sentence_list(df, labels=True):
    """Shows full sentences (tables cut long text off), one per line with its score."""
    if df.empty:
        st.write("Nothing to show.")
        return
    lines = []
    for r in df.itertuples():
        head = f"`{r.score:+.3f}`"
        if labels and hasattr(r, "model_label"):
            head += f" FinBERT: **{r.model_label}** | keyword list: **{r.keyword_label}**"
        lines.append(f"- {head}  \n  {md_escape(str(r.sentence))}")
    st.markdown("\n".join(lines))


def signed(x):
    return f"{x:+.3f}"


# ---------------------------------------------------------------------------
# Tab 1: score a PDF
# ---------------------------------------------------------------------------
def render_result(res, table):
    sdf, summ = res["sentences"], res["summary"]
    tone = summ["tone_prob"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meeting date (read from the text)", str(summ["meeting_date"]) if summ["meeting_date"] else "not found")
    c2.metric("Sentences scored", f"{summ['n_sentences']:,}")
    c3.metric("Tone score (FinBERT)", signed(tone))
    c4.metric("Tone by keyword list", signed(summ["tone_lex"]))
    lo, hi = table["tone_prob"].min(), table["tone_prob"].max()
    st.caption(f"The score runs from -1 (dovish) to +1 (hawkish). Across the {len(table)} meetings in our data it ranged "
               f"from {lo:+.2f} to {hi:+.2f}. Scored in {res['seconds']:.0f} seconds.")
    if not summ["looks_like_minutes"]:
        st.warning("This PDF does not open like RBI MPC minutes. Make sure you used the minutes, "
                   "not the resolution or the policy statement.")

    stored = None
    if summ["meeting_date"] is not None:
        hit = table[table["meeting_date"].dt.date == summ["meeting_date"]]
        if not hit.empty:
            stored = hit.iloc[0]
    if stored is not None:
        diff = abs(float(stored["tone_prob"]) - tone)
        if diff < 1e-3:
            st.success(f"This meeting is in the dataset. Its stored tone score is {signed(float(stored['tone_prob']))}, "
                       f"which matches the score computed here (difference {diff:.5f}).")
        else:
            st.warning(f"This meeting is in the dataset with a stored tone score of {signed(float(stored['tone_prob']))}, "
                       f"but the score computed here is {signed(tone)}. Check that this is the same minutes file.")

    st.markdown("#### Where this meeting sits among past meetings")
    st.altair_chart(position_chart(table, tone))
    pct = float((table["tone_prob"] < tone).mean() * 100)
    near = table.assign(gap=(table["tone_prob"] - tone).abs()).sort_values("gap").head(3)
    near_text = "; ".join(
        f"{r.meeting_date:%b %Y} ({r.phase.lower()}, {r.tone_prob:+.3f})" for r in near.itertuples())
    st.write(f"More hawkish than {pct:.0f}% of the {len(table)} past meetings. "
             f"Closest in tone: {near_text}. The black line is this meeting.")

    st.markdown("#### Does this tone relate to the 10-year G-Sec yield?")
    sm = yield_summary(table)
    if sm is None:
        st.info("There are too few meetings with yield data to test this.")
    else:
        if stored is not None and pd.notna(stored["dy_primary"]):
            hl = {"tone": tone, "dy": float(stored["dy_primary"]), "label": "This meeting"}
            actual = (f"For this meeting the 10-year yield actually changed by {float(stored['dy_primary']):+.3f} "
                      f"percentage points between just before the minutes were released and one trading day after.")
        else:
            hl = {"tone": tone, "dy": None, "label": "This tone"}
            fitted = sm["intercept"] + sm["slope"] * tone
            actual = (f"This meeting is not in the data, so its yield change is not known yet. At this tone the fitted line "
                      f"gives {fitted:+.3f} percentage points. That is not a forecast: the typical yield change is "
                      f"{sm['y_sd']:.3f} points either way, far larger than the fitted value.")
        st.altair_chart(scatter_chart(table, highlight=hl))
        st.caption("Each dot is a past meeting: tone score across, change in the Indian 10-year yield up. The yield change is "
                   "measured from the last close before the minutes were released to one trading day after. "
                   "The black line is the fitted line and the diamond is this meeting.")
        st.info(verdict_text(sm))
        st.write(actual)

    st.markdown("#### The sentences behind the score")
    st.caption("Single-sentence labels are weak (see the warning at the top). Read these as examples of what pulls "
               "the average up or down, and check any sentence where FinBERT and the keyword list disagree.")
    k = st.slider("Sentences to show on each side", 3, 20, 8)
    t_h, t_d = st.tabs(["Most hawkish sentences", "Most dovish sentences"])
    with t_h:
        sentence_list(sentence_view(sdf, k=k, hawkish=True), labels=True)
    with t_d:
        sentence_list(sentence_view(sdf, k=k, hawkish=False), labels=True)

    st.markdown("#### How many sentences got each label")
    st.dataframe(label_counts(sdf), hide_index=True)
    st.download_button("Download all sentence scores (CSV)", data=sdf.to_csv(index=False).encode("utf-8"),
                       file_name="bondsage_sentence_scores.csv", mime="text/csv")


def tab_score(table):
    st.subheader("Score a minutes PDF")
    st.write("Upload the PDF of one set of MPC minutes, or pick one that is already in your project folder. "
             "Scoring runs on the app's CPU and takes 1 to 2 minutes. The app does not keep the PDF after scoring.")
    source = st.radio("PDF source", ["Upload a PDF", "Use a PDF from data/raw_pdfs"], horizontal=True)
    upload, chosen = None, None
    if source == "Upload a PDF":
        upload = st.file_uploader("Minutes PDF", type=["pdf"])
    else:
        files = sorted(PDF_DIR.glob("*.pdf"), key=lambda f: name_date(f.stem), reverse=True) if PDF_DIR.exists() else []
        if files:
            chosen = st.selectbox("File (newest first)", [f.name for f in files])
        else:
            st.info("No PDFs found in data/raw_pdfs. Upload a PDF instead.")
    ready = (upload is not None) or (chosen is not None)
    if st.button("Score this PDF", type="primary", disabled=not ready):
        tmp_path = None
        try:
            if upload is not None:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(upload.getvalue())
                    tmp_path = tmp.name
                path, label = tmp_path, upload.name
            else:
                path, label = PDF_DIR / chosen, chosen
            bar = st.progress(0.0, text="Reading the PDF...")
            t0 = time.time()
            text = read_pdf_text(path)
            bar.progress(0.02, text="Scoring sentences...")
            sdf, summ = analyse_text(text, progress=lambda f: bar.progress(0.02 + 0.98 * f, text="Scoring sentences..."))
            bar.empty()
            st.session_state["result"] = {"sentences": sdf, "summary": summ, "label": label, "seconds": time.time() - t0}
        except ModuleNotFoundError as e:
            st.error(f"A required package or file is missing: {e}. Run the app from the project folder, "
                     "next to bondsage.py, inside the bondsage conda environment.")
        except OSError as e:
            st.error(f"The saved model could not be loaded from {MODEL_DIR}. Check that the model folder exists, or that the Hugging Face model name is correct and public. Details: {e}")
        except ValueError as e:
            st.error(str(e))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    res = st.session_state.get("result")
    if res:
        st.markdown(f"##### Result for {res['label']}")
        render_result(res, table)


def tab_yield(table):
    st.subheader("Tone against the 10-year G-Sec yield, all meetings")
    st.write("Each meeting has a tone score from its minutes and a change in the Indian 10-year government bond yield, "
             "measured from the last close before the minutes were released to one trading day after. "
             "The question is whether meetings with a more hawkish tone saw yields rise more, or fall.")
    options = sample_options(table)
    names = list(options.keys())
    default = [i for i, n in enumerate(names) if n.startswith("All meetings")][0]
    choice = st.selectbox("Meetings to include", names, index=default, key="yield_sample")
    d = table[table["meeting_date"] >= options[choice]].reset_index(drop=True)
    sm = yield_summary(d)
    if sm is None:
        st.info("Too few meetings with yield data in this sample.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meetings", sm["n"])
    c2.metric("Correlation (r)", f"{sm['r']:+.2f}")
    c3.metric("Permutation p-value", f"{sm['p']:.2f}")
    c4.metric("95% interval for r", f"{sm['lo']:+.2f} to {sm['hi']:+.2f}")
    st.info(verdict_text(sm))

    st.markdown("#### Scatter: each dot is one meeting")
    st.altair_chart(scatter_chart(d))
    st.caption("The black line is a simple fit. It slopes slightly down, but the dots are widely scattered around it.")

    st.markdown("#### Over time: tone (line) and yield change (bars)")
    st.altair_chart(tone_yield_time_chart(d))
    st.caption("If tone moved yields, the bars would tend to rise and fall with the line. Here they show no clear pattern. "
               "Orange bars are yield rises, blue bars are falls.")

    if sm["n"] >= 9:
        st.markdown("#### Average yield change by tone group")
        g = tone_group_data(d)
        st.altair_chart(tone_group_chart(g))
        means = ", ".join(f"{r.mean:+.3f} pp for the {str(r.group).lower()}" for r in g.itertuples())
        st.caption(f"Meetings are split into three equal groups by tone; the black whiskers show one standard error. "
                   f"Average yield change: {means}. Compare the gap between the left and right bars with the whiskers: "
                   f"if they overlap, the gap is within the noise.")

    st.markdown("#### The tests behind this")
    st.dataframe(build_stats(d), hide_index=True)
    st.caption("Same methods as the project paper (permutation tests, 20,000 shuffles). Only the first test was fixed in advance; "
               "the others are exploratory. The p-values can differ by about 0.01 from run to run.")
    st.markdown("**With controls (project paper, exploratory).** Adding the US 10-year yield, Brent crude oil and the RBI's "
                "inflation projection leaves tone non-significant (p = 0.88 in the full one-day model). Brent crude is the only "
                "variable with a stable association with yield changes (robust p = 0.015).")


# ---------------------------------------------------------------------------
# Tab 2: history and live statistics
# ---------------------------------------------------------------------------
def tab_history(table):
    st.subheader("Tone of every meeting")
    options = sample_options(table)
    choice = st.selectbox("Sample", list(options.keys()))
    d = table[table["meeting_date"] >= options[choice]].reset_index(drop=True)
    st.altair_chart(history_chart(d))
    st.caption("Each dot is one meeting, coloured by what the RBI did with the repo rate. "
               "Tone is lower around the 2025 cuts and higher around the 2022 and 2026 hikes.")

    st.markdown("#### FinBERT against a keyword list")
    scores = {"FinBERT mean probability": "tone_prob", "FinBERT label count": "tone_count", "Keyword list": "tone_lex"}
    use = d.dropna(subset=list(scores.values()))
    rows = []
    for name, col in scores.items():
        y = use.dropna(subset=["dy_primary"])
        r = float(np.corrcoef(y[col], y["dy_primary"])[0, 1]) if len(y) > 3 else np.nan
        rc = float(np.corrcoef(use[col], use["tone_prob"])[0, 1]) if len(use) > 3 else np.nan
        rows.append({"Score": name, "Correlation with FinBERT mean probability": round(rc, 3),
                     "Correlation with yield change": round(r, 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("The three scores are almost the same, and the keyword list does as well as FinBERT on these tests.")

    st.markdown("#### All meetings in this sample")
    show = d[["meeting_date", "phase", "repo_change", "tone_prob", "tone_lex", "dy_primary", "cpi_proj"]].copy()
    show["meeting_date"] = show["meeting_date"].dt.date
    show.columns = ["Meeting", "Decision", "Repo change (bps)", "Tone (FinBERT)", "Tone (keyword list)",
                    "Yield change (pp)", "Inflation projection (%)"]
    st.dataframe(show.sort_values("Meeting", ascending=False), hide_index=True)


# ---------------------------------------------------------------------------
# Tab 3: what the results show
# ---------------------------------------------------------------------------
RESULTS = [
    ("Does tone follow the rate cycle?",
     "Lower at the 4 rate cuts than at 21 holds (-0.285 vs -0.055, p = 0.001); higher at the 7 hikes (+0.042 vs -0.055, "
     "p = 0.020); correlated with RBI's inflation projection (r = 0.71, n = 28).",
     "Yes. The score describes where the committee is in the rate cycle."),
    ("Does tone explain the yield change after the minutes? (primary test)",
     "r = -0.23, permutation p = 0.21, n = 32 meetings from Oct 2021 to Oct 2026; 95% interval -0.52 to +0.15.",
     "No significant link was detected. That is not proof of no link: 32 meetings can only detect a correlation of about 0.48 or more."),
    ("Does that change with US yields, oil and the inflation projection as controls?",
     "Tone stays non-significant (p = 0.88 in the full one-day model). Brent crude is the only variable with a stable association "
     "with yield changes (robust p = 0.015).",
     "No. Oil, not tone, moves with yields around the minutes dates. This part is exploratory."),
    ("Is FinBERT better than a keyword list?",
     "The scores correlate 0.97. The difference in correlation with the yield change is +0.03 (95% interval -0.04 to +0.14).",
     "Not shown. The keyword list does as well."),
    ("How reliable are single-sentence labels?",
     "On a 100-sentence hand check the model agreed with one reader 38 times and the keyword list 32 times; chance is about 33 to 35.",
     "Weak. Use the average over a whole meeting, never one sentence."),
]


def tab_results():
    st.subheader("What the project found")
    st.write("The tone score reflects the rate cycle but does not explain how Indian 10-year yields move after the "
             "minutes are published. The table shows the fixed results from the project paper.")
    st.dataframe(pd.DataFrame(RESULTS, columns=["Question", "Result", "What it means"]), hide_index=True,
                 column_config={"Question": st.column_config.TextColumn(width="medium"),
                                "Result": st.column_config.TextColumn(width="large"),
                                "What it means": st.column_config.TextColumn(width="large")})
    st.markdown("#### How the score is built")
    st.markdown(
        "1. Each set of minutes is converted from PDF to text, cleaned and split into sentences.\n"
        "2. FinBERT (fine-tuned on keyword-based labels) gives each sentence a hawkish, dovish and neutral probability.\n"
        "3. The tone of a meeting is the average of hawkish probability minus dovish probability over its sentences.\n"
        "4. The yield change is measured from the last close before the minutes release date to the close one trading day "
        "after the first trading day on or after it. Minutes come out 14 days after each meeting.\n"
        "5. The primary test, tone against that yield change, was fixed before the later meetings were analysed.")
    st.markdown("#### Data")
    st.markdown(
        "- 35 sets of RBI MPC minutes, meetings from April 2021 to October 2026 (about 9,700 sentences).\n"
        "- Indian 10-year government bond yield from Investing.com. US 10-year yield and Brent crude from FRED.\n"
        "- Rate decisions and inflation projections were read from the minutes and checked.")
    st.markdown("#### Limits")
    st.markdown(
        "- The training labels come from a keyword list, not from people. The 77% agreement with them on 804 held-out "
        "sentences is agreement, not accuracy.\n"
        "- Only 32 meetings, 4 cuts (all in 2025) and 7 hikes (one cycle), so the cut and hike results are confounded with the "
        "inflation environment.\n"
        "- Markets mostly react on the decision day, two weeks before the minutes. The test measures the minutes date only.\n"
        "- This is a research prototype, not investment advice.")


# ---------------------------------------------------------------------------
# Tab 4: meeting explorer
# ---------------------------------------------------------------------------
def tab_explorer(table):
    st.subheader("Look at one meeting")
    labels = [f"{r.meeting_date:%d %b %Y}  |  {r.phase}" for r in table.itertuples()]
    pick = st.selectbox("Meeting (newest last)", labels, index=len(labels) - 1)
    row = table.iloc[labels.index(pick)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Tone (FinBERT)", signed(float(row["tone_prob"])))
    c2.metric("Tone (keyword list)", signed(float(row["tone_lex"])) if pd.notna(row["tone_lex"]) else "n/a")
    c3.metric("Rate decision", f"{row['phase']} ({int(row['repo_change']):+d} bps)")
    c4, c5, c6 = st.columns(3)
    c4.metric("Yield change after the minutes", f"{row['dy_primary']:+.3f} pp" if pd.notna(row["dy_primary"]) else "n/a")
    c5.metric("RBI inflation projection", f"{row['cpi_proj']:.1f}%" if pd.notna(row["cpi_proj"]) else "n/a")
    c6.metric("Minutes released", f"{pd.Timestamp(row['minutes_date']):%d %b %Y}" if "minutes_date" in row and pd.notna(row["minutes_date"]) else "n/a")

    sents = load_sentence_scores(str(SENTENCE_CSV), SENTENCE_CSV.stat().st_mtime) if SENTENCE_CSV.exists() else None
    if sents is None:
        st.info("Sentence scores are stored only for the first 21 meetings (data/sentences_model_scored_v2.csv). "
                "For any meeting, use the Score a minutes PDF tab to see its sentences.")
        return
    one = sents[sents["meeting_date"].dt.date == row["meeting_date"].date()]
    if one.empty:
        st.info("No stored sentence scores for this meeting. Use the Score a minutes PDF tab and pick its PDF.")
        return
    t_h, t_d = st.tabs(["Most hawkish sentences", "Most dovish sentences"])
    with t_h:
        sentence_list(one.sort_values("score", ascending=False).head(5), labels=False)
    with t_d:
        sentence_list(one.sort_values("score").head(5), labels=False)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        st.header("About BondSage")
        st.write("A 3rd-semester AIML project. It scores the language of RBI Monetary Policy Committee minutes "
                 "and tests whether that tone is related to Indian government bond yields.")
        st.markdown("**Files this app uses**")
        checks = [("Meeting table", TABLE_V4.exists() or TABLE_V3.exists()),
                  ("FinBERT model (local folder)" if LOCAL_MODEL.exists() else "FinBERT model (from Hugging Face)", True),
                  ("PDF folder (optional)", PDF_DIR.exists()),
                  ("Sentence scores (optional)", SENTENCE_CSV.exists())]
        for name, ok in checks:
            st.write(("Found: " if ok else "Missing: ") + name)
        st.caption("Scores here use the saved model. Nothing is retrained.")


def password_gate():
    """Asks for one password before the app opens. The password is read from the hosting
    secrets (APP_PASSWORD). If no secret is set (for example on your own laptop), the app opens normally."""
    try:
        secret = str(st.secrets["APP_PASSWORD"])
    except Exception:
        return
    if st.session_state.get("authed"):
        return
    st.title("BondSage")
    pw = st.text_input("Enter the password to open the app", type="password")
    if pw:
        import hmac
        if hmac.compare_digest(pw.encode("utf-8"), secret.encode("utf-8")):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()


def main():
    st.set_page_config(page_title="BondSage", layout="wide")
    password_gate()
    st.markdown("<style>.block-container{padding-top:2rem;max-width:1200px;}</style>", unsafe_allow_html=True)
    st.title("BondSage")
    st.write("Scores the tone of the Reserve Bank of India's Monetary Policy Committee minutes and compares it with "
             "Indian government bond yields.")
    st.warning("Research prototype. In our tests the tone score did not explain Indian 10-year yield changes after the "
               "minutes were published (n = 32, p = 0.21), so it is not a trading signal. Single-sentence labels are weak: "
               "on a 100-sentence hand check the model agreed with one reader 38 times and a keyword list 32 times, "
               "against about 33 to 35 expected by chance.")
    sidebar()
    path = TABLE_V4 if TABLE_V4.exists() else TABLE_V3
    if not path.exists():
        st.error("The meeting table was not found. Expected data/final_tone_table_v4.csv in the project folder. "
                 "Run the analysis cell that creates it, then reload this page.")
        st.stop()
    try:
        table = load_table(str(path), path.stat().st_mtime)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    t1, t2, t3, t4, t5 = st.tabs(["Score a minutes PDF", "Tone vs 10-year yield", "Meeting history",
                                  "What the project found", "Look at one meeting"])
    with t1:
        tab_score(table)
    with t2:
        tab_yield(table)
    with t3:
        tab_history(table)
    with t4:
        tab_results()
    with t5:
        tab_explorer(table)


if __name__ == "__main__":
    main()
