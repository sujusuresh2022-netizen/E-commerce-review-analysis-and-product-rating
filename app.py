import html
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

st.set_page_config(
    page_title="ReviewIQ • Multi-Task Review Analyzer",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants & Palette
# ---------------------------------------------------------------------------
LABELS = ["Negative", "Neutral", "Positive"]
COLORS = {"Negative": "#f43f7d", "Neutral": "#f59e0b", "Positive": "#4f8cff"}
COLOR_SOFT = {
    "Negative": "rgba(244, 63, 125, 0.16)",
    "Neutral": "rgba(245, 158, 11, 0.16)",
    "Positive": "rgba(79, 140, 255, 0.16)",
}
STARS = ["1 ★", "2 ★", "3 ★", "4 ★", "5 ★"]
STAR_COLORS = ["#f43f7d", "#fb7185", "#f59e0b", "#60a5fa", "#4f8cff"]

# Reported evaluation metrics (Configuration B, 3 seeds)
EVAL_METRICS = {
    "macro_f1": 0.6945,
    "rating_mae": 0.5267,
    "neutral_f1": 0.3992,
}

SAMPLES = [
    "Excellent quality, I love it.",
    "The screen cracked in a week. Terrible.",
    "It is okay for the price, nothing special.",
    "Delivery was fast and the camera is great.",
    "Battery is poor and charging is slow.",
    "Good value and works well.",
]

ASPECT_KEYWORDS = {
    "Battery": ("🔋", ["battery", "charge", "charging"]),
    "Screen": ("🖥️", ["screen", "display"]),
    "Camera": ("📷", ["camera", "photo", "photos"]),
    "Delivery": ("📦", ["delivery", "arrived", "package", "shipping"]),
    "Quality": ("✨", ["quality", "material", "build"]),
    "Price": ("💰", ["price", "cost", "expensive", "cheap", "value"]),
}

POS_WORDS = {
    "amazing", "perfect", "great", "good", "love", "excellent",
    "superb", "fast", "happy", "wonderful", "best", "value", "well",
}
NEG_WORDS = {
    "terrible", "broke", "bad", "cracked", "worst", "poor",
    "dies", "late", "slow", "broken", "disappointed",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Global Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-main: #0f1326;
  --bg-panel: #171c36;
  --bg-elevated: #1e2445;
  --border: #2a315a;
  --text-main: #eef0fb;
  --text-muted: #939bc2;
  --accent: #6c72ff;
  --accent-2: #4f8cff;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
  background: radial-gradient(circle at 12% 0%, #1a2147 0%, var(--bg-main) 46%);
  color: var(--text-main);
}

[data-testid="stHeader"] { background: transparent; }

.block-container {
  max-width: 1360px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #12162d 0%, #0d1022 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  width: 100%;
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px solid transparent;
  transition: all 0.16s ease;
  font-weight: 500;
  color: #c5cbe8;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(108, 114, 255, 0.10);
  border-color: rgba(108, 114, 255, 0.25);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(108,114,255,0.28), rgba(79,140,255,0.12));
  border-color: rgba(108, 114, 255, 0.55);
  color: #ffffff;
  font-weight: 600;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 4px 0 18px;
}
.brand-badge {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  display: grid;
  place-items: center;
  background: linear-gradient(135deg, #6c72ff, #4f8cff);
  color: #fff;
  font-weight: 800;
  font-size: 1.05rem;
  box-shadow: 0 8px 20px rgba(108, 114, 255, 0.35);
}
.brand-title {
  font-size: 1.35rem;
  font-weight: 800;
  color: #fff;
  line-height: 1.1;
}
.brand-sub {
  font-size: 0.72rem;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.side-section-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #7c84ad;
  margin: 18px 0 8px 4px;
}
.side-card {
  background: rgba(30, 36, 69, 0.65);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
  margin-top: 8px;
}
.side-kv {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.82rem;
  padding: 5px 0;
  border-bottom: 1px solid rgba(42, 49, 90, 0.6);
}
.side-kv:last-child { border-bottom: none; }
.side-kv span { color: var(--text-muted); }
.side-kv b { color: #eef0fb; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.status-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 8px #34d399;
  margin-right: 6px;
}

/* Page header */
.page-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  margin-bottom: 20px;
  flex-wrap: wrap;
}
.page-head h1 {
  margin: 0;
  font-size: 1.9rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #fff;
}
.page-head p {
  margin: 4px 0 0;
  color: var(--text-muted);
  font-size: 0.94rem;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: rgba(108, 114, 255, 0.14);
  border: 1px solid rgba(108, 114, 255, 0.35);
  color: #cfd3ff;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
}

/* KPI Cards */
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 16px;
  margin-bottom: 18px;
}
.card {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-top: 3px solid var(--g1);
  border-radius: 14px;
  padding: 18px 20px;
  position: relative;
  overflow: hidden;
  transition: transform 0.16s ease, border-color 0.16s ease;
}
.card:hover {
  transform: translateY(-2px);
  border-color: rgba(108, 114, 255, 0.55);
}
.card::after {
  content: "";
  position: absolute;
  right: -24px;
  top: -24px;
  width: 90px;
  height: 90px;
  border-radius: 50%;
  background: radial-gradient(circle, var(--g2), transparent 70%);
  opacity: 0.25;
}
.card-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  font-weight: 600;
}
.card-val {
  display: block;
  font-size: 2.05rem;
  font-weight: 800;
  color: #fff;
  margin: 6px 0 4px;
  letter-spacing: -0.02em;
}
.card-sub {
  font-size: 0.8rem;
  color: #aeb6da;
}

/* Panels */
[class*="st-key-panel"] {
  background: rgba(23, 28, 54, 0.92);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
}

/* Empty state */
.empty-hero {
  background: linear-gradient(135deg, rgba(108,114,255,0.12), rgba(79,140,255,0.05));
  border: 1px dashed rgba(108, 114, 255, 0.45);
  border-radius: 16px;
  padding: 28px 26px;
  margin-bottom: 18px;
}
.empty-hero h3 { margin: 0 0 6px; color: #fff; font-weight: 700; }
.empty-hero p { margin: 0; color: var(--text-muted); font-size: 0.94rem; }

/* Recent activity */
.item {
  display: flex;
  gap: 12px;
  align-items: center;
  padding: 10px 0;
  border-bottom: 1px solid rgba(42, 49, 90, 0.7);
}
.item:last-child { border-bottom: none; }
.dot {
  flex: none;
  width: 38px;
  height: 38px;
  border-radius: 10px;
  display: grid;
  place-items: center;
  color: #fff;
  font-weight: 700;
  font-size: 0.86rem;
}
.item-title {
  color: #eef0fb;
  font-size: 0.88rem;
  font-weight: 500;
  line-height: 1.3;
}
.item small {
  display: block;
  color: var(--text-muted);
  font-size: 0.76rem;
  margin-top: 2px;
}

/* Verdict hero */
.verdict {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 16px;
  border: 1px solid var(--c);
  border-left: 6px solid var(--c);
  background: linear-gradient(135deg, var(--soft), rgba(23,28,54,0.95) 60%);
  border-radius: 14px;
  padding: 22px 24px;
  margin: 14px 0 18px;
}
.verdict-label {
  font-size: 2.1rem;
  font-weight: 800;
  color: var(--c);
  line-height: 1.1;
}
.verdict-meta {
  color: #c7cde8;
  font-size: 0.88rem;
  margin-top: 6px;
}
.stars {
  font-size: 2rem;
  color: #fbbf24;
  letter-spacing: 2px;
  line-height: 1;
}
.stars i { color: #363d63; font-style: normal; }
.expected-score {
  color: var(--text-muted);
  font-size: 0.82rem;
  margin-top: 6px;
  text-align: right;
}

/* Probability bars */
.row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 10px 0;
  font-size: 0.88rem;
}
.row span:first-child { width: 72px; color: #dbe0f5; font-weight: 500; }
.row span:last-child {
  width: 52px;
  text-align: right;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.82rem;
  color: #cfd5f0;
}
.track {
  flex: 1;
  height: 10px;
  background: #232a4f;
  border-radius: 999px;
  overflow: hidden;
}
.fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.35s ease;
}

/* Keyword highlight quote */
.quote {
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  line-height: 1.95;
  font-size: 0.96rem;
}
mark.pos {
  background: rgba(16, 185, 129, 0.22);
  color: #6ee7b7;
  padding: 2px 6px;
  border-radius: 6px;
  font-weight: 600;
}
mark.neg {
  background: rgba(244, 63, 125, 0.22);
  color: #fda4af;
  padding: 2px 6px;
  border-radius: 6px;
  font-weight: 600;
}
.legend-row {
  display: flex;
  gap: 14px;
  margin-bottom: 10px;
  font-size: 0.8rem;
  color: var(--text-muted);
}

/* Aspect cards */
.aspect-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 12px;
  margin-top: 8px;
}
.aspect-card {
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
}
.aspect-card strong {
  display: inline-block;
  color: #eef0fb;
  font-size: 0.86rem;
  margin-bottom: 4px;
}
.aspect-card p {
  margin: 0;
  color: #b7bfdf;
  font-size: 0.83rem;
  line-height: 1.45;
}

/* Architecture diagram */
.arch-wrap {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px 20px;
  margin-bottom: 18px;
}
.arch-flow {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 10px;
}
.arch-node {
  width: 100%;
  max-width: 620px;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 16px;
  text-align: center;
}
.arch-node.backbone {
  border-color: rgba(108, 114, 255, 0.7);
  background: linear-gradient(135deg, rgba(108,114,255,0.22), rgba(79,140,255,0.10));
}
.arch-node b {
  display: block;
  color: #fff;
  font-size: 0.96rem;
}
.arch-node small {
  color: #b8c0e0;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
}
.arch-arrow {
  color: #6c72ff;
  font-size: 1.2rem;
  font-weight: 700;
  line-height: 1;
}
.arch-branches {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 16px;
  width: 100%;
  max-width: 760px;
  margin-top: 2px;
}
.arch-branch {
  background: rgba(23, 28, 54, 0.9);
  border: 1px solid var(--border);
  border-top: 3px solid var(--bc);
  border-radius: 12px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
}
.arch-step {
  width: 100%;
  background: var(--bg-elevated);
  border: 1px solid rgba(42,49,90,0.9);
  border-radius: 9px;
  padding: 9px 12px;
  text-align: center;
}
.arch-step b { display: block; color: #eef0fb; font-size: 0.88rem; }
.arch-step small { color: var(--text-muted); font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; }

/* Buttons & inputs */
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #6c72ff, #4f8cff);
  border: none;
  border-radius: 10px;
  font-weight: 600;
  box-shadow: 0 6px 16px rgba(108, 114, 255, 0.3);
}
.stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Model Definition & Loading
# ---------------------------------------------------------------------------
class AdvancedMultiTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.roberta = AutoModel.from_pretrained("roberta-base")
        self.sentiment_head = nn.Linear(self.roberta.config.hidden_size, 3)
        self.rating_head = nn.Linear(self.roberta.config.hidden_size, 5)

    def forward(self, input_ids, attention_mask):
        tokens = self.roberta(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(tokens.size()).float()
        mean = torch.sum(tokens * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return self.sentiment_head(tokens[:, 0, :]), self.rating_head(mean)


@st.cache_resource
def load_model():
    m = AdvancedMultiTask()
    state = torch.load("roberta_final_model.pth", map_location="cpu")
    m.load_state_dict(state)
    m.to(DEVICE)
    m.eval()
    tok = AutoTokenizer.from_pretrained("roberta-base")
    return m, tok


def predict(texts):
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        s, r = model(enc["input_ids"], enc["attention_mask"])
    return torch.softmax(s, 1).cpu().numpy(), torch.softmax(r, 1).cpu().numpy()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_aspects(text):
    found = {}
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        low = sentence.lower()
        for aspect, (icon, words) in ASPECT_KEYWORDS.items():
            if any(w in low for w in words):
                if aspect not in found:
                    found[aspect] = (icon, [])
                found[aspect][1].append(sentence.strip())
    return found


def highlight(text):
    out = []
    for token in text.split():
        word = re.sub(r"^\W+|\W+$", "", token).lower()
        cls = "pos" if word in POS_WORDS else "neg" if word in NEG_WORDS else None
        safe = html.escape(token)
        out.append(f"<mark class='{cls}'>{safe}</mark>" if cls else safe)
    return " ".join(out)


def render_bars(names, probs, colors):
    rows_html = "".join(
        f"<div class='row'><span>{html.escape(str(n))}</span>"
        f"<div class='track'><div class='fill' style='width:{p * 100:.1f}%;background:{c}'></div></div>"
        f"<span>{p * 100:.1f}%</span></div>"
        for n, p, c in zip(names, probs, colors)
    )
    st.markdown(rows_html, unsafe_allow_html=True)


def render_page_header(title, subtitle, badge=None):
    badge_html = f"<span class='pill'>{html.escape(badge)}</span>" if badge else ""
    st.markdown(
        f"<div class='page-head'><div><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(subtitle)}</p></div>{badge_html}</div>",
        unsafe_allow_html=True,
    )


def render_kpis(items):
    cards = "".join(
        f"<div class='card' style='--g1:{g1};--g2:{g2}'>"
        f"<div class='card-label'>{html.escape(label)}</div>"
        f"<span class='card-val'>{html.escape(str(val))}</span>"
        f"<div class='card-sub'>{html.escape(sub)}</div></div>"
        for label, val, sub, g1, g2 in items
    )
    st.markdown(f"<div class='cards'>{cards}</div>", unsafe_allow_html=True)


def plot_fig(fig, height=300):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=20, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#b9c0e0", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(gridcolor="rgba(42,49,90,0.45)", zeroline=False),
        yaxis=dict(gridcolor="rgba(42,49,90,0.45)", zeroline=False),
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def analyze(texts, progress_bar=None):
    if "history" not in st.session_state:
        st.session_state["history"] = []
    rows, all_s, all_r = [], [], []
    total = len(texts)
    for start in range(0, total, 16):
        chunk = texts[start : start + 16]
        s, r = predict(chunk)
        all_s.append(s)
        all_r.append(r)
        for text, sp, rp in zip(chunk, s, r):
            rows.append(
                {
                    "text": text,
                    "sentiment": LABELS[int(sp.argmax())],
                    "rating": int(rp.argmax()) + 1,
                    "neg": float(sp[0]) * 100,
                    "neu": float(sp[1]) * 100,
                    "pos": float(sp[2]) * 100,
                    "sent_conf": float(sp.max()) * 100,
                    "rate_conf": float(rp.max()) * 100,
                }
            )
        if progress_bar is not None:
            progress_bar.progress(min((start + len(chunk)) / max(total, 1), 1.0))
    st.session_state["history"].extend(rows)
    return rows, np.vstack(all_s), np.vstack(all_r)


# ---------------------------------------------------------------------------
# Load Model
# ---------------------------------------------------------------------------
try:
    with st.spinner("Loading RoBERTa multi-task model..."):
        model, tokenizer = load_model()
except Exception as exc:
    st.error(
        "The model could not be loaded. Put `roberta_final_model.pth` in the folder you run the app from."
    )
    st.exception(exc)
    st.stop()

if "history" not in st.session_state:
    st.session_state["history"] = []
history = st.session_state["history"]

cfg = model.roberta.config
total_params = count_params(model)
backbone_params = count_params(model.roberta)
sent_head_params = count_params(model.sentiment_head)
rate_head_params = count_params(model.rating_head)

# ---------------------------------------------------------------------------
# Sidebar Navigation + Live Model Snapshot
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='brand'><div class='brand-badge'>R</div>"
        "<div><div class='brand-title'>ReviewIQ</div>"
        "<div class='brand-sub'>Multi-Task NLP</div></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='side-section-label'>Workspace</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "🔎 Analyze Review",
            "📂 Batch Analysis",
            "📈 Model Performance",
            "🧠 Model Architecture",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div class='side-section-label'>Model Snapshot</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='side-card'>"
        f"<div style='font-size:0.8rem;color:#cfd5f0;margin-bottom:6px;font-weight:600;'>"
        f"<span class='status-dot'></span>RoBERTa-base Ready</div>"
        f"<div class='side-kv'><span>Macro-F1</span><b>{EVAL_METRICS['macro_f1']:.4f}</b></div>"
        f"<div class='side-kv'><span>Rating MAE</span><b>{EVAL_METRICS['rating_mae']:.4f}</b></div>"
        f"<div class='side-kv'><span>Neutral F1</span><b>{EVAL_METRICS['neutral_f1']:.4f}</b></div>"
        f"<div class='side-kv'><span>Parameters</span><b>{total_params / 1e6:.1f}M</b></div>"
        f"<div class='side-kv'><span>Device</span><b>{str(DEVICE).upper()}</b></div>"
        f"<div class='side-kv'><span>Session Reviews</span><b>{len(history):,}</b></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if history:
        st.write("")
        if st.button("🗑️ Clear session history", use_container_width=True):
            st.session_state["history"] = []
            st.session_state.pop("single", None)
            st.session_state.pop("batch", None)
            st.rerun()

# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
if page == "📊 Dashboard":
    render_page_header(
        "E-commerce Review Analyzer Overview Dashboard",
        "Real-time summary of sentiment polarity and predicted star ratings for this session.",
        badge="Configuration B • 3 Seeds",
    )

    if not history:
        st.markdown(
            "<div class='empty-hero'><h3>No reviews analyzed yet</h3>"
            "<p>Analyze a single review, upload a CSV batch, or load 6 sample reviews to preview the dashboard.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("✨ Load sample reviews", type="primary"):
            analyze(SAMPLES)
            st.rerun()

    df = pd.DataFrame(
        history,
        columns=["text", "sentiment", "rating", "neg", "neu", "pos", "sent_conf", "rate_conf"],
    )
    counts = df["sentiment"].value_counts()
    n_total = len(df)
    n_pos = int(counts.get("Positive", 0))
    n_neg = int(counts.get("Negative", 0))
    n_neu = int(counts.get("Neutral", 0))
    avg_stars = f"{df['rating'].mean():.2f}" if n_total else "0.00"
    pos_pct = f"{(n_pos / n_total * 100):.0f}% of total" if n_total else "Waiting for data"
    neg_pct = f"{(n_neg / n_total * 100):.0f}% of total" if n_total else "Waiting for data"
    avg_conf = f"Avg conf {df['sent_conf'].mean():.1f}%" if n_total else "No predictions"

    render_kpis(
        [
            ("Reviews Analyzed", f"{n_total:,}", avg_conf, "#6c72ff", "#6c72ff"),
            ("Positive", f"{n_pos:,}", pos_pct, "#4f8cff", "#4f8cff"),
            ("Negative", f"{n_neg:,}", neg_pct, "#f43f7d", "#f43f7d"),
            ("Neutral", f"{n_neu:,}", f"{(n_neu / n_total * 100):.0f}% of total" if n_total else "Waiting for data", "#f59e0b", "#f59e0b"),
            ("Average Stars", f"{avg_stars} ★", "Mean predicted rating", "#34d399", "#34d399"),
        ]
    )

    trend, activity, donut = st.columns([1.25, 1.05, 0.95])
    with trend:
        with st.container(border=True):
            st.subheader("Sentiment Probability Trend")
            if n_total:
                recent = df.tail(30).reset_index(drop=True)
                x_idx = list(range(1, len(recent) + 1))
                fig = go.Figure()
                for name, col, color, fill in [
                    ("Positive %", "pos", COLORS["Positive"], "rgba(79,140,255,0.16)"),
                    ("Neutral %", "neu", COLORS["Neutral"], "rgba(245,158,11,0.08)"),
                    ("Negative %", "neg", COLORS["Negative"], "rgba(244,63,125,0.14)"),
                ]:
                    fig.add_scatter(
                        x=x_idx,
                        y=recent[col],
                        name=name,
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor=fill,
                        line=dict(shape="spline", smoothing=0.8, color=color, width=2.2),
                        marker=dict(size=5),
                        hovertemplate="%{y:.1f}%<extra>" + name + "</extra>",
                    )
                fig.update_yaxes(range=[0, 100], ticksuffix="%")
                fig.update_xaxes(title_text="Recent Review #")
                plot_fig(fig, height=320)
            else:
                st.caption("Trend lines will appear once reviews are analyzed.")

    with activity:
        with st.container(border=True):
            st.subheader("Recent Activity")
            if n_total:
                for row in history[-6:][::-1]:
                    short = row["text"][:54] + ("..." if len(row["text"]) > 54 else "")
                    st.markdown(
                        f"<div class='item'>"
                        f"<div class='dot' style='background:{COLORS[row['sentiment']]}'>{row['rating']}★</div>"
                        f"<div><div class='item-title'>{html.escape(short)}</div>"
                        f"<small>{row['sentiment']} • {row['sent_conf']:.1f}% conf</small></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No recent predictions yet.")

    with donut:
        with st.container(border=True):
            st.subheader("Sentiment Share")
            if n_total:
                fig = go.Figure(
                    go.Pie(
                        labels=LABELS,
                        values=[n_neg, n_neu, n_pos],
                        hole=0.72,
                        sort=False,
                        marker=dict(colors=[COLORS[x] for x in LABELS], line=dict(color="#171c36", width=2)),
                        textinfo="percent",
                        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
                    )
                )
                fig.update_layout(
                    annotations=[
                        dict(text=f"<b>{n_total}</b><br>Total", x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#eef0fb"))
                    ]
                )
                plot_fig(fig, height=320)
            else:
                st.caption("Class proportions will appear here.")

    if n_total:
        dist_col, table_col = st.columns([0.85, 1.35])
        with dist_col:
            with st.container(border=True):
                st.subheader("Star Rating Distribution")
                star_counts = [int((df["rating"] == i).sum()) for i in range(1, 6)]
                fig_bar = go.Figure(
                    go.Bar(
                        x=STARS,
                        y=star_counts,
                        marker=dict(color=STAR_COLORS, line=dict(width=0)),
                        text=star_counts,
                        textposition="outside",
                        hovertemplate="%{x}: %{y} reviews<extra></extra>",
                    )
                )
                fig_bar.update_yaxes(title_text="Count", dtick=1)
                plot_fig(fig_bar, height=280)

        with table_col:
            with st.container(border=True):
                st.subheader("Recent Review Log")
                show_df = df[["text", "sentiment", "rating", "sent_conf"]].iloc[::-1].copy()
                show_df.columns = ["Review", "Sentiment", "Stars", "Confidence (%)"]
                st.dataframe(
                    show_df,
                    use_container_width=True,
                    hide_index=True,
                    height=280,
                    column_config={
                        "Confidence (%)": st.column_config.ProgressColumn(
                            "Confidence", min_value=0, max_value=100, format="%.1f%%"
                        ),
                        "Stars": st.column_config.NumberColumn("Stars", format="%d ★"),
                    },
                )

# ---------------------------------------------------------------------------
# Page 2: Analyze Review
# ---------------------------------------------------------------------------
elif page == "🔎 Analyze Review":
    render_page_header(
        "Analyze a Single Review",
        "Inspect sentiment polarity, predicted star rating, probability distributions, and mentioned product aspects.",
        badge="Max 256 Tokens",
    )

    def set_sample(sample):
        st.session_state["review_input"] = sample

    st.caption("Quick try:")
    qcols = st.columns(3)
    for col, sample_text in zip(qcols, SAMPLES[:3]):
        col.button(sample_text, on_click=set_sample, args=(sample_text,), use_container_width=True)

    text = st.text_area(
        "Customer review",
        key="review_input",
        height=130,
        placeholder="The camera takes amazing photos, but the battery dies in two hours.",
    ).strip()

    if st.button("🚀 Analyze review", type="primary"):
        if text:
            _, s, r = analyze([text])
            st.session_state["single"] = (text, s[0], r[0])
        else:
            st.warning("Enter a customer review to analyze.")

    if "single" in st.session_state:
        shown, s, r = st.session_state["single"]
        label = LABELS[int(s.argmax())]
        rating = int(r.argmax()) + 1
        expected_rating = float(np.sum(r * np.arange(1, 6)))

        st.markdown(
            f"<div class='verdict' style='--c:{COLORS[label]};--soft:{COLOR_SOFT[label]}'>"
            f"<div><div style='font-size:0.78rem;text-transform:uppercase;letter-spacing:0.08em;color:#aeb6da;'>Predicted Sentiment</div>"
            f"<div class='verdict-label'>{label}</div>"
            f"<div class='verdict-meta'>Sentiment confidence <b>{s.max() * 100:.1f}%</b> • Rating confidence <b>{r.max() * 100:.1f}%</b></div></div>"
            f"<div><div class='stars'>{'★' * rating}<i>{'★' * (5 - rating)}</i></div>"
            f"<div class='expected-score'>Top prediction: <b>{rating}/5</b> • Expected score: <b>{expected_rating:.2f}/5</b></div></div></div>",
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.subheader("Sentiment Probabilities")
                render_bars(LABELS, s, [COLORS[x] for x in LABELS])
                st.caption("Output of the [CLS] token → Linear(768, 3) → Softmax head.")

        with right:
            with st.container(border=True):
                st.subheader("Star Rating Probabilities")
                render_bars(STARS, r, STAR_COLORS)
                st.caption("Output of Masked Mean Pooling → Linear(768, 5) → Softmax head.")

        st.write("")
        with st.container(border=True):
            st.subheader("Lexicon Keyword Highlights")
            st.markdown(
                "<div class='legend-row'>"
                "<span><mark class='pos'>Positive cue</mark></span>"
                "<span><mark class='neg'>Negative cue</mark></span></div>"
                f"<div class='quote'>{highlight(shown)}</div>",
                unsafe_allow_html=True,
            )
            st.caption("Highlights are based on a fixed word list, not model attention or gradient attribution.")

        aspects = extract_aspects(shown)
        if aspects:
            st.write("")
            with st.container(border=True):
                st.subheader("Detected Aspects")
                cards_html = "".join(
                    f"<div class='aspect-card'><strong>{icon} {html.escape(name)}</strong>"
                    f"<p>{html.escape(' '.join(sents))}</p></div>"
                    for name, (icon, sents) in aspects.items()
                )
                st.markdown(f"<div class='aspect-grid'>{cards_html}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page 3: Batch Analysis
# ---------------------------------------------------------------------------
elif page == "📂 Batch Analysis":
    render_page_header(
        "Batch CSV Analysis",
        "Score hundreds or thousands of reviews at once, spot rating mismatches, and export enriched CSV results.",
        badge="Batch Size 16",
    )

    with st.container(border=True):
        file = st.file_uploader(
            "Upload a CSV containing a `text` or `Review` column (optional `rating` column enables mismatch detection)",
            type=["csv"],
        )
        if file is not None:
            try:
                up_df = pd.read_csv(file)
            except Exception as exc:
                st.error(f"Could not read this CSV file: {exc}")
                st.stop()

            col = next((c for c in ["text", "Review"] if c in up_df.columns), None)
            if col is None or up_df.empty:
                st.error("The CSV needs at least one row and a column named `text` or `Review`.")
            else:
                st.caption(f"Detected **{len(up_df):,}** rows using text column **`{col}`**.")
                if st.button(f"⚡ Process {len(up_df):,} reviews", type="primary"):
                    bar = st.progress(0.0)
                    with st.spinner("Running multi-task inference..."):
                        rows, _, _ = analyze(up_df[col].fillna("").astype(str).tolist(), progress_bar=bar)
                    bar.empty()
                    result = up_df.copy()
                    result["Predicted_Sentiment"] = [x["sentiment"] for x in rows]
                    result["Sentiment_Confidence"] = [round(x["sent_conf"], 1) for x in rows]
                    result["Predicted_Rating"] = [x["rating"] for x in rows]
                    if "rating" in result.columns:
                        given = pd.to_numeric(result["rating"], errors="coerce")
                        result["Mismatch"] = (result["Predicted_Rating"] - given).abs() >= 2
                    st.session_state["batch"] = result

    if "batch" in st.session_state:
        result = st.session_state["batch"]
        b_counts = result["Predicted_Sentiment"].value_counts()
        mismatches = int(result["Mismatch"].sum()) if "Mismatch" in result.columns else None

        kpis = [
            ("Processed", f"{len(result):,}", "Total batch rows", "#6c72ff", "#6c72ff"),
            ("Positive", f"{int(b_counts.get('Positive', 0)):,}", f"{b_counts.get('Positive', 0) / len(result) * 100:.1f}%", "#4f8cff", "#4f8cff"),
            ("Negative", f"{int(b_counts.get('Negative', 0)):,}", f"{b_counts.get('Negative', 0) / len(result) * 100:.1f}%", "#f43f7d", "#f43f7d"),
            ("Avg Predicted Stars", f"{result['Predicted_Rating'].mean():.2f} ★", "Batch average", "#34d399", "#34d399"),
        ]
        if mismatches is not None:
            kpis.append(("Mismatches", f"{mismatches:,}", "≥ 2 stars from given rating", "#f59e0b", "#f59e0b"))
        render_kpis(kpis)

        if mismatches:
            st.warning(f"{mismatches} reviews differ from their given rating by 2 or more stars.")

        with st.container(border=True):
            f1, f2, f3 = st.columns([1.2, 1, 1])
            sent_filter = f1.multiselect("Filter by sentiment", LABELS, default=LABELS)
            only_mismatch = False
            if "Mismatch" in result.columns:
                only_mismatch = f2.toggle("Only mismatches", value=False)

            filtered = result[result["Predicted_Sentiment"].isin(sent_filter)]
            if only_mismatch:
                filtered = filtered[filtered["Mismatch"]]

            f3.download_button(
                "⬇️ Download results (CSV)",
                result.to_csv(index=False).encode("utf-8-sig"),
                "review_analysis_results.csv",
                "text/csv",
                use_container_width=True,
            )

            st.dataframe(filtered, use_container_width=True, hide_index=True, height=380)

# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------
elif page == "📈 Model Performance":
    render_page_header(
        "Model Performance",
        "Held-out evaluation metrics for RoBERTa-base Multi-Task (Configuration B, averaged over 3 seeds).",
        badge="Evaluation Summary",
    )

    render_kpis(
        [
            ("Macro-F1", f"{EVAL_METRICS['macro_f1']:.4f}", "3-class sentiment (higher is better)", "#6c72ff", "#6c72ff"),
            ("Rating MAE", f"{EVAL_METRICS['rating_mae']:.4f}", "Avg star error on 1–5 scale (lower is better)", "#34d399", "#34d399"),
            ("Neutral F1", f"{EVAL_METRICS['neutral_f1']:.4f}", "Hardest class due to mixed phrasing", "#f59e0b", "#f59e0b"),
        ]
    )

    left, right = st.columns([1.15, 0.85])
    with left:
        with st.container(border=True):
            st.subheader("Reported Metric Benchmarks")
            fig = go.Figure()
            fig.add_bar(
                x=["Macro-F1", "Neutral F1"],
                y=[EVAL_METRICS["macro_f1"], EVAL_METRICS["neutral_f1"]],
                marker_color=["#6c72ff", "#f59e0b"],
                text=[f"{EVAL_METRICS['macro_f1']:.4f}", f"{EVAL_METRICS['neutral_f1']:.4f}"],
                textposition="outside",
                name="F1 Score (0–1)",
                hovertemplate="%{x}: %{y:.4f}<extra></extra>",
            )
            fig.update_yaxes(range=[0, 1.0], title_text="Score")
            plot_fig(fig, height=300)

    with right:
        with st.container(border=True):
            st.subheader("Rating Error Gauge (MAE)")
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=EVAL_METRICS["rating_mae"],
                    number=dict(valueformat=".4f", suffix=" ★", font=dict(color="#eef0fb", size=34)),
                    gauge=dict(
                        axis=dict(range=[0, 2.0], tickcolor="#939bc2"),
                        bar=dict(color="#34d399"),
                        bgcolor="#1e2445",
                        bordercolor="#2a315a",
                        steps=[
                            dict(range=[0, 0.6], color="rgba(52, 211, 153, 0.22)"),
                            dict(range=[0.6, 1.2], color="rgba(245, 158, 11, 0.18)"),
                            dict(range=[1.2, 2.0], color="rgba(244, 63, 125, 0.18)"),
                        ],
                    ),
                )
            )
            plot_fig(gauge, height=300)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Interpretation Notes")
            st.markdown(
                f"- **Macro-F1 ({EVAL_METRICS['macro_f1']:.4f})** weights Negative, Neutral, and Positive equally, so class imbalance does not hide weak minority performance.\n"
                f"- **Rating MAE ({EVAL_METRICS['rating_mae']:.4f})** means predicted star ratings are off by roughly **half a star** on average across the 1–5 scale.\n"
                f"- **Neutral F1 ({EVAL_METRICS['neutral_f1']:.4f})** is naturally lower because neutral reviews often blend praise and complaints (e.g., *\"Great camera, average battery\"*)."
            )

    with c2:
        with st.container(border=True):
            st.subheader("Live Session Confidence")
            if history:
                hdf = pd.DataFrame(history)
                fig_h = go.Figure(
                    go.Histogram(
                        x=hdf["sent_conf"],
                        nbinsx=12,
                        marker_color="#4f8cff",
                        opacity=0.85,
                        hovertemplate="Confidence %{x:.0f}%: %{y} reviews<extra></extra>",
                    )
                )
                fig_h.update_xaxes(title_text="Top Sentiment Confidence (%)", range=[0, 100])
                fig_h.update_yaxes(title_text="Count", dtick=1)
                plot_fig(fig_h, height=220)
            else:
                st.info("Analyze some reviews (or load samples on the Dashboard) to inspect live confidence distribution.")

    with st.expander("Add training curves or a confusion matrix later"):
        st.write(
            "Only verified metrics from your script (`Macro-F1`, `Rating MAE`, `Neutral F1`) are plotted above. "
            "If you save evaluation artifacts (e.g. `confusion_matrix.csv` or `training_log.csv`), "
            "you can load and plot them right inside this tab."
        )

# ---------------------------------------------------------------------------
# Page 5: Model Architecture
# ---------------------------------------------------------------------------
else:
    render_page_header(
        "Model Architecture",
        "Dual-head multi-task RoBERTa-base network sharing contextual representations across sentiment and star rating prediction.",
        badge="AdvancedMultiTask (PyTorch)",
    )

    render_kpis(
        [
            ("Total Parameters", f"{total_params / 1e6:.2f}M", f"{total_params:,} exact", "#6c72ff", "#6c72ff"),
            ("Hidden Size", f"{cfg.hidden_size}", f"{cfg.num_attention_heads} attention heads", "#4f8cff", "#4f8cff"),
            ("Transformer Layers", f"{cfg.num_hidden_layers}", "RoBERTa-base encoder", "#34d399", "#34d399"),
            ("Task Heads", "2", "3-class sentiment + 5-star rating", "#f59e0b", "#f59e0b"),
        ]
    )

    st.markdown(
        f"<div class='arch-wrap'>"
        f"<div style='font-size:1.05rem;font-weight:700;color:#fff;margin-bottom:16px;text-align:center;'>Forward Pass Blueprint</div>"
        f"<div class='arch-flow'>"
        f"<div class='arch-node'><b>Raw Review Text</b><small>String input (single or batch of 16)</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-node'><b>RoBERTa Tokenizer</b><small>vocab={cfg.vocab_size:,} • truncation=True • max_length=256</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-node backbone'><b>RoBERTa-base Backbone</b><small>{cfg.num_hidden_layers} layers • hidden={cfg.hidden_size} • {cfg.num_attention_heads} heads • {backbone_params:,} params</small></div>"
        f"<div class='arch-arrow'>↙ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ↘</div>"
        f"<div class='arch-branches'>"
        f"<div class='arch-branch' style='--bc:#6c72ff'>"
        f"<span class='pill'>Head A • Sentiment</span>"
        f"<div class='arch-step'><b>[CLS] Token Pooling</b><small>tokens[:, 0, :] → [B, {cfg.hidden_size}]</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-step'><b>Linear Classifier</b><small>Linear({cfg.hidden_size} → 3) • {sent_head_params:,} params</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-step'><b>Softmax Output</b><small>Negative / Neutral / Positive</small></div>"
        f"</div>"
        f"<div class='arch-branch' style='--bc:#34d399'>"
        f"<span class='pill'>Head B • Star Rating</span>"
        f"<div class='arch-step'><b>Masked Mean Pooling</b><small>Σ(tokens × mask) / max(Σmask, 1e-9)</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-step'><b>Linear Classifier</b><small>Linear({cfg.hidden_size} → 5) • {rate_head_params:,} params</small></div>"
        f"<div class='arch-arrow'>↓</div>"
        f"<div class='arch-step'><b>Softmax Output</b><small>1 ★ / 2 ★ / 3 ★ / 4 ★ / 5 ★</small></div>"
        f"</div></div></div></div>",
        unsafe_allow_html=True,
    )

    col_tbl, col_why = st.columns([1.15, 0.95])
    with col_tbl:
        with st.container(border=True):
            st.subheader("Component & Parameter Breakdown")
            spec_df = pd.DataFrame(
                [
                    ("Backbone", "roberta-base (AutoModel)", f"[B, T] → [B, T, {cfg.hidden_size}]", f"{backbone_params:,}"),
                    ("Sentiment Head", "nn.Linear(768, 3) on [CLS]", f"[B, {cfg.hidden_size}] → [B, 3]", f"{sent_head_params:,}"),
                    ("Rating Head", "nn.Linear(768, 5) on mean pool", f"[B, {cfg.hidden_size}] → [B, 5]", f"{rate_head_params:,}"),
                    ("Checkpoint", "roberta_final_model.pth", "CPU/GPU map_location safe", f"{total_params:,}"),
                ],
                columns=["Component", "Layer / Source", "Shape", "Parameters"],
            )
            st.dataframe(spec_df, use_container_width=True, hide_index=True)

    with col_why:
        with st.container(border=True):
            st.subheader("Why Split Pooling?")
            st.markdown(
                "- **`[CLS]` pooling for sentiment**: RoBERTa aggregates sequence-level classification cues into token index `0`, well suited for coarse 3-class polarity.\n"
                "- **Masked mean pooling for rating**: Averaging over all non-padding tokens captures nuanced intensity cues across the entire review (e.g., mixed praise and drawbacks) to distinguish 3★ vs. 4★ vs. 5★.\n"
                "- **Shared encoder**: One forward pass produces both predictions simultaneously, keeping inference fast."
            )

    with st.expander("View PyTorch forward() implementation"):
        st.code(
            """class AdvancedMultiTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.roberta = AutoModel.from_pretrained("roberta-base")
        self.sentiment_head = nn.Linear(self.roberta.config.hidden_size, 3)
        self.rating_head = nn.Linear(self.roberta.config.hidden_size, 5)

    def forward(self, input_ids, attention_mask):
        tokens = self.roberta(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(tokens.size()).float()
        mean = torch.sum(tokens * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return self.sentiment_head(tokens[:, 0, :]), self.rating_head(mean)""",
            language="python",
        )
