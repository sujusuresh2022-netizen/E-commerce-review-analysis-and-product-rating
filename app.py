import html
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Review Analyzer Pro",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM THEME
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #0b1120;
        --panel: #121d31;
        --panel-soft: #17243a;
        --border: rgba(148, 163, 184, .16);
        --text: #edf4ff;
        --muted: #91a2ba;
        --cyan: #38bdf8;
        --violet: #8b7cff;
        --green: #34d399;
        --red: #fb7185;
        --amber: #fbbf24;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(56,189,248,.09), transparent 32%),
            radial-gradient(ellipse at 90% 8%, rgba(139,124,255,.08), transparent 30%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111c30 0%, #0e1728 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }

    .brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.08rem;
        font-weight: 700;
        letter-spacing: -.3px;
        color: #f4f8ff;
        text-align: center;
        margin: .3rem 0 .2rem 0;
    }

    .brand-sub {
        color: var(--muted);
        text-align: center;
        font-size: .75rem;
        margin-bottom: 1.6rem;
    }

    .eyebrow {
        color: var(--cyan);
        text-transform: uppercase;
        letter-spacing: 1.7px;
        font-size: .72rem;
        font-weight: 700;
        margin-bottom: .45rem;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.8rem, 3vw, 2.65rem);
        line-height: 1.12;
        font-weight: 700;
        letter-spacing: -1.2px;
        margin: 0;
        color: #f8fbff;
    }

    .hero-title span {
        background: linear-gradient(90deg, #38bdf8, #9b8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: .98rem;
        margin-top: .65rem;
        margin-bottom: 1.5rem;
    }

    .section-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 1.12rem;
        color: #edf4ff;
        margin: .35rem 0 .8rem 0;
    }

    .panel {
        background: linear-gradient(145deg, rgba(23,36,58,.96), rgba(18,29,49,.96));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 12px 30px rgba(0,0,0,.12);
    }

    .kpi-label {
        color: #9aabc2;
        font-size: .78rem;
        font-weight: 600;
        margin-bottom: .45rem;
    }

    .kpi-value {
        font-family: 'Space Grotesk', sans-serif;
        color: #f7fbff;
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1.15;
    }

    .kpi-note {
        color: #8fa2bb;
        font-size: .74rem;
        margin-top: .4rem;
    }

    .result-card {
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        min-height: 125px;
        background: linear-gradient(145deg, #17263d, #121e32);
    }

    .result-label {
        color: #a7b7cc;
        font-size: .8rem;
        font-weight: 600;
        margin-bottom: .55rem;
    }

    .result-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fbff;
    }

    .result-note {
        color: #9aabc2;
        font-size: .78rem;
        margin-top: .35rem;
    }

    .aspect-card {
        background: #17263d;
        border: 1px solid var(--border);
        border-left: 3px solid var(--violet);
        border-radius: 12px;
        padding: .85rem 1rem;
        margin-bottom: .65rem;
    }

    .aspect-name {
        color: #eaf1fc;
        font-weight: 700;
        font-size: .9rem;
        margin-bottom: .3rem;
    }

    .aspect-quote {
        color: #9aabc2;
        font-size: .83rem;
        font-style: italic;
    }

    .explain-box {
        background: #17263d;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        line-height: 2.05;
        color: #e5edf9;
        min-height: 100px;
    }

    .positive-highlight {
        background: rgba(16,185,129,.16);
        color: #6ee7b7;
        border: 1px solid rgba(16,185,129,.5);
        border-radius: 5px;
        padding: 2px 5px;
        font-weight: 700;
    }

    .negative-highlight {
        background: rgba(251,113,133,.14);
        color: #fda4af;
        border: 1px solid rgba(251,113,133,.5);
        border-radius: 5px;
        padding: 2px 5px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: #17263d;
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 12px 15px;
    }

    .stTextArea textarea, [data-testid="stFileUploader"] section {
        background: #121f34 !important;
        color: #edf4ff !important;
        border: 1px solid #34445e !important;
        border-radius: 12px !important;
    }

    .stTextArea textarea:focus {
        border-color: var(--cyan) !important;
        box-shadow: 0 0 0 1px var(--cyan) !important;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(56,189,248,.35);
        font-weight: 700;
        min-height: 2.7rem;
        transition: all .2s ease;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0891b2, #4f7cf7);
        color: white;
        border: none;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #38bdf8;
        transform: translateY(-1px);
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    hr {
        border-color: var(--border);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    .small-muted {
        color: var(--muted);
        font-size: .82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL ARCHITECTURE — ORIGINAL PREDICTION LOGIC PRESERVED
# ============================================================
class AdvancedMultiTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.roberta = AutoModel.from_pretrained("roberta-base")
        self.sentiment_head = nn.Linear(self.roberta.config.hidden_size, 3)
        self.rating_head = nn.Linear(self.roberta.config.hidden_size, 5)

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        mean_output = sum_embeddings / sum_mask
        return self.sentiment_head(cls_output), self.rating_head(mean_output)


@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = AdvancedMultiTask().to(device)
    model.load_state_dict(torch.load("roberta_final_model.pth", map_location=device))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    return model, tokenizer, device


# ============================================================
# HELPERS
# ============================================================
def extract_aspects(review_text):
    aspects_dict = {
        "Battery": ["battery", "charge"],
        "Screen": ["screen", "display"],
        "Camera": ["camera", "photo"],
        "Delivery": ["delivery", "arrived", "package"],
        "Quality": ["quality", "material"],
        "Price": ["price", "cost", "expensive", "cheap"],
    }
    found = {}
    for sentence in re.split(r"(?<=[.!?])\s+", review_text):
        for aspect, keywords in aspects_dict.items():
            if any(keyword in sentence.lower() for keyword in keywords):
                found[aspect] = sentence.strip()
    return found


def make_chart_layout(fig, height=310):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dce7f6", family="DM Sans"),
        height=height,
        margin=dict(l=10, r=10, t=35, b=10),
        hoverlabel=dict(bgcolor="#17263d", font_color="#f8fbff"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(148,163,184,.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.13)", zeroline=False)
    return fig


def render_kpi(label, value, note, icon):
    st.markdown(
        f"""
        <div class="panel">
            <div class="kpi-label">{icon}&nbsp; {label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def highlight_review(review_text):
    positive_words = {
        "amazing", "perfect", "great", "good", "love", "excellent",
        "superb", "fast", "happy", "wonderful", "best",
    }
    negative_words = {
        "terrible", "broke", "bad", "cracked", "worst", "poor",
        "dies", "late", "slow", "broken", "disappointed",
    }

    highlighted = []
    for token in review_text.split():
        clean = re.sub(r"^[^\w]+|[^\w]+$", "", token).lower()
        safe_token = html.escape(token)
        if clean in positive_words:
            highlighted.append(f"<span class='positive-highlight'>{safe_token}</span>")
        elif clean in negative_words:
            highlighted.append(f"<span class='negative-highlight'>{safe_token}</span>")
        else:
            highlighted.append(safe_token)
    return " ".join(highlighted)


def analyze_one(review_text, model, tokenizer, device):
    encoded = tokenizer(
        review_text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        sentiment_logits, rating_logits = model(
            encoded["input_ids"].to(device),
            encoded["attention_mask"].to(device),
        )
        sentiment_probs = torch.softmax(sentiment_logits, dim=1)[0].cpu().numpy()
        rating_probs = torch.softmax(rating_logits, dim=1)[0].cpu().numpy()

    sentiment_index = int(sentiment_probs.argmax())
    rating_index = int(rating_probs.argmax()) + 1
    return sentiment_index, sentiment_probs, rating_index, rating_probs


# ============================================================
# LOAD MODEL
# ============================================================
try:
    with st.spinner("Starting the AI engine..."):
        model, tokenizer, device = load_model()
except Exception as exc:
    st.error(
        "The AI model could not be loaded. Check that "
        "`roberta_final_model.pth` is in the same folder as `app.py`, "
        "and that the model dependencies are installed."
    )
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("<div style='text-align:center;font-size:2.5rem'>✦</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand'>REVIEW ANALYZER PRO</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-sub'>E-Commerce Intelligence</div>", unsafe_allow_html=True)

    st.markdown("#### System health")
    st.success("AI Engine online")
    st.caption("RoBERTa multi-task model")

    st.markdown("---")
    st.markdown("#### Model performance")
    st.metric("Macro-F1 score", "0.7250")
    st.metric("Rating MAE", "0.4998")

    st.markdown("---")
    st.markdown("#### Model architecture")
    st.markdown(
        """
        <div class="panel" style="padding:.9rem">
            <div style="font-weight:700;color:#eaf1fc">RoBERTa</div>
            <div class="small-muted">Shared text encoder</div>
            <hr>
            <div style="color:#67d5fa;font-size:.85rem">↳ Sentiment classification</div>
            <div style="color:#b5a7ff;font-size:.85rem;margin-top:.4rem">↳ Star-rating prediction</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("MCA Major Project · Review Analysis")


# ============================================================
# HEADER
# ============================================================
st.markdown("<div class='eyebrow'>AI-powered customer intelligence</div>", unsafe_allow_html=True)
st.markdown(
    "<h1 class='hero-title'>E-Commerce <span>Review Analyzer</span></h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p class='hero-subtitle'>Understand customer opinions, predict product ratings, "
    "and discover the aspects that shape customer experience.</p>",
    unsafe_allow_html=True,
)

# Top-level overview cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Sentiment classes", "03", "Negative · Neutral · Positive", "◉")
with k2:
    render_kpi("Rating scale", "1–5 ★", "Predicted customer rating", "★")
with k3:
    render_kpi("Macro-F1 score", "0.7250", "Model evaluation metric", "◎")
with k4:
    render_kpi("Rating MAE", "0.4998", "Mean absolute error", "⌁")

st.write("")
tab_single, tab_batch = st.tabs(["  ✦  SINGLE REVIEW  ", "  ▦  BATCH ANALYSIS  "])


# ============================================================
# SINGLE REVIEW ANALYSIS
# ============================================================
with tab_single:
    left, right = st.columns([1.45, 1], gap="large")

    with left:
        st.markdown("<div class='section-heading'>Analyze a customer review</div>", unsafe_allow_html=True)
        st.markdown(
            "<p class='small-muted'>Paste a product review to predict its sentiment and rating.</p>",
            unsafe_allow_html=True,
        )
        review_input = st.text_area(
            "Customer review",
            height=155,
            placeholder="Example: The camera quality is excellent, but the battery drains quickly...",
            label_visibility="collapsed",
            key="single_review_input",
        )
        analyze_clicked = st.button(
            "✦  Analyze review",
            type="primary",
            use_container_width=True,
            key="analyze_single",
        )

    with right:
        st.markdown("<div class='section-heading'>What you will get</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="panel" style="min-height:190px">
                <div style="font-weight:700;color:#eaf1fc;margin-bottom:.65rem">Review intelligence</div>
                <div class="small-muted" style="line-height:2">
                    ◉ &nbsp;Sentiment classification<br>
                    ★ &nbsp;1–5 star rating prediction<br>
                    ▤ &nbsp;Sentiment and rating probabilities<br>
                    ⌕ &nbsp;Product aspect extraction<br>
                    ✧ &nbsp;Important keyword highlighting
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze_clicked:
        if not review_input.strip():
            st.warning("Please enter a review before starting the analysis.")
        else:
            with st.spinner("Analyzing review with RoBERTa..."):
                sentiment_index, sentiment_probs, predicted_rating, rating_probs = analyze_one(
                    review_input.strip(), model, tokenizer, device
                )

            sentiment_names = ["Negative", "Neutral", "Positive"]
            sentiment_colors = ["#fb7185", "#fbbf24", "#34d399"]
            sentiment_name = sentiment_names[sentiment_index]
            sentiment_color = sentiment_colors[sentiment_index]
            sentiment_conf = float(sentiment_probs[sentiment_index]) * 100
            rating_conf = float(rating_probs[predicted_rating - 1]) * 100

            st.markdown("---")
            st.markdown("<div class='section-heading'>Prediction results</div>", unsafe_allow_html=True)
            result1, result2 = st.columns(2, gap="medium")

            with result1:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTED SENTIMENT</div>
                        <div class="result-value" style="color:{sentiment_color}">{sentiment_name}</div>
                        <div class="result-note">{sentiment_conf:.1f}% model confidence</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with result2:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTED STAR RATING</div>
                        <div class="result-value" style="color:#fbbf24">{predicted_rating} / 5 ★</div>
                        <div class="result-note">{rating_conf:.1f}% model confidence</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            chart1, chart2 = st.columns(2, gap="large")

            with chart1:
                st.markdown("<div class='section-heading'>Sentiment probability</div>", unsafe_allow_html=True)
                fig_sent = go.Figure(
                    go.Bar(
                        x=sentiment_names,
                        y=sentiment_probs * 100,
                        marker_color=sentiment_colors,
                        text=[f"{p * 100:.1f}%" for p in sentiment_probs],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_sent.update_yaxes(title="Probability (%)", range=[0, 110])
                st.plotly_chart(make_chart_layout(fig_sent), use_container_width=True)

            with chart2:
                st.markdown("<div class='section-heading'>Rating probability</div>", unsafe_allow_html=True)
                fig_rating = go.Figure(
                    go.Bar(
                        x=["1 ★", "2 ★", "3 ★", "4 ★", "5 ★"],
                        y=rating_probs * 100,
                        marker_color="#38bdf8",
                        text=[f"{p * 100:.1f}%" for p in rating_probs],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_rating.update_yaxes(title="Probability (%)", range=[0, max(10, float(rating_probs.max() * 115))])
                st.plotly_chart(make_chart_layout(fig_rating), use_container_width=True)

            st.markdown("---")
            st.markdown("<div class='section-heading'>Review insights</div>", unsafe_allow_html=True)
            insight1, insight2 = st.columns(2, gap="large")

            with insight1:
                st.markdown("**Detected product aspects**")
                detected_aspects = extract_aspects(review_input.strip())
                if detected_aspects:
                    for aspect, sentence in detected_aspects.items():
                        safe_aspect = html.escape(aspect)
                        safe_sentence = html.escape(sentence)
                        st.markdown(
                            f"""
                            <div class="aspect-card">
                                <div class="aspect-name">⌕ &nbsp;{safe_aspect}</div>
                                <div class="aspect-quote">“{safe_sentence}”</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No supported product aspects were detected by the current keyword rules.")

            with insight2:
                st.markdown("**Important keyword highlights**")
                st.markdown(
                    "<p class='small-muted'>Illustrative positive/negative keyword highlighting. "
                    "This is not a LIME feature-attribution explanation.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='explain-box'>{highlight_review(review_input.strip())}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='small-muted' style='margin-top:.6rem'>"
                    "<span class='positive-highlight'>Positive keyword</span> &nbsp; "
                    "<span class='negative-highlight'>Negative keyword</span></div>",
                    unsafe_allow_html=True,
                )


# ============================================================
# BATCH ANALYSIS
# ============================================================
with tab_batch:
    st.markdown("<div class='section-heading'>Bulk review processing</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='small-muted'>Upload a CSV file with a review column named "
        "<code>text</code> or <code>Review</code>. The model will predict sentiment and rating for each row.</p>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Your CSV must contain a column named text or Review.",
        key="batch_csv",
    )

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")
            st.stop()

        text_col = "text" if "text" in batch_df.columns else (
            "Review" if "Review" in batch_df.columns else None
        )

        if text_col is None:
            st.error("CSV column not found. Please include a column named `text` or `Review`.")
        elif batch_df.empty:
            st.warning("The uploaded CSV does not contain any rows.")
        else:
            st.markdown("#### Data preview")
            st.caption(f"{len(batch_df):,} reviews found · Showing the first five rows")
            st.dataframe(batch_df[[text_col]].head(5), use_container_width=True, hide_index=True)

            if st.button("▶  Process all reviews", type="primary", use_container_width=True):
                review_texts = batch_df[text_col].fillna("").astype(str).tolist()
                sentiments = []
                ratings = []
                batch_size = 16
                progress = st.progress(0, text="Preparing reviews...")

                with st.spinner(f"Analyzing {len(review_texts):,} reviews..."):
                    for start in range(0, len(review_texts), batch_size):
                        chunk = review_texts[start:start + batch_size]
                        encoded = tokenizer(
                            chunk,
                            padding=True,
                            truncation=True,
                            max_length=256,
                            return_tensors="pt",
                        )
                        with torch.no_grad():
                            s_logits, r_logits = model(
                                encoded["input_ids"].to(device),
                                encoded["attention_mask"].to(device),
                            )
                            s_predictions = torch.argmax(s_logits, dim=1).cpu().tolist()
                            r_predictions = (torch.argmax(r_logits, dim=1) + 1).cpu().tolist()

                        sentiments.extend(
                            ["Negative", "Neutral", "Positive"][prediction]
                            for prediction in s_predictions
                        )
                        ratings.extend(r_predictions)
                        completed = min(start + len(chunk), len(review_texts))
                        progress.progress(
                            completed / len(review_texts),
                            text=f"Processed {completed:,} of {len(review_texts):,} reviews",
                        )

                result_df = batch_df.copy()
                result_df["Predicted_Sentiment"] = sentiments
                result_df["Predicted_Rating"] = ratings
                st.session_state["batch_result_df"] = result_df
                st.success(f"Batch analysis completed for {len(result_df):,} reviews.")

    # Persist results across Streamlit reruns so download and charts remain visible.
    if "batch_result_df" in st.session_state:
        result_df = st.session_state["batch_result_df"]

        st.markdown("---")
        st.markdown("<div class='section-heading'>Batch analysis overview</div>", unsafe_allow_html=True)

        total_reviews = len(result_df)
        sentiment_counts = result_df["Predicted_Sentiment"].value_counts()
        positive_count = int(sentiment_counts.get("Positive", 0))
        neutral_count = int(sentiment_counts.get("Neutral", 0))
        negative_count = int(sentiment_counts.get("Negative", 0))
        average_rating = result_df["Predicted_Rating"].mean() if total_reviews else 0

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_kpi("Total reviews", f"{total_reviews:,}", "Rows processed", "▤")
        with b2:
            render_kpi("Positive reviews", f"{positive_count:,}", f"{positive_count / total_reviews * 100:.1f}% of total", "↗")
        with b3:
            render_kpi("Negative reviews", f"{negative_count:,}", f"{negative_count / total_reviews * 100:.1f}% of total", "↘")
        with b4:
            render_kpi("Average predicted rating", f"{average_rating:.2f} ★", "Out of five stars", "★")

        st.write("")
        batch_chart1, batch_chart2 = st.columns(2, gap="large")

        with batch_chart1:
            st.markdown("**Sentiment distribution**")
            order = ["Positive", "Neutral", "Negative"]
            values = [int(sentiment_counts.get(label, 0)) for label in order]
            pie = go.Figure(
                go.Pie(
                    labels=order,
                    values=values,
                    hole=.62,
                    marker=dict(colors=["#34d399", "#fbbf24", "#fb7185"]),
                    textinfo="label+percent",
                    textfont=dict(color="#edf4ff"),
                )
            )
            st.plotly_chart(make_chart_layout(pie, 340), use_container_width=True)

        with batch_chart2:
            st.markdown("**Star rating distribution**")
            rating_counts = result_df["Predicted_Rating"].value_counts().reindex(
                [1, 2, 3, 4, 5], fill_value=0
            )
            rating_chart = go.Figure(
                go.Bar(
                    x=["1 ★", "2 ★", "3 ★", "4 ★", "5 ★"],
                    y=rating_counts.values,
                    marker_color="#38bdf8",
                    text=rating_counts.values,
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            rating_chart.update_yaxes(title="Number of reviews", rangemode="tozero")
            st.plotly_chart(make_chart_layout(rating_chart, 340), use_container_width=True)

        st.markdown("---")
        st.markdown("**Processed review results**")
        filter_choice = st.selectbox(
            "Filter by predicted sentiment",
            ["All", "Positive", "Neutral", "Negative"],
            key="batch_sentiment_filter",
        )
        display_df = result_df if filter_choice == "All" else result_df[
            result_df["Predicted_Sentiment"] == filter_choice
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv_data = result_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇  Download complete results (CSV)",
            data=csv_data,
            file_name="review_analysis_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
