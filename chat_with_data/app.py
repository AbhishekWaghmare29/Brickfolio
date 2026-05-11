"""
Brickfolio — Enterprise Conversational Analytics Platform
Main Streamlit Application
"""
import io
import os
import sys
import time
from typing import Optional

import pandas as pd
import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from analytics.pipeline import AnalyticsPipeline
from charts.plotly_charts import auto_chart, chart_distribution, chart_comparison, chart_pie
from config.settings import llm_config, app_config, ui_config

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brickfolio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — Enterprise dark theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=Space+Grotesk:wght@300;400;600;700&display=swap');

  /* Global */
  html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #07071A;
    color: #E0E0F0;
  }

  /* Main container */
  .main .block-container {
    padding: 1.5rem 2rem 2rem;
    max-width: 1400px;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0D2B 0%, #0A0A1F 100%);
    border-right: 1px solid rgba(108,99,255,0.2);
  }

  /* Hero banner */
  .hero-banner {
    background: linear-gradient(135deg, #0D0D2B 0%, #1A0A3B 40%, #0D1A3B 100%);
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(108,99,255,0.15) 0%, transparent 70%);
    pointer-events: none;
  }
  .hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #00D4FF, #6C63FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.3rem;
    letter-spacing: -0.5px;
  }
  .hero-sub {
    color: #8080B0;
    font-size: 0.95rem;
    margin: 0;
    font-weight: 300;
  }

  /* KPI cards */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .kpi-card {
    background: linear-gradient(135deg, #0F0F28, #141430);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: border-color 0.2s;
  }
  .kpi-card:hover { border-color: rgba(108,99,255,0.6); }
  .kpi-value { font-size: 1.8rem; font-weight: 700; color: #6C63FF; font-family: 'IBM Plex Mono', monospace; }
  .kpi-label { font-size: 0.75rem; color: #6060A0; text-transform: uppercase; letter-spacing: 1px; margin-top: 0.3rem; }

  /* Chat container */
  .chat-container {
    background: #0A0A1E;
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    min-height: 200px;
    max-height: 600px;
    overflow-y: auto;
  }

  /* Message bubbles */
  .msg-user {
    background: linear-gradient(135deg, #1A1040, #221055);
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 12px 12px 4px 12px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 0 0.5rem 3rem;
    font-size: 0.9rem;
  }
  .msg-ai {
    background: linear-gradient(135deg, #0A1A30, #0A1528);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 12px 12px 12px 4px;
    padding: 0.8rem 1.2rem;
    margin: 0.5rem 3rem 0.5rem 0;
    font-size: 0.9rem;
  }
  .msg-label {
    font-size: 0.7rem;
    color: #5050A0;
    margin-bottom: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-family: 'IBM Plex Mono', monospace;
  }

  /* Confidence badge */
  .conf-badge {
    display: inline-block;
    font-size: 0.75rem;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.3);
    color: #A0A0D0;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 0.5rem;
  }

  /* Quick prompt chips */
  .chip-container { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
  .chip {
    background: rgba(108,99,255,0.1);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 20px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    color: #A0A0D0;
    cursor: pointer;
    transition: all 0.2s;
    font-family: 'IBM Plex Mono', monospace;
  }
  .chip:hover { background: rgba(108,99,255,0.25); color: #E0E0FF; }

  /* Section header */
  .section-header {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #4040A0;
    margin-bottom: 0.75rem;
    font-family: 'IBM Plex Mono', monospace;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }
  .section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: rgba(108,99,255,0.15);
  }

  /* Status pill */
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-family: 'IBM Plex Mono', monospace;
  }
  .status-ok { background: rgba(0,230,118,0.1); border: 1px solid rgba(0,230,118,0.3); color: #00E676; }
  .status-err { background: rgba(255,82,82,0.1); border: 1px solid rgba(255,82,82,0.3); color: #FF5252; }
  .status-warn { background: rgba(255,215,64,0.1); border: 1px solid rgba(255,215,64,0.3); color: #FFD740; }

  /* Dataframe */
  .stDataFrame { border-radius: 8px; overflow: hidden; }
  .stDataFrame thead tr { background: rgba(108,99,255,0.2) !important; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 4px; height: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.4); border-radius: 2px; }

  /* Streamlit overrides */
  .stButton > button {
    background: linear-gradient(135deg, #6C63FF, #4A43CC);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    padding: 0.5rem 1.2rem;
    transition: all 0.2s;
  }
  .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 20px rgba(108,99,255,0.4); }
  .stTextInput > div > div > input, .stTextArea textarea {
    background: #0F0F28 !important;
    border: 1px solid rgba(108,99,255,0.3) !important;
    color: #E0E0F0 !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Mono', monospace !important;
  }
  .stTextInput > div > div > input:focus, .stTextArea textarea:focus {
    border-color: rgba(108,99,255,0.7) !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.15) !important;
  }
  [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: #6C63FF; }
  hr { border-color: rgba(108,99,255,0.15); }
  .stExpander { border: 1px solid rgba(108,99,255,0.2); border-radius: 8px; }
  .stTabs [data-baseweb="tab"] { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }
  .stTabs [data-baseweb="tab-highlight"] { background-color: #6C63FF; }
  div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialization
# ─────────────────────────────────────────────────────────────────────────────
def init_session():
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = AnalyticsPipeline()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "dataset_loaded" not in st.session_state:
        st.session_state.dataset_loaded = False
    if "df" not in st.session_state:
        st.session_state.df = None
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = ""
    if "submit_query" not in st.session_state:
        st.session_state.submit_query = ""
    if "_input_key" not in st.session_state:
        st.session_state._input_key = 0


init_session()
pipeline: AnalyticsPipeline = st.session_state.pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_file(uploaded_file) -> Optional[pd.DataFrame]:
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file type. Upload CSV or Excel.")
            return None
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        return None


def render_kpi(col, label, value, delta=None):
    with col:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-value">{value}</div>
          <div class="kpi-label">{label}</div>
        </div>""", unsafe_allow_html=True)


def render_response(entry: dict):
    """Render a single chat response entry."""
    # User message
    st.markdown(f"""
    <div class="msg-user">
      <div class="msg-label">🧑 You</div>
      {entry['query']}
    </div>""", unsafe_allow_html=True)

    # AI header + confidence badge (no summary text here yet)
    cache_tag = " <span style='font-size:0.65rem;color:#4040A0;'>⚡ cached</span>" if entry.get("from_cache") else ""
    st.markdown(f"""
    <div class="msg-ai">
      <div class="msg-label">🧠 Brickfolio{cache_tag}</div>
      <span class="conf-badge">{entry.get('confidence_badge', '')} · {entry.get('execution_ms', 0)}ms</span>
    </div>""", unsafe_allow_html=True)

    # Tables
    for table in entry.get("tables", []):
        df_show = table["df"]
        if not df_show.empty:
            with st.expander(f"📊 {table['label']} ({len(df_show)} rows)", expanded=len(entry["tables"]) == 1):
                fig = auto_chart(df_show, pipeline.schema)
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key=f"chart_{id(table)}_{time.time()}")

                st.dataframe(
                    df_show.head(100),
                    use_container_width=True,
                    hide_index=True,
                )

                csv_bytes = df_show.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download CSV",
                    csv_bytes,
                    file_name=f"{table['label'][:30]}.csv",
                    mime="text/csv",
                    key=f"dl_{id(table)}_{time.time()}",
                )

    # Scalars
    if entry.get("scalars"):
        cols = st.columns(min(len(entry["scalars"]), 4))
        for i, sc in enumerate(entry["scalars"]):
            with cols[i % 4]:
                val = sc["value"]
                if isinstance(val, float):
                    val = f"{val:,.2f}"
                st.metric(sc["label"], val)

    # Summary — always shown after data
    summary = entry.get("summary", "").strip()
    if summary:
        st.markdown(f"""
        <div style="
          background: linear-gradient(135deg, #0D1A30, #0A1225);
          border: 1px solid rgba(0,212,255,0.15);
          border-left: 3px solid #6C63FF;
          border-radius: 8px;
          padding: 0.9rem 1.2rem;
          margin: 0.5rem 0 1rem 0;
          font-size: 0.85rem;
          color: #C0C0E0;
          line-height: 1.6;
        ">
          <div style="font-size:0.7rem;color:#4040A0;font-family:'IBM Plex Mono',monospace;
                      text-transform:uppercase;letter-spacing:1px;margin-bottom:0.5rem;">
            📝 Summary
          </div>
          {summary.replace(chr(10), '<br>')}
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 1.5rem;">
      <div style="font-size:2rem;">🧠</div>
      <div style="font-size:1.1rem;font-weight:700;color:#6C63FF;letter-spacing:-0.5px;">Brickfolio</div>
      <div style="font-size:0.7rem;color:#404080;font-family:'IBM Plex Mono',monospace;margin-top:0.2rem;">
        ENTERPRISE ANALYTICS v1.0
      </div>
    </div>""", unsafe_allow_html=True)

    # ── API Status (keys loaded from .env / environment — not shown in UI) ──
    st.markdown('<div class="section-header">⚙ API Configuration</div>', unsafe_allow_html=True)

    status = pipeline.llm.status
    g_cls = "status-ok" if "✅" in status["gemini"] else "status-err"
    o_cls = "status-ok" if "✅" in status["openai"] else "status-warn"
    st.markdown(f"""
    <div style="display:flex;flex-direction:column;gap:0.4rem;margin-top:0.5rem;">
      <span class="status-pill {g_cls}">Gemini: {status['gemini']}</span>
      <span class="status-pill {o_cls}">OpenAI: {status['openai']}</span>
    </div>
    <div style="font-size:0.65rem;color:#303060;font-family:'IBM Plex Mono',monospace;margin-top:0.5rem;">
      Keys loaded from environment / .env
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── File Upload ──
    st.markdown('<div class="section-header">📁 Dataset</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"],
        label_visibility="collapsed",
    )

    if uploaded:
        with st.spinner("Analyzing dataset..."):
            df = load_file(uploaded)
        if df is not None and (
            not st.session_state.dataset_loaded
            or st.session_state.get("_last_file") != uploaded.name
        ):
            pipeline.load_dataset(df)
            st.session_state.df = df
            st.session_state.dataset_loaded = True
            st.session_state._last_file = uploaded.name
            st.session_state.chat_history = []
            st.success(f"✅ Loaded: {len(df):,} rows × {len(df.columns)} columns")

    if st.session_state.dataset_loaded and pipeline.schema:
        # Dataset info
        st.markdown('<div class="section-header" style="margin-top:1rem;">📋 Schema</div>', unsafe_allow_html=True)
        schema = pipeline.schema
        with st.expander("View columns", expanded=False):
            for col in pipeline.df.columns:
                t = schema.type_map.get(col, "?")
                icon = "🔢" if t == "numeric" else ("📅" if t == "date" else "🏷️")
                st.markdown(f"<span style='font-family:IBM Plex Mono;font-size:0.75rem;'>{icon} {col}</span>", unsafe_allow_html=True)

        # Column synonyms detected
        if schema.column_map:
            st.markdown('<div class="section-header">🔗 Mapped Columns</div>', unsafe_allow_html=True)
            for canonical, actual in schema.column_map.items():
                st.markdown(
                    f"<span style='font-size:0.72rem;font-family:IBM Plex Mono;color:#6060A0;'>"
                    f"{canonical} → <span style='color:#8080C0;'>{actual}</span></span>",
                    unsafe_allow_html=True
                )

    st.markdown("---")

    # ── Session stats ──
    st.markdown('<div class="section-header">📈 Session Stats</div>', unsafe_allow_html=True)
    stats = pipeline.session_stats
    st.markdown(f"""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#6060A0;line-height:1.8;">
      Queries: <span style="color:#8080C0;">{stats.get('total_queries', 0)}</span><br>
      Cache hits: <span style="color:#8080C0;">{stats.get('cache_hits', 0)}</span><br>
      Cache rate: <span style="color:#8080C0;">{stats.get('cache_hit_rate', '0%')}</span><br>
      LLM calls: <span style="color:#8080C0;">{stats.get('llm_calls', 0)}</span><br>
      Token est.: <span style="color:#8080C0;">~{stats['llm_status'].get('token_estimate', 0):,}</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Reset
    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.chat_history = []
        pipeline.memory.reset()
        pipeline.query_cache.clear()
        st.rerun()

    st.markdown("""
    <div style="text-align:center;font-size:0.65rem;color:#2A2A50;margin-top:2rem;font-family:'IBM Plex Mono',monospace;">
      Built with Gemini + OpenAI + Pandas<br>Zero hallucination architecture
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────────────────────

# Hero Banner
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🧠 Brickfolio</div>
  <div class="hero-sub">Enterprise Conversational Analytics · Ask anything about your data in plain English</div>
</div>""", unsafe_allow_html=True)

# ── KPI Strip ──
if st.session_state.dataset_loaded and pipeline.is_ready():
    quick_stats = pipeline.get_quick_stats()
    row_count = quick_stats.get("row_count", 0)
    col_count = quick_stats.get("col_count", 0)
    num_count = len(pipeline.schema.numeric_cols)
    cat_count = len(pipeline.schema.categorical_cols)

    # Get budget stats if available
    budget_col = pipeline.schema.resolve("budget")
    avg_budget = ""
    if budget_col:
        b_stats = pipeline.schema.get_column_stats(budget_col)
        avg_budget = f"₹{b_stats.get('mean', 0):.1f}L"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Records", f"{row_count:,}")
    with k2:
        st.metric("Columns", f"{col_count}")
    with k3:
        st.metric("Numeric Fields", f"{num_count}")
    with k4:
        st.metric("Avg Budget" if avg_budget else "Categories", avg_budget or f"{cat_count}")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_chat, tab_analytics, tab_data = st.tabs(
    ["💬 Chat", "📊 Analytics", "🗂️ Data"]
)

# ─── CHAT TAB ───────────────────────────────────────────────────────────────
with tab_chat:
    if not st.session_state.dataset_loaded:
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;">
          <div style="font-size:3rem;margin-bottom:1rem;">📂</div>
          <div style="font-size:1.2rem;color:#6060A0;margin-bottom:0.5rem;">No dataset loaded</div>
          <div style="font-size:0.85rem;color:#404060;">Upload a CSV or Excel file in the sidebar to get started</div>
        </div>""", unsafe_allow_html=True)
    else:
        # Quick prompt suggestions
        st.markdown('<div class="section-header">⚡ Quick Queries</div>', unsafe_allow_html=True)

        quick_prompts = [
            "Give a complete dataset summary",
            "What is the average budget?",
            "Top 10 premium customers by budget",
            "Most preferred location and property type",
            "Show budget distribution",
            "Compare top 3 locations by average budget",
            "Analyze customer demand trends",
            "How many records are there?",
        ]

        # Build clickable chips using columns
        cols = st.columns(4)
        for i, prompt in enumerate(quick_prompts):
            with cols[i % 4]:
                if st.button(prompt, key=f"chip_{i}", use_container_width=True):
                    st.session_state.submit_query = prompt
                    st.session_state.pending_query = ""
                    st.session_state._input_key += 1

        st.markdown("---")

        # Chat history
        if st.session_state.chat_history:
            st.markdown('<div class="section-header">💬 Conversation</div>', unsafe_allow_html=True)
            for entry in st.session_state.chat_history:
                render_response(entry)

        # Input area
        st.markdown('<div class="section-header">✏️ Ask a Question</div>', unsafe_allow_html=True)

        col_input, col_send = st.columns([5, 1])
        with col_input:
            user_query = st.text_area(
                "Query",
                value=st.session_state.pending_query,
                placeholder='e.g. "How many buyers are looking for 3BHK in Pune above ₹80L?"',
                height=80,
                label_visibility="collapsed",
                key=f"query_input_{st.session_state._input_key}",
            )
        with col_send:
            st.write("")
            st.write("")
            send_clicked = st.button("Send ➤", use_container_width=True, key="send_btn")

        # Multi-question examples info
        with st.expander("💡 Example multi-question queries"):
            st.code("""
Give me:
- Most preferred location
- Most preferred property type
- Average customer budget
- Top 5 premium buyers

---

Compare Pune vs Mumbai:
- Customer count
- Average budget
- Most preferred BHK type
            """)

        # ── Process query ──
        # Determine what to execute
        query_to_run = ""
        if send_clicked and user_query.strip():
            query_to_run = user_query.strip()
        elif st.session_state.submit_query:
            query_to_run = st.session_state.submit_query

        if query_to_run:
            # Clear input state BEFORE processing so it resets on rerun
            st.session_state.pending_query = ""
            st.session_state.submit_query = ""
            st.session_state._input_key += 1

            with st.spinner("🧠 Analyzing your query..."):
                response = pipeline.process_query(query_to_run)

            st.session_state.chat_history.append(response)
            st.rerun()


# ─── ANALYTICS TAB ──────────────────────────────────────────────────────────
with tab_analytics:
    if not st.session_state.dataset_loaded or not pipeline.is_ready():
        st.info("Upload a dataset to see analytics.")
    else:
        schema = pipeline.schema
        df = pipeline.df

        st.markdown('<div class="section-header">📊 Automated Analytics Dashboard</div>', unsafe_allow_html=True)

        col_l, col_r = st.columns(2)

        # ── Categorical distributions ──
        with col_l:
            for col in schema.categorical_cols[:3]:
                st.markdown(f"**{col} Distribution**")
                vc = df[col].value_counts().head(10).reset_index()
                vc.columns = [col, "Count"]
                from charts.plotly_charts import chart_pie, chart_comparison
                if len(vc) <= 6:
                    fig = chart_pie(vc, col, "Count", f"{col} Breakdown")
                else:
                    fig = chart_comparison(vc, col, "Count", f"{col} Distribution")
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

        # ── Numeric distributions ──
        with col_r:
            for col in schema.numeric_cols[:3]:
                st.markdown(f"**{col} Distribution**")
                num = pd.to_numeric(df[col], errors="coerce").dropna()
                import numpy as np
                counts, edges = np.histogram(num, bins=20)
                labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}" for i in range(len(edges)-1)]
                hist_df = pd.DataFrame({"Range": labels, "Count": counts})
                from charts.plotly_charts import chart_distribution
                fig = chart_distribution(hist_df, "Range", f"{col} Histogram")
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

        # ── AI Insights ──
        st.markdown("---")
        st.markdown('<div class="section-header">💡 AI-Generated Insights</div>', unsafe_allow_html=True)
        if st.button("🔍 Generate Insights", key="gen_insights"):
            with st.spinner("Generating insights..."):
                insights = pipeline.get_dataset_insights()
            st.markdown(insights or "No insights generated. Check API keys.")


# ─── DATA TAB ───────────────────────────────────────────────────────────────
with tab_data:
    if not st.session_state.dataset_loaded:
        st.info("Upload a dataset to explore data.")
    else:
        df = pipeline.df
        st.markdown(f"**Dataset:** {len(df):,} rows × {len(df.columns)} columns")

        # Filters
        with st.expander("🔧 Filter Data", expanded=False):
            filter_cols = st.multiselect("Filter columns", df.columns.tolist())
            filtered_df = df.copy()
            for fc in filter_cols:
                if df[fc].dtype == object:
                    vals = st.multiselect(f"Values for {fc}", df[fc].dropna().unique().tolist())
                    if vals:
                        filtered_df = filtered_df[filtered_df[fc].isin(vals)]
                else:
                    mn, mx = float(df[fc].min()), float(df[fc].max())
                    rng = st.slider(f"Range for {fc}", mn, mx, (mn, mx))
                    filtered_df = filtered_df[
                        (pd.to_numeric(filtered_df[fc], errors="coerce") >= rng[0]) &
                        (pd.to_numeric(filtered_df[fc], errors="coerce") <= rng[1])
                    ]

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv = filtered_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download filtered CSV", csv, "filtered_data.csv", "text/csv")

        # Stats
        with st.expander("📈 Descriptive Statistics"):
            num_df = df[pipeline.schema.numeric_cols] if pipeline.schema.numeric_cols else pd.DataFrame()
            if not num_df.empty:
                st.dataframe(num_df.describe().round(2), use_container_width=True)