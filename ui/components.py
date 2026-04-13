"""
ui/components.py
----------------
Reusable Streamlit HTML/CSS components for premium UI elements.
"""

import streamlit as st


# ─── CSS Injection ─────────────────────────────────────────────────────────────

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}
.stApp {
    background-color: #0a0f1e;
    color: #e5e7eb;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #111827;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(255,255,255,0.08);
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    border-radius: 8px;
    color: #9ca3af;
    font-weight: 500;
    font-size: 14px;
    padding: 8px 20px;
    border: none !important;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(29,78,216,0.4);
}
.stTabs [data-baseweb="tab"]:hover {
    color: #e5e7eb !important;
    background-color: rgba(255,255,255,0.06) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px 20px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
}
[data-testid="stMetricLabel"] {
    font-size: 12px !important;
    color: #9ca3af !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
[data-testid="stMetricValue"] {
    font-size: 24px !important;
    font-weight: 700 !important;
    color: #f59e0b !important;
}
[data-testid="stMetricDelta"] {
    font-size: 13px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #312e81);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 14px;
    padding: 10px 24px;
    transition: all 0.2s ease;
    box-shadow: 0 2px 8px rgba(29,78,216,0.3);
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2563eb, #4338ca);
    box-shadow: 0 4px 16px rgba(29,78,216,0.5);
    transform: translateY(-1px);
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div {
    background-color: #1f2937 !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 8px !important;
    color: #e5e7eb !important;
}
.stSlider > div > div > div > div {
    background-color: #1d4ed8 !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background-color: #111827 !important;
    border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    font-weight: 600 !important;
    color: #e5e7eb !important;
}
.streamlit-expanderContent {
    background-color: #0f172a !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
}

/* ── DataFrames / Tables ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }
[data-testid="stTable"] { border-radius: 10px; }

/* ── Sidebar ── */
.css-1d391kg, [data-testid="stSidebar"] {
    background-color: #111827 !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── Info / Warning / Success boxes ── */
.stInfo { background-color: rgba(29,78,216,0.15) !important; border-left-color: #3b82f6 !important; }
.stWarning { background-color: rgba(245,158,11,0.15) !important; border-left-color: #f59e0b !important; }
.stSuccess { background-color: rgba(16,185,129,0.15) !important; border-left-color: #10b981 !important; }
.stError { background-color: rgba(239,68,68,0.15) !important; border-left-color: #ef4444 !important; }
</style>
"""


def inject_css():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ─── Reusable components ─────────────────────────────────────────────────────

def page_header(title: str, subtitle: str = ""):
    st.markdown(f"""
    <div style="padding: 0 0 24px 0;">
        <h1 style="font-size:2rem; font-weight:700; color:#f59e0b; margin:0; line-height:1.2;">{title}</h1>
        {"<p style='color:#9ca3af; font-size:1rem; margin:6px 0 0 0;'>" + subtitle + "</p>" if subtitle else ""}
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str):
    st.markdown(f"""
    <div style="margin: 24px 0 12px 0; padding-bottom: 8px;
                border-bottom: 1px solid rgba(245,158,11,0.3);">
        <h3 style="color:#f59e0b; font-size:1.1rem; font-weight:600; margin:0;">{title}</h3>
    </div>
    """, unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str = "", delta_color: str = "#10b981"):
    delta_html = ""
    if delta:
        delta_html = f'<div style="color:{delta_color}; font-size:13px; margin-top:4px;">{delta}</div>'
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #111827, #1f2937);
                border: 1px solid rgba(255,255,255,0.08); border-radius:12px;
                padding:16px 20px; text-align:center;">
        <div style="color:#9ca3af; font-size:11px; text-transform:uppercase;
                    letter-spacing:1px; margin-bottom:6px;">{label}</div>
        <div style="color:#f59e0b; font-size:22px; font-weight:700;">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def valuation_badge(label: str):
    colors = {
        "Undervalued":         ("#10b981", "#064e3b"),
        "Fairly Valued":       ("#f59e0b", "#451a03"),
        "Slightly Overvalued": ("#f97316", "#431407"),
        "Overvalued":          ("#ef4444", "#450a0a"),
    }
    text_color, bg_color = colors.get(label, ("#9ca3af", "#1f2937"))
    st.markdown(f"""
    <div style="display:inline-block; padding:8px 20px; border-radius:50px;
                background-color:{bg_color}; border: 1px solid {text_color};
                color:{text_color}; font-size:15px; font-weight:700;
                letter-spacing:0.5px; margin: 8px 0;">
        {label}
    </div>
    """, unsafe_allow_html=True)


def info_box(text: str, icon: str = "💡", accent: str = "#3b82f6"):
    st.markdown(f"""
    <div style="background:rgba(59,130,246,0.08); border-left: 3px solid {accent};
                border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 8px 0;
                color:#e5e7eb; font-size:14px; line-height:1.6;">
        {icon} {text}
    </div>
    """, unsafe_allow_html=True)


def score_ring(score: float, label: str = "Diversification Score"):
    """Circular score display."""
    color = "#10b981" if score >= 75 else "#f59e0b" if score >= 50 else "#ef4444"
    st.markdown(f"""
    <div style="text-align:center; padding:16px;">
        <div style="display:inline-block; width:100px; height:100px;
                    border-radius:50%; border:5px solid {color};
                    background:linear-gradient(135deg,#111827,#1f2937);
                    position:relative; box-shadow: 0 0 20px {color}40;">
            <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
                        color:{color}; font-size:24px; font-weight:700;">{score:.0f}</div>
        </div>
        <div style="color:#9ca3af; font-size:12px; margin-top:8px;">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def app_header():
    """Top-of-page brand header with persistent disclaimer ribbon."""
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0a0f1e 0%, #111827 50%, #0a0f1e 100%);
                padding: 28px 32px 16px;
                border-bottom: 1px solid rgba(245,158,11,0.2);
                margin: -1rem -1rem 0 -1rem;">
        <div style="display:flex; align-items:center; gap:16px;">
            <div style="font-size:2.8rem;">💎</div>
            <div>
                <div style="font-size:1.8rem; font-weight:800; color:#f59e0b;
                            letter-spacing:-0.5px; line-height:1.1;">
                    Generational Wealth Builder
                </div>
                <div style="color:#6b7280; font-size:0.9rem; margin-top:4px;">
                    Long-Term Portfolio Optimization &bull; DCF Analysis &bull; Buffett-Inspired Diversification
                </div>
            </div>
        </div>
    </div>
    <div style="background: rgba(245,158,11,0.07);
                border-bottom: 1px solid rgba(245,158,11,0.15);
                padding: 8px 32px;
                margin: 0 -1rem 2rem -1rem;
                display: flex; align-items: center; gap: 10px;">
        <span style="font-size:0.78rem; color:#6b7280; line-height:1.5;">
            ⚠️ <strong style="color:#9ca3af;">Educational Use Only.</strong>
            This tool is for informational and educational purposes only.
            Nothing presented here constitutes financial advice, a solicitation, or a recommendation to buy or sell any security.
            All models rely on assumptions and historical data that may not reflect future results.
            Always consult a licensed financial professional before making investment decisions.
        </span>
    </div>
    """, unsafe_allow_html=True)
