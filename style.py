# The look of the dashboard: colours, fonts, Plotly theme and page CSS. Imported by app.py (never run alone).
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------- palette ("observatory at night": deep ink background, warm paper text, one gold accent) ----------
INK = "#0a0e17"
PANEL = "#111725"
TEXT = "#ebe7df"
MUTED = "#8d95a7"
GOLD = "#f2c14e"
GRID = "rgba(235,231,223,0.07)"

# biggest class first (full dataset), UNKNOWN last. Same order and colour on every plot.
CLASS_ORDER = ["LPV", "ECL", "SOLAR_LIKE", "AGN", "DSCT|GDOR|SXPHE", "RS", "S", "RR", "YSO", "ELL", "CEP", "UNKNOWN"]
CLASS_COLORS = {
    "LPV": "#ef476f",              # red giants -> red
    "ECL": "#4c7cf0",
    "SOLAR_LIKE": "#f6e7b4",       # Sun-like -> pale yellow
    "AGN": "#9d8df1",
    "DSCT|GDOR|SXPHE": "#2ec4b6",
    "RS": "#ff8fab",
    "S": "#a7c957",
    "RR": "#ff9f1c",
    "YSO": "#7ae7ff",
    "ELL": "#d77fe6",
    "CEP": "#ffd166",
    "UNKNOWN": "#7d8597",
}

# one colour per family of features (page "The 16 features")
GROUP_COLORS = {
    "Photometry": "#f2c14e",
    "Amplitude in G": "#ff8fab",
    "Amplitude in BP / RP": "#d77fe6",
    "Light-curve shape": "#2ec4b6",
    "Astrometry": "#4c7cf0",
}

DIVERGING = [[0.0, "#2f5fd0"], [0.5, "#161c2c"], [1.0, "#d9922e"]]                       # below / above average
SEQUENTIAL = [[0.0, "#1b1030"], [0.3, "#5c2a6b"], [0.6, "#d1495b"], [0.85, GOLD], [1.0, "#fff6d5"]]
GHOST = [[0.0, "rgba(235,231,223,0.04)"], [1.0, "rgba(235,231,223,0.55)"]]               # grey background density


def rgba(hex_colour, alpha):
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ---------- Plotly theme ----------
def _setup_plotly():
    axis = dict(gridcolor=GRID, zeroline=False, showline=True, linecolor="rgba(235,231,223,0.18)",
                ticks="outside", tickcolor="rgba(235,231,223,0.18)", ticklen=4,
                tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=MUTED),
                title=dict(font=dict(size=12, color=MUTED)))
    pio.templates["atlas"] = go.layout.Template(layout=dict(
        font=dict(family="IBM Plex Sans, Helvetica, sans-serif", size=13, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[CLASS_COLORS[c] for c in CLASS_ORDER],
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=TEXT), itemsizing="constant"),
        hoverlabel=dict(bgcolor="#1a2133", bordercolor="#2c3550",
                        font=dict(family="IBM Plex Mono, monospace", size=12, color=TEXT)),
        margin=dict(l=10, r=10, t=36, b=10),
    ))
    pio.templates.default = "plotly_dark+atlas"


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp {
  background:
    radial-gradient(900px 500px at 85% -8%, rgba(242,193,78,0.07), transparent 60%),
    radial-gradient(700px 500px at -10% 110%, rgba(76,124,240,0.06), transparent 60%),
    #0a0e17;
}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button { font-family: 'IBM Plex Sans', Helvetica, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
.block-container { max-width: 1280px; padding-top: 2.4rem; padding-bottom: 4rem; }

/* sidebar */
section[data-testid="stSidebar"] { background: #0d1220; border-right: 1px solid rgba(235,231,223,0.06); }
section[data-testid="stSidebar"] .stMarkdown p { font-size: 0.86rem; }

/* titles */
.eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.16em;
           text-transform: uppercase; color: #f2c14e; margin-bottom: 0.35rem; }
.page-title { font-family: 'Fraunces', Georgia, serif; font-weight: 500; font-size: 2.55rem; line-height: 1.1;
              letter-spacing: -0.015em; color: #f4f1ea; margin: 0 0 0.7rem 0; }
.lede { font-size: 1.04rem; line-height: 1.65; color: #b6bccb; max-width: 74ch; margin-bottom: 1.6rem; }
.section { font-family: 'Fraunces', Georgia, serif; font-weight: 500; font-size: 1.45rem; color: #f4f1ea;
           margin: 2.4rem 0 0.25rem 0; padding-top: 1.3rem; border-top: 1px solid rgba(235,231,223,0.08); }
.section-sub { color: #8d95a7; font-size: 0.93rem; margin-bottom: 0.9rem; max-width: 80ch; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; font-weight: 500 !important; }

/* "how to read this plot" note */
.note { border-left: 2px solid #f2c14e; padding: 0.15rem 0 0.15rem 1rem; margin: 0.6rem 0 1.2rem 0;
        color: #aeb5c3; font-size: 0.92rem; line-height: 1.6; max-width: 82ch; }
.note b { color: #ebe7df; font-weight: 500; }

/* key numbers */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1px;
        background: rgba(235,231,223,0.08); border: 1px solid rgba(235,231,223,0.08); border-radius: 6px;
        overflow: hidden; margin: 0.4rem 0 1.4rem 0; }
.kpi { background: #0e1320; padding: 1.05rem 1.2rem 1rem 1.2rem; }
.kpi .v { font-family: 'Fraunces', Georgia, serif; font-size: 2.05rem; line-height: 1.1; color: #f4f1ea; }
.kpi .l { font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.12em;
          text-transform: uppercase; color: #8d95a7; margin-top: 0.35rem; }

/* pipeline strip */
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1.4rem; margin: 0.6rem 0 0.4rem 0; }
.step .n { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: #f2c14e; letter-spacing: 0.12em; }
.step .t { font-family: 'Fraunces', Georgia, serif; font-size: 1.12rem; color: #f4f1ea; margin: 0.15rem 0 0.25rem 0; }
.step .d { color: #9aa1b2; font-size: 0.88rem; line-height: 1.5; }

/* class cards */
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(275px, 1fr)); gap: 0.9rem; margin-top: 0.6rem; }
.card { background: rgba(17,23,37,0.75); border: 1px solid rgba(235,231,223,0.07); border-radius: 6px;
        padding: 0.95rem 1.05rem 0.9rem 1.05rem; }
.card .top { display: flex; align-items: center; gap: 0.55rem; }
.card .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
.card .code { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; color: #ebe7df; letter-spacing: 0.04em; }
.card .count { margin-left: auto; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #8d95a7; }
.card .name { font-family: 'Fraunces', Georgia, serif; font-size: 1.06rem; color: #f4f1ea; margin: 0.45rem 0 0.2rem 0; }
.card .desc { color: #9aa1b2; font-size: 0.86rem; line-height: 1.5; }

/* feature cards and tables (page "The 16 features") */
.fgroup { display: flex; align-items: center; gap: 0.6rem; margin: 1.6rem 0 0.2rem 0;
          font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; letter-spacing: 0.14em; text-transform: uppercase; color: #ebe7df; }
.fgroup .bar { width: 22px; height: 3px; border-radius: 2px; }
.card .why { color: #d4d7de; font-size: 0.85rem; line-height: 1.5; margin-top: 0.55rem; padding-top: 0.5rem;
             border-top: 1px dashed rgba(235,231,223,0.1); }
.card .why b { color: #f2c14e; font-weight: 500; font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
               letter-spacing: 0.1em; text-transform: uppercase; margin-right: 0.35rem; }
.ftable { width: 100%; border-collapse: collapse; margin-top: 0.4rem; font-size: 0.9rem; }
.ftable th { text-align: left; font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.12em;
             text-transform: uppercase; color: #8d95a7; font-weight: 400; padding: 0.5rem 0.8rem 0.5rem 0;
             border-bottom: 1px solid rgba(235,231,223,0.12); }
.ftable td { padding: 0.65rem 0.8rem 0.65rem 0; border-bottom: 1px solid rgba(235,231,223,0.06); color: #b6bccb;
             vertical-align: top; line-height: 1.5; }
.ftable td:first-child { font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; color: #ebe7df; width: 32%; }

/* star card (inspector) */
.starcard { background: rgba(17,23,37,0.8); border: 1px solid rgba(235,231,223,0.08); border-radius: 6px; padding: 1.1rem 1.25rem; }
.starcard .id { font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem; color: #f4f1ea; }
.starcard .chip { display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; padding: 0.12rem 0.5rem;
                  border-radius: 3px; color: #0a0e17; margin: 0.5rem 0.4rem 0.6rem 0; }
.starcard .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.55rem 1.2rem; margin-top: 0.4rem; }
.starcard .k { font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; letter-spacing: 0.1em; text-transform: uppercase; color: #8d95a7; }
.starcard .val { font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem; color: #ebe7df; }
.starcard a { color: #f2c14e; text-decoration: none; font-size: 0.85rem; }

.side-count { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: #8d95a7; margin-top: 0.4rem; }
.side-count b { color: #f2c14e; font-weight: 500; }
.side-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.16em;
              text-transform: uppercase; color: #8d95a7; margin: 0.4rem 0 0.6rem 0; }
.footer { margin-top: 3.5rem; padding-top: 1rem; border-top: 1px solid rgba(235,231,223,0.07);
          color: #6f7789; font-size: 0.8rem; font-family: 'IBM Plex Mono', monospace; }

/* tabs */
button[data-baseweb="tab"] p { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; letter-spacing: 0.04em; }
"""


def apply():
    """Call once at the top of app.py."""
    _setup_plotly()
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
