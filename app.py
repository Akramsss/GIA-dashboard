# Gaia DR3 variable stars - exploration dashboard (deliverable 2)
# Run:   python -m streamlit run app.py          (from this folder, after: pip install -r requirements.txt
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import style
from style import CLASS_COLORS, CLASS_ORDER, GOLD, MUTED, TEXT, rgba

st.set_page_config(page_title="Gaia DR3 · Variable-star atlas", page_icon="✦", layout="wide")
style.apply()

DATA_DIR = Path(__file__).resolve().parent / "data"
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}
# newer Streamlit uses width="stretch", older versions use_container_width=True
STRETCH = ({"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
           else {"use_container_width": True})


# ======================================================================================================
# What the columns and classes mean
# ======================================================================================================
def feat(label, short, unit, group, log, text):
    return dict(label=label, short=short, unit=unit, group=group, log=log, text=text)


FEATURES = {
    "bp_rp": feat("Colour BP − RP", "BP−RP", "mag", "Photometry", False,
                  "Blue magnitude minus red magnitude. Small = hot, blue star. Large = cool, red star."),
    "phot_g_mean_mag": feat("Mean G magnitude", "G", "mag", "Photometry", False,
                            "How bright the star looks from Earth. A bigger number means a fainter star."),
    "range_mag_g_fov": feat("G amplitude (max − min)", "G range", "mag", "Amplitude in G", True,
                            "Difference between the faintest and the brightest measurement in G."),
    "std_dev_mag_g_fov": feat("G scatter (std)", "G std", "mag", "Amplitude in G", True,
                              "Standard deviation of the G measurements: the typical size of the variation."),
    "mad_mag_g_fov": feat("G scatter (MAD)", "G MAD", "mag", "Amplitude in G", True,
                          "Median absolute deviation: like the std, but not pulled by a few extreme points."),
    "iqr_mag_g_fov": feat("G scatter (IQR)", "G IQR", "mag", "Amplitude in G", True,
                          "Interquartile range: spread of the middle 50% of the G measurements."),
    "range_mag_bp": feat("BP amplitude (max − min)", "BP range", "mag", "Amplitude in BP / RP", True,
                         "Amplitude in the blue band."),
    "range_mag_rp": feat("RP amplitude (max − min)", "RP range", "mag", "Amplitude in BP / RP", True,
                         "Amplitude in the red band."),
    "std_dev_mag_bp": feat("BP scatter (std)", "BP std", "mag", "Amplitude in BP / RP", True,
                           "Typical variation in the blue band."),
    "std_dev_mag_rp": feat("RP scatter (std)", "RP std", "mag", "Amplitude in BP / RP", True,
                           "Typical variation in the red band."),
    "skewness_mag_g_fov": feat("G skewness", "skew", "", "Light-curve shape", False,
                               "Positive: usually bright with short dimmings (eclipses). "
                               "Negative: usually faint with short brightenings (pulsations)."),
    "kurtosis_mag_g_fov": feat("G kurtosis", "kurt", "", "Light-curve shape", False,
                               "High: rare, sharp events. Negative: the star spends its time at the extremes, "
                               "like a sine wave."),
    "abbe_mag_g_fov": feat("G Abbe value", "Abbe", "", "Light-curve shape", True,
                           "Near 0: slow, smooth changes from one measurement to the next. "
                           "Near 1: the changes look like random noise."),
    "parallax": feat("Parallax", "parallax", "mas", "Astrometry", False,
                     "Tiny yearly shift of the star on the sky, = 1 / distance. About 0 for distant galaxies (AGN)."),
    "ruwe": feat("RUWE", "RUWE", "", "Astrometry", True,
                 "Quality of the position fit. Above about 1.4 the source is often an unresolved double star."),
    "b": feat("Galactic latitude b", "b", "deg", "Astrometry", False,
              "Angle above or below the plane of the Milky Way."),
}
MODEL_FEATURES = list(FEATURES)            # the 16 features used by the models
FEATURES.update({                          # extra columns, only for the dashboard
    "abs_g": feat("Absolute G magnitude", "M_G", "mag", "Derived", False,
                  "Brightness the star would have at 10 parsecs: G + 5 log10(parallax) − 10."),
    "score": feat("Gaia confidence (best_class_score)", "score", "", "Label", False,
                  "How sure Gaia's own classifier was about the class."),
    "l": feat("Galactic longitude l", "l", "deg", "Position", False, "Position along the Milky Way plane."),
    "ra": feat("Right ascension", "RA", "deg", "Position", False, "Sky longitude (equatorial)."),
    "dec": feat("Declination", "Dec", "deg", "Position", False, "Sky latitude (equatorial)."),
    "parallax_over_error": feat("Parallax / error", "ϖ/σ", "", "Astrometry", True,
                                "How precise the parallax is. Above 5 = distance known to better than 20%."),
})

CLASS_INFO = {
    "LPV": ("Long-period variables",
            "Cool red giants (Miras, semi-regulars) that swell and shrink over 50 to 1000 days, with large amplitudes."),
    "ECL": ("Eclipsing binaries",
            "Two stars orbiting each other: the light drops each time one passes in front of the other."),
    "SOLAR_LIKE": ("Solar-like variability",
                   "Sun-like stars with spots and flares: small changes as the star rotates."),
    "AGN": ("Active galactic nuclei",
            "Not stars at all: quasars and galaxies far outside the Milky Way, slowly and irregularly changing."),
    "DSCT|GDOR|SXPHE": ("δ Scuti, γ Doradus, SX Phoenicis",
                        "Small pulsating stars near the main sequence, periods from 30 minutes to 3 days."),
    "RS": ("RS Canum Venaticorum",
           "Close binaries with very active, spotted stars: slow wave-like changes."),
    "S": ("Short-timescale variables",
          "Stars that change within minutes to hours, with no clear long cycle."),
    "RR": ("RR Lyrae",
           "Old pulsating stars with periods of 0.2 to 1 day: sharp rise, slow decline. Used to measure distances."),
    "YSO": ("Young stellar objects",
            "Newborn stars still wrapped in gas and dust: irregular changes, found in star-forming regions."),
    "ELL": ("Ellipsoidal variables",
            "Stars stretched into an egg shape by a close companion: a smooth double wave per orbit."),
    "CEP": ("Cepheids",
            "Bright pulsating supergiants with periods of 1 to 100 days: the classic distance 'standard candles'."),
    "UNKNOWN": ("All other Gaia classes",
                "The rare Gaia classes merged together (white dwarfs, cataclysmic variables, microlensing, ...)."),
}


# why each feature was kept (page "The 16 features", from gaia_project/FEATURES.md)
FEATURE_WHY = {
    "bp_rp": "The most useful single number: LPV are very red, YSO red, RR Lyrae and δ Scuti blue-white, "
             "UNKNOWN (white dwarfs, ...) very blue.",
    "phot_g_mean_mag": "Faint stars have noisier light curves: the same amplitude does not mean the same thing at "
                       "G = 12 and at G = 20.",
    "range_mag_g_fov": "Size of the variation: LPV change by several magnitudes, δ Scuti by a few hundredths.",
    "std_dev_mag_g_fov": "Same idea as the range, but one extreme measurement does not change it much.",
    "mad_mag_g_fov": "Robust version: not fooled by a few bad measurements.",
    "iqr_mag_g_fov": "Robust version: only looks at the middle half of the measurements.",
    "range_mag_bp": "Pulsating stars change temperature, so they vary more in blue than in red ...",
    "range_mag_rp": "... while an eclipse dims blue and red light by about the same amount.",
    "std_dev_mag_bp": "Typical blue variation, less sensitive to one extreme point than the range.",
    "std_dev_mag_rp": "Typical red variation, less sensitive to one extreme point than the range.",
    "skewness_mag_g_fov": "Eclipses (short dips) give a positive value, RR Lyrae (short bright peaks) a negative one.",
    "kurtosis_mag_g_fov": "Rare sharp events (eclipses, flares) give a high value, smooth pulsations a low one.",
    "abbe_mag_g_fov": "Slow changes (LPV, AGN) give a value near 0; fast stars look random at Gaia's sampling (near 1).",
    "parallax": "AGN are galaxies, so far away that their parallax is about 0. Nearby Sun-like stars have a large one.",
    "ruwe": "A poor position fit often means an unresolved double star: useful for ECL, ELL and RS.",
    "b": "Young stars (YSO, Cepheids) stay close to the Galactic plane; AGN are seen far from it.",
}

# the 20 downloaded columns that were not kept (step 8 of the data preparation)
REMOVED = [
    ("num_selected_g_fov / _bp / _rp", "Number of measurements: depends on how Gaia scanned the sky, not on the star."),
    ("time_duration_g_fov / _bp / _rp", "Time between the first and last measurement: almost the same for every star, "
                                        "set by Gaia's scanning."),
    ("mean_mag_g_fov / _bp / _rp", "Same information as phot_g_mean_mag and bp_rp (correlation 0.98 to 1.00)."),
    ("parallax_over_error", "Quality of the parallax measurement, not a property of the star."),
    ("mad_mag_bp / _rp, iqr_mag_bp / _rp", "Same information as std_dev_mag_bp and std_dev_mag_rp."),
    ("skewness, kurtosis, abbe in BP and RP", "Same shape information as in G, but noisier: the blue and red "
                                              "signals are fainter."),
]
# information that is never given to the model
NEVER_USED = [
    ("source_id", "Only an identifier: it says nothing about the star."),
    ("best_class_score", "Gaia's confidence in its own label. Used only to choose confident stars, never as an input: "
                         "it would leak the answer."),
    ("periods (vari_cepheid, vari_rrlyrae, vari_eclipsing_binary, ...)", "These tables exist only for one class each: "
     "having a row in vari_cepheid already says 'Cepheid'."),
]


# ======================================================================================================
# Small helpers
# ======================================================================================================
def axis_title(col):
    f = FEATURES[col]
    return f"{f['label']} [{f['unit']}]" if f["unit"] else f["label"]


def fmt_count(n):
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e4:
        return f"{n / 1e3:.0f} k"
    if n >= 1e3:
        return f"{n / 1e3:.1f} k"
    return f"{int(n)}"


def fmt_value(v):
    if pd.isna(v):
        return "—"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    if a >= 0.01:
        return f"{v:.3f}"
    if a >= 0.001:
        return f"{v:.4f}"
    return f"{v:.1e}"


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def header(eyebrow, title, lede):
    html(f'<div class="eyebrow">{eyebrow}</div><div class="page-title">{title}</div><p class="lede">{lede}</p>')


def section(title, sub=None):
    html(f'<div class="section">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""))


def note(text):
    html(f'<div class="note">{text}</div>')


def show(fig, key=None):
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key, **STRETCH)


def thin(df, n):
    """At most n random rows (plots with 100,000+ points get slow in the browser)."""
    return df if len(df) <= n else df.sample(n=n, random_state=7)


def present_classes(df):
    found = set(df["cls"].unique())
    return [c for c in CLASS_ORDER if c in found]


def value_range(values, log, low=0.003, high=0.997):
    """Axis range that ignores the 0.3% most extreme values on each side."""
    v = pd.Series(values).astype(float)
    if log:
        v = v[v > 0]
    v = v.dropna()
    if v.empty:
        return None
    lo, hi = v.quantile(low), v.quantile(high)
    if log:
        lo, hi = np.log10(lo), np.log10(hi)
    pad = (hi - lo) * 0.04 or 0.5
    return [lo - pad, hi + pad]


def scatter_classes(df, x, y, logx=False, logy=False, height=560, size=3.2, opacity=0.55, reverse_y=False):
    """One coloured cloud per class (WebGL, fast). Click a class in the legend to hide it."""
    fig = go.Figure()
    for c in present_classes(df):
        part = df[df["cls"] == c]
        fig.add_trace(go.Scattergl(
            x=part[x], y=part[y], mode="markers", name=c, customdata=part["id"],
            marker=dict(size=size, color=CLASS_COLORS[c], opacity=opacity, line=dict(width=0)),
            hovertemplate="<b>" + c + "</b><br>" + FEATURES[x]["short"] + " %{x:.3g}<br>"
                          + FEATURES[y]["short"] + " %{y:.3g}<br>id %{customdata}<extra></extra>"))
    fig.update_layout(height=height, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(title=axis_title(x), type="log" if logx else "linear", range=value_range(df[x], logx),
                     dtick=1 if logx else None)
    yr = value_range(df[y], logy)
    if reverse_y and yr:
        yr = yr[::-1]
    fig.update_yaxes(title=axis_title(y), type="log" if logy else "linear", range=yr, dtick=1 if logy else None)
    return fig


def smooth_hist(values, edges):
    h, _ = np.histogram(values, bins=edges)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    h = np.convolve(h, kernel / kernel.sum(), mode="same")
    return h / h.sum() if h.sum() > 0 else h


def class_densities(df, col, classes, log, bins=140):
    """Smoothed distribution of one column for each class, on the same bins (each sums to 1)."""
    v = df[col].astype(float)
    if log:
        v = np.log10(v.where(v > 0))
    lo, hi = np.nanpercentile(v, [0.5, 99.5])
    edges = np.linspace(lo, hi, bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    dens = {c: smooth_hist(v[df["cls"] == c].dropna(), edges) for c in classes}
    return (10 ** centres if log else centres), dens


def overlap(p, q):
    """Share of two distributions that is common (0 = fully separated, 1 = identical)."""
    return float(np.minimum(p, q).sum())


# ======================================================================================================
# Sky projection (Mollweide, longitude growing to the left as on astronomical maps)
# ======================================================================================================
XMAX, YMAX = 2 * np.sqrt(2), np.sqrt(2)
ICRS_TO_GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                        [0.4941094279, -0.4448296300, 0.7469822445],
                        [-0.8676661490, -0.1980763734, 0.4559837762]])
LANDMARKS = {"Galactic centre": (0.0, 0.0), "LMC": (280.47, -32.89), "SMC": (302.81, -44.33)}   # galactic l, b


def _moll(lon_c, lat):
    """lon_c in [-180, 180] (already centred and flipped), lat in degrees -> x, y."""
    lam = np.radians(np.asarray(lon_c, dtype=float))
    phi = np.radians(np.clip(np.asarray(lat, dtype=float), -89.9999, 89.9999))
    theta = phi.copy()
    for _ in range(25):   # Newton: 2θ + sin 2θ = π sin φ
        theta = theta - (2 * theta + np.sin(2 * theta) - np.pi * np.sin(phi)) / (2 + 2 * np.cos(2 * theta))
    return 2 * np.sqrt(2) / np.pi * lam * np.cos(theta), np.sqrt(2) * np.sin(theta)


def project(lon, lat):
    lon_c = (np.asarray(lon, dtype=float) + 180.0) % 360.0 - 180.0
    return _moll(-lon_c, lat)


def galactic_to_equatorial(l, b):
    l, b = np.radians(np.asarray(l, dtype=float)), np.radians(np.asarray(b, dtype=float))
    v = np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    x, y, z = ICRS_TO_GAL.T @ v
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(np.clip(z, -1, 1)))


def break_jumps(x, y):
    """Insert a gap where a line jumps from one edge of the map to the other."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    cut = np.where(np.abs(np.diff(x)) > XMAX)[0] + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def sky_frame(fig, coords, row=None, col=None, labels=True):
    """Outline, grid, plane and landmarks of the map."""
    where = dict(row=row, col=col) if row else {}

    def line(x, y, colour, width=1.0, dash=None):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colour, width=width, dash=dash),
                                 hoverinfo="skip", showlegend=False), **where)

    grid = "rgba(235,231,223,0.08)"
    for lat in (-60, -30, 30, 60):
        line(*_moll(np.linspace(-180, 180, 241), np.full(241, lat)), grid)
    for lon in (-120, -60, 0, 60, 120):
        line(*_moll(np.full(181, lon), np.linspace(-90, 90, 181)), grid)
    line(*_moll(np.linspace(-180, 180, 241), np.zeros(241)), "rgba(235,231,223,0.18)")
    t = np.linspace(0, 2 * np.pi, 400)
    line(XMAX * np.cos(t), YMAX * np.sin(t), "rgba(235,231,223,0.35)", 1.2)

    if coords == "Equatorial":   # draw the Milky Way plane in gold
        ra, dec = galactic_to_equatorial(np.linspace(0, 360, 721), np.zeros(721))
        line(*break_jumps(*project(ra, dec)), rgba(GOLD, 0.45), 1.2, "dot")

    if not labels:
        return
    name = "l" if coords == "Galactic" else "RA"
    for lon in (0, 60, 120, 240, 300):
        x, y = project(lon, 0)
        fig.add_annotation(x=float(x), y=float(y), text=f"{name} {lon}°", showarrow=False, yshift=-10,
                           font=dict(size=10, color=MUTED, family="IBM Plex Mono"), **where)
    for text, (l, b) in LANDMARKS.items():
        lon, lat = (l, b) if coords == "Galactic" else galactic_to_equatorial(l, b)
        x, y = project(lon, lat)
        fig.add_annotation(x=float(x), y=float(y), text=text, showarrow=True, arrowhead=0, arrowwidth=1,
                           arrowcolor=rgba(TEXT, 0.6), ax=38, ay=-30, bgcolor="rgba(10,14,23,0.8)", borderpad=3,
                           font=dict(size=11, color=TEXT, family="IBM Plex Sans"), **where)


def sky_axes(fig, n_maps=1, cols=1):
    for i in range(1, n_maps + 1):
        suffix = "" if i == 1 else str(i)
        fig.update_layout({f"xaxis{suffix}": dict(visible=False, range=[-XMAX * 1.02, XMAX * 1.02]),
                           f"yaxis{suffix}": dict(visible=False, range=[-YMAX * 1.05, YMAX * 1.05],
                                                  scaleanchor=f"x{suffix}", scaleratio=1)})


def sky_density(x, y, nx, ny):
    """Stars per cell of the map, log10, empty cells and cells outside the oval left transparent."""
    h, xe, ye = np.histogram2d(x, y, bins=[nx, ny], range=[[-XMAX, XMAX], [-YMAX, YMAX]])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    z = np.where(h.T > 0, np.log10(np.maximum(h.T, 1)), np.nan)
    gx, gy = np.meshgrid(xc, yc)
    z[(gx / XMAX) ** 2 + (gy / YMAX) ** 2 > 1] = np.nan
    return xc, yc, z


# ======================================================================================================
# Data
# ======================================================================================================
@st.cache_data(show_spinner="Loading the star sample…")
def load_stars():
    stars = pd.read_parquet(DATA_DIR / "stars_sample.parquet")
    positions_file = DATA_DIR / "star_positions.parquet"
    if positions_file.exists():
        stars = stars.merge(pd.read_parquet(positions_file), on="source_id", how="left")
    stars = stars.rename(columns={"best_class_name": "cls", "best_class_score": "score"})
    stars["id"] = stars["source_id"].astype(str)          # as text: 19-digit ids lose digits in JavaScript
    plx = stars["parallax"].where(stars["parallax"] > 0)
    stars["abs_g"] = stars["phot_g_mean_mag"] + 5 * np.log10(plx) - 10
    if "l" in stars:
        stars["gal_x"], stars["gal_y"] = project(stars["l"], stars["b"])
        stars["equ_x"], stars["equ_y"] = project(stars["ra"], stars["dec"])
    return stars


@st.cache_data
def load_summaries():
    out = {}
    for name in ("classes", "scores", "missing"):
        file = DATA_DIR / f"summary_{name}.csv"
        out[name] = pd.read_csv(file) if file.exists() else None
    return out


@st.cache_data
def load_feature_results():
    """Results copied from the project by step3_copy_feature_results.py (None if a file is missing)."""
    out = {}
    for name in ("feature_sets", "feature_importance", "no_parallax_test", "no_parallax_summary"):
        file = DATA_DIR / f"{name}.csv"
        out[name] = pd.read_csv(file) if file.exists() else None
    return out


# ======================================================================================================
# Pages
# ======================================================================================================
def page_overview():
    header("Gaia DR3 · variable stars", "Twelve ways a star can flicker",
           "Gaia, the European space telescope, measured the brightness of almost two billion stars many times "
           "over three years. About ten million of them change in brightness, and Gaia's own classifier sorted "
           "them into types. Our project trains a model that recognises the type from 16 simple numbers about "
           "each star. This dashboard is a guided tour of that data: where these stars are, what they look like, "
           "and how the classes differ.")

    classes = SUM["classes"]
    if classes is not None:
        total, conf = int(classes["n_stars"].sum()), int(classes["n_confident"].sum())
        html('<div class="kpis">'
             f'<div class="kpi"><div class="v">{fmt_count(total)}</div><div class="l">variable stars in the dataset</div></div>'
             f'<div class="kpi"><div class="v">{conf / total:.0%}</div><div class="l">with a confident label (score ≥ 0.5)</div></div>'
             f'<div class="kpi"><div class="v">{len(classes)}</div><div class="l">classes</div></div>'
             f'<div class="kpi"><div class="v">{len(MODEL_FEATURES)}</div><div class="l">features per star</div></div>'
             f'<div class="kpi"><div class="v">{fmt_count(len(STARS))}</div><div class="l">stars in this dashboard</div></div>'
             '</div>')

    section("From the Gaia archive to a training set")
    html('<div class="steps">'
         '<div class="step"><div class="n">01 · DOWNLOAD</div><div class="t">Three Gaia DR3 tables</div>'
         '<div class="d">The class given by Gaia, light-curve statistics, and colour / position / parallax, '
         'joined on source_id.</div></div>'
         '<div class="step"><div class="n">02 · LABEL</div><div class="t">11 classes + UNKNOWN</div>'
         '<div class="d">The 11 biggest Gaia classes are kept; all the rare ones are merged into UNKNOWN.</div></div>'
         '<div class="step"><div class="n">03 · SELECT</div><div class="t">16 features</div>'
         '<div class="d">Colour, brightness, amplitude in three bands, light-curve shape and astrometry. '
         'No period: it only exists for some classes.</div></div>'
         '<div class="step"><div class="n">04 · MODEL</div><div class="t">Boosted trees</div>'
         '<div class="d">60 / 20 / 20 split, only confident labels. Not shown here: this dashboard is about the data.</div></div>'
         '</div>')

    if classes is not None:
        section("A very unbalanced sky",
                "Stars per class in the full dataset. The pale bar is every star; the solid bar is the stars with a "
                "confident label (score ≥ 0.5), the ones used for training.")
        log = st.toggle("Logarithmic scale", value=True, key="ov_log")
        c = classes.set_index("class_name").reindex([k for k in CLASS_ORDER if k in set(classes["class_name"])])
        colours = [CLASS_COLORS[k] for k in c.index]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=c.index, x=c["n_stars"], orientation="h", name="all stars",
                             marker=dict(color=[rgba(k, 0.28) for k in colours]),
                             text=[fmt_count(v) for v in c["n_stars"]], textposition="outside",
                             textfont=dict(family="IBM Plex Mono", size=11, color=MUTED),
                             hovertemplate="%{y}: %{x:,} stars<extra></extra>"))
        fig.add_trace(go.Bar(y=c.index, x=c["n_confident"], orientation="h", name="score ≥ 0.5",
                             marker=dict(color=colours),
                             hovertemplate="%{y}: %{x:,} confident stars<extra></extra>"))
        fig.update_layout(barmode="overlay", height=470, showlegend=False, bargap=0.28)
        fig.update_yaxes(autorange="reversed", showline=False, ticks="")
        fig.update_xaxes(type="log" if log else "linear", title="stars", dtick=1 if log else None)
        show(fig)
        ratio = c["n_stars"].max() / c["n_stars"].min()
        note(f"The biggest class has <b>{ratio:.0f} times</b> more stars than the smallest one. A model trained on "
             "this would mostly learn the big classes, so the training uses at most 50,000 stars per class, and this "
             "dashboard uses the same number of stars for every class (10,000) so the small classes stay visible.")

    section("The twelve classes", "Colour codes used on every page of the dashboard.")
    counts = {} if classes is None else dict(zip(classes["class_name"], classes["n_stars"]))
    cards = ""
    for k in CLASS_ORDER:
        name, desc = CLASS_INFO[k]
        n = f"{fmt_count(counts[k])} stars" if k in counts else ""
        cards += (f'<div class="card"><div class="top"><span class="dot" style="background:{CLASS_COLORS[k]}"></span>'
                  f'<span class="code">{k}</span><span class="count">{n}</span></div>'
                  f'<div class="name">{name}</div><div class="desc">{desc}</div></div>')
    html(f'<div class="cards">{cards}</div>')


def page_features():
    header("Why these columns", "The 16 features",
           "The three Gaia tables give 36 usable numbers for each star. We kept 16 of them, following three simple "
           "rules, and checked the choice twice: with a quick model before training, and by removing columns from "
           "the final model. This page shows the rules, every feature, and the evidence.")
    res = load_feature_results()
    sets, imp, nop, nop_sum = (res["feature_sets"], res["feature_importance"],
                               res["no_parallax_test"], res["no_parallax_summary"])

    tiles = [("36 → 16", "candidate columns → kept")]
    if sets is not None:
        f16 = sets.loc[sets["n_features"] == 16, "macro_f1"].iloc[0]
        tiles.append((f"−{sets['macro_f1'].max() - f16:.3f}", "macro F1 lost with 20 fewer columns"))
    if imp is not None:
        top = imp.sort_values("f1_macro_drop", ascending=False)["feature"].iloc[0]
        tiles.append((FEATURES[top]["short"], "most important feature of the final model"))
    if nop_sum is not None:
        a, b = nop_sum["f1_macro"].iloc[0], nop_sum["f1_macro"].iloc[1]
        tiles.append((f"{a:.3f} → {b:.3f}", "macro F1 without parallax and RUWE"))
    html('<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{t}</div></div>'
                                        for v, t in tiles) + '</div>')

    section("Three rules")
    html('<div class="steps">'
         '<div class="step"><div class="n">RULE 1 · EVERY CLASS</div><div class="t">It exists for every star</div>'
         '<div class="d">The column must exist whatever the class. Periods come from class-specific tables '
         '(vari_cepheid, vari_rrlyrae, ...): their mere presence would give the answer away.</div></div>'
         '<div class="step"><div class="n">RULE 2 · THE STAR, NOT GAIA</div><div class="t">It describes the star</div>'
         '<div class="d">Not how Gaia observed it. The number of measurements and the time span depend on how Gaia '
         'scanned the sky, so the model could learn the survey instead of the stars.</div></div>'
         '<div class="step"><div class="n">RULE 3 · NO REPEATS</div><div class="t">It says something new</div>'
         '<div class="d">When two columns carry the same information (correlation ≈ 1), only the clearest is kept: '
         'mean_mag_g_fov and phot_g_mean_mag have a correlation of 1.00.</div></div>'
         '</div>')

    section("The 16 features, family by family",
            "What each one measures, and why it helps to recognise the classes. The rank is its importance in the "
            "final model (1 = most important).")
    rank = {} if imp is None else {f: i + 1 for i, f in
                                   enumerate(imp.sort_values("f1_macro_drop", ascending=False)["feature"])}
    for group, colour in style.GROUP_COLORS.items():
        feats = [f for f in MODEL_FEATURES if FEATURES[f]["group"] == group]
        html(f'<div class="fgroup"><span class="bar" style="background:{colour}"></span>{group} · {len(feats)}</div>')
        cards = ""
        for f in feats:
            unit = FEATURES[f]["unit"] or "no unit"
            r = f"rank {rank[f]} / 16" if f in rank else ""
            cards += (f'<div class="card"><div class="top"><span class="dot" style="background:{colour}"></span>'
                      f'<span class="code">{f}</span><span class="count">{r}</span></div>'
                      f'<div class="name">{FEATURES[f]["label"]}</div>'
                      f'<div class="desc">{FEATURES[f]["text"]} <span style="color:#6f7789">[{unit}]</span></div>'
                      f'<div class="why"><b>why</b>{FEATURE_WHY[f]}</div></div>')
        html(f'<div class="cards">{cards}</div>')

    if imp is not None:
        section("What the final model relies on",
                "Permutation importance: how much the macro F1 of the final model drops on the validation stars when "
                "one feature is shuffled (its link with the class is destroyed). Bigger drop = the model needs it more.")
        d = imp.sort_values("f1_macro_drop")
        fig = go.Figure(go.Bar(
            x=d["f1_macro_drop"], y=[FEATURES[f]["label"] for f in d["feature"]], orientation="h", showlegend=False,
            marker=dict(color=[style.GROUP_COLORS[FEATURES[f]["group"]] for f in d["feature"]]),
            error_x=dict(type="data", array=d["f1_macro_drop_std"], color=rgba(TEXT, 0.5), thickness=1, width=3),
            text=[f"{v:.3f}" for v in d["f1_macro_drop"]], textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=11, color=MUTED),
            hovertemplate="%{y}: macro F1 drops by %{x:.3f}<extra></extra>"))
        for g, c in style.GROUP_COLORS.items():     # legend: one entry per family
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=g,
                                     marker=dict(symbol="square", size=10, color=c)))
        fig.update_layout(height=580, bargap=0.3, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
        fig.update_xaxes(title="drop of macro F1 when the feature is shuffled",
                         range=[0, d["f1_macro_drop"].max() * 1.18])
        fig.update_yaxes(showline=False, ticks="", ticksuffix="  ")
        show(fig, key="feat_imp")
        note("Colour (BP − RP) and distance (parallax) come first, then the shape of the light curve (Abbe, skewness) "
             "and the size of the variation. The amplitude features look weak one by one because they repeat each "
             "other: when one is shuffled, its 'twins' still carry the same information (see the correlation heatmap "
             "on the Data quality page).")

    if sets is not None:
        section("16 columns instead of 36",
                "Quick test before training (step 7 of the data preparation): the same model trained with three "
                "sets of columns on a sample of 228,019 stars.")
        left, right = st.columns([1.5, 1], vertical_alignment="center")
        d = sets.iloc[::-1]
        lo = d["macro_f1"].min() - 0.004
        fig = go.Figure()
        for _, row in d.iterrows():
            colour = GOLD if row["n_features"] == 16 else MUTED
            fig.add_trace(go.Scatter(x=[lo, row["macro_f1"]], y=[row["feature_set"]] * 2, mode="lines",
                                     line=dict(color=rgba(colour, 0.5), width=2), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=d["macro_f1"], y=d["feature_set"], mode="markers+text", showlegend=False,
            marker=dict(size=15, color=[GOLD if n == 16 else MUTED for n in d["n_features"]]),
            text=[f"{v:.4f}" for v in d["macro_f1"]], textposition="middle right",
            textfont=dict(family="IBM Plex Mono", size=12, color=TEXT),
            hovertemplate="%{y}: macro F1 %{x:.4f}<extra></extra>"))
        fig.update_layout(height=300)
        fig.update_xaxes(title="macro F1 (axis zoomed in)", range=[lo, d["macro_f1"].max() + 0.003])
        fig.update_yaxes(showline=False, ticks="", ticksuffix="  ")
        with left:
            show(fig, key="feat_sets")
        with right:
            note("Keeping all 36 columns gains only <b>0.003</b> of macro F1. The 6 extra 'risky' columns (number of "
                 "measurements and time span) break rule 2: they describe Gaia's scanning, not the star. With 16 "
                 "columns the model is simpler, faster to train and easier to explain, for almost the same score.")

    if nop is not None:
        section("Proof: what happens without parallax and RUWE",
                "Same model, same stars, trained again without these 2 columns (14 features). Each line goes from the "
                "F1 without them (grey) to the F1 with all 16 (colour).")
        d = nop.assign(drop=nop["f1_16_features"] - nop["f1_without_parallax_ruwe"]).sort_values("drop")
        xs, ys = [], []
        for _, row in d.iterrows():
            xs += [row["f1_without_parallax_ruwe"], row["f1_16_features"], None]
            ys += [row["class_name"]] * 2 + [None]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=rgba(TEXT, 0.25), width=2),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=d["f1_without_parallax_ruwe"], y=d["class_name"], mode="markers",
                                 name="without parallax and RUWE", marker=dict(size=11, color=MUTED),
                                 hovertemplate="%{y}: F1 %{x:.3f} without<extra></extra>"))
        fig.add_trace(go.Scatter(x=d["f1_16_features"], y=d["class_name"], mode="markers", name="all 16 features",
                                 marker=dict(size=11, color=[CLASS_COLORS.get(c, GOLD) for c in d["class_name"]]),
                                 hovertemplate="%{y}: F1 %{x:.3f} with all 16<extra></extra>"))
        worst = d.iloc[-1]
        fig.add_annotation(x=worst["f1_without_parallax_ruwe"], y=worst["class_name"], ax=60, ay=28,
                           text=f"{worst['class_name']}: {worst['f1_16_features']:.2f} → "
                                f"{worst['f1_without_parallax_ruwe']:.2f}",
                           showarrow=True, arrowhead=0, arrowcolor=rgba(TEXT, 0.6), bgcolor="rgba(10,14,23,0.85)",
                           font=dict(family="IBM Plex Mono", size=12, color=TEXT))
        fig.update_layout(height=520, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
        fig.update_xaxes(title="F1 score of the class (validation stars)",
                         range=[d["f1_without_parallax_ruwe"].min() - 0.04, 1.01])
        fig.update_yaxes(showline=False, ticks="", ticksuffix="  ")
        show(fig, key="feat_noplx")
        text = ""
        if nop_sum is not None:
            text = (f"Macro F1 falls from <b>{nop_sum['f1_macro'].iloc[0]:.3f}</b> to "
                    f"<b>{nop_sum['f1_macro'].iloc[1]:.3f}</b>. ")
        text += f"<b>{worst['class_name']}</b> suffers the most"
        if worst["class_name"] == "YSO":
            text += (": without a distance, a young red star cannot be told apart from a red giant or a Sun-like "
                     "star (in that run, about 4,000 LPV and 1,000 SOLAR_LIKE stars were predicted as YSO)")
        note(text + ". Parallax and RUWE stay in the 16 features.")

    section("Left out on purpose",
            "20 columns were downloaded but not kept, and three kinds of information are never given to the model.")
    left, right = st.columns(2, gap="large")
    with left:
        rows = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in REMOVED)
        html(f'<table class="ftable"><tr><th>Removed column</th><th>Reason</th></tr>{rows}</table>')
    with right:
        rows = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in NEVER_USED)
        html(f'<table class="ftable"><tr><th>Never an input</th><th>Reason</th></tr>{rows}</table>')


def page_sky():
    header("Where they are", "The variable sky",
           "Every point is a star of the sample, placed where it is on the sky. The oval is the whole sky "
           "unrolled (Mollweide projection). In galactic coordinates, the Milky Way lies along the horizontal middle "
           "line, and its centre is in the middle of the map.")
    if "gal_x" not in VIEW:
        st.info("The sky positions are not downloaded yet: run `python step2_download_positions.py` "
                "(about 5 minutes), then reload this page.")
    else:
        c1, c2, c3 = st.columns([1.6, 1.1, 1.3])
        mode = c1.segmented_control("View", ["All classes", "One map per class", "Density"],
                                    default="All classes", key="sky_mode") or "All classes"
        coords = c2.segmented_control("Coordinates", ["Galactic", "Equatorial"],
                                      default="Galactic", key="sky_coords") or "Galactic"
        npts = c3.slider("Points drawn", 5000, 120000, 40000, 5000, key="sky_n",
                         disabled=mode != "All classes")
        xcol, ycol = ("gal_x", "gal_y") if coords == "Galactic" else ("equ_x", "equ_y")
        df = VIEW.dropna(subset=[xcol])

        if mode == "All classes":
            fig = go.Figure()
            sky_frame(fig, coords)
            part_all = thin(df, npts)
            for c in present_classes(part_all):
                part = part_all[part_all["cls"] == c]
                fig.add_trace(go.Scattergl(
                    x=part[xcol], y=part[ycol], mode="markers", name=c, customdata=part["id"],
                    marker=dict(size=2.6, color=CLASS_COLORS[c], opacity=0.65, line=dict(width=0)),
                    hovertemplate="<b>" + c + "</b><br>id %{customdata}<extra></extra>"))
            sky_axes(fig)
            fig.update_layout(height=640, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
            show(fig)
        elif mode == "Density":
            fig = go.Figure()
            xc, yc, z = sky_density(df[xcol], df[ycol], 220, 110)
            fig.add_trace(go.Heatmap(x=xc, y=yc, z=z, colorscale=style.SEQUENTIAL, hoverinfo="skip",
                                     colorbar=dict(title=dict(text="stars / cell", side="right"), thickness=10,
                                                   tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1000"],
                                                   tickfont=dict(family="IBM Plex Mono", size=10, color=MUTED))))
            sky_frame(fig, coords)
            sky_axes(fig)
            fig.update_layout(height=640, showlegend=False)
            show(fig)
        else:
            classes = present_classes(df)
            ncols = 3
            nrows = int(np.ceil(len(classes) / ncols))
            fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=classes,
                                horizontal_spacing=0.02, vertical_spacing=0.06)
            for i, c in enumerate(classes):
                r, k = i // ncols + 1, i % ncols + 1
                part = df[df["cls"] == c]
                xc, yc, z = sky_density(part[xcol], part[ycol], 90, 45)
                fig.add_trace(go.Heatmap(x=xc, y=yc, z=z, showscale=False, hoverinfo="skip",
                                         colorscale=[[0, rgba(CLASS_COLORS[c], 0.18)], [1, CLASS_COLORS[c]]]),
                              row=r, col=k)
                sky_frame(fig, coords, row=r, col=k, labels=False)
            sky_axes(fig, n_maps=nrows * ncols)
            fig.update_layout(height=250 * nrows, showlegend=False, margin=dict(l=0, r=0, t=30, b=0))
            fig.update_annotations(font=dict(family="IBM Plex Mono", size=12, color=TEXT))
            show(fig)

        note("<b>What to look for.</b> YSO (young stars) hug the Milky Way plane, where new stars are born. "
             "AGN are galaxies far behind the Milky Way: they avoid the plane, because its dust hides them. "
             "LPV and many pulsating stars pile up towards the bulge in the centre. The two spots below the plane "
             "on the right are the <b>Large and Small Magellanic Clouds</b>, two small galaxies next to ours that "
             "are full of LPV, Cepheids and RR Lyrae. Try <i>One map per class</i> to compare them side by side.")

    section("Distance from the Milky Way plane",
            "Distribution of |b| for each class (0° = in the plane, 90° = straight above it). "
            "This is why the latitude b is one of the 16 features.")
    df = VIEW.assign(abs_b=VIEW["b"].abs())
    order = df.groupby("cls")["abs_b"].median().sort_values(ascending=False).index   # closest to the plane on top
    fig = go.Figure()
    for c in order:
        part = df.loc[df["cls"] == c, "abs_b"]
        fig.add_trace(go.Violin(x=part, y=[c] * len(part), orientation="h", side="positive", width=1.7,
                                line=dict(color=CLASS_COLORS[c], width=1), fillcolor=rgba(CLASS_COLORS[c], 0.35),
                                points=False, spanmode="hard", meanline=dict(visible=False), name=c,
                                hoverinfo="skip", showlegend=False))
    fig.update_layout(height=520, violingap=0, violinmode="overlay")
    fig.update_xaxes(title="|b|  [deg]", range=[0, 90])
    fig.update_yaxes(showline=False, ticks="", ticksuffix="  ")
    show(fig)


def page_hr():
    header("What kind of stars", "The colour–magnitude diagram",
           "The most famous plot in astronomy (the Hertzsprung–Russell diagram): colour on the horizontal axis, "
           "true brightness on the vertical axis. A star's place on it tells its temperature, size and age, so each "
           "class lives in its own region.")
    c1, c2 = st.columns([1.3, 1])
    ymode = c1.segmented_control("Vertical axis", ["Absolute magnitude", "Apparent magnitude"],
                                 default="Absolute magnitude", key="hr_y") or "Absolute magnitude"
    df = VIEW
    if ymode == "Absolute magnitude":
        df = df[df["abs_g"].notna()]
        if "parallax_over_error" in df:
            min_poe = c2.slider("Minimum parallax precision (parallax / error)", 0, 20, 5, key="hr_poe",
                                help="Above 5 the distance is known to better than 20%. Lower it to see more stars, "
                                     "including far-away ones with uncertain distances.")
            df = df[df["parallax_over_error"] >= min_poe]
        else:
            c2.caption("Run step 2 to filter on parallax precision (for now: all stars with a positive parallax).")
        ycol = "abs_g"
    else:
        ycol = "phot_g_mean_mag"

    present = present_classes(df)
    if not present:
        st.warning("No star left with these filters.")
        return
    hl = st.pills("Highlight", present, default=[c for c in ("LPV", "RR", "CEP", "YSO") if c in present],
                  selection_mode="multi", key=f"hr_hl_{len(present)}")
    xr, yr = value_range(df["bp_rp"], False), value_range(df[ycol], False)
    if xr is None or yr is None:
        st.warning("No star left with these filters.")
        return

    fig = go.Figure()
    both = df.dropna(subset=["bp_rp", ycol])
    h, xe, ye = np.histogram2d(both["bp_rp"], both[ycol], bins=[200, 200], range=[xr, yr])
    fig.add_trace(go.Heatmap(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2,
                             z=np.where(h.T > 0, np.log10(np.maximum(h.T, 1)), np.nan),
                             colorscale=style.GHOST, showscale=False, hoverinfo="skip"))
    for c in [k for k in present if k in (hl or [])]:
        part = thin(df[df["cls"] == c], 8000)
        fig.add_trace(go.Scattergl(
            x=part["bp_rp"], y=part[ycol], mode="markers", name=c, customdata=part["id"],
            marker=dict(size=3.6, color=CLASS_COLORS[c], opacity=0.7, line=dict(width=0)),
            hovertemplate="<b>" + c + "</b><br>BP−RP %{x:.2f}<br>" + FEATURES[ycol]["short"]
                          + " %{y:.2f}<br>id %{customdata}<extra></extra>"))
    fig.update_layout(height=680, legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0))
    fig.update_xaxes(title=axis_title("bp_rp") + "   ← hotter · cooler →", range=xr)
    fig.update_yaxes(title=axis_title(ycol) + "   (brighter ↑)", range=yr[::-1])
    show(fig)
    st.caption(f"{len(df):,} stars in grey, highlighted classes in colour (at most 8,000 points per class).")
    note("<b>How to read it.</b> The long diagonal band in grey is the <b>main sequence</b>: ordinary stars like the "
         "Sun, hot and bright at the top left, cool and faint at the bottom right. The branch going up to the right "
         "holds the <b>red giants</b>, and LPV sit at its very top: the biggest, coolest, brightest stars. RR Lyrae "
         "form a compact clump (the horizontal branch, M_G ≈ +0.6), Cepheids are higher (brighter supergiants), "
         "δ Scuti stars sit on the main sequence just above the Sun, and young YSO are above the main sequence "
         "because they are still contracting. The colours are not corrected for interstellar dust, which makes "
         "distant stars look a bit redder and fainter.")


def page_variability():
    header("How they vary", "The shape of the variation",
           "These features summarise each light curve (brightness over time) in a few numbers: how much the star "
           "changes, how smoothly, and in which direction. They are the core of the classification, because they "
           "are measured the same way for every class.")
    npts = st.slider("Points drawn", 5000, 120000, 40000, 5000, key="var_n",
                     help="Fewer points = faster. The points are a random subset of the filtered stars.")
    df = thin(VIEW, npts)
    tabs = st.tabs(["Amplitude vs brightness", "Amplitude vs colour", "Light-curve shape", "Blue vs red amplitude"])

    with tabs[0]:
        show(scatter_classes(df, "phot_g_mean_mag", "std_dev_mag_g_fov", logy=True), key="v1")
        note("<b>The noise floor.</b> The lower edge of the cloud rises to the right: faint stars are measured less "
             "precisely, so even a constant star seems to vary a little. A star must vary more than this floor to "
             "be detected. LPV are far above it (up to several magnitudes); SOLAR_LIKE and S sit close to it, which "
             "makes them the hardest to separate.")
    with tabs[1]:
        show(scatter_classes(df, "bp_rp", "range_mag_g_fov", logy=True), key="v2")
        note("<b>Two numbers already split many classes.</b> Red and very variable = LPV (top right). Blue with a "
             "medium amplitude = RR Lyrae and δ Scuti. AGN have a typical colour around BP−RP ≈ 0.6–1 with modest "
             "amplitudes. Classes that overlap here need the other features.")
    with tabs[2]:
        fig = scatter_classes(df, "skewness_mag_g_fov", "abbe_mag_g_fov", logy=True)
        fig.add_vline(x=0, line=dict(color=rgba(TEXT, 0.25), width=1, dash="dot"))
        show(fig, key="v3")
        note("<b>Skewness</b> (horizontal) tells the direction of the changes. Right of the dotted line, the star "
             "is usually bright and sometimes dims: eclipses (ECL). Left, it is usually faint with short bright "
             "peaks: pulsations like RR Lyrae. <b>Abbe</b> (vertical) is small when the light changes slowly and "
             "smoothly between measurements (LPV with periods of months, AGN with slow drifts) and near 1 when the changes look random "
             "at Gaia's sampling (short periods, noise).")
    with tabs[3]:
        fig = scatter_classes(df, "range_mag_rp", "range_mag_bp", logx=True, logy=True)
        lo = max(df["range_mag_rp"][df["range_mag_rp"] > 0].quantile(0.003), 1e-3)
        hi = df["range_mag_rp"].quantile(0.997)
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="same amplitude",
                                 line=dict(color=GOLD, width=1.6, dash="dash"), hoverinfo="skip"))
        show(fig, key="v4")
        note("<b>Above the dashed line the star varies more in blue than in red.</b> That is the signature of a "
             "temperature change: pulsating stars (RR, CEP, DSCT) heat up and cool down as they pulse. In an "
             "eclipse of two similar stars the light drops by about the same amount in every colour, so ECL stay "
             "closer to the line.")


def page_profiles():
    header("How the classes differ", "Class profiles",
           "A compact portrait of each class across the 16 features, then a closer look at the pairs of classes "
           "that resemble each other the most.")
    present = present_classes(VIEW)
    # |b| instead of b: above or below the plane does not matter, the distance to it does
    med = VIEW[MODEL_FEATURES].assign(b=VIEW["b"].abs()).groupby(VIEW["cls"]).median().reindex(present)
    val = med.copy()
    for f in MODEL_FEATURES:
        if FEATURES[f]["log"]:
            val[f] = np.log10(med[f].where(med[f] > 0))
    z = (val - val.mean()) / val.std().replace(0, np.nan)

    section("Fingerprints", "Median value of each feature for each class. The colour compares the classes "
                            "(gold = high compared with the other classes, blue = low); the number is the real median.")
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=["|b|" if f == "b" else FEATURES[f]["short"] for f in MODEL_FEATURES], y=present,
        text=med.map(fmt_value).to_numpy(), texttemplate="%{text}",
        textfont=dict(family="IBM Plex Mono", size=10, color=rgba(TEXT, 0.85)),
        colorscale=style.DIVERGING, zmid=0, zmin=-2.2, zmax=2.2, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="vs other classes", side="right"), thickness=10,
                      tickvals=[-2, 0, 2], ticktext=["low", "average", "high"],
                      tickfont=dict(family="IBM Plex Mono", size=10, color=MUTED)),
        hovertemplate="<b>%{y}</b> · %{x}<br>median %{text}<extra></extra>"))
    fig.update_layout(height=520)
    fig.update_xaxes(side="top", showline=False, ticks="", tickfont=dict(size=11, color=TEXT))
    fig.update_yaxes(autorange="reversed", showline=False, ticks="", tickfont=dict(size=11, color=TEXT))
    show(fig)
    note("Read it row by row. LPV: red, very variable, low Abbe (smooth, slow changes). AGN: parallax about 0 "
         "(they are extremely far) and far from the plane. YSO: red and close to the plane. The amplitude columns "
         "are compared in log scale, so 'average' can still mean a factor of 2 from another class.")

    section("Where classes overlap",
            "Choose a feature and a few classes. The curves are the distribution of the feature in each class; "
            "the table gives how much two curves have in common.")
    c1, c2 = st.columns([1, 1.4], vertical_alignment="bottom")
    col = c1.selectbox("Feature", MODEL_FEATURES, index=MODEL_FEATURES.index("std_dev_mag_g_fov"),
                       format_func=lambda f: FEATURES[f]["label"], key="ov_feat")
    log = c2.toggle("Logarithmic scale", value=FEATURES[col]["log"], key=f"ov_log_{col}",
                    disabled=not (VIEW[col] > 0).any())
    st.caption(FEATURES[col]["text"])
    pick = st.pills("Classes", present, selection_mode="multi", key=f"ov_pick_{len(present)}",
                    default=[c for c in ("RS", "DSCT|GDOR|SXPHE", "ECL") if c in present])
    pick = [c for c in present if c in (pick or [])]
    if len(pick) < 1:
        st.info("Choose at least one class.")
        return
    x, dens = class_densities(VIEW, col, pick, log)
    left, right = st.columns([2.2, 1])
    fig = go.Figure()
    for c in pick:
        fig.add_trace(go.Scatter(x=x, y=dens[c], mode="lines", name=c, fill="tozeroy",
                                 line=dict(color=CLASS_COLORS[c], width=1.6), fillcolor=rgba(CLASS_COLORS[c], 0.18),
                                 hovertemplate=c + "<br>%{x:.3g}<extra></extra>"))
    fig.update_layout(height=400, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(title=axis_title(col), type="log" if log else "linear", dtick=1 if log else None)
    fig.update_yaxes(title="share of the class", showticklabels=False)
    with left:
        show(fig, key="ov_curves")
    with right:
        if len(pick) >= 2:
            m = pd.DataFrame([[overlap(dens[a], dens[b]) for b in pick] for a in pick], index=pick, columns=pick)
            hm = go.Figure(go.Heatmap(z=m.to_numpy(), x=pick, y=pick, zmin=0, zmax=1, colorscale=style.SEQUENTIAL,
                                      text=(m * 100).round(0).astype(int).astype(str).to_numpy() + "%",
                                      texttemplate="%{text}", showscale=False, xgap=2, ygap=2,
                                      textfont=dict(family="IBM Plex Mono", size=11),
                                      hovertemplate="%{y} vs %{x}: %{text} in common<extra></extra>"))
            hm.update_layout(height=400, margin=dict(l=10, r=10, t=36, b=10))
            hm.update_xaxes(showline=False, ticks="", tickangle=-30)
            hm.update_yaxes(showline=False, ticks="", autorange="reversed")
            show(hm, key="ov_matrix")
        else:
            st.caption("Pick two classes or more to see how much they overlap.")
    note("The default choice (RS, DSCT|GDOR|SXPHE, ECL) is on purpose: these are the classes our model confuses "
         "the most (RS ↔ DSCT|GDOR|SXPHE and RS → ECL). Change the feature and watch the overlap: a feature that "
         "fails for one pair can work for another, which is why the model combines all 16.")

    if len(pick) >= 2:
        section("Which feature separates these classes best?",
                "For the classes chosen above: average overlap between every pair, for each of the 16 features. "
                "Shorter bar = the feature tells these classes apart better.")
        scores = {}
        for f in MODEL_FEATURES:
            _, d = class_densities(VIEW, f, pick, FEATURES[f]["log"], bins=100)
            pairs = [overlap(d[a], d[b]) for i, a in enumerate(pick) for b in pick[i + 1:]]
            scores[f] = float(np.mean(pairs))
        s = pd.Series(scores).sort_values()
        fig = go.Figure(go.Bar(x=s.to_numpy(), y=[FEATURES[f]["label"] for f in s.index], orientation="h",
                               marker=dict(color=[rgba(GOLD, 0.35 + 0.6 * (1 - v)) for v in s.to_numpy()]),
                               text=[f"{v:.0%}" for v in s.to_numpy()], textposition="outside",
                               textfont=dict(family="IBM Plex Mono", size=11, color=MUTED),
                               hovertemplate="%{y}: %{x:.0%} overlap<extra></extra>"))
        fig.update_layout(height=520, bargap=0.3)
        fig.update_xaxes(title="average overlap between the chosen classes", range=[0, 1.1], tickformat=".0%")
        fig.update_yaxes(autorange="reversed", showline=False, ticks="")
        show(fig, key="ov_rank")


def page_explorer():
    header("Free exploration", "Explorer",
           "Pick any two columns and see how the classes spread. Click a class in the legend to hide it, "
           "double-click to keep only that class, drag to zoom.")
    cols = [c for c in FEATURES if c in VIEW.columns]
    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox("Horizontal axis", cols, index=cols.index("bp_rp"), format_func=lambda c: FEATURES[c]["label"])
    y = c2.selectbox("Vertical axis", cols, index=cols.index("range_mag_g_fov"),
                     format_func=lambda c: FEATURES[c]["label"])
    colour = c3.selectbox("Colour points by", ["cls"] + cols, format_func=lambda c: "Class" if c == "cls" else FEATURES[c]["label"])
    side = c4.selectbox("Side plots", ["None", "Histogram", "Box"])
    t1, t2, t3 = st.columns([1, 1, 2])
    logx = t1.toggle("Log horizontal", value=FEATURES[x]["log"], key=f"ex_lx_{x}")
    logy = t2.toggle("Log vertical", value=FEATURES[y]["log"], key=f"ex_ly_{y}")
    npts = t3.slider("Points drawn", 5000, 120000, 30000, 5000, key="ex_n")

    df = thin(VIEW.dropna(subset=[x, y]), npts)
    if logx:
        df = df[df[x] > 0]
    if logy:
        df = df[df[y] > 0]
    margin = None if side == "None" else side.lower()
    common = dict(x=x, y=y, log_x=logx, log_y=logy, render_mode="webgl", opacity=0.6,
                  marginal_x=margin, marginal_y=margin, hover_data={"id": True, "cls": True},
                  labels={c: FEATURES[c]["short"] for c in cols} | {"cls": "class"})
    if colour == "cls":
        fig = px.scatter(df, color="cls", color_discrete_map=CLASS_COLORS,
                         category_orders={"cls": present_classes(df)}, **common)
    else:
        fig = px.scatter(df, color=colour, color_continuous_scale=style.SEQUENTIAL, **common)
    fig.update_traces(marker=dict(size=3.4, line=dict(width=0)), selector=dict(type="scattergl"))
    fig.update_layout(height=700, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None))
    fig.update_xaxes(title=axis_title(x), row=1, col=1, dtick=1 if logx else None)
    fig.update_yaxes(title=axis_title(y), row=1, col=1, dtick=1 if logy else None)
    if not margin:
        fig.update_xaxes(range=value_range(df[x], logx))
        fig.update_yaxes(range=value_range(df[y], logy))
    show(fig)
    with st.expander("What do these columns mean?"):
        for c in (x, y):
            st.markdown(f"**{FEATURES[c]['label']}**: {FEATURES[c]['text']}")


def page_quality():
    header("Can we trust the labels?", "Data quality",
           "The classes come from Gaia's own classifier, with a confidence score, and some measurements are "
           "missing. This page shows both, and how the 16 features repeat each other.")
    scores, classes = SUM["scores"], SUM["classes"]

    if scores is not None:
        section("The confidence threshold",
                "Move the slider: how many stars of each class keep a label at least this confident "
                "(full dataset, not only the sample). Training uses 0.5.")
        t = st.slider("Minimum best_class_score", 0.0, 0.99, 0.5, 0.01, key="q_t")
        cut = int(round(t * 100))
        total = scores.groupby("class_name")["n_stars"].sum()
        kept = scores[scores["score_bin"] >= cut].groupby("class_name")["n_stars"].sum().reindex(total.index).fillna(0)
        share = (kept / total).sort_values(ascending=False)
        html('<div class="kpis">'
             f'<div class="kpi"><div class="v">{fmt_count(kept.sum())}</div><div class="l">stars kept</div></div>'
             f'<div class="kpi"><div class="v">{kept.sum() / total.sum():.0%}</div><div class="l">of the dataset</div></div>'
             f'<div class="kpi"><div class="v">{share.index[-1]}</div><div class="l">class losing the most ({1 - share.iloc[-1]:.0%})</div></div>'
             '</div>')
        fig = go.Figure()
        fig.add_trace(go.Bar(y=share.index, x=share.to_numpy(), orientation="h", name="kept",
                             marker=dict(color=[CLASS_COLORS[c] for c in share.index]),
                             customdata=np.stack([kept[share.index], total[share.index]], axis=-1),
                             text=[f"{v:.0%}" for v in share.to_numpy()], textposition="inside",
                             insidetextanchor="start", textfont=dict(family="IBM Plex Mono", size=11, color="#0a0e17"),
                             hovertemplate="%{y}: %{customdata[0]:,.0f} of %{customdata[1]:,.0f} stars kept<extra></extra>"))
        fig.add_trace(go.Bar(y=share.index, x=(1 - share).to_numpy(), orientation="h", name="removed",
                             marker=dict(color="rgba(235,231,223,0.06)"), hoverinfo="skip"))
        fig.update_layout(barmode="stack", height=440, showlegend=False, bargap=0.3)
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title="share of the class kept")
        fig.update_yaxes(autorange="reversed", showline=False, ticks="", ticksuffix="  ")
        show(fig)

        section("How sure is Gaia, class by class?",
                "Distribution of best_class_score in each class (full dataset). The gold line is the threshold above.")
        order = share.index.tolist()
        fig = go.Figure()
        xs = (np.arange(100) + 0.5) / 100
        n = len(order)
        for i, c in enumerate(order):
            h = (scores[scores["class_name"] == c].set_index("score_bin")["n_stars"]
                 .reindex(range(100), fill_value=0).to_numpy().astype(float))
            counts = h.copy()
            h = h / h.max() if h.max() > 0 else h
            base = n - 1 - i
            fig.add_trace(go.Scatter(x=xs, y=np.full(100, base), mode="lines", line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=xs, y=base + 1.5 * h, mode="lines", fill="tonexty", showlegend=False,
                                     line=dict(color=CLASS_COLORS[c], width=1.3), fillcolor=rgba(CLASS_COLORS[c], 0.3),
                                     customdata=counts, name=c,
                                     hovertemplate=c + " · score %{x:.2f}: %{customdata:,.0f} stars<extra></extra>"))
        fig.add_vline(x=t, line=dict(color=GOLD, width=1.4, dash="dash"))
        fig.update_layout(height=560)
        fig.update_xaxes(title="best_class_score", range=[0, 1])
        fig.update_yaxes(tickvals=list(range(n)), ticktext=order[::-1], showgrid=False, showline=False, ticks="",
                         range=[-0.2, n + 0.9])
        show(fig)
        note(f"At a threshold of <b>{t:.2f}</b>, {share.index[0]} keeps the largest share of its stars "
             f"({share.iloc[0]:.0%}) and {share.index[-1]} the smallest ({share.iloc[-1]:.0%}). A class whose curve "
             "leans to the right is one Gaia recognises easily; a flat or left-leaning curve means many doubtful "
             "labels. A higher threshold gives a cleaner training set, but removes more of the hard classes.")

    missing = SUM["missing"]
    if missing is not None:
        section("Missing values",
                "Share of empty cells, per class and per feature (full dataset). Features without any empty cell are "
                "left out. The models accept empty cells, so nothing is filled in.")
        m = missing.set_index("class_name")
        m = m.reindex([c for c in CLASS_ORDER if c in m.index])
        keep = [f for f in MODEL_FEATURES if f in m.columns and m[f].max() > 0]
        if keep:
            vals = m[keep]
            fig = go.Figure(go.Heatmap(
                z=vals.to_numpy(), x=[FEATURES[f]["short"] for f in keep], y=vals.index, zmin=0,
                colorscale=[[0, "#151b2b"], [0.35, "#5c2a6b"], [0.7, "#d1495b"], [1, GOLD]],
                text=vals.map(lambda v: "0" if v == 0 else ("<0.1%" if v < 0.1 else f"{v:.1f}%")).to_numpy(),
                texttemplate="%{text}", textfont=dict(family="IBM Plex Mono", size=11), xgap=2, ygap=2,
                colorbar=dict(title=dict(text="% empty", side="right"), thickness=10,
                              tickfont=dict(family="IBM Plex Mono", size=10, color=MUTED)),
                hovertemplate="%{y} · %{x}: %{text} empty<extra></extra>"))
            fig.update_layout(height=480)
            fig.update_xaxes(side="top", showline=False, ticks="", tickfont=dict(color=TEXT))
            fig.update_yaxes(autorange="reversed", showline=False, ticks="", tickfont=dict(color=TEXT))
            show(fig)
            (worst_cls, worst_f), worst_v = vals.stack().idxmax(), vals.stack().max()
            n_big = int((vals > 1).to_numpy().sum())
            note(f"The biggest gap: <b>{FEATURES[worst_f]['label']}</b> is empty for <b>{worst_v:.1f}%</b> of the "
                 f"{worst_cls} stars. {n_big} of the {vals.size} cells shown are above 1%. The BP / RP amplitudes go "
                 "missing together (no usable blue / red light curve), and parallax and RUWE go missing together "
                 "(no astrometric solution).")
        else:
            st.caption("No empty cell in the 16 features.")

    section("Which features repeat each other?",
            "Spearman correlation between the 16 features, on the filtered sample. Features are grouped by type.")
    corr = VIEW[MODEL_FEATURES].corr(method="spearman")
    n = len(MODEL_FEATURES)
    z = corr.to_numpy().copy()
    z[np.triu_indices(n, k=0)] = np.nan            # keep the lower triangle only: each pair once
    labels = [FEATURES[f]["short"] for f in MODEL_FEATURES]
    fig = go.Figure(go.Heatmap(z=z, x=list(range(n)), y=list(range(n)), texttemplate="%{z:.2f}",
                               textfont=dict(family="IBM Plex Mono", size=10), colorscale=style.DIVERGING,
                               zmin=-1, zmax=1, xgap=2, ygap=2,
                               colorbar=dict(thickness=10, tickfont=dict(family="IBM Plex Mono", size=10, color=MUTED)),
                               customdata=np.array([[f"{labels[i]} · {labels[j]}" for j in range(n)] for i in range(n)]),
                               hovertemplate="%{customdata}: %{z:.2f}<extra></extra>"))
    groups = [FEATURES[f]["group"] for f in MODEL_FEATURES]
    for b in [i for i in range(1, n) if groups[i] != groups[i - 1]]:
        fig.add_shape(type="line", x0=b - 0.5, x1=b - 0.5, y0=b - 0.5, y1=n - 0.5,
                      line=dict(color=rgba(GOLD, 0.85), width=1.6), layer="above")
        fig.add_shape(type="line", x0=-0.5, x1=b - 0.5, y0=b - 0.5, y1=b - 0.5,
                      line=dict(color=rgba(GOLD, 0.85), width=1.6), layer="above")
    fig.update_layout(height=640)
    fig.update_xaxes(tickvals=list(range(n)), ticktext=labels, tickangle=-40, showgrid=False, showline=False,
                     ticks="", range=[-0.5, n - 1.5], tickfont=dict(color=TEXT))
    fig.update_yaxes(tickvals=list(range(n)), ticktext=labels, showgrid=False, showline=False, ticks="",
                     range=[n - 0.5, 0.5], tickfont=dict(color=TEXT))
    show(fig)
    amp = [f for f in MODEL_FEATURES if FEATURES[f]["group"].startswith("Amplitude")]
    inside = corr.loc[amp, amp].to_numpy()[np.tril_indices(len(amp), k=-1)].mean()
    note(f"The gold lines separate the groups. Inside the amplitude group the average correlation is "
         f"<b>{inside:.2f}</b>: these 8 features measure almost the same thing in different ways. That is why, in the "
         "model, only a few of them really matter, while colour, parallax and the light-curve shape bring new "
         "information.")


def page_inspector():
    header("One star at a time", "Star inspector",
           "Pick a star and see whether it is a typical member of its class, feature by feature.")
    present = present_classes(VIEW)
    c1, c2, c3 = st.columns([1.1, 0.7, 1.4], vertical_alignment="bottom")
    cls = c1.selectbox("Class", present, index=present.index("RR") if "RR" in present else 0,
                       format_func=lambda c: f"{c} · {CLASS_INFO[c][0]}")
    new = c2.button("Another random star", key="ins_new")
    typed = c3.text_input("…or paste a source_id from the sample", key="ins_id", placeholder="e.g. 4295806720")

    star = None
    if typed.strip():
        found = STARS[STARS["id"] == typed.strip()]
        if found.empty:
            st.warning("This source_id is not in the dashboard sample.")
        else:
            star = found.iloc[0]
    if star is None:
        if new or st.session_state.get("ins_cls") != cls or st.session_state.get("ins_star") not in set(STARS["id"]):
            pool = VIEW[VIEW["cls"] == cls]
            st.session_state["ins_star"] = pool.sample(1)["id"].iloc[0]
            st.session_state["ins_cls"] = cls
        star = STARS[STARS["id"] == st.session_state["ins_star"]].iloc[0]
    k = star["cls"]

    left, right = st.columns([1, 1.9])
    with left:
        pos = (f"l {star['l']:.2f}°, b {star['b']:.2f}°" if "l" in star and pd.notna(star.get("l"))
               else f"b {star['b']:.2f}°")
        simbad = f"https://simbad.cds.unistra.fr/simbad/sim-id?Ident=Gaia+DR3+{star['id']}"
        items = [("confidence", f"{star['score']:.2f}"), ("G magnitude", fmt_value(star["phot_g_mean_mag"])),
                 ("colour BP−RP", fmt_value(star["bp_rp"])), ("parallax", fmt_value(star["parallax"]) + " mas"),
                 ("abs. magnitude", fmt_value(star["abs_g"])), ("position", pos)]
        grid = "".join(f'<div><div class="k">{a}</div><div class="val">{b}</div></div>' for a, b in items)
        html(f'<div class="starcard"><div class="k">Gaia DR3 source_id</div><div class="id">{star["id"]}</div>'
             f'<span class="chip" style="background:{CLASS_COLORS[k]}">{k}</span>'
             f'<span style="color:#b6bccb;font-size:.88rem">{CLASS_INFO[k][0]}</span>'
             f'<div class="grid">{grid}</div>'
             f'<div style="margin-top:.9rem"><a href="{simbad}" target="_blank">Look it up in SIMBAD ↗</a></div></div>')

        # small colour-magnitude diagram with the star
        base = VIEW.dropna(subset=["bp_rp", "abs_g"])
        if pd.notna(star["abs_g"]) and pd.notna(star["bp_rp"]) and len(base) > 100:
            xr, yr = value_range(base["bp_rp"], False), value_range(base["abs_g"], False)
            h, xe, ye = np.histogram2d(base["bp_rp"], base["abs_g"], bins=[120, 120], range=[xr, yr])
            fig = go.Figure(go.Heatmap(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2,
                                       z=np.where(h.T > 0, np.log10(np.maximum(h.T, 1)), np.nan),
                                       colorscale=style.GHOST, showscale=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[star["bp_rp"]], y=[star["abs_g"]], mode="markers", hoverinfo="skip",
                                     marker=dict(symbol="star", size=17, color=CLASS_COLORS[k],
                                                 line=dict(color="#0a0e17", width=1))))
            fig.update_layout(height=330, showlegend=False, title=dict(text="Colour–magnitude", font=dict(size=13)))
            fig.update_xaxes(title="BP−RP", range=xr)
            fig.update_yaxes(title="M_G", range=yr[::-1])
            show(fig, key="ins_hr")
        else:
            st.caption("No colour–magnitude position for this star: its parallax is not positive (too far away "
                       "or too uncertain to compute a distance).")

    with right:
        same = STARS[STARS["cls"] == k]
        rows = []
        for f in MODEL_FEATURES:
            ref = same[f].dropna()
            v = star[f]
            pct = np.nan if pd.isna(v) or ref.empty else float((ref < v).mean() * 100)
            rows.append((FEATURES[f]["label"], v, pct, ref.median() if not ref.empty else np.nan))
        t = pd.DataFrame(rows, columns=["feature", "value", "pct", "median"])
        fig = go.Figure()
        fig.add_vrect(x0=25, x1=75, fillcolor=rgba(CLASS_COLORS[k], 0.08), line_width=0)
        fig.add_vline(x=50, line=dict(color=rgba(CLASS_COLORS[k], 0.5), width=1, dash="dot"))
        ok = t[t["pct"].notna()]
        fig.add_trace(go.Scatter(
            x=ok["pct"], y=ok["feature"], mode="markers",
            marker=dict(symbol="diamond", size=13, color=GOLD, line=dict(color="#0a0e17", width=1)),
            customdata=np.stack([ok["value"].map(fmt_value), ok["median"].map(fmt_value)], axis=-1),
            hovertemplate="<b>%{y}</b><br>this star %{customdata[0]}<br>class median %{customdata[1]}"
                          "<br>percentile %{x:.0f}<extra></extra>"))
        empty = t[t["pct"].isna()]
        if not empty.empty:
            fig.add_trace(go.Scatter(x=[50] * len(empty), y=empty["feature"], mode="text", text=["no value"] * len(empty),
                                     textfont=dict(family="IBM Plex Mono", size=10, color=MUTED), hoverinfo="skip"))
        fig.update_layout(height=620, showlegend=False,
                          title=dict(text=f"Where this star stands among the {len(same):,} {k} of the sample",
                                     font=dict(size=13)))
        fig.update_xaxes(range=[-3, 103], tickvals=[0, 25, 50, 75, 100], ticksuffix="%",
                         title="percentile within its class (50% = typical, band = middle half of the class)")
        fig.update_yaxes(categoryorder="array", categoryarray=t["feature"][::-1].tolist(), showline=False, ticks="")
        show(fig, key="ins_pct")
        note("A diamond inside the shaded band means the star is ordinary for its class on that feature. "
             "A star with many diamonds at the edges (0% or 100%) is unusual: it may be a rare object, or a "
             "misclassified one. Those are the stars a model will find hard.")


# ======================================================================================================
# App
# ======================================================================================================
if not (DATA_DIR / "stars_sample.parquet").exists():
    header("Setup", "The data files are missing",
           "Run the two preparation scripts once, from this folder, then reload this page.")
    st.code("python step1_make_sample.py\npython step2_download_positions.py", language="bash")
    st.stop()

STARS = load_stars()
SUM = load_summaries()

nav = st.navigation([
    st.Page(page_overview, title="Overview", icon=":material/auto_awesome:", url_path="overview", default=True),
    st.Page(page_features, title="The 16 features", icon=":material/tune:", url_path="features"),
    st.Page(page_sky, title="Sky map", icon=":material/public:", url_path="sky"),
    st.Page(page_hr, title="Colour–magnitude", icon=":material/scatter_plot:", url_path="hr-diagram"),
    st.Page(page_variability, title="Variability", icon=":material/ssid_chart:", url_path="variability"),
    st.Page(page_profiles, title="Class profiles", icon=":material/grid_on:", url_path="profiles"),
    st.Page(page_explorer, title="Explorer", icon=":material/explore:", url_path="explorer"),
    st.Page(page_quality, title="Data quality", icon=":material/rule:", url_path="quality"),
    st.Page(page_inspector, title="Star inspector", icon=":material/search:", url_path="inspector"),
])

with st.sidebar:
    html('<div class="side-label">Filters · apply to every page</div>')
    chosen = st.pills("Classes", CLASS_ORDER, default=CLASS_ORDER, selection_mode="multi", key="f_cls")
    score_range = st.slider("Gaia confidence (best_class_score)", 0.0, 1.0, (0.5, 1.0), 0.05, key="f_score",
                            help="0.5 = the threshold used for the training. Lower it to see the uncertain labels too.")
    g_lo, g_hi = float(np.floor(STARS["phot_g_mean_mag"].min())), float(np.ceil(STARS["phot_g_mean_mag"].max()))
    g_range = st.slider("G magnitude (brightness)", g_lo, g_hi, (g_lo, g_hi), 0.5, key="f_g",
                        help="Small number = bright star. Gaia's limit is about G = 21.")
    VIEW = STARS[STARS["cls"].isin(chosen or [])
                 & STARS["score"].between(*score_range)
                 & STARS["phot_g_mean_mag"].between(*g_range)]
    html(f'<div class="side-count"><b>{len(VIEW):,}</b> of {len(STARS):,} sample stars shown</div>')
    html('<div class="side-count" style="margin-top:1.6rem;line-height:1.6">Data: ESA Gaia DR3 '
         '(vari_classifier_result, vari_summary, gaia_source), via the ARI Heidelberg TAP mirror. '
         'Sample: 10,000 random stars per class.</div>')

if VIEW.empty:
    st.warning("No star matches the filters in the sidebar. Select at least one class or widen the ranges.")
    st.stop()

nav.run()
html('<div class="footer">Gaia DR3 variable-star classification · Master project · exploration dashboard</div>')
