"""
NeuroScan AI - Stroke detection from brain CT (Streamlit interface, version 2)

Pages
-----
Home       - hero with CT viewer illustration, key figures, how it works, features, awareness band, models
Awareness  - stroke types (illustrated), F.A.S.T., risk factors, prevention, myths vs facts
AI Detection - choose model, patient ID, upload CT -> analysis dashboard -> history
Models     - accuracy chart and details for each trained model
About      - project, detailed workflow, training pipeline, tech stack, team

Where to edit the common things
-------------------------------
* Team names ...................... TEAM_MEMBERS                      (section 1)
* Model files / accuracies ........ MODEL_PATHS, MODEL_ACCURACIES     (section 2)
* Model descriptions .............. MODEL_INFO                        (section 2)
* Colours (light + dark) .......... THEMES                            (section 3)
* Page text ....................... the page_*() functions            (section 8)
"""

import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from gradcam import make_gradcam_heatmap, overlay_heatmap
from pdf_report import create_pdf


# ==========================================================
# 1. Page config, paths, project details
# ==========================================================
st.set_page_config(
    page_title="NeuroScan AI - Stroke Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# app.py lives in <project root>/app/ so parent.parent is the project root.
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = APP_DIR / "assets"
WORKFLOW_IMAGE_PATH = ASSETS_DIR / "workflow.png"
REPORT_PATH = BASE_DIR / "stroke_report.pdf"

PROJECT_TITLE = "AI-Based Stroke Detection Using Brain CT Images"

# (name, role) - add every team member here.
TEAM_MEMBERS = [
    ("Prem Kanade", "Project team member"),
    ("Chetan Devkar", "Project team member"),
    ("Yash Rathod", "Project team member"),
    ("Kunal Bhuyal", "Project team member")
]

DISCLAIMER = (
    "For educational and research use only. Not a medical device and not a substitute "
    "for professional diagnosis."
)

FONT = "'Plus Jakarta Sans','Segoe UI',system-ui,-apple-system,sans-serif"


# ==========================================================
# 2. Models
# ==========================================================
MODEL_PATHS = {
    "EfficientNetB0": MODEL_DIR / "stroke_detection_model.keras",
    "CNN": MODEL_DIR / "cnn.keras",
    "ResNet50": MODEL_DIR / "resnet50.keras",
    "DenseNet121": MODEL_DIR / "densenet121.keras",
    "MobileNetV2": MODEL_DIR / "mobilenetv2.keras",
}

# Keep these only if they match your actual evaluation results.
MODEL_ACCURACIES = {
    "EfficientNetB0": 85.41,
    "CNN": 62.07,
    "ResNet50": 80.64,
    "DenseNet121": 81.96,
    "MobileNetV2": 64.19,
}

MODEL_INFO = {
    "EfficientNetB0": {
        "family": "Pretrained backbone",
        "blurb": "Compound-scaled network that balances accuracy and efficiency.",
        "pre": "EfficientNet preprocessing",
        "note": "Best accuracy among the trained models.",
    },
    "ResNet50": {
        "family": "Pretrained backbone",
        "blurb": "Deep residual network whose skip connections keep training stable.",
        "pre": "ResNet preprocessing (mean subtraction)",
        "note": "Strong, widely used baseline for medical imaging.",
    },
    "DenseNet121": {
        "family": "Pretrained backbone",
        "blurb": "Dense connections reuse features across layers for compact models.",
        "pre": "DenseNet preprocessing",
        "note": "Good accuracy with efficient feature reuse.",
    },
    "MobileNetV2": {
        "family": "Pretrained backbone",
        "blurb": "Lightweight network designed for speed on low-power devices.",
        "pre": "MobileNetV2 preprocessing (scales to -1 to 1)",
        "note": "Fastest, but lower accuracy on this dataset.",
    },
    "CNN": {
        "family": "Custom CNN",
        "blurb": "Baseline convolutional network built for this project.",
        "pre": "Pixel values scaled to 0 - 1",
        "note": "Used as a baseline to compare against the other models.",
    },
}

CLASSES = ["Normal", "Stroke"]

# Newer Streamlit replaced use_container_width=True with width="stretch".
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}


@st.cache_resource
def load_my_model(model_path_string):
    """Load a Keras model once and keep it in memory."""
    from tensorflow.keras.models import load_model

    model_file = Path(model_path_string).resolve()
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    name = model_file.name.lower()
    custom_objects = {}
    if name == "stroke_detection_model.keras":
        from tensorflow.keras.applications.efficientnet import preprocess_input
        custom_objects = {"preprocess_input": preprocess_input}
    elif name == "resnet50.keras":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        custom_objects = {"preprocess_input": preprocess_input}
    elif name == "densenet121.keras":
        from tensorflow.keras.applications.densenet import preprocess_input
        custom_objects = {"preprocess_input": preprocess_input}

    return load_model(str(model_file), custom_objects=custom_objects, compile=False)


def preprocess_for(model_name, pil_image):
    """Resize to 224x224 and apply the preprocessing the chosen model expects."""
    arr = np.asarray(pil_image.resize((224, 224)), dtype=np.float32)
    if model_name == "EfficientNetB0":
        from tensorflow.keras.applications.efficientnet import preprocess_input
        arr = preprocess_input(arr)
    elif model_name == "ResNet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        arr = preprocess_input(arr)
    elif model_name == "DenseNet121":
        from tensorflow.keras.applications.densenet import preprocess_input
        arr = preprocess_input(arr)
    elif model_name == "MobileNetV2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        arr = preprocess_input(arr)
    else:  # CNN
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def confidence_level(conf):
    if conf >= 90:
        return "Very high"
    if conf >= 75:
        return "High"
    if conf >= 60:
        return "Moderate"
    return "Low"


def interpret(cls, conf):
    """Returns (callout kind, title, text) for the result explanation."""
    if conf < 60:
        return (
            "warn",
            "Low confidence",
            "The model is unsure about this scan. Try another model or a clearer image, "
            "and do not rely on this result.",
        )
    if cls == 1:
        return (
            "danger",
            "What this means",
            "The model found patterns it associates with stroke. In a real situation this "
            "needs urgent review by a doctor. This tool is for learning only.",
        )
    return (
        "ok",
        "What this means",
        "The model did not find stroke-related patterns. A normal AI result never rules "
        "out stroke - if someone has symptoms, seek medical care immediately.",
    )


# ==========================================================
# 3. Themes (light + dark). Edit colours here.
# ==========================================================
THEMES = {
    "light": {
        "bg": "#F3F8FB", "surface": "#FFFFFF", "surface2": "#F6FAFD",
        "text": "#16283A", "muted": "#5D7285", "border": "#DCE7EF",
        "primary": "#2B86C5", "primary2": "#2FB5A8",
        "soft": "rgba(43,134,197,0.09)", "onprimary": "#FFFFFF",
        "grad": "linear-gradient(135deg,#2279B8,#1E9486)",
        "ok": "#2FA37A", "okbg": "rgba(47,163,122,0.12)",
        "danger": "#E0605E", "dangerbg": "rgba(224,96,94,0.12)",
        "warn": "#D9922B", "warnbg": "rgba(227,161,59,0.15)",
        "shadow": "0 8px 24px rgba(30,70,110,0.07)",
        "glow1": "rgba(47,181,168,0.14)", "glow2": "rgba(43,134,197,0.12)",
        "icon": "#E3A13B",
    },
    "dark": {
        "bg": "#0B141D", "surface": "#132231", "surface2": "#182B3D",
        "text": "#E6EEF5", "muted": "#8FA6B8", "border": "#223648",
        "primary": "#4DB6E8", "primary2": "#45D1C0",
        "soft": "rgba(77,182,232,0.13)", "onprimary": "#06202B",
        "grad": "linear-gradient(135deg,#4DB6E8,#45D1C0)",
        "ok": "#4CD3A0", "okbg": "rgba(76,211,160,0.13)",
        "danger": "#FF7B79", "dangerbg": "rgba(255,123,121,0.13)",
        "warn": "#F2B656", "warnbg": "rgba(242,182,86,0.14)",
        "shadow": "0 8px 24px rgba(0,0,0,0.35)",
        "glow1": "rgba(69,209,192,0.09)", "glow2": "rgba(77,182,232,0.11)",
        "icon": "#A9C4DA",
    },
}

SUN_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{c}' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='4'/>"
    "<path d='M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2"
    "M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41'/></svg>"
)
MOON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{c}' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z'/></svg>"
)


# ==========================================================
# 4. CSS (uses the theme variables above)
# ==========================================================
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
body .stApp, body .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons):not(.material-symbols-rounded):not(code):not(pre) { font-family:'Plus Jakarta Sans','Segoe UI',system-ui,-apple-system,sans-serif !important; }
.stApp { background:radial-gradient(900px 480px at 92% -8%,var(--glow1),transparent 60%),radial-gradient(800px 460px at -8% 6%,var(--glow2),transparent 55%),var(--bg); color:var(--text); }
[data-testid="stHeader"] { background:transparent; }
#MainMenu, footer { visibility:hidden; }
.block-container { max-width:1180px; padding-top:1.1rem; padding-bottom:3rem; }
.stApp h1,.stApp h2,.stApp h3,.stApp h4 { color:var(--text); letter-spacing:-0.01em; }
[data-testid="stMarkdownContainer"] { color:var(--text); }

/* ---------- animations ---------- */
@keyframes fadeUp { from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:none} }
@keyframes spin { to{transform:rotate(360deg)} }
@keyframes pulse { 0%{transform:scale(0.8);opacity:0.7} 100%{transform:scale(2.4);opacity:0} }
@keyframes pulseSoft { 0%,100%{transform:scale(1)} 50%{transform:scale(1.15)} }
@keyframes grow { from{width:0} }
@keyframes flow { 0%{transform:translateX(0);opacity:0} 15%{opacity:1} 80%{opacity:1} 100%{transform:translateX(150px);opacity:0} }
@keyframes drip { 0%{transform:translateY(0);opacity:0} 20%{opacity:1} 100%{transform:translateY(42px);opacity:0} }
@keyframes blink { 50%{opacity:0.25} }
@keyframes heat { 0%,100%{transform:scale(0.88);opacity:0.7} 50%{transform:scale(1.12);opacity:1} }
@keyframes dash { to{stroke-dashoffset:-22} }
@keyframes scan2 { 0%{transform:translateY(0)} 50%{transform:translateY(246px)} 100%{transform:translateY(0)} }
@keyframes bounce { 0%,80%,100%{transform:scale(0.5);opacity:0.4} 40%{transform:scale(1);opacity:1} }
@keyframes shimmer { 0%{background-position:-200% 0} 100%{background-position:200% 0} }
.fade { animation:fadeUp .65s cubic-bezier(.2,.7,.2,1) both; }
.d1{animation-delay:.05s}.d2{animation-delay:.12s}.d3{animation-delay:.19s}.d4{animation-delay:.26s}.d5{animation-delay:.33s}.d6{animation-delay:.40s}
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }

/* ---------- header / navigation ---------- */
.brand { display:flex; align-items:center; gap:14px; }
.brand-logo { width:48px; height:48px; border-radius:14px; background:var(--grad); display:grid; place-items:center; font-size:25px; box-shadow:var(--shadow); flex:none; }
.brand-name { font-weight:800; font-size:1.2rem; line-height:1.1; letter-spacing:-0.02em; color:var(--text); }
.brand-tag { font-size:.74rem; color:var(--muted); margin-top:3px; letter-spacing:.01em; }
.nav-rule { height:1px; background:var(--border); margin:10px 0 28px; }
div[role="radiogroup"] { gap:2px; justify-content:center; flex-wrap:wrap; }
div[role="radiogroup"] label { background:transparent; border:none; border-bottom:2px solid transparent; border-radius:0; padding:10px 16px; cursor:pointer; transition:border-color .2s, color .2s; }
/* Remove the radio dot before each item: hide every div inside the label that is not the text (or does not contain the text). */
div[role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])) { display:none !important; }
div[role="radiogroup"] label p { color:var(--muted); font-size:.92rem; margin:0; font-weight:600; letter-spacing:.005em; }
div[role="radiogroup"] label:hover p { color:var(--text); }
div[role="radiogroup"] label:has(input:checked), div[role="radiogroup"] label[data-selected="true"] { border-bottom-color:var(--primary); }
div[role="radiogroup"] label:has(input:checked) p, div[role="radiogroup"] label[data-selected="true"] p { color:var(--primary); font-weight:800; }
.st-key-theme_btn { display:flex; justify-content:flex-end; }
.st-key-theme_btn button { position:relative; width:44px; height:44px; min-height:44px; padding:0; border-radius:50%; overflow:hidden; background:var(--surface); border:1px solid var(--border); }
.st-key-theme_btn button > div, .st-key-theme_btn button p { display:none !important; }
.st-key-theme_btn button::before { content:""; position:absolute; inset:0; background-repeat:no-repeat; background-position:center; background-size:22px 22px; }
.st-key-theme_btn button:hover { border-color:var(--primary); transform:none; box-shadow:var(--shadow); }
[data-testid="stTooltipContent"] { background:var(--surface2); border:1px solid var(--border); border-radius:8px; }
[data-testid="stTooltipContent"] * { color:var(--text); }
[data-testid="stAppDeployButton"] { display:none; }

/* ---------- buttons ---------- */
.stButton button, .stDownloadButton button { border-radius:12px; border:1px solid var(--border); background:var(--surface); color:var(--text); font-weight:700; padding:.55rem 1.3rem; transition:all .2s; }
.stButton button p, .stDownloadButton button p { color:inherit; }
.stButton button:hover, .stDownloadButton button:hover { border-color:var(--primary); color:var(--primary); box-shadow:var(--shadow); }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"], .stDownloadButton button[kind="primary"], .stDownloadButton button[data-testid="stBaseButton-primary"] { background:var(--grad); color:var(--onprimary); border:none; }
.stButton button [data-testid="stMarkdownContainer"], .stDownloadButton button [data-testid="stMarkdownContainer"] { color:inherit; }
.stButton button[kind="primary"] [data-testid="stMarkdownContainer"], .stButton button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"], .stDownloadButton button[kind="primary"] [data-testid="stMarkdownContainer"], .stDownloadButton button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"], .stButton button[data-testid="stBaseButton-primary"] p, .stDownloadButton button[data-testid="stBaseButton-primary"] p { color:var(--onprimary) !important; }
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover, .stDownloadButton button[kind="primary"]:hover, .stDownloadButton button[data-testid="stBaseButton-primary"]:hover { color:var(--onprimary); filter:brightness(1.07); }

/* ---------- inputs (new Streamlit markup + legacy baseweb) ---------- */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color:var(--text) !important; font-weight:600; }
[data-testid="stTextInputRootElement"], [data-testid="stSelectbox"] [role="group"], .stTextInput [data-baseweb="input"], [data-baseweb="select"] > div { background:var(--surface) !important; border:1px solid var(--border) !important; border-radius:12px !important; box-shadow:none; }
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stSelectbox"] [role="group"]:focus-within { border-color:var(--primary) !important; box-shadow:0 0 0 3px var(--soft) !important; }
[data-testid="stTextInputField"], [data-testid="stSelectbox"] input, .stTextInput input, [data-baseweb="select"] * { color:var(--text) !important; -webkit-text-fill-color:var(--text) !important; background:transparent !important; caret-color:var(--primary); }
[data-testid="stTextInputField"]::placeholder, .stTextInput input::placeholder, [data-testid="stSelectbox"] input::placeholder { color:var(--muted) !important; -webkit-text-fill-color:var(--muted) !important; opacity:.85; }
input:-webkit-autofill, input:-webkit-autofill:focus { -webkit-box-shadow:0 0 0 1000px var(--surface) inset !important; -webkit-text-fill-color:var(--text) !important; }
[data-testid="stSelectbox"] svg, [data-baseweb="select"] svg { color:var(--muted); fill:var(--muted); }
[data-testid="stSelectboxVirtualDropdown"], [data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"] { background:var(--surface) !important; border-radius:12px; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"], [data-testid="stSelectboxVirtualDropdown"] [role="option"] *, [data-baseweb="popover"] li { color:var(--text) !important; background:transparent; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover, [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"], [data-baseweb="popover"] li:hover { background:var(--soft) !important; }
[data-testid="stFileChip"] { background:var(--surface2) !important; border:1px solid var(--border); border-radius:10px; }
[data-testid="stFileChip"], [data-testid="stFileChip"] * { color:var(--text) !important; }
[data-testid="stFileChip"] svg { fill:var(--muted); }
[data-testid="stFileChipDeleteBtn"] button { background:transparent !important; }
[data-testid="stFileChipDeleteBtn"] button, [data-testid="stFileChipDeleteBtn"] button * { color:var(--muted) !important; }
.st-key-report_panel, [data-testid="stVerticalBlockBorderWrapper"] { background:var(--surface); border:1px solid var(--border) !important; border-radius:16px; box-shadow:var(--shadow); padding:24px 26px 20px; margin:14px 0 8px; }
.rp-title { font-size:1.35rem; font-weight:800; letter-spacing:-0.02em; color:var(--text); }
.rp-sub { color:var(--muted); font-size:.9rem; line-height:1.6; max-width:780px; margin:6px 0 16px; }
.rp-id-label { font-size:.875rem; font-weight:600; margin-bottom:6px; color:var(--text); }
.rp-id { height:40px; display:flex; align-items:center; padding:0 14px; border-radius:12px; background:var(--soft); border:1px solid var(--border); font-weight:800; color:var(--primary); }
.rp-hint { font-size:.76rem; color:var(--muted); margin-top:6px; }
[data-testid="stFileUploader"] * { color:var(--text); }
[data-testid="stFileUploaderDropzone"] { background:var(--surface); border:2px dashed var(--primary); border-radius:16px; padding:22px; transition:all .25s; }
[data-testid="stFileUploaderDropzone"]:hover { background:var(--soft); }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color:var(--muted); }
[data-testid="stFileUploaderDropzone"] button { background:var(--grad); border:none; }
[data-testid="stFileUploaderDropzone"] button * { color:var(--onprimary); }
[data-testid="stExpander"] { background:var(--surface); border:1px solid var(--border); border-radius:14px; }
[data-testid="stExpander"] * { color:var(--text); }
[data-testid="stProgress"] [role="progressbar"] > div { background:var(--grad); }
[data-testid="stImage"] img { border-radius:14px; border:1px solid var(--border); }
[data-testid="stImageCaption"] { color:var(--muted); }
[data-testid="stSpinner"] * { color:var(--muted); }

/* ---------- typography blocks ---------- */
.eyebrow { font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; color:var(--primary); font-weight:800; margin-bottom:10px; }
.eyebrow::before { content:""; display:inline-block; width:22px; height:2px; background:var(--primary); margin-right:10px; vertical-align:middle; }
.page-title { font-size:2.3rem; font-weight:800; letter-spacing:-0.03em; line-height:1.15; color:var(--text); }
.page-sub { color:var(--muted); font-size:1.02rem; line-height:1.7; max-width:720px; margin:10px 0 26px; }
.sec-title { font-size:1.55rem; font-weight:800; letter-spacing:-0.02em; margin:52px 0 4px; color:var(--text); }
.sec-sub { color:var(--muted); margin-bottom:20px; line-height:1.6; max-width:680px; }
.hero-title { font-size:3.05rem; line-height:1.08; font-weight:800; margin:6px 0 16px; letter-spacing:-0.035em; color:var(--text); }
.grad { background:var(--grad); -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent; }
.hero-sub { font-size:1.06rem; color:var(--muted); line-height:1.75; max-width:520px; margin-bottom:14px; }
.hero-art svg { width:100%; max-width:440px; display:block; margin:0 auto; filter:drop-shadow(0 24px 40px rgba(0,0,0,0.22)); }

/* ---------- cards & grids ---------- */
.grid { display:grid; gap:16px; }
.g2 { grid-template-columns:repeat(2,1fr); } .g3 { grid-template-columns:repeat(3,1fr); } .g4 { grid-template-columns:repeat(4,1fr); } .g5 { grid-template-columns:repeat(5,1fr); }
.card { background:var(--surface); border:1px solid var(--border); border-radius:16px; padding:22px; box-shadow:var(--shadow); transition:border-color .25s; }
.card:hover { border-color:var(--primary); }
.card-n { font-size:.78rem; font-weight:800; letter-spacing:.12em; color:var(--primary); }
.card-t { font-weight:800; font-size:1.02rem; margin:8px 0 6px; color:var(--text); }
.card-p { color:var(--muted); font-size:.9rem; line-height:1.65; }
.strip { display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--border); border-bottom:1px solid var(--border); margin-top:44px; }
.strip-i { padding:22px 24px; border-right:1px solid var(--border); }
.strip-i:last-child { border-right:none; }
.strip-i b { display:block; font-size:1.8rem; font-weight:800; letter-spacing:-0.02em; color:var(--text); }
.strip-i span { color:var(--muted); font-size:.84rem; }
.tl { margin-top:4px; }
.tl-i { position:relative; padding:0 0 26px 58px; }
.tl-i:not(:last-child)::before { content:""; position:absolute; left:17px; top:40px; bottom:4px; width:2px; background:var(--border); }
.tl-n { position:absolute; left:0; top:0; width:36px; height:36px; border-radius:50%; background:var(--surface); border:2px solid var(--primary); color:var(--primary); display:grid; place-items:center; font-weight:800; font-size:.9rem; }
.tl-t { font-weight:800; font-size:1.05rem; color:var(--text); margin-bottom:4px; }
.tl-p { color:var(--muted); font-size:.92rem; line-height:1.7; }
.tl-tech { display:inline-block; margin-top:8px; padding:4px 10px; border-radius:8px; background:var(--soft); color:var(--primary); font-size:.76rem; font-weight:700; }
.feat { border-top:1px solid var(--border); padding:20px 4px; display:flex; gap:20px; }
.feat-n { color:var(--primary); font-weight:800; font-size:.85rem; letter-spacing:.1em; width:30px; flex:none; padding-top:3px; }
.feat-t { font-weight:800; color:var(--text); margin-bottom:4px; }
.feat-p { color:var(--muted); font-size:.9rem; line-height:1.65; }
.band { background:var(--grad); border-radius:22px; padding:38px 40px; display:grid; grid-template-columns:1.1fr 1fr; gap:30px; align-items:center; margin-top:56px; color:var(--onprimary); box-shadow:var(--shadow); }
.band-e { font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; font-weight:800; opacity:.85; }
.band-t { font-size:1.9rem; font-weight:800; letter-spacing:-0.02em; line-height:1.2; margin:8px 0; color:var(--onprimary); }
.band-p { opacity:.9; line-height:1.65; font-size:.95rem; color:var(--onprimary); }
.band-r { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.band-tile { background:rgba(255,255,255,0.2); border-radius:14px; padding:16px 8px; text-align:center; }
.band-tile b { display:block; font-size:2.1rem; font-weight:800; line-height:1; color:var(--onprimary); }
.band-tile span { font-size:.72rem; font-weight:700; color:var(--onprimary); }
.fast-l { font-size:2.8rem; font-weight:800; line-height:1; background:var(--grad); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.tag { display:inline-block; padding:4px 11px; margin:3px 4px 0 0; border-radius:999px; background:var(--soft); color:var(--primary); font-size:.78rem; font-weight:700; }
.tag.red { background:var(--dangerbg); color:var(--danger); }
.list { margin:8px 0 0; padding:0; list-style:none; }
.list li { padding:7px 0 7px 22px; position:relative; color:var(--muted); font-size:.92rem; line-height:1.5; border-bottom:1px dashed var(--border); }
.list li:last-child { border-bottom:none; }
.list li::before { content:""; position:absolute; left:3px; top:15px; width:7px; height:7px; border-radius:50%; background:var(--primary); }
.list.red li::before { background:var(--danger); }
.myth { font-weight:800; color:var(--danger); font-size:.74rem; letter-spacing:.12em; }
.fact { font-weight:800; color:var(--ok); font-size:.74rem; letter-spacing:.12em; margin-top:10px; }

/* ---------- callouts ---------- */
.callout { padding:15px 18px; border-radius:12px; border:1px solid var(--border); border-left:4px solid var(--primary); background:var(--soft); margin:14px 0; }
.callout.ok { background:var(--okbg); border-left-color:var(--ok); } .callout.danger { background:var(--dangerbg); border-left-color:var(--danger); } .callout.warn { background:var(--warnbg); border-left-color:var(--warn); }
.callout-t { font-weight:800; margin-bottom:2px; color:var(--text); }
.callout-p { color:var(--muted); font-size:.9rem; line-height:1.6; }

/* ---------- detection ---------- */
.step-label { display:flex; align-items:center; gap:10px; font-weight:800; font-size:1.02rem; margin:6px 0 10px; color:var(--text); }
.step-n { width:28px; height:28px; border-radius:50%; background:var(--grad); color:var(--onprimary); display:grid; place-items:center; font-weight:800; font-size:.82rem; flex:none; }
.model-card { background:var(--surface); border:1px solid var(--border); border-left:5px solid var(--primary); border-radius:14px; padding:16px 18px; margin-top:12px; }
.mc-top { display:flex; justify-content:space-between; align-items:center; }
.mc-name { font-weight:800; font-size:1.05rem; color:var(--text); }
.mc-acc { font-weight:800; color:var(--primary); font-size:1.2rem; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
.chip { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:6px 12px; font-size:.8rem; color:var(--muted); }
.chip b { color:var(--text); }
.dash-head { display:flex; justify-content:space-between; align-items:flex-end; gap:20px; margin:34px 0 14px; flex-wrap:wrap; }
.dash-title { font-size:1.7rem; font-weight:800; letter-spacing:-0.02em; color:var(--text); }
.kpi { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px 18px 16px 22px; position:relative; overflow:hidden; box-shadow:var(--shadow); }
.kpi::before { content:""; position:absolute; left:0; top:0; bottom:0; width:5px; background:var(--primary); }
.kpi.ok::before { background:var(--ok); } .kpi.danger::before { background:var(--danger); }
.kpi-l { font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); font-weight:800; }
.kpi-v { font-size:1.75rem; font-weight:800; margin-top:6px; letter-spacing:-0.02em; color:var(--text); }
.kpi.ok .kpi-v { color:var(--ok); } .kpi.danger .kpi-v { color:var(--danger); }
.kpi-s { font-size:.8rem; color:var(--muted); margin-top:2px; }
.panel { background:var(--surface); border:1px solid var(--border); border-radius:16px; padding:20px 22px; box-shadow:var(--shadow); }
.panel-t { font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:800; margin-bottom:10px; }
.result { display:flex; align-items:center; gap:18px; padding:22px 24px; border-radius:16px; border:1px solid var(--border); box-shadow:var(--shadow); margin-bottom:14px; }
.result.normal { background:linear-gradient(135deg,var(--okbg),var(--surface)); border-left:7px solid var(--ok); }
.result.stroke { background:linear-gradient(135deg,var(--dangerbg),var(--surface)); border-left:7px solid var(--danger); }
.result-body { flex:1; }
.result-label { font-size:.7rem; letter-spacing:.14em; color:var(--muted); font-weight:800; }
.result-title { font-size:1.5rem; font-weight:800; color:var(--text); }
.result-sub { color:var(--muted); font-size:.88rem; }
.conf-num { font-size:2.1rem; font-weight:800; text-align:right; color:var(--text); }
.conf-lab { font-size:.76rem; color:var(--muted); text-align:right; }
.prob { margin:12px 0; }
.prob-top { display:flex; justify-content:space-between; font-size:.9rem; margin-bottom:6px; color:var(--text); }
.track { height:11px; border-radius:99px; background:var(--soft); overflow:hidden; }
.fill { height:100%; border-radius:99px; animation:grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.fill.ok { background:var(--ok); } .fill.danger { background:var(--danger); } .fill.primary { background:var(--grad); }
.empty { text-align:center; padding:40px 20px 34px; }
.loader { width:56px; height:56px; margin:0 auto 18px; border-radius:50%; border:4px solid var(--soft); border-top-color:var(--primary); border-right-color:var(--primary2); animation:spin 1s linear infinite; }
.dots { display:inline-block; margin-left:6px; }
.dots i { display:inline-block; width:5px; height:5px; border-radius:50%; background:var(--primary); margin-left:4px; animation:bounce 1.2s infinite; }
.dots i:nth-child(2) { animation-delay:.18s; } .dots i:nth-child(3) { animation-delay:.36s; }
.skel { height:8px; border-radius:6px; margin:10px auto 0; max-width:260px; background:linear-gradient(90deg,var(--soft) 25%,var(--border) 50%,var(--soft) 75%); background-size:200% 100%; animation:shimmer 1.6s linear infinite; }
.hist { width:100%; border-collapse:collapse; background:var(--surface); border-radius:14px; overflow:hidden; border:1px solid var(--border); }
.hist th { text-align:left; padding:12px 16px; font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); background:var(--surface2); }
.hist td { padding:12px 16px; border-top:1px solid var(--border); font-size:.9rem; color:var(--text); font-variant-numeric:tabular-nums; }
.hist td.no { color:var(--muted); font-weight:700; width:48px; }
.pill-ok { color:var(--ok); font-weight:800; } .pill-bad { color:var(--danger); font-weight:800; }
.footer { text-align:center; color:var(--muted); margin-top:64px; padding-top:24px; border-top:1px solid var(--border); font-size:.85rem; line-height:1.8; }
.footer b { color:var(--text); }

/* ---------- svg illustration classes ---------- */
.sv-frame { fill:#0A0E13; stroke:var(--border); stroke-width:2; }
.sv-hud { fill:#7D8794; font-size:11px; letter-spacing:.08em; font-weight:600; }
.sv-sulcus { fill:none; stroke:#596068; stroke-width:2.2; stroke-linecap:round; opacity:.8; }
.sv-heat { transform-box:fill-box; transform-origin:center; animation:heat 2.4s ease-in-out infinite; }
.sv-box { fill:none; stroke:#FF5A4D; stroke-width:2; stroke-dasharray:6 5; animation:dash 1.2s linear infinite; }
.sv-scan2 { animation:scan2 4.5s ease-in-out infinite; }
.sv-dot { fill:#FF5A4D; animation:blink 1.4s ease-in-out infinite; }
.vs-wall { fill:none; stroke:var(--primary); stroke-width:5; stroke-linecap:round; opacity:.75; }
.vs-cell { fill:var(--danger); opacity:0; animation:flow 3.4s linear infinite; }
.vs-clot { fill:var(--warn); stroke:var(--danger); stroke-width:2; }
.vs-clot-line { fill:none; stroke:var(--danger); stroke-width:2; stroke-linecap:round; opacity:.6; }
.vs-ghost circle { fill:var(--danger); opacity:.18; }
.vs-leak { fill:var(--danger); opacity:.35; transform-box:fill-box; transform-origin:center; animation:pulseSoft 3s ease-in-out infinite; }
.vs-drop { fill:var(--danger); opacity:0; animation:drip 2.2s ease-in infinite; }
.vessel-art { background:var(--surface2); border-radius:14px; padding:8px; border:1px solid var(--border); }
.vessel-art svg { width:100%; height:auto; display:block; }

@media (max-width:900px) {
  .g3,.g4,.g5,.strip { grid-template-columns:repeat(2,1fr); }
  .band { grid-template-columns:1fr; padding:28px; }
  .hero-title { font-size:2.3rem; } .page-title { font-size:1.8rem; }
}
@media (max-width:560px) {
  .g2,.g3,.g4,.g5,.strip { grid-template-columns:1fr; }
  .result { flex-wrap:wrap; }
}
</style>
"""


def ui(markup):
    """Render HTML. Blank lines and indentation are stripped so Markdown never breaks the HTML block."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_theme(dark):
    t = THEMES["dark" if dark else "light"]
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    svg = (MOON_SVG if dark else SUN_SVG).format(c=t["icon"])
    uri = "data:image/svg+xml;utf8," + quote(svg, safe="/:=,")
    ui(f"<style>{root}</style>")
    ui(BASE_CSS)
    ui(f'<style>.st-key-theme_btn button::before{{background-image:url("{uri}");}}</style>')


# ==========================================================
# 5. SVG illustrations
# ==========================================================
# CT-viewer illustration: grayscale axial slice with an AI heat overlay on a possible stroke region.
HERO_SVG = """
<div class="hero-art">
<svg viewBox="0 0 440 440" role="img" aria-label="Brain CT slice where the AI highlights a possible stroke region">
<defs>
<radialGradient id="brainG" cx="50%" cy="46%" r="62%">
<stop offset="0" stop-color="#9AA0A8"/><stop offset="0.7" stop-color="#7D838B"/><stop offset="1" stop-color="#666C74"/>
</radialGradient>
<radialGradient id="heatG" cx="50%" cy="50%" r="50%">
<stop offset="0" stop-color="#FF2D1F" stop-opacity="0.95"/>
<stop offset="0.35" stop-color="#FF7A1A" stop-opacity="0.75"/>
<stop offset="0.65" stop-color="#FFD21F" stop-opacity="0.4"/>
<stop offset="1" stop-color="#FFD21F" stop-opacity="0"/>
</radialGradient>
<linearGradient id="scanG2" x1="0" x2="0" y1="0" y2="1">
<stop offset="0" stop-color="#34E0C6" stop-opacity="0"/>
<stop offset="1" stop-color="#34E0C6" stop-opacity="0.55"/>
</linearGradient>
<linearGradient id="legendG" x1="0" x2="1" y1="0" y2="0">
<stop offset="0" stop-color="#FFD21F"/><stop offset="0.5" stop-color="#FF7A1A"/><stop offset="1" stop-color="#FF2D1F"/>
</linearGradient>
<clipPath id="brainClip"><ellipse cx="220" cy="228" rx="112" ry="140"/></clipPath>
<filter id="soft"><feGaussianBlur stdDeviation="3"/></filter>
</defs>
<rect class="sv-frame" x="6" y="6" width="428" height="428" rx="26"/>
<text class="sv-hud" x="28" y="36">AXIAL  CT HEAD</text>
<text class="sv-hud" x="412" y="36" text-anchor="end">NeuroScan AI</text>
<text class="sv-hud" x="24" y="232" font-size="14">R</text>
<text class="sv-hud" x="416" y="232" font-size="14" text-anchor="end">L</text>
<ellipse cx="220" cy="228" rx="134" ry="162" fill="none" stroke="#3D444C" stroke-width="3"/>
<ellipse cx="220" cy="228" rx="123" ry="151" fill="#0A0E13" stroke="#E6EAF0" stroke-width="9"/>
<ellipse cx="220" cy="228" rx="112" ry="140" fill="url(#brainG)"/>
<g clip-path="url(#brainClip)">
<path class="sv-sulcus" d="M112 170 C124 176,120 190,132 196 C140 200,136 212,126 218"/>
<path class="sv-sulcus" d="M114 250 C126 254,124 268,136 274 C142 280,134 292,126 296"/>
<path class="sv-sulcus" d="M130 118 C138 128,150 126,156 136"/>
<path class="sv-sulcus" d="M328 170 C316 176,320 190,308 196 C300 200,304 212,314 218"/>
<path class="sv-sulcus" d="M326 250 C314 254,316 268,304 274 C298 280,306 292,314 296"/>
<path class="sv-sulcus" d="M310 118 C302 128,290 126,284 136"/>
<path class="sv-sulcus" d="M180 96 C188 106,200 102,206 112"/>
<path class="sv-sulcus" d="M236 96 C244 106,256 102,262 112"/>
<path class="sv-sulcus" d="M170 350 C180 342,194 348,202 340"/>
<path class="sv-sulcus" d="M240 340 C250 348,264 342,272 350"/>
<path d="M220 90 C217 150,223 300,220 366" stroke="#A9AFB7" stroke-width="1.5" fill="none" opacity="0.55"/>
<path d="M212 190 C196 186,186 206,194 228 C198 240,208 236,210 222 C212 212,214 200,212 190 Z" fill="#22272D" opacity="0.9"/>
<path d="M228 190 C244 186,254 206,246 228 C242 240,232 236,230 222 C228 212,226 200,228 190 Z" fill="#22272D" opacity="0.9"/>
<path d="M270 196 C284 184,306 190,312 208 C318 226,306 246,286 248 C268 248,258 228,270 196 Z" fill="#3A4047" opacity="0.8" filter="url(#soft)"/>
<circle class="sv-heat" cx="290" cy="220" r="46" fill="url(#heatG)"/>
<circle class="sv-heat" cx="278" cy="232" r="22" fill="url(#heatG)" style="animation-delay:.7s"/>
<rect class="sv-scan2" x="100" y="88" width="240" height="36" fill="url(#scanG2)"/>
</g>
<rect class="sv-box" x="250" y="180" width="80" height="80" rx="6"/>
<path d="M250 196 V180 H266 M314 180 H330 V196 M330 244 V260 H314 M266 260 H250 V244" stroke="#FF5A4D" stroke-width="3" fill="none" stroke-linecap="round"/>
<path d="M318 134 L310 180" stroke="#FF5A4D" stroke-width="1.5" fill="none"/>
<rect x="290" y="92" width="132" height="42" rx="9" fill="#1B1114" stroke="#FF5A4D" stroke-width="1.5"/>
<circle class="sv-dot" cx="304" cy="108" r="3.5"/>
<text x="314" y="112" fill="#FFD9D4" font-size="12" font-weight="700">Stroke region</text>
<text x="302" y="126" fill="#C9A29D" font-size="9.5" font-weight="600">Grad-CAM overlay</text>
<text class="sv-hud" x="28" y="396" font-size="9.5">ATTENTION</text>
<rect x="28" y="404" width="96" height="6" rx="3" fill="url(#legendG)"/>
<text class="sv-hud" x="28" y="424" font-size="9">low</text>
<text class="sv-hud" x="124" y="424" font-size="9" text-anchor="end">high</text>
<text class="sv-hud" x="412" y="410" text-anchor="end" font-size="9.5">W 80   L 40</text>
</svg>
</div>
"""

ISCHEMIC_SVG = """
<div class="vessel-art">
<svg viewBox="0 0 320 140" role="img" aria-label="Blood vessel blocked by a clot">
<path class="vs-wall" d="M8 38 H312"/>
<path class="vs-wall" d="M8 102 H312"/>
<circle class="vs-cell" cx="22" cy="70" r="9"/>
<circle class="vs-cell" cx="22" cy="56" r="9" style="animation-delay:.85s"/>
<circle class="vs-cell" cx="22" cy="82" r="9" style="animation-delay:1.7s"/>
<circle class="vs-cell" cx="22" cy="66" r="9" style="animation-delay:2.55s"/>
<ellipse class="vs-clot" cx="218" cy="70" rx="34" ry="29"/>
<path class="vs-clot-line" d="M200 62 q10 8 8 18 M226 54 q-6 12 4 24"/>
<g class="vs-ghost"><circle cx="272" cy="62" r="8"/><circle cx="298" cy="80" r="8"/></g>
</svg>
</div>
"""

HEMORRHAGIC_SVG = """
<div class="vessel-art">
<svg viewBox="0 0 320 140" role="img" aria-label="Blood vessel that has ruptured">
<path class="vs-wall" d="M8 38 H148"/>
<path class="vs-wall" d="M202 38 H312"/>
<path class="vs-wall" d="M8 102 H312"/>
<circle class="vs-cell" cx="22" cy="70" r="9"/>
<circle class="vs-cell" cx="22" cy="56" r="9" style="animation-delay:.85s"/>
<circle class="vs-cell" cx="22" cy="82" r="9" style="animation-delay:1.7s"/>
<circle class="vs-cell" cx="22" cy="66" r="9" style="animation-delay:2.55s"/>
<ellipse class="vs-leak" cx="175" cy="22" rx="50" ry="18"/>
<circle class="vs-drop" cx="164" cy="42" r="5"/>
<circle class="vs-drop" cx="178" cy="42" r="5" style="animation-delay:.7s"/>
<circle class="vs-drop" cx="191" cy="42" r="5" style="animation-delay:1.3s"/>
</svg>
</div>
"""


# ==========================================================
# 6. Small HTML helpers
# ==========================================================
def go_to(page):
    st.session_state.page = page


def toggle_theme():
    st.session_state.dark_mode = not st.session_state.get("dark_mode", False)


def page_head(eyebrow, title, sub):
    ui(
        f"""<div class="fade">
        <div class="eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-sub">{sub}</div>
        </div>"""
    )


def section(title, sub=""):
    ui(f'<div class="sec-title">{title}</div><div class="sec-sub">{sub}</div>')


def card(title, text, idx=None, delay=1, extra=""):
    num = f'<div class="card-n">{idx}</div>' if idx else ""
    return (
        f'<div class="card fade d{delay}">{num}'
        f'<div class="card-t">{title}</div><div class="card-p">{text}</div>{extra}</div>'
    )


def grid(items, cols=3):
    ui(f'<div class="grid g{cols}">{"".join(items)}</div>')


def callout(kind, title, text):
    ui(f'<div class="callout {kind}"><div class="callout-t">{title}</div><div class="callout-p">{text}</div></div>')


def prob_bar(label, pct, kind):
    return (
        f'<div class="prob"><div class="prob-top"><span>{label}</span><b>{pct:.2f}%</b></div>'
        f'<div class="track"><div class="fill {kind}" style="width:{pct:.2f}%"></div></div></div>'
    )


def kpi(label, value, sub="", kind=""):
    return f'<div class="kpi {kind}"><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>'


def accuracy_text(name):
    acc = MODEL_ACCURACIES.get(name)
    return f"{acc:.2f}%" if acc is not None else "Not verified"


def model_card(name):
    info = MODEL_INFO[name]
    acc = MODEL_ACCURACIES.get(name)
    bar = (
        f'<div class="track" style="margin-top:12px"><div class="fill primary" style="width:{acc:.2f}%"></div></div>'
        if acc is not None
        else ""
    )
    return f"""<div class="model-card fade">
    <div class="mc-top"><div class="mc-name">{name}</div><div class="mc-acc">{accuracy_text(name)}</div></div>
    <div class="card-p" style="margin-top:6px">{info['blurb']}</div>{bar}
    <div class="chips">
    <div class="chip">Type <b>{info['family']}</b></div>
    <div class="chip">Input <b>224 x 224</b></div>
    <div class="chip">Classes <b>Normal / Stroke</b></div>
    </div>
    <div class="card-p" style="margin-top:10px">Preprocessing: {info['pre']}</div>
    </div>"""


def style_fig(fig, height=320):
    t = THEMES["dark" if st.session_state.get("dark_mode", False) else "light"]
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=t["text"]),
    )
    return fig


def render_footer():
    team = ", ".join(n for n, _ in TEAM_MEMBERS)
    ui(
        f"""<div class="footer">
        <b>NeuroScan AI</b> - {PROJECT_TITLE}<br>
        Developed by {team}<br>
        {DISCLAIMER}<br>© 2026 Final Year Project
        </div>"""
    )


# ==========================================================
# 7. Header (brand + navigation + theme icon)
# ==========================================================
PAGES = ["Home", "Awareness", "Detect", "Models", "About"]
NAV_LABELS = {
    "Home": "Home",
    "Awareness": "Awareness",
    "Detect": "AI Detection",
    "Models": "Models",
    "About": "About",
}


def render_header(dark):
    try:
        c1, c2, c3 = st.columns([1.7, 4.2, 0.6], vertical_alignment="center")
    except TypeError:  # older Streamlit
        c1, c2, c3 = st.columns([1.7, 4.2, 0.6])
    with c1:
        ui(
            """<div class="brand"><div class="brand-logo">🧠</div>
            <div><div class="brand-name">NeuroScan AI</div>
            <div class="brand-tag">Stroke detection from brain CT</div></div></div>"""
        )
    with c2:
        st.radio(
            "Navigation",
            PAGES,
            key="page",
            horizontal=True,
            label_visibility="collapsed",
            format_func=lambda p: NAV_LABELS[p],
        )
    with c3:
        st.button(
            "☾" if dark else "☀",
            key="theme_btn",
            on_click=toggle_theme,
            help="Switch to light theme" if dark else "Switch to dark theme",
        )
    ui('<div class="nav-rule"></div>')


# ==========================================================
# 8. Pages
# ==========================================================
# ---------------------------------------------------------- HOME
def page_home():
    best_name, best_acc = max(MODEL_ACCURACIES.items(), key=lambda kv: kv[1])

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        ui(
            """<div class="fade" style="padding-top:18px">
            <div class="eyebrow">Explainable stroke detection</div>
            <div class="hero-title">Brain CT analysis you can <span class="grad">see and understand.</span></div>
            <div class="hero-sub">Upload a brain CT scan, choose one of five trained deep learning models,
            and get a clear result with confidence scores and a Grad-CAM heatmap that shows
            where the AI looked.</div>
            </div>"""
        )
        b1, b2, _ = st.columns([1.15, 1.25, 0.5])
        b1.button("Start analysis →", type="primary", on_click=go_to, args=("Detect",), key="home_start")
        b2.button("Learn about stroke", on_click=go_to, args=("Awareness",), key="home_learn")
    with right:
        ui(HERO_SVG)

    ui(
        f"""<div class="strip fade d2">
        <div class="strip-i"><b>5</b><span>Trained models</span></div>
        <div class="strip-i"><b>{best_acc:.1f}%</b><span>Best test accuracy, {best_name}</span></div>
        <div class="strip-i"><b>224 x 224</b><span>Model input size</span></div>
        <div class="strip-i"><b>Grad-CAM</b><span>Visual explanation for every result</span></div>
        </div>"""
    )

    # ---- how it works: heading on the left, timeline on the right
    st.write("")
    hl, hr = st.columns([1, 1.5], gap="large")
    with hl:
        section("How it works", "From upload to report in four steps. Every result is explained, not just labelled.")
        st.button("Open AI Detection →", on_click=go_to, args=("Detect",), key="home_how")
    with hr:
        steps = [
            ("Choose a model", "Pick EfficientNetB0, ResNet50, DenseNet121, MobileNetV2 or the custom CNN."),
            ("Upload a CT scan", "Drag and drop a JPG or PNG image of a brain CT slice, with an optional patient ID."),
            ("AI analysis", "The image is preprocessed and classified as Normal or Stroke with confidence scores."),
            ("Review the dashboard", "Check the heatmap, compare models and download a PDF report."),
        ]
        ui(
            '<div class="tl" style="margin-top:58px">'
            + "".join(
                f'<div class="tl-i fade d{i+1}"><div class="tl-n">{i+1}</div>'
                f'<div class="tl-t">{t}</div><div class="tl-p">{p}</div></div>'
                for i, (t, p) in enumerate(steps)
            )
            + "</div>"
        )

    # ---- features: numbered rows, no cards
    section("What is inside", "")
    feats = [
        ("Five trained models", "Switch between architectures and see how each behaves on the same scan."),
        ("Clear confidence scores", "Probability bars and a gauge show how sure the model is, not just its answer."),
        ("Grad-CAM heatmaps", "See which regions of the scan influenced the prediction."),
        ("Model comparison", "Run every model on one scan and check whether they agree."),
        ("PDF reports", "Download a report for each prediction in one click."),
        ("Light and dark themes", "A calm colour palette that is easy on the eyes, day or night."),
    ]
    half = (len(feats) + 1) // 2
    fl, fr = st.columns(2, gap="large")
    for col, subset, start in ((fl, feats[:half], 1), (fr, feats[half:], half + 1)):
        with col:
            ui(
                "".join(
                    f'<div class="feat"><div class="feat-n">{start+i:02d}</div>'
                    f'<div><div class="feat-t">{t}</div><div class="feat-p">{p}</div></div></div>'
                    for i, (t, p) in enumerate(subset)
                )
            )

    # ---- awareness band
    ui(
        """<div class="band fade">
        <div><div class="band-e">Stroke awareness</div>
        <div class="band-t">Every minute matters. Learn the signs with F.A.S.T.</div>
        <div class="band-p">Early recognition and fast treatment save brain tissue. Know what to look for and when to call for help.</div></div>
        <div class="band-r">
        <div class="band-tile"><b>F</b><span>Face</span></div>
        <div class="band-tile"><b>A</b><span>Arm</span></div>
        <div class="band-tile"><b>S</b><span>Speech</span></div>
        <div class="band-tile"><b>T</b><span>Time</span></div>
        </div></div>"""
    )
    st.write("")
    st.button("Read the awareness guide →", on_click=go_to, args=("Awareness",), key="home_aware")

    # ---- models: text left, leaderboard right
    st.write("")
    ml, mr = st.columns([1, 1.2], gap="large")
    with ml:
        section("Pick the right model", "Higher accuracy is not the only factor. Lighter models run faster, and comparing several gives you a second opinion.")
        st.button("Explore the models →", on_click=go_to, args=("Models",), key="home_models")
    with mr:
        rows = "".join(
            f'<div class="prob"><div class="prob-top"><span>{n}</span><b>{a:.2f}%</b></div>'
            f'<div class="track"><div class="fill primary" style="width:{a:.2f}%"></div></div></div>'
            for n, a in sorted(MODEL_ACCURACIES.items(), key=lambda kv: -kv[1])
        )
        ui(f'<div class="panel" style="margin-top:50px"><div class="panel-t">Test accuracy</div>{rows}</div>')


# ---------------------------------------------------------- AWARENESS
def page_awareness():
    page_head(
        "Stroke awareness",
        "Understand stroke. <span class='grad'>Act fast.</span>",
        "A stroke happens when blood flow to part of the brain is blocked or a blood vessel bursts. "
        "Brain cells start to die within minutes, so quick action matters.",
    )
    callout(
        "danger",
        "Think someone is having a stroke? Call emergency services now.",
        "In India dial 112 (national emergency) or 108 (ambulance in many states). Note the time "
        "symptoms started and do not wait for them to pass. Treatment works best in the first hours.",
    )

    section("Two main types of stroke", "A CT scan helps doctors tell them apart quickly, because the treatments are different.")
    ui(
        f"""<div class="grid g2">
        <div class="card fade d1">{ISCHEMIC_SVG}
        <div class="card-t">Ischemic stroke</div>
        <div class="card-p">A clot blocks an artery and cuts off blood supply to part of the brain.
        It is the most common type, accounting for most strokes.</div>
        <span class="tag">Blocked vessel</span><span class="tag">Most common</span></div>
        <div class="card fade d2">{HEMORRHAGIC_SVG}
        <div class="card-t">Hemorrhagic stroke</div>
        <div class="card-p">A weakened blood vessel bursts and bleeds into or around the brain,
        causing pressure and damage.</div>
        <span class="tag red">Burst vessel</span><span class="tag red">Bleeding</span></div>
        </div>"""
    )

    section("Recognise stroke with F.A.S.T.", "If you notice any one of these signs, act immediately.")
    fast = [
        ("F", "Face drooping", "One side of the face droops or feels numb. Ask the person to smile."),
        ("A", "Arm weakness", "One arm is weak or numb. Ask them to raise both arms."),
        ("S", "Speech difficulty", "Speech is slurred or strange. Ask them to repeat a simple sentence."),
        ("T", "Time to call", "Call emergency services at once, even if the signs go away."),
    ]
    ui(
        '<div class="grid g4">'
        + "".join(
            f'<div class="card fade d{i+1}"><div class="fast-l">{l}</div><div class="card-t">{t}</div><div class="card-p">{p}</div></div>'
            for i, (l, t, p) in enumerate(fast)
        )
        + "</div>"
    )
    callout(
        "warn",
        "Other warning signs",
        "Sudden severe headache, sudden trouble seeing in one or both eyes, sudden loss of balance "
        "or coordination, and sudden confusion. Some doctors teach BE-FAST (Balance, Eyes + FAST).",
    )

    section("Know your risk", "Many risk factors can be controlled with healthy habits and regular check-ups.")
    ui(
        """<div class="grid g2">
        <div class="card fade d1"><div class="card-t">Risks you can change</div>
        <ul class="list red">
        <li>High blood pressure (the biggest single risk factor)</li>
        <li>Smoking and tobacco use</li>
        <li>Diabetes and high blood sugar</li>
        <li>High cholesterol</li>
        <li>Obesity and low physical activity</li>
        <li>Heavy alcohol use</li>
        <li>Irregular heartbeat (atrial fibrillation)</li>
        </ul></div>
        <div class="card fade d2"><div class="card-t">Risks you cannot change</div>
        <ul class="list">
        <li>Increasing age</li>
        <li>Family history of stroke</li>
        <li>A previous stroke or mini-stroke (TIA)</li>
        </ul>
        <div class="card-p" style="margin-top:12px">Even with these, controlling the risks you can change lowers your overall chance of stroke.</div></div>
        </div>"""
    )

    section("Prevention tips", "Small daily habits add up.")
    tips = [
        ("Check blood pressure", "Measure it regularly and follow your doctor's advice if it is high."),
        ("Eat well", "More vegetables, fruit, whole grains and less salt, sugar and fried food."),
        ("Stay active", "Aim for about 150 minutes of moderate exercise each week."),
        ("Avoid tobacco", "Quitting smoking lowers stroke risk, and the benefit starts quickly."),
        ("Limit alcohol", "Keep alcohol low or avoid it completely."),
        ("Sleep and manage stress", "Regular sleep and stress management support heart and brain health."),
    ]
    grid([card(t, p, idx=f"{k+1:02d}", delay=(k % 6) + 1) for k, (t, p) in enumerate(tips)], 3)

    section("Myths vs facts")
    myths = [
        ("Stroke only happens to old people.", "Risk rises with age, but stroke can happen at any age."),
        ("If symptoms go away, I am fine.", "A mini-stroke (TIA) is a serious warning. Get medical help straight away."),
        ("Stroke cannot be prevented.", "Most strokes are linked to risk factors that can be controlled."),
    ]
    ui(
        '<div class="grid g3">'
        + "".join(
            f'<div class="card fade d{i+1}"><div class="myth">MYTH</div><div class="card-t" style="margin-top:4px">{m}</div>'
            f'<div class="fact">FACT</div><div class="card-p">{f}</div></div>'
            for i, (m, f) in enumerate(myths)
        )
        + "</div>"
    )

    section("How CT scans help")
    callout(
        "",
        "CT is usually the first scan in a suspected stroke",
        "It is fast and can quickly show bleeding in the brain. This project explores how deep "
        "learning can learn patterns in CT images and explain its decision with Grad-CAM.",
    )
    st.button("Try the AI detection tool →", type="primary", on_click=go_to, args=("Detect",), key="aw_try")



def build_detailed_pdf(patient_name, patient_age, patient_id, res, image, comparison_rows):
    """Build a structured, multi-section PDF report from the current real inference results."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage,
        PageBreak, KeepTogether
    )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
        topMargin=17*mm, bottomMargin=17*mm,
        title="NeuroScan AI - Detailed Stroke Analysis Report",
        author="NeuroScan AI",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, textColor=colors.HexColor("#15324B"),
        alignment=TA_CENTER, spaceAfter=5*mm
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitle", parent=styles["Normal"], fontSize=9,
        leading=13, alignment=TA_CENTER, textColor=colors.HexColor("#536575"),
        spaceAfter=6*mm
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", parent=styles["Heading2"], fontSize=12,
        leading=15, textColor=colors.HexColor("#15324B"),
        spaceBefore=4*mm, spaceAfter=2*mm, keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="BodySmall", parent=styles["BodyText"], fontSize=8.5,
        leading=12, textColor=colors.HexColor("#263746"), spaceAfter=2*mm
    ))
    styles.add(ParagraphStyle(
        name="Cell", parent=styles["BodyText"], fontSize=7.5, leading=9
    ))
    styles.add(ParagraphStyle(
        name="CellHeader", parent=styles["BodyText"], fontName="Helvetica-Bold",
        fontSize=7.5, leading=9, textColor=colors.white
    ))

    def para(value, style="BodySmall"):
        safe = escape(str(value if value is not None else "—")).replace("\n", "<br/>")
        return Paragraph(safe, styles[style])

    def section(title):
        return Paragraph(escape(title), styles["SectionHeading"])

    def table(data, widths, header=True):
        converted = []
        for ri, row in enumerate(data):
            converted.append([
                (para(cell, "CellHeader") if header and ri == 0 else para(cell, "Cell"))
                if not hasattr(cell, "drawOn") else cell
                for cell in row
            ])
        tbl = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        commands = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8E1E8")),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        if header:
            commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#234D68")))
            if len(converted) > 1:
                commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7FA")]))
        tbl.setStyle(TableStyle(commands))
        return tbl

    def image_flowable(pil_or_array, max_w, max_h):
        if pil_or_array is None:
            return para("Image unavailable.")
        try:
            if isinstance(pil_or_array, Image.Image):
                pil = pil_or_array.copy()
            else:
                arr = np.asarray(pil_or_array)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                pil = Image.fromarray(arr)
            if pil.mode not in ("RGB", "L"):
                pil = pil.convert("RGB")
            img_bytes = BytesIO()
            pil.save(img_bytes, format="PNG")
            img_bytes.seek(0)
            flow = PDFImage(img_bytes)
            flow._restrictSize(max_w, max_h)
            return flow
        except Exception:
            return para("Image could not be embedded.")

    cls = int(res["cls"])
    confidence = float(res["conf"])
    verdict = CLASSES[cls]
    now_text = res.get("when", datetime.now().strftime("%d %b %Y, %H:%M"))
    k, interpretation_title, interpretation_text = interpret(cls, confidence)
    original = np.asarray(image.convert("RGB"))
    gradcam = res.get("gradcam")
    heatmap_img = gradcam[1] if gradcam is not None else None
    overlay_img = gradcam[2] if gradcam is not None else None

    story = [
        Paragraph("NEUROSCAN AI", styles["ReportTitle"]),
        Paragraph("Detailed Brain CT Stroke Analysis Report", styles["ReportSubtitle"]),
        table([
            ["PATIENT INFORMATION", "ANALYSIS INFORMATION"],
            [f"Patient name: {patient_name}", f"Report date and time: {now_text}"],
            [f"Patient ID: {patient_id}", f"Selected model: {res.get('model', '—')}"],
            [f"Age: {patient_age} years", f"Uploaded file: {res.get('file', '—')}"],
        ], [85*mm, 85*mm]),
        Spacer(1, 3*mm),
        section("1. Report result"),
        table([
            ["Predicted result", "Confidence", "Normal score", "Stroke score"],
            [verdict, f"{confidence:.2f}%", f"{float(res['normal']):.2f}%", f"{float(res['stroke']):.2f}%"],
        ], [42*mm, 42*mm, 43*mm, 43*mm]),
        Spacer(1, 2*mm),
        para(f"Interpretation: {interpretation_title}. {interpretation_text}"),
        para(f"Selected model test accuracy listed in this application: {accuracy_text(res.get('model', ''))}."),
        section("2. Analysis report"),
        para(
            f"The selected model, {res.get('model', '—')}, processed the uploaded CT image and returned "
            f"'{verdict}' as its predicted class. The model confidence score was {confidence:.2f}%. "
            f"The displayed class scores were {float(res['normal']):.2f}% for Normal and "
            f"{float(res['stroke']):.2f}% for Stroke. These are model outputs, not a confirmed clinical diagnosis."
        ),
        para(
            "Important: This AI-generated result is for educational and research use only. "
            "It is not a medical device and must not replace review by a qualified healthcare professional."
        ),
        section("3. Uploaded brain CT image"),
        table([
            ["Original uploaded image", "Image details"],
            [image_flowable(original, 82*mm, 76*mm),
             Paragraph(
                 f"File: {escape(str(res.get('file', '—')))}<br/>"
                 f"Image dimensions: {image.width} × {image.height} pixels<br/>"
                 f"Colour mode: {escape(str(image.mode))}<br/>"
                 f"Analysis date/time: {escape(str(now_text))}",
                 styles["Cell"]
             )],
        ], [90*mm, 80*mm]),
        section("4. Model result"),
        table([
            ["Field", "Result"],
            ["Selected model", res.get("model", "—")],
            ["Predicted class", verdict],
            ["Confidence", f"{confidence:.2f}%"],
            ["Normal class score", f"{float(res['normal']):.2f}%"],
            ["Stroke class score", f"{float(res['stroke']):.2f}%"],
            ["Model test accuracy shown in app", accuracy_text(res.get("model", ""))],
        ], [82*mm, 88*mm]),
        section("5. Model comparison — all available models"),
        para("Comparison results below are generated by running each configured model on the same uploaded CT image. Missing or failed models are identified explicitly."),
    ]

    cmp_table = [["Model", "Prediction", "Confidence", "Stroke probability", "Listed test accuracy", "Status"]]
    for row in comparison_rows:
        if row.get("err"):
            cmp_table.append([
                row.get("name", "—"), "—", "—", "—",
                accuracy_text(row.get("name", "")), f"Unavailable: {row['err']}"
            ])
        else:
            cmp_table.append([
                row.get("name", "—"), CLASSES[int(row["cls"])],
                f"{float(row['conf']):.2f}%", f"{float(row['stroke']):.2f}%",
                accuracy_text(row.get("name", "")), "Completed"
            ])
    story.append(table(cmp_table, [28*mm, 22*mm, 23*mm, 27*mm, 25*mm, 45*mm]))
    good = [r for r in comparison_rows if not r.get("err")]
    if good:
        stroke_count = sum(int(r["cls"]) == 1 for r in good)
        story.extend([
            Spacer(1, 2*mm),
            para(f"Model agreement: {stroke_count} of {len(good)} available models predicted Stroke; "
                 f"{len(good) - stroke_count} predicted Normal. Model agreement does not establish a diagnosis.")
        ])

    story.extend([
        section("6. Grad-CAM explainability images"),
        para("Grad-CAM visualisations are explanatory aids showing image regions associated with the model output. They should not be interpreted as proof of disease or as a clinical segmentation."),
    ])
    gradcam_cells = [
        ["Original CT image", "Attention heatmap", "Grad-CAM overlay"],
        [image_flowable(original, 53*mm, 48*mm),
         image_flowable(heatmap_img, 53*mm, 48*mm),
         image_flowable(overlay_img, 53*mm, 48*mm)],
    ]
    story.append(table(gradcam_cells, [56*mm, 56*mm, 56*mm]))
    if gradcam is None:
        story.append(Spacer(1, 2*mm))
        story.append(para(f"Grad-CAM image generation was not available for this run. Details: {res.get('gradcam_error') or 'No error detail recorded.'}"))

    story.extend([
        section("7. Report notes"),
        para("The report contains the information available from this application session at the time of generation. "
             "Model accuracy figures are the configured test-set figures shown in the app, not a measurement of this individual scan."),
        Spacer(1, 3*mm),
        para("Generated by NeuroScan AI • AI-Based Stroke Detection Using Brain CT Images"),
    ])

    def add_page_footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D8E1E8"))
        canvas.line(17*mm, 13*mm, A4[0] - 17*mm, 13*mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#536575"))
        canvas.drawString(17*mm, 8*mm, "CONFIDENTIAL • For educational and research use only")
        canvas.drawRightString(A4[0] - 17*mm, 8*mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_footer, onLaterPages=add_page_footer)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------- DETECT
def run_new_analysis(image, model_name, model, scan_key, upload_name, patient_id):
    """Runs the prediction once per (file, model) and caches everything in session_state."""
    x = preprocess_for(model_name, image)

    progress = st.progress(0)
    status = st.empty()
    steps = [
        f"Loading {model_name}",
        "Preprocessing image",
        f"Extracting features with {model_name}",
        "Running prediction",
        "Generating Grad-CAM explanation",
    ]
    for i, step in enumerate(steps):
        status.markdown(f"<div class='card-p'>{step}...</div>", unsafe_allow_html=True)
        progress.progress((i + 1) / len(steps))
        time.sleep(0.2)

    try:
        prediction = np.asarray(model.predict(x, verbose=0))
    except Exception as exc:
        progress.empty()
        status.empty()
        return {"error": f"Prediction failed: {exc}"}

    progress.empty()
    status.empty()

    if prediction.ndim != 2 or prediction.shape[0] < 1 or prediction.shape[1] != 2:
        return {
            "error": "This app expects two class scores in the order [Normal, Stroke], but "
            f"{model_name} returned an output with shape {prediction.shape}. "
            "Check the model's output layer and class order."
        }

    scores = prediction[0]
    cls = int(np.argmax(scores))
    conf = float(np.max(scores)) * 100
    normal_p = float(scores[0]) * 100
    stroke_p = float(scores[1]) * 100

    history = st.session_state.history
    number = len(history) + 1
    pid = patient_id or f"PT-{number:04d}"
    now = datetime.now()

    record = {
        "No": number,
        "Patient ID": pid,
        "Time": now.strftime("%H:%M:%S"),
        "Model": model_name,
        "Prediction": CLASSES[cls],
        "Confidence": f"{conf:.2f}%",
    }

    result = {
        "model": model_name, "cls": cls, "conf": conf, "normal": normal_p, "stroke": stroke_p,
        "raw": prediction, "gradcam": None, "gradcam_error": None, "pdf_error": None,
        "patient_id": pid, "file": upload_name, "when": now.strftime("%d %b %Y, %H:%M"),
        "datetime": now, "record": record,
    }

    try:
        heatmap = make_gradcam_heatmap(x, model)
        original = np.asarray(image)
        heatmap_img, overlay_img = overlay_heatmap(original, heatmap)
        result["gradcam"] = (original, heatmap_img, overlay_img)
    except Exception as exc:
        result["gradcam_error"] = str(exc)

    try:
        create_pdf(str(REPORT_PATH), CLASSES[cls], conf, normal_p, stroke_p)
    except Exception as exc:
        result["pdf_error"] = str(exc)

    history.append(record)
    st.session_state.scan_key = scan_key
    st.session_state.result = result
    return result


def compare_all(image):
    rows = []
    for name, path in MODEL_PATHS.items():
        if not path.is_file():
            rows.append({"name": name, "err": "model file missing"})
            continue
        try:
            m = load_my_model(str(path))
            p = np.asarray(m.predict(preprocess_for(name, image), verbose=0))
            if p.ndim != 2 or p.shape[1] != 2:
                raise ValueError(f"unexpected output shape {p.shape}")
            s = p[0]
            rows.append(
                {"name": name, "cls": int(np.argmax(s)), "conf": float(np.max(s)) * 100,
                 "stroke": float(s[1]) * 100, "err": None}
            )
        except Exception as exc:
            rows.append({"name": name, "err": str(exc)})
    return rows


def render_history():
    section("Session history", "Every analysis made since you opened the app.")
    if not st.session_state.history:
        callout("", "No predictions yet", "Your analyses will appear here with a number and patient ID.")
        return
    body = "".join(
        f"<tr><td class='no'>{r['No']}</td><td>{r['Patient ID']}</td><td>{r['Time']}</td><td>{r['Model']}</td>"
        f"<td class='{'pill-bad' if r['Prediction'] == 'Stroke' else 'pill-ok'}'>{r['Prediction']}</td>"
        f"<td>{r['Confidence']}</td></tr>"
        for r in reversed(st.session_state.history)
    )
    ui(
        f"""<table class="hist"><thead><tr><th>#</th><th>Patient ID</th><th>Time</th><th>Model</th><th>Prediction</th><th>Confidence</th></tr></thead>
        <tbody>{body}</tbody></table>"""
    )
    st.write("")
    if st.button("Clear history", key="clear_hist"):
        st.session_state.history = []
        st.rerun()


def render_report_panel(res, image, scan_key):
    """Inline panel where the patient details for the PDF report are entered."""
    try:
        panel = st.container(key="report_panel")
    except TypeError:  # older Streamlit without container keys
        try:
            panel = st.container(border=True)
        except TypeError:
            panel = st.container()

    with panel:
        ui(
            """<div class="eyebrow">Patient report</div>
            <div class="rp-title">Generate the detailed PDF report</div>
            <div class="rp-sub">Enter the patient details below. The report includes these details, the date and
            time of analysis, the CT scan, the prediction and confidence, the Grad-CAM images and a table
            comparing all five models.</div>"""
        )
        c1, c2, c3 = st.columns([2, 1, 1.4], gap="medium")
        with c1:
            name = st.text_input("Patient name", key="rp_name", placeholder="e.g. Ramesh Patil").strip()
        with c2:
            age_text = st.text_input("Age (years)", key="rp_age", placeholder="e.g. 54", max_chars=3).strip()
        with c3:
            ui(
                f"""<div class="rp-id-label">Patient ID</div>
                <div class="rp-id">{res['patient_id']}</div>
                <div class="rp-hint">Set in step 2 above</div>"""
            )

        details = (name, age_text)
        ready = bool(
            st.session_state.get("generated_detailed_pdf")
            and st.session_state.get("generated_detailed_pdf_for") == (scan_key, details)
        )

        b1, b2, b3, _ = st.columns([1.2, 1.2, 0.8, 2])
        with b1:
            make = st.button("Generate report", type="secondary" if ready else "primary", key="rp_generate")
        with b2:
            if ready:
                safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", res["patient_id"])
                st.download_button(
                    "Download PDF",
                    data=st.session_state["generated_detailed_pdf"],
                    file_name=f"NeuroScan_Report_{safe_id}.pdf",
                    mime="application/pdf",
                    type="primary",
                    key="rp_download",
                )
        with b3:
            if st.button("Close", key="rp_close"):
                st.session_state["show_report_form"] = False
                st.rerun()

        if make:
            problem = None
            if not name:
                problem = "Please enter the patient name."
            elif not age_text.isdigit() or not (1 <= int(age_text) <= 120):
                problem = "Please enter a valid age between 1 and 120."
            if problem:
                callout("danger", "Missing details", problem)
            else:
                with st.spinner("Comparing all models and building the PDF..."):
                    cmp_data = st.session_state.get("compare")
                    if not cmp_data or cmp_data.get("key") != scan_key:
                        cmp_data = {"key": scan_key, "rows": compare_all(image)}
                        st.session_state.compare = cmp_data
                    try:
                        pdf_bytes = build_detailed_pdf(
                            name, int(age_text), res["patient_id"], res, image, cmp_data["rows"]
                        )
                    except Exception as exc:
                        pdf_bytes = None
                        callout("danger", "Could not generate the report", str(exc))
                if pdf_bytes:
                    st.session_state["generated_detailed_pdf"] = pdf_bytes
                    st.session_state["generated_detailed_pdf_for"] = (scan_key, details)
                    st.rerun()
        elif ready:
            callout("ok", "Report ready", "Press Download PDF to save it. Change any detail and press Generate report again to update it.")


def page_detect():
    page_head(
        "AI detection",
        "Brain CT stroke analysis",
        "Choose a model, add a patient ID, upload a scan, and review the analysis dashboard.",
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        ui('<div class="step-label"><span class="step-n">1</span>Choose a model</div>')
        model_name = st.selectbox(
            "Deep learning model",
            list(MODEL_PATHS.keys()),
            key="model_choice",
            label_visibility="collapsed",
        )
        ui(model_card(model_name))
    with c_right:
        ui('<div class="step-label"><span class="step-n">2</span>Patient ID and CT scan</div>')
        pid_in = st.text_input(
            "Patient ID",
            key="patient_id_in",
            placeholder="Patient ID (optional). Leave blank to auto-generate, e.g. PT-0001",
            label_visibility="collapsed",
        ).strip()
        uploaded = st.file_uploader(
            "Upload a CT scan image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="uploader",
        )
        ui('<div class="card-p" style="margin-top:8px">JPG, JPEG or PNG. Use an anonymised ID, not a patient name.</div>')

    # ---- load the chosen model
    model_path = MODEL_PATHS[model_name]
    if not model_path.is_file():
        callout("danger", f"Model file for {model_name} was not found", f"Expected at: {model_path}")
        return
    try:
        with st.spinner(f"Loading {model_name}..."):
            model = load_my_model(str(model_path))
    except Exception as exc:
        callout("danger", f"Could not load {model_name}", str(exc))
        return

    # ---- nothing uploaded yet: animated waiting state
    if uploaded is None:
        ui(
            """<div class="card empty fade" style="margin-top:26px">
            <div class="loader"></div>
            <div class="card-t" style="margin:0">Waiting for a CT scan<span class="dots"><i></i><i></i><i></i></span></div>
            <div class="card-p" style="margin-top:6px">Upload an image above and the analysis dashboard will appear here.</div>
            <div class="skel"></div><div class="skel" style="max-width:180px"></div>
            </div>"""
        )
        grid(
            [
                card("Use a clear image", "Sharp, uncropped brain CT slices give the most reliable results.", "01", 1),
                card("Any size works", "Images are resized to 224 x 224 automatically.", "02", 2),
                card("Stays in your session", "Images are processed locally by this app.", "03", 3),
            ],
            3,
        )
        render_history()
        return

    # ---- analysis
    image = Image.open(uploaded).convert("RGB")
    scan_key = f"{uploaded.name}-{uploaded.size}-{model_name}"

    if st.session_state.get("scan_key") == scan_key and "result" in st.session_state:
        res = st.session_state.result
        if pid_in and pid_in != res["patient_id"]:  # patient ID edited after analysis
            res["patient_id"] = pid_in
            res["record"]["Patient ID"] = pid_in
    else:
        ui('<div class="step-label" style="margin-top:22px"><span class="step-n">3</span>Analysing</div>')
        res = run_new_analysis(image, model_name, model, scan_key, uploaded.name, pid_in)

    if res.get("error"):
        callout("danger", "Analysis failed", res["error"])
        return

    cls, conf = res["cls"], res["conf"]
    width, height = image.size
    verdict = CLASSES[cls]
    kind = "danger" if cls == 1 else "ok"

    # ================= DASHBOARD =================
    h_left, h_right = st.columns([3, 1.1], gap="large")
    with h_left:
        ui(
            f"""<div class="dash-head" style="margin-bottom:0"><div>
            <div class="eyebrow">Analysis dashboard</div>
            <div class="dash-title">Result for {res['patient_id']}</div>
            <div class="chips">
            <div class="chip">Patient ID <b>{res['patient_id']}</b></div>
            <div class="chip">Scan <b>{res['file']}</b></div>
            <div class="chip">Analysed <b>{res['when']}</b></div>
            <div class="chip">Model <b>{res['model']}</b></div>
            </div></div></div>"""
        )
    with h_right:
        st.write("")
        if st.button("Download detailed report", type="primary", key="prepare_detailed_report"):
            st.session_state["show_report_form"] = not st.session_state.get("show_report_form", False)

    if st.session_state.get("show_report_form", False):
        render_report_panel(res, image, scan_key)

    st.write("")
    grid(
        [
            kpi("Prediction", verdict, "Predicted class", kind),
            kpi("Confidence", f"{conf:.1f}%", f"{confidence_level(conf)} confidence"),
            kpi("Normal probability", f"{res['normal']:.1f}%", "Class score"),
            kpi("Stroke probability", f"{res['stroke']:.1f}%", "Class score"),
            kpi("Model accuracy", accuracy_text(res["model"]), "On the test set"),
        ],
        5,
    )

    st.write("")
    col_img, col_res = st.columns([1, 1.15], gap="large")
    with col_img:
        ui('<div class="panel-t">Uploaded scan</div>')
        st.image(image, **STRETCH)
        ui(
            f"""<div class="chips">
            <div class="chip">Format <b>{uploaded.type.split('/')[-1].upper()}</b></div>
            <div class="chip">Resolution <b>{width} x {height}</b></div>
            <div class="chip">Mode <b>{image.mode}</b></div>
            </div>"""
        )
        if width < 224 or height < 224:
            callout("warn", "Low resolution", "The image is smaller than 224 x 224, so results may be less reliable.")

    with col_res:
        ui('<div class="panel-t">Prediction</div>')
        if cls == 0:
            rkind, title, sub = "normal", "No stroke detected", "The model classifies this CT scan as Normal."
        else:
            rkind, title, sub = "stroke", "Stroke pattern detected", "The model classifies this CT scan as Stroke."
        ui(
            f"""<div class="result {rkind} fade">
            <div class="result-body"><div class="result-label">AI PREDICTION</div>
            <div class="result-title">{title}</div><div class="result-sub">{sub}</div></div>
            <div><div class="conf-num">{conf:.1f}%</div><div class="conf-lab">{confidence_level(conf)} confidence</div></div>
            </div>"""
        )
        ui(
            '<div class="panel">'
            + prob_bar("Normal", res["normal"], "ok")
            + prob_bar("Stroke", res["stroke"], "danger")
            + "</div>"
        )
        k, t, p = interpret(cls, conf)
        callout(k, t, p)

    # ---- gauge + model info
    st.write("")
    g_left, g_right = st.columns(2, gap="large")
    theme = THEMES["dark" if st.session_state.get("dark_mode") else "light"]
    with g_left:
        ui('<div class="panel-t">Confidence gauge</div>')
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=conf,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": theme["primary"]},
                    "bgcolor": "rgba(0,0,0,0)",
                    "steps": [
                        {"range": [0, 60], "color": "rgba(224,96,94,0.25)"},
                        {"range": [60, 80], "color": "rgba(227,161,59,0.28)"},
                        {"range": [80, 100], "color": "rgba(47,163,122,0.28)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_fig(fig, 280), **STRETCH, config={"displayModeBar": False})
    with g_right:
        ui('<div class="panel-t">Model used</div>')
        ui(model_card(res["model"]))
        with st.expander("Raw model output"):
            st.write("Raw prediction:", res["raw"])
            st.write("Predicted index:", cls, "->", CLASSES[cls])

    # ---- explainability
    section("Explainability", "Grad-CAM shows where the model looked. Warmer colours influenced the decision most.")
    if res["gradcam"] is not None:
        original, heatmap_img, overlay_img = res["gradcam"]
        g1, g2, g3 = st.columns(3)
        g1.image(original, caption="Original CT scan", **STRETCH)
        g2.image(heatmap_img, caption="Attention heatmap", **STRETCH)
        g3.image(overlay_img, caption="AI explanation overlay", **STRETCH)
    else:
        callout(
            "warn",
            "Grad-CAM could not be generated for this model",
            f"Grad-CAM may need model-specific layer handling. Details: {res['gradcam_error']}",
        )

    # ---- model comparison
    section("Model comparison", "Run all five models on this scan and check whether they agree.")
    if st.button("Show Model Comparison", type="primary", key="run_compare"):
        with st.spinner("Running all models..."):
            st.session_state.compare = {"key": scan_key, "rows": compare_all(image)}
    cmp_data = st.session_state.get("compare")
    if cmp_data and cmp_data["key"] == scan_key:
        ok_rows = [r for r in cmp_data["rows"] if not r["err"]]
        if ok_rows:
            # One vertical bar per model. Show only the higher class probability.
            # Green = Normal; red = Stroke. The model name is printed below each bar.
            chart_rows = sorted(
                ok_rows,
                key=lambda r: max(float(r["stroke"]), 100.0 - float(r["stroke"])),
                reverse=True,
            )
            model_names = [r["name"] for r in chart_rows]
            top_scores = [
                max(float(r["stroke"]), 100.0 - float(r["stroke"]))
                for r in chart_rows
            ]
            top_classes = [
                "Stroke" if float(r["stroke"]) >= 50.0 else "Normal"
                for r in chart_rows
            ]
            bar_colors = [
                theme["danger"] if label == "Stroke" else theme["ok"]
                for label in top_classes
            ]
            accuracy_texts = [
                f"{MODEL_ACCURACIES[r['name']]:.2f}%"
                if r["name"] in MODEL_ACCURACIES else "Not verified"
                for r in chart_rows
            ]
            hover_details = [
                [
                    label,
                    f"{float(r['conf']):.1f}%",
                    accuracy,
                    f"{float(r['stroke']):.1f}%",
                    f"{100.0 - float(r['stroke']):.1f}%",
                ]
                for r, label, accuracy in zip(chart_rows, top_classes, accuracy_texts)
            ]

            cfig = go.Figure()
            cfig.add_trace(go.Bar(
                x=model_names,
                y=top_scores,
                marker=dict(color=bar_colors, line=dict(color=bar_colors, width=1)),
                text=[
                    f"{label} · {score:.1f}%"
                    for label, score in zip(top_classes, top_scores)
                ],
                textposition="outside",
                textfont=dict(size=12, color=theme["text"]),
                cliponaxis=False,
                customdata=hover_details,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Shown result: %{customdata[0]} (%{y:.1f}%)<br>"
                    "Model confidence: %{customdata[1]}<br>"
                    "Stroke probability: %{customdata[3]}<br>"
                    "Normal probability: %{customdata[4]}<br>"
                    "Listed test accuracy: %{customdata[2]}"
                    "<extra></extra>"
                ),
            ))
            cfig.add_hline(
                y=50,
                line_dash="dot",
                line_width=1.5,
                line_color=theme["muted"],
                annotation_text="50% reference",
                annotation_position="top left",
                annotation_font_color=theme["muted"],
            )
            cfig.update_layout(
                height=500,
                margin=dict(l=24, r=24, t=75, b=95),
                title=dict(
                    text="Highest class probability by model",
                    x=0.02,
                    xanchor="left",
                    font=dict(size=19),
                ),
                showlegend=False,
                font=dict(family=FONT, color=theme["text"], size=12),
                hoverlabel=dict(
                    bgcolor=theme["surface"],
                    bordercolor=theme["border"],
                    font=dict(color=theme["text"], family=FONT, size=12),
                ),
            )
            cfig.update_xaxes(
                title_text="",
                tickangle=0,
                tickfont=dict(size=13, color=theme["text"]),
                gridcolor="rgba(0,0,0,0)",
                showline=True,
                linecolor=theme["border"],
                automargin=True,
                ticks="outside",
                tickcolor=theme["border"],
                ticklen=6,
            )
            cfig.update_yaxes(
                range=[0, 112],
                title_text="Higher probability (%)",
                ticksuffix="%",
                dtick=20,
                gridcolor=theme["border"],
                zeroline=False,
                showline=True,
                linecolor=theme["border"],
            )
            st.plotly_chart(
                style_fig(cfig, 500),
                **STRETCH,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "responsive": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": "neuroscan_model_comparison",
                        "scale": 2,
                    },
                },
            )
            st.caption(
                "Each model has one bar showing only its higher class probability. Green = Normal; red = Stroke. "
                "The model name appears below the bar. Hover to see both class probabilities and listed test accuracy. "
                "The 50% line is a visual reference, not a clinical decision threshold. "
                "Test-set accuracy is not the same as confidence on this individual scan."
            )
            n_stroke = sum(1 for r in ok_rows if r["cls"] == 1)
            callout(
                "",
                "Agreement",
                f"{n_stroke} of {len(ok_rows)} models predict Stroke and {len(ok_rows) - n_stroke} predict Normal. "
                "When models disagree, trust the higher-accuracy ones more, but treat the result with caution.",
            )
        for r in cmp_data["rows"]:
            if r["err"]:
                callout("warn", f"{r['name']} skipped", r["err"])

    render_history()


# ---------------------------------------------------------- MODELS
def page_models():
    page_head(
        "Model zoo",
        "Five trained models, one goal",
        "Compare architectures side by side. Pick the one that fits your needs on the AI Detection page.",
    )

    ordered = sorted(MODEL_ACCURACIES.items(), key=lambda kv: kv[1])
    t = THEMES["dark" if st.session_state.get("dark_mode") else "light"]
    fig = go.Figure(
        go.Bar(
            x=[a for _, a in ordered],
            y=[n for n, _ in ordered],
            orientation="h",
            text=[f"{a:.2f}%" for _, a in ordered],
            textposition="outside",
            marker=dict(color=[t["primary2"] if n == ordered[-1][0] else t["primary"] for n, _ in ordered]),
        )
    )
    fig.update_xaxes(range=[0, 105], gridcolor=t["border"], title="Test accuracy (%)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(style_fig(fig, 340), **STRETCH, config={"displayModeBar": False})

    section("Model details")
    cards = []
    for i, (name, info) in enumerate(MODEL_INFO.items()):
        extra = (
            f'<div style="margin-top:12px"><span class="tag">{info["family"]}</span>'
            f'<span class="tag">{accuracy_text(name)}</span></div>'
            f'<div class="card-p" style="margin-top:10px"><b>Preprocessing:</b> {info["pre"]}</div>'
            f'<div class="card-p" style="margin-top:4px"><b>Note:</b> {info["note"]}</div>'
        )
        cards.append(card(name, info["blurb"], idx=f"{i+1:02d}", delay=(i % 6) + 1, extra=extra))
    grid(cards, 3)

    callout(
        "",
        "About these numbers",
        "Accuracy is measured on the held-out test set. Results on new scanners or patients can differ.",
    )
    st.button("Try a model now →", type="primary", on_click=go_to, args=("Detect",), key="models_try")


# ---------------------------------------------------------- ABOUT
def timeline(steps):
    ui(
        '<div class="tl">'
        + "".join(
            f'<div class="tl-i fade d{(i % 6) + 1}"><div class="tl-n">{i+1}</div>'
            f'<div class="tl-t">{t}</div><div class="tl-p">{p}</div>'
            + (f'<span class="tl-tech">{tech}</span>' if tech else "")
            + "</div>"
            for i, (t, p, tech) in enumerate(steps)
        )
        + "</div>"
    )


def page_about():
    page_head("About the project", "NeuroScan AI", PROJECT_TITLE)

    ui(
        """<div class="card fade"><div class="card-p" style="font-size:.98rem">
        This application classifies brain CT images as <b>Normal</b> or <b>Stroke</b> using deep learning.
        You can choose between five trained models, view how confident each prediction is, and see a
        Grad-CAM heatmap that highlights the image regions that influenced the decision. Results are
        collected in an analysis dashboard, logged in a numbered history with patient IDs, and can be
        exported as a PDF report.
        </div></div>"""
    )

    section("How the system works", "What happens, step by step, from the moment you upload a scan.")
    timeline(
        [
            (
                "Image upload",
                "You upload a brain CT slice as a JPG, JPEG or PNG file, optionally with a patient ID. "
                "The image is opened with Pillow and converted to three-channel RGB so every model receives "
                "the same format. The app shows the resolution and warns if the image is smaller than 224 x 224.",
                "Pillow  |  RGB conversion",
            ),
            (
                "Preprocessing",
                "The image is resized to 224 x 224 pixels, the input size of all five models. Each network then "
                "receives the normalisation it was trained with: EfficientNetB0, ResNet50, DenseNet121 and "
                "MobileNetV2 use their own Keras preprocessing functions, while the custom CNN simply scales "
                "pixel values to the 0 - 1 range. A batch dimension is added before prediction.",
                "NumPy  |  Keras preprocess_input",
            ),
            (
                "Model prediction",
                "The selected .keras model is loaded once and kept in memory, so later scans are faster. "
                "It returns two scores, Normal and Stroke, that add up to 1. The class with the higher score "
                "becomes the prediction. You can also run all five models on the same scan to compare them.",
                "TensorFlow  |  model.predict  |  argmax",
            ),
            (
                "Confidence analysis",
                "The higher score is shown as the confidence and grouped into Very high (90% and above), "
                "High (75 to 89%), Moderate (60 to 74%) and Low (below 60%). The dashboard shows both class "
                "probabilities, a gauge, and a warning when the confidence is low.",
                "Probability bars  |  Plotly gauge",
            ),
            (
                "Grad-CAM explanation",
                "Grad-CAM uses the gradients flowing into the last convolutional layer to find which parts of "
                "the image pushed the model towards its answer. These regions become a heatmap that is overlaid "
                "on the original scan, so you can check whether the model looked at a sensible area.",
                "gradcam.py  |  heatmap + overlay",
            ),
            (
                "Report and history",
                "Every result is added to the session history with a running number and a patient ID. "
                "A PDF report with the prediction and confidence scores is generated and can be downloaded "
                "from the dashboard.",
                "pdf_report.py  |  ReportLab",
            ),
        ]
    )

    section("Training and evaluation", "How the models behind the app were prepared.")
    timeline(
        [
            ("Data", "Brain CT images labelled as Normal or Stroke form the dataset used for training and testing.", ""),
            (
                "Training",
                "Five architectures were trained on the same two-class task: EfficientNetB0, ResNet50, "
                "DenseNet121, MobileNetV2 and a custom CNN.",
                "",
            ),
            (
                "Evaluation",
                "Each model was tested on held-out images it had not seen during training. The resulting "
                "accuracies are shown on the Models page and in the dashboard.",
                "",
            ),
            (
                "Deployment",
                "The trained models are saved as .keras files in the models folder and loaded by this app "
                "only when you select them.",
                "",
            ),
        ]
    )
    if WORKFLOW_IMAGE_PATH.is_file():
        with st.expander("View the full system workflow diagram"):
            st.image(str(WORKFLOW_IMAGE_PATH), caption="AI-based stroke detection workflow", **STRETCH)

    section("Technology stack")
    techs = ["TensorFlow", "Keras", "Streamlit", "NumPy", "Pillow", "Plotly", "OpenCV", "ReportLab", "Grad-CAM"]
    ui('<div class="card">' + "".join(f'<span class="tag">{x}</span>' for x in techs) + "</div>")

    section("Team")
    ui(
        '<div class="grid g3">'
        + "".join(
            f'<div class="card fade d{i+1}"><div class="card-t" style="margin-top:0">{n}</div>'
            f'<div class="card-p">{role}</div></div>'
            for i, (n, role) in enumerate(TEAM_MEMBERS)
        )
        + "</div>"
    )


# ==========================================================
# 9. App entry point
# ==========================================================
def main():
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("dark_mode", False)

    dark = st.session_state.dark_mode
    inject_theme(dark)  # before drawing anything, so there is no colour flash
    render_header(dark)

    page = st.session_state.page
    if page == "Home":
        page_home()
    elif page == "Awareness":
        page_awareness()
    elif page == "Detect":
        page_detect()
    elif page == "Models":
        page_models()
    else:
        page_about()

    render_footer()


main()
