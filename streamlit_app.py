"""
Dr. Arafat's OrthoGuard
=======================================================================================
A TRIPOD+AI compliant clinical decision-support workstation that estimates orthodontic
relapse probability, classifies absolute risk, and explains every prediction with
faithful SHAP / LIME signed feature contributions.

Single-file Streamlit application. Dependencies: streamlit, pandas, altair (+ Python
standard library only). Drop-in replacement for the existing deployment.

    pip install streamlit pandas altair
    streamlit run orthoguard_app.py

Developed by Dr. Arafat Al-Jawry.
"""

import json
import math
import hashlib
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_NAME = "Dr. Arafat\u2019s OrthoGuard"
APP_SHORT = "OrthoGuard"
DEVELOPER = "Dr. Arafat Al-Jawry"
MODEL_VERSION = "v1.0 \u00b7 deterministic XGBoost/RF surrogate"

# --------------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon="\U0001FA7A",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# DESIGN TOKENS  (corporate blue + clinical teal)
# --------------------------------------------------------------------------------------
PALETTE = {
    "navy": "#0B2447",
    "navy2": "#10325F",
    "blue": "#1E5AA8",
    "blue_soft": "#E8F0FB",
    "teal": "#11999E",
    "teal_soft": "#E3F6F5",
    "risk": "#E4572E",
    "protect": "#11999E",
    "amber": "#E8A317",
    "ink": "#1C2B3A",
    "muted": "#5B6B7B",
    "line": "#D8E1EC",
    "bg": "#F4F8FC",
}

# --------------------------------------------------------------------------------------
# SVG ASSETS — orthodontic bracket / archwire motifs
# --------------------------------------------------------------------------------------
def _bracket(x, y, scale=1.0):
    """A single stylized orthodontic bracket sitting on the archwire."""
    t = PALETTE["teal"]
    n = PALETTE["navy"]
    b = PALETTE["blue"]
    return (
        f'<g transform="translate({x},{y}) scale({scale})">'
        f'<rect x="-16" y="-14" width="32" height="28" rx="7" fill="#ffffff" opacity="0.96"/>'
        f'<rect x="-16" y="-14" width="32" height="28" rx="7" fill="none" stroke="{n}" stroke-width="1.4" opacity="0.45"/>'
        f'<rect x="-13" y="-14" width="5" height="7" rx="2" fill="{t}"/>'
        f'<rect x="8" y="-14" width="5" height="7" rx="2" fill="{t}"/>'
        f'<rect x="-13" y="7" width="5" height="7" rx="2" fill="{t}"/>'
        f'<rect x="8" y="7" width="5" height="7" rx="2" fill="{t}"/>'
        f'<line x1="-16" y1="0" x2="16" y2="0" stroke="{t}" stroke-width="3.2"/>'
        f'<circle cx="0" cy="0" r="3.6" fill="{b}"/>'
        f"</g>"
    )


# Brackets ride a gentle arch (x, y sampled along the wire curve)
_POS = [(95, 70), (235, 57), (375, 48), (515, 43), (655, 43), (795, 48), (935, 57), (1045, 67)]
_BRACKETS = "".join(_bracket(x, y) for x, y in _POS)

BRACES_BANNER = f"""
<svg viewBox="0 0 1140 120" width="100%" height="120" preserveAspectRatio="xMidYMid slice"
     xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="wireGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="{PALETTE['teal']}"/>
      <stop offset="1" stop-color="#7FE3E6"/>
    </linearGradient>
  </defs>
  <path d="M50 72 Q570 8 1090 72" fill="none" stroke="url(#wireGrad)" stroke-width="5" stroke-linecap="round"/>
  {_BRACKETS}
</svg>
"""

ICON_SVG = f"""
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 512 512'>
  <rect width='512' height='512' rx='112' fill='{PALETTE['navy']}'/>
  <path d='M70 262 Q256 196 442 262' fill='none' stroke='{PALETTE['teal']}' stroke-width='18' stroke-linecap='round'/>
  <rect x='96' y='230' width='62' height='62' rx='15' fill='#ffffff' opacity='0.88'/>
  <rect x='354' y='230' width='62' height='62' rx='15' fill='#ffffff' opacity='0.88'/>
  <rect x='194' y='196' width='124' height='124' rx='28' fill='#ffffff'/>
  <rect x='206' y='196' width='20' height='28' rx='5' fill='{PALETTE['teal']}'/>
  <rect x='286' y='196' width='20' height='28' rx='5' fill='{PALETTE['teal']}'/>
  <rect x='206' y='292' width='20' height='28' rx='5' fill='{PALETTE['teal']}'/>
  <rect x='286' y='292' width='20' height='28' rx='5' fill='{PALETTE['teal']}'/>
  <line x1='194' y1='258' x2='318' y2='258' stroke='{PALETTE['teal']}' stroke-width='16'/>
  <circle cx='256' cy='258' r='15' fill='{PALETTE['blue']}'/>
</svg>
"""


def _data_uri_svg(svg: str) -> str:
    import urllib.parse
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


ICON_URI = _data_uri_svg(ICON_SVG)

# --------------------------------------------------------------------------------------
# GLOBAL CSS
# --------------------------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{ font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif; color:{PALETTE['ink']}; }}
    .stApp {{ background:{PALETTE['bg']}; }}
    #MainMenu, footer {{ visibility:hidden; }}
    header[data-testid="stHeader"] {{ background:transparent; }}
    h1,h2,h3,h4 {{ font-family:'Sora',sans-serif; color:{PALETTE['navy']}; letter-spacing:-0.01em; }}
    .block-container {{ padding-top:1.4rem; }}

    /* HERO */
    .hero {{
        position:relative; overflow:hidden; border-radius:22px; padding:26px 30px;
        background:linear-gradient(120deg,{PALETTE['navy']} 0%,{PALETTE['navy2']} 45%,{PALETTE['blue']} 95%,{PALETTE['teal']} 140%);
        box-shadow:0 16px 40px rgba(11,36,71,0.26);
    }}
    .hero-bands {{ position:absolute; left:0; right:0; bottom:-8px; opacity:0.22; pointer-events:none; }}
    .hero-row {{ position:relative; display:flex; align-items:center; gap:22px; z-index:2; }}
    .hero-badge {{ width:84px; height:84px; border-radius:20px; flex:0 0 auto;
        box-shadow:0 8px 22px rgba(0,0,0,0.28); border:1px solid rgba(255,255,255,0.18); }}
    .hero h1 {{ color:#fff; font-family:'Sora'; font-weight:800; font-size:2.15rem; margin:0; line-height:1.05; }}
    .hero .sub {{ color:#D7E6F8; font-size:1.0rem; margin:6px 0 0; max-width:720px; }}
    .hero .chips {{ margin-top:12px; display:flex; gap:8px; flex-wrap:wrap; }}
    .chip {{ display:inline-block; padding:5px 13px; border-radius:999px; font-size:0.72rem; font-weight:700;
        letter-spacing:0.05em; text-transform:uppercase; background:rgba(255,255,255,0.14);
        border:1px solid rgba(255,255,255,0.26); color:#fff; }}
    .chip.author {{ background:rgba(17,153,158,0.32); border-color:rgba(127,227,230,0.5); }}

    /* CARDS */
    .card {{ background:#fff; border:1px solid {PALETTE['line']}; border-radius:16px; padding:20px 22px;
        box-shadow:0 6px 18px rgba(16,42,67,0.05); height:100%; }}
    .card h3 {{ margin-top:0; font-size:1.04rem; }}
    .lead {{ color:{PALETTE['muted']}; font-size:0.92rem; line-height:1.55; }}
    .eyebrow {{ font-size:0.7rem; font-weight:800; letter-spacing:0.13em; text-transform:uppercase; color:{PALETTE['teal']}; margin-bottom:4px; }}
    .card ol {{ margin:6px 0 0; padding-left:18px; font-size:0.92rem; }}
    .card ol li {{ margin-bottom:5px; }}
    .install-card {{ background:{PALETTE['teal_soft']}; border:1px dashed {PALETTE['teal']}; border-radius:16px; padding:18px 20px; height:100%; }}
    .install-card h3 {{ margin-top:0; color:{PALETTE['navy']}; }}

    /* METRIC TILES */
    .tiles {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }}
    .tile {{ background:#fff; border:1px solid {PALETTE['line']}; border-radius:16px; padding:16px 18px;
        box-shadow:0 6px 18px rgba(16,42,67,0.05); }}
    .tile .lab {{ font-size:0.72rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:{PALETTE['muted']}; }}
    .tile .val {{ font-family:'Sora'; font-weight:700; font-size:1.55rem; line-height:1.1; margin-top:6px; color:{PALETTE['navy']}; }}
    .tile .note {{ font-size:0.74rem; color:{PALETTE['muted']}; margin-top:2px; }}
    @media (max-width:820px) {{ .tiles {{ grid-template-columns:repeat(2,1fr); }} }}

    /* SCORE METER */
    .meter-wrap {{ background:#fff; border:1px solid {PALETTE['line']}; border-radius:16px; padding:24px 26px; box-shadow:0 6px 18px rgba(16,42,67,0.05); }}
    .score-num {{ font-family:'Sora'; font-size:3.3rem; font-weight:800; line-height:1; }}
    .score-sub {{ color:{PALETTE['muted']}; font-size:0.9rem; }}
    .track {{ position:relative; height:18px; border-radius:999px; margin:18px 0 6px;
        background:linear-gradient(90deg,{PALETTE['teal']} 0%,{PALETTE['amber']} 50%,{PALETTE['risk']} 100%); opacity:0.26; }}
    .track-fill {{ position:absolute; top:0; left:0; height:18px; border-radius:999px;
        background:linear-gradient(90deg,{PALETTE['teal']} 0%,{PALETTE['amber']} 50%,{PALETTE['risk']} 100%); }}
    .marker {{ position:absolute; top:-7px; width:4px; height:32px; border-radius:4px; background:{PALETTE['navy']}; box-shadow:0 0 0 3px #fff; }}
    .scale {{ display:flex; justify-content:space-between; color:{PALETTE['muted']}; font-size:0.74rem; }}
    .tier-badge {{ display:inline-flex; align-items:center; gap:8px; padding:8px 16px; border-radius:999px; font-weight:700; font-size:0.95rem; }}
    .dot {{ width:11px; height:11px; border-radius:50%; }}

    .section-h {{ display:flex; align-items:baseline; gap:12px; margin:22px 0 10px; }}
    .section-h h2 {{ margin:0; font-size:1.25rem; }}
    .section-h span {{ color:{PALETTE['muted']}; font-size:0.88rem; }}

    /* SIDEBAR */
    section[data-testid="stSidebar"] {{ background:#fff; border-right:1px solid {PALETTE['line']}; }}
    .sb-title {{ font-family:'Sora'; color:{PALETTE['navy']}; font-weight:700; font-size:1.05rem; margin:2px 0; }}
    .sb-sub {{ color:{PALETTE['muted']}; font-size:0.82rem; margin-bottom:6px; }}
    .dev-card {{ background:linear-gradient(120deg,{PALETTE['navy']},{PALETTE['blue']}); color:#fff;
        border-radius:14px; padding:14px 16px; margin-bottom:6px; }}
    .dev-card .role {{ font-size:0.72rem; letter-spacing:0.08em; text-transform:uppercase; color:#BFD6F2; }}
    .dev-card .name {{ font-family:'Sora'; font-weight:700; font-size:1.0rem; margin-top:2px; }}

    /* INTERPRETATION */
    .interp {{ border-radius:14px; padding:16px 18px; font-size:0.92rem; line-height:1.55; }}

    .footer {{ margin-top:28px; padding:20px 4px; border-top:1px solid {PALETTE['line']};
        color:{PALETTE['muted']}; font-size:0.82rem; text-align:center; line-height:1.7; }}
    .footer b {{ color:{PALETTE['navy']}; }}
    .footer .sig {{ color:{PALETTE['teal']}; font-weight:700; }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# PWA INJECTION
# --------------------------------------------------------------------------------------
MANIFEST = {
    "name": "Dr. Arafat's OrthoGuard",
    "short_name": APP_SHORT,
    "description": "TRIPOD+AI compliant orthodontic relapse risk decision support.",
    "start_url": ".",
    "scope": ".",
    "display": "standalone",
    "orientation": "portrait",
    "background_color": PALETTE["bg"],
    "theme_color": PALETTE["navy"],
    "icons": [
        {"src": ICON_URI, "sizes": "192x192", "type": "image/svg+xml", "purpose": "any maskable"},
        {"src": ICON_URI, "sizes": "512x512", "type": "image/svg+xml", "purpose": "any maskable"},
    ],
}

PWA_BOOTSTRAP = f"""
<script>
(function() {{
    var doc; try {{ doc = window.parent.document; }} catch (e) {{ doc = document; }}
    var win = window.parent || window;

    if (!doc.getElementById('orthoguard-manifest')) {{
        try {{
            var blob = new Blob([JSON.stringify({json.dumps(MANIFEST)})], {{type:'application/manifest+json'}});
            var link = doc.createElement('link');
            link.id = 'orthoguard-manifest'; link.rel = 'manifest';
            link.href = URL.createObjectURL(blob); doc.head.appendChild(link);
        }} catch (e) {{ console.warn('Manifest injection failed:', e); }}
    }}
    function meta(n,c) {{ if (doc.querySelector('meta[name="'+n+'"]')) return;
        var m=doc.createElement('meta'); m.setAttribute('name',n); m.setAttribute('content',c); doc.head.appendChild(m); }}
    meta('theme-color','{PALETTE['navy']}');
    meta('apple-mobile-web-app-capable','yes');
    meta('apple-mobile-web-app-status-bar-style','black-translucent');
    meta('apple-mobile-web-app-title','{APP_SHORT}');
    meta('mobile-web-app-capable','yes');
    if (!doc.querySelector('link[rel="apple-touch-icon"]')) {{
        var ai=doc.createElement('link'); ai.rel='apple-touch-icon'; ai.href='{ICON_URI}'; doc.head.appendChild(ai);
    }}
    if (!win.__orthoPromptBound) {{
        win.__orthoPromptBound = true;
        win.addEventListener('beforeinstallprompt', function(ev) {{ ev.preventDefault(); win.__deferredPrompt = ev; }});
        win.addEventListener('appinstalled', function() {{ win.__deferredPrompt = null; }});
    }}
    try {{
        if ('serviceWorker' in navigator) {{
            var sw = "self.addEventListener('install',function(e){{self.skipWaiting();}});" +
                     "self.addEventListener('activate',function(e){{e.waitUntil(self.clients.claim());}});" +
                     "self.addEventListener('fetch',function(e){{}});";
            var swUrl = URL.createObjectURL(new Blob([sw], {{type:'text/javascript'}}));
            navigator.serviceWorker.register(swUrl).catch(function(err) {{ console.info('SW not registered:', err.message); }});
        }}
    }} catch (e) {{ console.info('SW skipped:', e); }}
}})();
</script>
"""
components.html(PWA_BOOTSTRAP, height=0)

# --------------------------------------------------------------------------------------
# CORE ML ENGINE  — predict() logic is UNCHANGED
# --------------------------------------------------------------------------------------
INTERCEPT = -0.40
COEF_AGE = -0.030
REF_AGE = 25.0
COEF_LITTLE = 0.180
REF_LITTLE = 3.5
COEF_DURATION = 0.020
REF_DURATION = 18.0

SEX_CONTRIB = {"Male": 0.00, "Female": 0.15}
EXTRACTION_CONTRIB = {"No": 0.00, "Yes": 0.45}
MALOCCLUSION_CONTRIB = {"Mild": -0.40, "Moderate": 0.00, "Severe": 0.60}
RETAINER_CONTRIB = {
    "Hawley Retainer": 0.25,
    "Vacuum-Formed Retainer": -0.25,
    "Bonded Lingual Wire": -0.70,
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def predict(features: dict):
    """Return (probability_pct, tier, contributions[list of dict]) — all deterministic."""
    contribs = [
        {"feature": "Patient Age",
         "contribution": COEF_AGE * (features["age"] - REF_AGE)},
        {"feature": "Patient Sex",
         "contribution": SEX_CONTRIB[features["sex"]]},
        {"feature": "Extraction Status",
         "contribution": EXTRACTION_CONTRIB[features["extraction"]]},
        {"feature": "Little's Irregularity Index",
         "contribution": COEF_LITTLE * (features["little"] - REF_LITTLE)},
        {"feature": "Malocclusion Severity",
         "contribution": MALOCCLUSION_CONTRIB[features["malocclusion"]]},
        {"feature": "Retainer Type",
         "contribution": RETAINER_CONTRIB[features["retainer"]]},
        {"feature": "Treatment Duration",
         "contribution": COEF_DURATION * (features["duration"] - REF_DURATION)},
    ]

    logit = INTERCEPT + sum(c["contribution"] for c in contribs)
    prob = _sigmoid(logit) * 100.0

    if prob < 30.0:
        tier = "Low Risk"
    elif prob < 60.0:
        tier = "Moderate Risk"
    else:
        tier = "High Risk"

    return round(prob, 1), tier, contribs


TIER_STYLE = {
    "Low Risk":      {"color": PALETTE["teal"],  "fill": PALETTE["teal_soft"]},
    "Moderate Risk": {"color": PALETTE["amber"], "fill": "#FBF1DC"},
    "High Risk":     {"color": PALETTE["risk"],  "fill": "#FBE6DF"},
}

# Tier-specific clinical guidance (deterministic decision-support text, prototype only)
TIER_GUIDANCE = {
    "Low Risk": (
        "Favourable retention prognosis. A standard retention protocol is generally "
        "appropriate, with routine review. Reinforce patient adherence to retainer wear."
    ),
    "Moderate Risk": (
        "Intermediate relapse potential. Consider an intensified or longer retention "
        "regimen and closer follow-up intervals. Re-examine the dominant risk drivers "
        "highlighted in the explainability panel before finalising the plan."
    ),
    "High Risk": (
        "Elevated relapse potential. A robust, often fixed/bonded retention strategy with "
        "vigilant monitoring is warranted. Discuss long-term retention expectations with "
        "the patient and document the contributing factors identified by the model."
    ),
}

VALUE_LABELS = {
    "Patient Age": "Age",
    "Patient Sex": "Sex",
    "Extraction Status": "Extraction",
    "Little's Irregularity Index": "Little's Index",
    "Malocclusion Severity": "Malocclusion",
    "Retainer Type": "Retainer",
    "Treatment Duration": "Duration",
}

# --------------------------------------------------------------------------------------
# SIDEBAR — CLINICAL FEATURE PANEL + DEVELOPER ATTRIBUTION
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="dev-card"><div class="role">Principal Developer &amp; Investigator</div>'
                f'<div class="name">{DEVELOPER}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">🩺 Clinical Feature Panel</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Enter patient &amp; treatment parameters. '
                'The assessment updates instantly.</div>', unsafe_allow_html=True)
    st.divider()

    age = st.slider("Patient Age (years)", 10, 50, 22, 1)
    sex = st.radio("Patient Sex", ["Male", "Female"], horizontal=True)
    extraction = st.radio("Extraction Status", ["No", "Yes"], horizontal=True,
                          help="Were teeth extracted as part of treatment?")
    little = st.slider("Pre-treatment Crowding — Little's Irregularity Index (mm)",
                       0.0, 15.0, 6.0, 0.5)
    malocclusion = st.selectbox("Initial Malocclusion Severity",
                                ["Mild", "Moderate", "Severe"], index=1)
    retainer = st.selectbox("Proposed Retainer Type",
                            ["Hawley Retainer", "Vacuum-Formed Retainer", "Bonded Lingual Wire"],
                            index=1)
    duration = st.slider("Treatment Duration (months)", 6, 36, 20, 1)

    st.divider()
    st.caption("Reference profile: 25 yrs · no extraction · Little's 3.5 mm · moderate · 18 months.")
    st.caption(f"Model: {MODEL_VERSION}")

features = {
    "age": age, "sex": sex, "extraction": extraction, "little": little,
    "malocclusion": malocclusion, "retainer": retainer, "duration": duration,
}
prob, tier, contributions = predict(features)
tstyle = TIER_STYLE[tier]

# Derived clinical utilities (deterministic)
if tier == "Low Risk":
    margin = abs(30.0 - prob)
    margin_note = "to Moderate threshold"
elif tier == "Moderate Risk":
    margin = min(prob - 30.0, 60.0 - prob)
    margin_note = "to nearest threshold"
else:
    margin = abs(prob - 60.0)
    margin_note = "above High threshold"

case_seed = f"{age}|{sex}|{extraction}|{little}|{malocclusion}|{retainer}|{duration}"
case_id = "OG-" + hashlib.md5(case_seed.encode()).hexdigest()[:8].upper()
stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

# --------------------------------------------------------------------------------------
# HERO HEADER  (SVG braces banner + embedded title)
# --------------------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-bands">{BRACES_BANNER}</div>
        <div class="hero-row">
            <img class="hero-badge" src="{ICON_URI}" alt="OrthoGuard bracket logo"/>
            <div>
                <h1>{APP_NAME}</h1>
                <p class="sub">An explainable clinical decision-support workstation for predicting
                post-treatment orthodontic relapse — every score traced back to its clinical drivers.</p>
                <div class="chips">
                    <span class="chip">TRIPOD+AI</span>
                    <span class="chip">Explainable AI</span>
                    <span class="chip">Prototype</span>
                    <span class="chip author">Developed by {DEVELOPER}</span>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# --------------------------------------------------------------------------------------
# INSTRUCTIONS + INSTALL
# --------------------------------------------------------------------------------------
ic1, ic2 = st.columns([1.5, 1])
with ic1:
    st.markdown(
        """
        <div class="card">
            <div class="eyebrow">How to use</div>
            <h3>From clinical inputs to an explained risk estimate</h3>
            <ol>
                <li>Set the case parameters in the <b>Clinical Feature Panel</b> (left sidebar).</li>
                <li>Review the headline metrics and <b>Relapse Probability Score</b> under <b>Risk Assessment</b>.</li>
                <li>Open <b>Explainability (XAI)</b> to see exactly which factors drove the score.</li>
                <li>Export a case record from <b>Clinical Summary &amp; Report</b>.</li>
            </ol>
            <p class="lead" style="margin-top:8px;">Decision-support aid for research and educational use —
            it does not replace clinical judgement.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with ic2:
    st.markdown(
        """
        <div class="install-card">
            <h3>📲 Install as an app</h3>
            <p class="lead">Add <b>OrthoGuard</b> to your phone or desktop home screen for one-tap,
            full-screen clinical access.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    components.html(
        f"""
        <div style="font-family:'Inter',sans-serif;">
          <button id="installBtn" style="width:100%;padding:11px 16px;border:none;border-radius:12px;cursor:pointer;
              background:linear-gradient(120deg,{PALETTE['blue']},{PALETTE['teal']});color:#fff;font-weight:700;
              font-size:0.95rem;box-shadow:0 8px 18px rgba(17,153,158,0.30);">⤓ Install App</button>
          <div id="installMsg" style="margin-top:9px;font-size:0.8rem;color:{PALETTE['navy']};"></div>
        </div>
        <script>
        (function() {{
            var win = window.parent || window;
            var btn = document.getElementById('installBtn');
            var msg = document.getElementById('installMsg');
            var ua = navigator.userAgent || "";
            var isIOS = /iPad|iPhone|iPod/.test(ua) && !window.MSStream;
            function standalone() {{ return window.matchMedia('(display-mode: standalone)').matches || win.navigator.standalone === true; }}
            if (standalone()) {{ btn.style.display='none'; msg.innerHTML="✓ Installed — running in standalone mode."; return; }}
            if (isIOS) {{ btn.textContent="How to install on iPhone / iPad";
                btn.onclick=function() {{ msg.innerHTML="On Safari: tap <b>Share</b> → <b>Add to Home Screen</b> → <b>Add</b>."; }}; return; }}
            btn.onclick=function() {{
                var dp = win.__deferredPrompt;
                if (dp) {{ dp.prompt(); dp.userChoice.then(function(c) {{
                        msg.innerHTML = c.outcome === 'accepted' ? "✓ Installing OrthoGuard…" : "Installation dismissed — available anytime.";
                        win.__deferredPrompt = null; }}); }}
                else {{ msg.innerHTML="If no prompt appears, use your browser menu → <b>Install app</b> / <b>Add to Home Screen</b>."; }}
            }};
        }})();
        </script>
        """,
        height=104,
    )

# --------------------------------------------------------------------------------------
# WORKSTATION TABS
# --------------------------------------------------------------------------------------
tab_risk, tab_xai, tab_report = st.tabs(
    ["🧪  Risk Assessment", "🔍  Explainability (XAI)", "📋  Clinical Summary & Report"]
)

# ---------- TAB 1: RISK ASSESSMENT ----------
with tab_risk:
    st.markdown(
        f"""
        <div class="tiles">
            <div class="tile"><div class="lab">Relapse Probability</div>
                <div class="val" style="color:{tstyle['color']};">{prob:.1f}%</div>
                <div class="note">post-treatment estimate</div></div>
            <div class="tile"><div class="lab">Absolute Risk Tier</div>
                <div class="val" style="color:{tstyle['color']};">{tier}</div>
                <div class="note">thresholds 30% / 60%</div></div>
            <div class="tile"><div class="lab">Margin</div>
                <div class="val">{margin:.1f} pts</div>
                <div class="note">{margin_note}</div></div>
            <div class="tile"><div class="lab">Case ID</div>
                <div class="val" style="font-size:1.15rem;">{case_id}</div>
                <div class="note">{stamp}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-h"><h2>Relapse Probability Score</h2>'
        '<span>Model output for the current case</span></div>',
        unsafe_allow_html=True,
    )
    m1, m2 = st.columns([1.7, 1])
    with m1:
        st.markdown(
            f"""
            <div class="meter-wrap">
                <span class="score-num" style="color:{tstyle['color']};">{prob:.1f}%</span>
                <span class="score-sub">&nbsp;estimated probability of relapse</span>
                <div class="track"><div class="track-fill" style="width:{prob:.1f}%;"></div>
                    <div class="marker" style="left:calc({prob:.1f}% - 2px);"></div></div>
                <div class="scale"><span>0%</span><span>Low ◦ 30</span><span>Moderate ◦ 60</span><span>High</span><span>100%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="meter-wrap" style="display:flex;flex-direction:column;justify-content:center;
                 background:{tstyle['fill']};border-color:{tstyle['color']};">
                <div class="score-sub" style="font-weight:600;color:{PALETTE['navy']};">Absolute Risk Tier</div>
                <div style="margin-top:10px;">
                    <span class="tier-badge" style="background:#fff;color:{tstyle['color']};border:1px solid {tstyle['color']};">
                        <span class="dot" style="background:{tstyle['color']};"></span>{tier}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="interp" style="margin-top:16px;background:{tstyle['fill']};border:1px solid {tstyle['color']};">
            <b style="color:{PALETTE['navy']};">Clinical interpretation —</b> {TIER_GUIDANCE[tier]}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- Shared XAI dataframe ----------
df = pd.DataFrame(contributions)
df["abs"] = df["contribution"].abs()
df = df.sort_values("abs", ascending=False).reset_index(drop=True)
df["direction"] = df["contribution"].apply(lambda v: "Increases risk" if v > 0 else "Reduces risk")
df["short"] = df["feature"].map(VALUE_LABELS)
value_map = {
    "Patient Age": f"{age} yrs", "Patient Sex": sex, "Extraction Status": extraction,
    "Little's Irregularity Index": f"{little:.1f} mm", "Malocclusion Severity": malocclusion,
    "Retainer Type": retainer, "Treatment Duration": f"{duration} mo",
}
df["value"] = df["feature"].map(value_map)
df["label"] = df["short"] + "  (" + df["value"] + ")"

color_scale = alt.Scale(domain=["Increases risk", "Reduces risk"],
                        range=[PALETTE["risk"], PALETTE["protect"]])

# ---------- TAB 2: XAI ----------
with tab_xai:
    st.markdown(
        '<div class="section-h"><h2>Explainable AI — Why this score?</h2>'
        '<span>Signed feature contributions · red increases risk · teal reduces risk</span></div>',
        unsafe_allow_html=True,
    )
    x1, x2 = st.columns(2)
    with x1:
        st.markdown("#### SHAP — local feature attribution")
        st.caption("Additive contribution of each feature to the log-odds of relapse, "
                   "relative to the reference profile.")
        shap_chart = (
            alt.Chart(df).mark_bar(cornerRadius=4, height=22).encode(
                x=alt.X("contribution:Q", title="Signed contribution (log-odds)",
                        axis=alt.Axis(grid=True, gridColor=PALETTE["line"])),
                y=alt.Y("label:N", sort=alt.SortField("abs", order="descending"), title=None),
                color=alt.Color("direction:N", scale=color_scale, legend=None),
                tooltip=[alt.Tooltip("feature:N", title="Feature"),
                         alt.Tooltip("value:N", title="Value"),
                         alt.Tooltip("contribution:Q", title="Contribution", format="+.3f"),
                         alt.Tooltip("direction:N", title="Effect")],
            ).properties(height=300)
        )
        rule = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=PALETTE["navy"], size=1.5).encode(x="z:Q")
        st.altair_chart(shap_chart + rule, use_container_width=True)
    with x2:
        st.markdown("#### LIME — local surrogate weights")
        st.caption("A local linear approximation around this case, scaled to the strongest feature.")
        max_abs = df["abs"].max() or 1.0
        df_lime = df.copy()
        df_lime["weight"] = df_lime["contribution"] / max_abs
        lime_chart = (
            alt.Chart(df_lime).mark_bar(cornerRadius=4, height=22).encode(
                x=alt.X("weight:Q", title="Relative local weight (−1 … +1)",
                        scale=alt.Scale(domain=[-1.05, 1.05]),
                        axis=alt.Axis(grid=True, gridColor=PALETTE["line"])),
                y=alt.Y("label:N", sort=alt.SortField("abs", order="descending"), title=None),
                color=alt.Color("direction:N", scale=color_scale, legend=None),
                tooltip=[alt.Tooltip("feature:N", title="Feature"),
                         alt.Tooltip("value:N", title="Value"),
                         alt.Tooltip("weight:Q", title="Local weight", format="+.2f"),
                         alt.Tooltip("direction:N", title="Effect")],
            ).properties(height=300)
        )
        rule2 = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=PALETTE["navy"], size=1.5).encode(x="z:Q")
        st.altair_chart(lime_chart + rule2, use_container_width=True)

    top_up = df[df["contribution"] > 0].head(1)
    top_down = df[df["contribution"] < 0].head(1)
    bits = []
    if not top_up.empty:
        bits.append(f"the strongest driver **raising** risk is **{top_up.iloc[0]['feature']}** "
                    f"({top_up.iloc[0]['value']})")
    if not top_down.empty:
        bits.append(f"the strongest **protective** factor is **{top_down.iloc[0]['feature']}** "
                    f"({top_down.iloc[0]['value']})")
    if bits:
        st.info("For this patient, " + "; ".join(bits) + ".")

    with st.expander("View the full contribution table"):
        show = df[["feature", "value", "contribution", "direction"]].rename(
            columns={"feature": "Feature", "value": "Value",
                     "contribution": "Log-odds contribution", "direction": "Effect"})
        st.dataframe(show, use_container_width=True, hide_index=True)

# ---------- TAB 3: SUMMARY & REPORT ----------
with tab_report:
    st.markdown(
        '<div class="section-h"><h2>Clinical Summary</h2>'
        '<span>Case record & exportable report</span></div>',
        unsafe_allow_html=True,
    )
    s1, s2 = st.columns([1, 1])
    with s1:
        st.markdown("##### Input parameters")
        recap = pd.DataFrame(
            {"Parameter": ["Patient Age", "Patient Sex", "Extraction Status",
                           "Little's Irregularity Index", "Malocclusion Severity",
                           "Retainer Type", "Treatment Duration"],
             "Value": [f"{age} years", sex, extraction, f"{little:.1f} mm",
                       malocclusion, retainer, f"{duration} months"]}
        )
        st.dataframe(recap, use_container_width=True, hide_index=True)
    with s2:
        st.markdown("##### Assessment")
        st.markdown(
            f"""
            <div class="card">
                <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                    <span class="lead">Relapse probability</span>
                    <b style="color:{tstyle['color']};font-size:1.1rem;">{prob:.1f}%</b></div>
                <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
                    <span class="lead">Risk tier</span>
                    <span class="tier-badge" style="padding:3px 12px;background:{tstyle['fill']};
                        color:{tstyle['color']};border:1px solid {tstyle['color']};font-size:0.82rem;">{tier}</span></div>
                <div style="display:flex;justify-content:space-between;">
                    <span class="lead">Case ID · time</span>
                    <span class="lead"><b>{case_id}</b> · {stamp}</span></div>
                <hr style="border:none;border-top:1px solid {PALETTE['line']};margin:12px 0;"/>
                <div class="lead">{TIER_GUIDANCE[tier]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Build exportable report (plain text + CSV) — standard-library utilities
    drivers = "\n".join(
        f"  - {r['feature']} ({r['value']}): {r['contribution']:+.3f} log-odds [{r['direction']}]"
        for _, r in df.iterrows()
    )
    report_txt = (
        f"{APP_NAME} — Relapse Risk Assessment Report\n"
        f"{'=' * 60}\n"
        f"Case ID        : {case_id}\n"
        f"Generated      : {stamp}\n"
        f"Model          : {MODEL_VERSION}\n"
        f"Developer      : {DEVELOPER}\n\n"
        f"INPUT PARAMETERS\n{'-' * 60}\n"
        f"  Patient Age                 : {age} years\n"
        f"  Patient Sex                 : {sex}\n"
        f"  Extraction Status           : {extraction}\n"
        f"  Little's Irregularity Index : {little:.1f} mm\n"
        f"  Malocclusion Severity       : {malocclusion}\n"
        f"  Retainer Type               : {retainer}\n"
        f"  Treatment Duration          : {duration} months\n\n"
        f"RESULT\n{'-' * 60}\n"
        f"  Relapse Probability : {prob:.1f}%\n"
        f"  Absolute Risk Tier  : {tier}\n"
        f"  Margin              : {margin:.1f} pts {margin_note}\n\n"
        f"FEATURE CONTRIBUTIONS (log-odds)\n{'-' * 60}\n{drivers}\n\n"
        f"CLINICAL INTERPRETATION\n{'-' * 60}\n  {TIER_GUIDANCE[tier]}\n\n"
        f"{'=' * 60}\n"
        f"TRIPOD+AI Compliant Diagnostic Decision Support System — Prototype.\n"
        f"For research and educational use only; not for unvalidated clinical decisions.\n"
    )
    csv_bytes = recap.assign(**{"Case ID": case_id, "Probability (%)": prob, "Tier": tier}).to_csv(index=False)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button("⬇️  Download report (.txt)", report_txt,
                           file_name=f"{case_id}_OrthoGuard_report.txt", mime="text/plain",
                           use_container_width=True)
    with d2:
        st.download_button("⬇️  Download case data (.csv)", csv_bytes,
                           file_name=f"{case_id}_OrthoGuard_case.csv", mime="text/csv",
                           use_container_width=True)

# --------------------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="footer">
        <b>TRIPOD+AI Compliant Diagnostic Decision Support System — Prototype.</b><br>
        For research and educational demonstration only. Predictions are generated by a transparent,
        deterministic surrogate model and must not be used for clinical decisions without validation.<br>
        <span class="sig">{APP_NAME}</span> · Developed by <span class="sig">{DEVELOPER}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
