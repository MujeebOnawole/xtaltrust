"""
XtalTrust: Crystal Property & XAI Predictor - Gradio Web Application
"""

import gradio as gr
import warnings
import os
import re
import tempfile
import traceback
import numpy as np

warnings.filterwarnings('ignore')

from config import (
    PROPERTY_NAMES, PROPERTY_LABELS, PROPERTY_UNITS,
    MINERAL_ELEMENTS, METALS, EDGE_TYPES,
    SULFIDE_ANIONS, OXIDE_ANIONS, HALIDE_ANIONS, CARBONATE_MARKERS,
    HEAVY_METALS, CARBONATE_CATIONS,
)
from build_graph import cif_to_graph
from xai_engine import (
    load_ensemble, ensemble_predict, compute_attributions,
    summarize_xai, create_3d_visualization,
)

# ==============================================================================
# CONSTANTS
# ==============================================================================

EV_TO_KJMOL = 96.485  # 1 eV/atom = 96.485 kJ/mol

REFERENCE_MINERALS = [
    {'name': 'Pyrite', 'formula': 'FeS2', 'ef': -0.167, 'class': 'sulfide'},
    {'name': 'Galena', 'formula': 'PbS', 'ef': -0.528, 'class': 'sulfide'},
    {'name': 'Hematite', 'formula': 'Fe2O3', 'ef': -1.462, 'class': 'oxide'},
    {'name': 'Calcite', 'formula': 'CaCO3', 'ef': -2.501, 'class': 'carbonate'},
    {'name': 'Quartz', 'formula': 'SiO2', 'ef': -2.946, 'class': 'silicate'},
    {'name': 'Corundum', 'formula': 'Al2O3', 'ef': -2.967, 'class': 'oxide'},
]

EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_cifs')

EXAMPLE_LABELS = {
    'mp-1143.cif': 'Corundum (Al2O3)',
    'mp-1522.cif': 'Pyrite (FeS2)',
    'mp-19770.cif': 'Hematite (Fe2O3)',
    'mp-21276.cif': 'Galena (PbS)',
    'mp-22862.cif': 'Halite (NaCl)',
    'mp-3953.cif': 'Calcite (CaCO3)',
}

# ==============================================================================
# LOAD MODELS AT STARTUP
# ==============================================================================

print("=" * 60)
print("XtalTrust: Crystal Property & XAI Predictor - Loading Models...")
print("=" * 60)

try:
    MODELS, BEST_MODEL = load_ensemble(device='cpu')
    MODEL_STATUS = f"Loaded {len(MODELS)} ensemble models"
    print(MODEL_STATUS)
except Exception as e:
    MODELS, BEST_MODEL = None, None
    MODEL_STATUS = f"Model loading failed: {e}"
    print(MODEL_STATUS)
    traceback.print_exc()

print("=" * 60)


# ==============================================================================
# CSS
# ==============================================================================

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
:root { --ink:#0f172a; --muted:#475569; --faint:#94a3b8; --line:#cbd5e1; --teal:#0d9488; --aqua:#5eead4; --deep:#134e4a;
        --accept:#0d9488; --check:#4f46e5; --dft:#d97706; --stab:#2563eb; --destab:#dc2626;
        --serif:'Source Serif 4',Georgia,serif; --sans:'IBM Plex Sans',-apple-system,'Segoe UI',sans-serif; }
.gradio-container { max-width: 1360px !important; font-family: var(--sans) !important; background: #f4f7f9 !important; }

/* ---- Header ---- */
.app-header { position: relative; overflow: hidden; background: linear-gradient(100deg, #0f172a 0%, #134e4a 55%, #0d9488 100%) !important;
    border-radius: 14px !important; padding: 30px 36px 26px !important; margin-bottom: 20px !important; border: 1px solid #0d9488;
    box-shadow: 0 10px 36px rgba(13,148,136,0.22); }
.app-header .hdr-grid { display: grid; grid-template-columns: 1fr 230px; gap: 24px; align-items: center; position: relative; z-index: 2; }
.app-header h1 { color: var(--aqua) !important; font-family: var(--serif) !important; font-weight: 600 !important; font-size: 2.7em !important;
    letter-spacing: -0.01em; margin: 0 0 6px 0 !important; text-shadow: 0 0 22px rgba(94,234,212,0.45); }
.app-header .subtitle { color: #d7e6ea !important; font-size: 1.02em !important; line-height: 1.6; margin: 0 0 14px 0 !important; max-width: 720px; }
.app-header .spec { color: #9fd6cf; font-size: 0.86em; margin: 12px 0 0 0; }
.app-header .byline { color: #bfe3dd; font-size: 0.9em; margin: 14px 0 0 0; }
.app-header .byline a, .app-header .gh-btn { color: #0f172a !important; background: var(--aqua); padding: 4px 12px; border-radius: 999px; font-weight: 600; text-decoration: none; margin-left: 8px; font-size: 0.92em; }
.app-header .crystal { width: 100%; height: auto; filter: drop-shadow(0 0 14px rgba(94,234,212,0.35)); }
.flow { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }
.flow .box-plain { background: #f1f5f9; color: var(--ink); padding: 9px 16px; border-radius: 9px; border: 2px solid var(--teal); font-weight: 600; font-size: 0.95em; line-height: 1.35; }
.flow .arrow { color: var(--aqua); font-size: 1.6em; }
.flow .box-glass { background: linear-gradient(135deg, rgba(45,212,191,0.30), rgba(45,212,191,0.12)); color: #fff; padding: 9px 16px; border-radius: 9px;
    border: 2px solid #2dd4bf; box-shadow: 0 0 22px rgba(45,212,191,0.4); font-weight: 600; font-size: 0.95em; line-height: 1.35; }
.pill-row, .pill { display: none; }

/* ---- Triage strip ---- */
.quality-strip { display: flex; align-items: center; gap: 14px; padding: 12px 20px; border-radius: 10px; margin-bottom: 14px; font-size: 0.93em; border: 1px solid; }
.quality-a { background: linear-gradient(90deg,#ecfdf5,#d1fae5); border-color: #6ee7b7; color: #065f46; }
.quality-b { background: linear-gradient(90deg,#eef2ff,#e0e7ff); border-color: #a5b4fc; color: #3730a3; }
.quality-cd { background: linear-gradient(90deg,#fffbeb,#fef3c7); border-color: #fcd34d; color: #92400e; }
.quality-icon { font-size: 1.5em; } .quality-label { font-weight: 700; font-size: 1.05em; }

/* ---- Property cards ---- */
.pred-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
.pred-card { border-radius: 12px; padding: 20px 24px 16px; border: 1px solid var(--line); border-left: 6px solid var(--faint); background: #fff; }
.pred-card.state-a { background: linear-gradient(135deg,#f0fdfa 0%,#ccfbf1 100%); border-color: #99f6e4; border-left-color: var(--accept); }
.pred-card.state-b { background: linear-gradient(135deg,#eef2ff 0%,#e0e7ff 100%); border-color: #c7d2fe; border-left-color: var(--check); }
.pred-card.state-cd { background: linear-gradient(135deg,#fffbeb 0%,#fde68a55 100%); border-color: #fde68a; border-left-color: var(--dft); }
.pred-card .prop-label { font-size: 0.95em; font-weight: 600; color: var(--muted) !important; margin: 0 0 2px 0; }
.pred-card .value { font-family: var(--serif); font-weight: 600; font-size: 3.1em; line-height: 1.05; color: var(--ink) !important; margin: 0; font-variant-numeric: tabular-nums; }
.pred-card .value .unit { font-family: var(--sans); font-size: 0.32em; font-weight: 400; color: var(--muted); margin-left: 4px; }
.pred-card .secondary-value { font-size: 0.9em; color: var(--muted); margin: 2px 0 8px 0; }
.pred-card .meta { font-size: 0.82em; color: var(--muted); margin: 0 0 6px 0; line-height: 1.5; }
.verdict { margin: 8px 0 6px 0; padding-top: 8px; border-top: 1px solid rgba(15,23,42,0.12); font-size: 0.92em; line-height: 1.45; color: var(--ink); }
.verdict b { font-weight: 700; } .verdict-a b { color: #0f766e; } .verdict-b b { color: #4338ca; } .verdict-cd b { color: #b45309; }
.scenario-tag { display: inline-block; padding: 1px 9px; border-radius: 10px; font-size: 0.8em; font-weight: 600; }
.tag-a { background: #ccfbf1; color: #115e59; } .tag-b { background: #e0e7ff; color: #3730a3; } .tag-c { background: #fef3c7; color: #92400e; } .tag-d { background: #fee2e2; color: #991b1b; }
.risk-badge { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; font-size: 0.86em; color: var(--ink); margin-top: 2px; }
.risk-dot { width: 10px; height: 10px; border-radius: 50%; } .risk-dot-low { background: #10b981; } .risk-dot-moderate { background: #f59e0b; } .risk-dot-high { background: #ef4444; }
.mineral-class-badge { display: inline-block; padding: 2px 10px; border-radius: 8px; font-weight: 600; font-size: 0.8em; margin: 4px 8px 0 0; background: rgba(255,255,255,0.7); border: 1px solid var(--line); color: var(--ink); }
.confidence-warning { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 10px; padding: 10px 16px; margin: 8px 0; font-size: 0.86em; color: #92400e; }

/* ---- Stability scale ---- */
.gauge-container { background: #fff; border-radius: 12px; padding: 18px 24px 62px; border: 1px solid var(--line); margin-bottom: 14px; }
.gauge-container h3 { margin: 0 0 2px 0; font-size: 1em; font-weight: 600; color: var(--ink); }
.gauge-hint { font-size: 0.82em; color: var(--muted); margin: 0 0 16px 0; }
.gauge-bar { position: relative; height: 24px; border-radius: 12px; background: linear-gradient(to right,#fca5a5 0%,#fdba74 22%,#fde68a 40%,#86efac 65%,#2dd4bf 100%); }
.gauge-tick { position: absolute; top: 0; width: 1px; height: 24px; background: rgba(15,23,42,0.35); }
.gauge-tick-label { position: absolute; top: 30px; font-size: 0.72em; color: var(--muted); transform: translateX(-50%); white-space: nowrap; line-height: 1.25; text-align: center; }
.gauge-needle { position: absolute; top: -8px; width: 4px; height: 40px; background: var(--ink); border-radius: 2px; z-index: 10; transform: translateX(-50%); }
.gauge-needle-label { position: absolute; top: -36px; font-size: 0.82em; font-weight: 700; color: #fff; transform: translateX(-50%); white-space: nowrap; background: var(--ink); padding: 4px 12px; border-radius: 8px; z-index: 11; }
.gauge-needle-label::after { content: ''; position: absolute; bottom: -5px; left: 50%; transform: translateX(-50%); border-left: 5px solid transparent; border-right: 5px solid transparent; border-top: 5px solid var(--ink); }
.gauge-endpoints { display: flex; justify-content: space-between; font-size: 0.78em; color: var(--faint); margin-top: 56px; }

/* ---- Interpretation, attribution split, tables ---- */
.interp-box { border-radius: 10px; padding: 12px 16px; margin: 8px 0; border-left: 5px solid; font-size: 0.92em; line-height: 1.5; }
.interp-good { background: #ecfdf5; border-color: #10b981; } .interp-moderate { background: #fffbeb; border-color: #f59e0b; } .interp-caution { background: #fef2f2; border-color: #ef4444; } .interp-elec { background: #f5f3ff; border-color: #8b5cf6; }
.xai-bar-container { background: #fff; border-radius: 12px; padding: 16px 22px; border: 1px solid var(--line); margin: 12px 0; }
.xai-bar-container h3 { margin: 0 0 10px 0; font-size: 1em; font-weight: 600; color: var(--ink); }
.xai-stacked-bar { display: flex; height: 16px; border-radius: 8px; overflow: hidden; }
.xai-metal-seg { background: #f97316; } .xai-nonmetal-seg { background: #0ea5e9; }
.xai-bar-legend { display: flex; gap: 20px; margin-top: 8px; font-size: 0.84em; color: var(--muted); }
.xai-bar-legend span::before { content: ''; display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
.legend-metal::before { background: #f97316; } .legend-nonmetal::before { background: #0ea5e9; }
.attr-table { width: 100%; border-collapse: separate; border-spacing: 0; margin: 10px 0; font-size: 0.9em; background: #fff; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.attr-table thead th { background: linear-gradient(90deg,#0f172a,#134e4a) !important; color: #ccfbf1 !important; padding: 10px 12px; text-align: left; font-weight: 600; font-size: 0.86em; }
.attr-table tbody td { padding: 8px 12px; border-bottom: 1px solid #eef2f6; font-variant-numeric: tabular-nums; }
.attr-table tbody tr:last-child td { border-bottom: none; } .attr-table tbody tr:hover { background: #f0fdfa; }
.stab-text { color: var(--stab); font-weight: 700; } .destab-text { color: var(--destab); font-weight: 700; }
.type-metal, .type-nonmetal { display: inline-block; padding: 1px 9px; border-radius: 8px; font-size: 0.84em; font-weight: 600; }
.type-metal { background: #ffedd5; color: #9a3412; } .type-nonmetal { background: #e0f2fe; color: #075985; }
.struct-card { background: #fff; border: 1px solid var(--line); border-top: 4px solid var(--teal); border-radius: 12px; padding: 16px 20px; margin: 8px 0; }
.struct-card .formula { font-family: var(--serif); font-size: 1.9em; font-weight: 600; color: var(--ink); margin: 0 0 10px 0; }
.struct-grid { display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; font-size: 0.88em; }
.struct-grid .label { color: var(--muted); } .struct-grid .val { font-weight: 600; color: var(--ink); }

/* ---- Welcome, author card, footer ---- */
.welcome-box { display: grid; grid-template-columns: 170px 1fr; gap: 26px; align-items: center; padding: 30px 34px; color: var(--muted);
    border: 1px solid #99f6e4; background: linear-gradient(135deg,#f0fdfa,#fff); border-radius: 14px; margin: 10px 0; line-height: 1.6; }
.welcome-box h2 { color: var(--ink); margin: 0 0 8px 0; font-family: var(--serif); font-size: 1.6em; font-weight: 600; }
.welcome-box p { margin: 4px 0; font-size: 0.97em; } .welcome-box svg { width: 100%; height: auto; }
.author-card { background: linear-gradient(135deg,#0f172a,#134e4a); color: #d7e6ea; border-radius: 14px; padding: 20px 26px; margin-top: 16px; border: 1px solid #0d9488; }
.author-card b { color: var(--aqua); font-size: 1.05em; } .author-card a { color: var(--aqua); font-weight: 600; }
.author-card p { margin: 4px 0; font-size: 0.92em; line-height: 1.55; }
.model-footer { text-align: center; font-size: 0.8em; color: var(--muted); margin-top: 10px; padding: 12px 0; border-top: 1px solid var(--line); }
.model-footer a { color: var(--teal); font-weight: 600; }
:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }

/* ---- Illustrated layout (v2) ---- */
.gradio-container { background-color: #eef4f6 !important;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='90' height='90'%3E%3Cg fill='none' stroke='%230d9488' stroke-opacity='.10' stroke-width='1.2'%3E%3Cpath d='M12 30h26v26H12zM26 18h26v26M12 30l14-12M38 30l14-12M38 56l14-12'/%3E%3C/g%3E%3Cg fill='%230d9488' fill-opacity='.14'%3E%3Ccircle cx='12' cy='30' r='2.6'/%3E%3Ccircle cx='38' cy='56' r='2.6'/%3E%3Ccircle cx='52' cy='18' r='2.6'/%3E%3C/g%3E%3Cg fill='%234f46e5' fill-opacity='.14'%3E%3Ccircle cx='25' cy='43' r='2.6'/%3E%3Ccircle cx='70' cy='70' r='2.6'/%3E%3C/g%3E%3C/svg%3E") !important; }
.topbar { display: flex; justify-content: space-between; align-items: center; background: #fff; border: 1px solid #d3e3e6; border-radius: 14px 14px 0 0; padding: 10px 22px; }
.topbar .brand { font-family: var(--serif); font-size: 1.35em; font-weight: 600; color: var(--ink); }
.topbar .brand-mark { color: var(--teal); }
.topbar-right { display: flex; align-items: center; gap: 14px; font-size: 0.88em; color: var(--muted); }
.topbar .gh-btn { background: var(--ink); color: #fff !important; padding: 5px 14px; border-radius: 8px; font-weight: 600; text-decoration: none; }
.hero { position: relative; height: 230px; overflow: hidden; border-left: 1px solid #0d9488; border-right: 1px solid #0d9488; }
.hero-scene { position: absolute; inset: 0; width: 100%; height: 100%; }
.hero-text { position: relative; z-index: 2; text-align: center; padding-top: 38px; }
.hero-text h1 { color: #fff !important; font-family: var(--serif) !important; font-weight: 600 !important; font-size: 3.2em !important; margin: 0 0 6px 0 !important; text-shadow: 0 2px 14px rgba(8,47,73,0.65); }
.hero-text .subtitle { color: #e6fbf7 !important; font-size: 1.08em !important; max-width: 640px; margin: 0 auto !important; line-height: 1.55; text-shadow: 0 1px 8px rgba(8,47,73,0.7); }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; background: #fff; border: 1px solid #d3e3e6; border-top: none; border-radius: 0 0 14px 14px; margin-bottom: 8px; }
.step { display: flex; align-items: center; gap: 14px; padding: 16px 22px; border-right: 1px solid #e3eef0; }
.step:last-child { border-right: none; }
.step-ic svg { width: 46px; height: 46px; flex: none; }
.step b { color: var(--ink); font-size: 1em; } .step p { margin: 2px 0 0 0; color: var(--muted); font-size: 0.86em; line-height: 1.4; }
.app-header { display: none; }
.spec { color: var(--muted); font-size: 0.86em; margin: 4px 4px 16px; }
/* tabs and examples */
.gradio-container button[role="tab"] { font-weight: 600; font-size: 1.02em; }
.gradio-container button[role="tab"].selected { color: var(--teal) !important; border-bottom: 3px solid var(--teal) !important; }
.gradio-container .gallery-item, .gradio-container .examples button { border: 2px solid #99f6e4 !important; border-radius: 12px !important; background: linear-gradient(135deg,#f0fdfa,#fff) !important; font-weight: 600; }
.gradio-container .gallery-item:hover { border-color: var(--teal) !important; transform: translateY(-2px); }
.gradio-container button.primary { background: linear-gradient(90deg,#0d9488,#2dd4bf) !important; border: none !important; box-shadow: 0 4px 14px rgba(13,148,136,0.35) !important; }
.gradio-container button.primary:hover { box-shadow: 0 6px 18px rgba(13,148,136,0.5) !important; }
@media (max-width: 760px) { .steps { grid-template-columns: 1fr; } .step { border-right: none; border-bottom: 1px solid #e3eef0; } .hero-text h1 { font-size: 2.3em !important; } }

/* ---- Readability pass (contrast and sizes) ---- */
.gradio-container { font-size: 16px; color: var(--ink); }
.hero { height: 250px; }
.hero-text { padding-top: 30px; }
.hero-text h1 { font-size: 3.4em !important; }
.hero-text .subtitle { display: inline-block; background: rgba(8,47,73,0.72); padding: 12px 22px; border-radius: 12px; max-width: 700px;
    font-size: 1.12em !important; font-weight: 500; color: #ffffff !important; text-shadow: none; box-shadow: 0 6px 24px rgba(0,0,0,0.25); }
.topbar .brand { font-size: 1.5em; } .topbar-right { font-size: 0.95em; color: #334155; }
.step b { font-size: 1.08em; } .step p { font-size: 0.95em; color: #3b4a5c; }
.spec { font-size: 0.95em; color: #334155; background: rgba(255,255,255,0.75); border-radius: 8px; padding: 8px 14px; display: block; }
/* author card: force light text on the dark panel (Gradio paragraph colours otherwise win) */
.author-card, .author-card p, .author-card span { color: #e2f1f3 !important; font-size: 1em !important; }
.author-card b { color: #5eead4 !important; font-size: 1.15em !important; }
.author-card a { color: #5eead4 !important; text-decoration: underline; }
.model-footer, .model-footer * { color: #334155 !important; font-size: 0.9em; }
.model-footer a { color: #0f766e !important; }
/* result panels: stronger text colours and larger body text */
.pred-card .meta, .pred-card .secondary-value, .pred-card .prop-label { color: #334155 !important; font-size: 0.95em; }
.verdict { font-size: 1.02em; color: #0f172a !important; }
.interp-box, .interp-box * { color: #1e293b !important; font-size: 0.98em; }
.struct-grid, .struct-grid .label { font-size: 0.95em; } .struct-grid .label { color: #475569 !important; }
.attr-table { font-size: 0.97em; } .attr-table tbody td { color: #1e293b; }
.gauge-tick-label { font-size: 0.8em; color: #334155; } .gauge-hint, .gauge-endpoints { color: #475569; font-size: 0.88em; }
.xai-bar-legend { color: #334155; font-size: 0.92em; }
.welcome-box, .welcome-box p { color: #334155 !important; font-size: 1.02em; } .welcome-box h2 { color: #0f172a !important; }
.gradio-container h2, .gradio-container h3 { color: var(--ink); }
.gradio-container label span, .gradio-container .label-wrap { font-size: 0.98em; }
.gradio-container .prose, .gradio-container .prose p, .gradio-container .prose li { color: #1e293b; font-size: 1rem; }
"""


# ==============================================================================
# HTML GENERATORS
# ==============================================================================

def make_header_html():
    return """
    <div class="topbar"><div class="brand"><span class="brand-mark">&#9670;</span> XtalTrust</div>
        <div class="topbar-right"><span class="who">Abdulmujeeb T. Onawole</span>
        <a class="gh-btn" href="https://github.com/MujeebOnawole/xtaltrust" target="_blank" rel="noopener">GitHub</a></div></div>
    <div class="hero"><svg class="hero-scene" viewBox="0 0 1200 200" preserveAspectRatio="xMidYMax slice" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><defs><linearGradient id="bgc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#082f49"/><stop offset=".55" stop-color="#0b5563"/><stop offset="1" stop-color="#0d9488"/></linearGradient><linearGradient id="ray" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ccfbf1" stop-opacity=".30"/><stop offset="1" stop-color="#ccfbf1" stop-opacity="0"/></linearGradient></defs><rect width="1200" height="200" fill="url(#bgc)"/><polygon points="60,0 120,0 320,200 210,200" fill="url(#ray)"/><polygon points="300,0 360,0 560,200 450,200" fill="url(#ray)"/><polygon points="560,0 620,0 820,200 710,200" fill="url(#ray)"/><polygon points="820,0 880,0 1080,200 970,200" fill="url(#ray)"/><polygon points="1060,0 1120,0 1320,200 1210,200" fill="url(#ray)"/><circle cx="683" cy="53" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="118" cy="33" r="2" fill="#bff7ee" fill-opacity="0.4"/><circle cx="138" cy="144" r="3" fill="#bff7ee" fill-opacity="0.25"/><circle cx="196" cy="126" r="5" fill="#bff7ee" fill-opacity="0.25"/><circle cx="512" cy="38" r="5" fill="#bff7ee" fill-opacity="0.25"/><circle cx="1178" cy="46" r="3" fill="#bff7ee" fill-opacity="0.55"/><circle cx="146" cy="116" r="2" fill="#bff7ee" fill-opacity="0.25"/><circle cx="115" cy="49" r="4" fill="#bff7ee" fill-opacity="0.4"/><circle cx="315" cy="45" r="4" fill="#bff7ee" fill-opacity="0.55"/><circle cx="390" cy="41" r="3" fill="#bff7ee" fill-opacity="0.4"/><circle cx="219" cy="31" r="2" fill="#bff7ee" fill-opacity="0.55"/><circle cx="441" cy="142" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="973" cy="131" r="4" fill="#bff7ee" fill-opacity="0.4"/><circle cx="528" cy="61" r="3" fill="#bff7ee" fill-opacity="0.25"/><circle cx="634" cy="149" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="939" cy="88" r="2" fill="#bff7ee" fill-opacity="0.25"/><circle cx="1068" cy="122" r="3" fill="#bff7ee" fill-opacity="0.4"/><circle cx="331" cy="140" r="5" fill="#bff7ee" fill-opacity="0.25"/><circle cx="178" cy="95" r="4" fill="#bff7ee" fill-opacity="0.55"/><circle cx="737" cy="142" r="5" fill="#bff7ee" fill-opacity="0.25"/><circle cx="211" cy="84" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="153" cy="30" r="4" fill="#bff7ee" fill-opacity="0.55"/><circle cx="932" cy="87" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="730" cy="20" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="364" cy="44" r="5" fill="#bff7ee" fill-opacity="0.25"/><circle cx="466" cy="88" r="3" fill="#bff7ee" fill-opacity="0.55"/><circle cx="527" cy="116" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="185" cy="57" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="1145" cy="86" r="3" fill="#bff7ee" fill-opacity="0.4"/><circle cx="1146" cy="86" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="799" cy="74" r="3" fill="#bff7ee" fill-opacity="0.25"/><circle cx="380" cy="53" r="3" fill="#bff7ee" fill-opacity="0.55"/><circle cx="497" cy="18" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="393" cy="82" r="4" fill="#bff7ee" fill-opacity="0.25"/><circle cx="318" cy="122" r="4" fill="#bff7ee" fill-opacity="0.55"/><circle cx="1179" cy="96" r="3" fill="#bff7ee" fill-opacity="0.55"/><circle cx="1075" cy="28" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="1165" cy="115" r="5" fill="#bff7ee" fill-opacity="0.4"/><circle cx="827" cy="41" r="5" fill="#bff7ee" fill-opacity="0.55"/><circle cx="840" cy="30" r="3" fill="#bff7ee" fill-opacity="0.25"/><g opacity="0.95"><path d="M150.0,55.0L196.0,55.0L196.0,101.0L150.0,101.0ZM170.7,36.599999999999994L216.7,36.599999999999994L216.7,82.6L170.7,82.6ZM150,55L171,37M196,55L217,37M196,101L217,83M150,101L171,83" stroke="#a5f3fc" stroke-opacity=".6" stroke-width="1.6" fill="none"/><circle cx="150" cy="55" r="5.1" fill="#5eead4"/><circle cx="196" cy="55" r="5.1" fill="#5eead4"/><circle cx="196" cy="101" r="5.1" fill="#5eead4"/><circle cx="150" cy="101" r="5.1" fill="#5eead4"/><circle cx="171" cy="37" r="5.1" fill="#5eead4"/><circle cx="217" cy="37" r="5.1" fill="#5eead4"/><circle cx="217" cy="83" r="5.1" fill="#5eead4"/><circle cx="171" cy="83" r="5.1" fill="#5eead4"/><circle cx="183" cy="69" r="7.8" fill="#fbbf24"/><circle cx="173" cy="78" r="5.1" fill="#818cf8"/><circle cx="194" cy="60" r="5.1" fill="#818cf8"/><circle cx="160" cy="69" r="5.1" fill="#818cf8"/><circle cx="206" cy="69" r="5.1" fill="#818cf8"/><circle cx="183" cy="46" r="5.1" fill="#818cf8"/><circle cx="183" cy="92" r="5.1" fill="#818cf8"/></g><g opacity="0.95"><path d="M1010.0,40.0L1062.0,40.0L1062.0,92.0L1010.0,92.0ZM1033.4,19.2L1085.4,19.2L1085.4,71.2L1033.4,71.2ZM1010,40L1033,19M1062,40L1085,19M1062,92L1085,71M1010,92L1033,71" stroke="#a5f3fc" stroke-opacity=".6" stroke-width="1.6" fill="none"/><circle cx="1010" cy="40" r="5.7" fill="#5eead4"/><circle cx="1062" cy="40" r="5.7" fill="#5eead4"/><circle cx="1062" cy="92" r="5.7" fill="#5eead4"/><circle cx="1010" cy="92" r="5.7" fill="#5eead4"/><circle cx="1033" cy="19" r="5.7" fill="#5eead4"/><circle cx="1085" cy="19" r="5.7" fill="#5eead4"/><circle cx="1085" cy="71" r="5.7" fill="#5eead4"/><circle cx="1033" cy="71" r="5.7" fill="#5eead4"/><circle cx="1048" cy="56" r="8.8" fill="#fbbf24"/><circle cx="1036" cy="66" r="5.7" fill="#818cf8"/><circle cx="1059" cy="45" r="5.7" fill="#818cf8"/><circle cx="1022" cy="56" r="5.7" fill="#818cf8"/><circle cx="1074" cy="56" r="5.7" fill="#818cf8"/><circle cx="1048" cy="30" r="5.7" fill="#818cf8"/><circle cx="1048" cy="82" r="5.7" fill="#818cf8"/></g><g opacity="0.55"><path d="M330.0,35.0L356.0,35.0L356.0,61.0L330.0,61.0ZM341.7,24.6L367.7,24.6L367.7,50.6L341.7,50.6ZM330,35L342,25M356,35L368,25M356,61L368,51M330,61L342,51" stroke="#a5f3fc" stroke-opacity=".6" stroke-width="1.6" fill="none"/><circle cx="330" cy="35" r="2.9" fill="#5eead4"/><circle cx="356" cy="35" r="2.9" fill="#5eead4"/><circle cx="356" cy="61" r="2.9" fill="#5eead4"/><circle cx="330" cy="61" r="2.9" fill="#5eead4"/><circle cx="342" cy="25" r="2.9" fill="#5eead4"/><circle cx="368" cy="25" r="2.9" fill="#5eead4"/><circle cx="368" cy="51" r="2.9" fill="#5eead4"/><circle cx="342" cy="51" r="2.9" fill="#5eead4"/><circle cx="349" cy="43" r="4.4" fill="#fbbf24"/><circle cx="343" cy="48" r="2.9" fill="#818cf8"/><circle cx="355" cy="38" r="2.9" fill="#818cf8"/><circle cx="336" cy="43" r="2.9" fill="#818cf8"/><circle cx="362" cy="43" r="2.9" fill="#818cf8"/><circle cx="349" cy="30" r="2.9" fill="#818cf8"/><circle cx="349" cy="56" r="2.9" fill="#818cf8"/></g><g opacity="0.6"><path d="M880.0,60.0L910.0,60.0L910.0,90.0L880.0,90.0ZM893.5,48.0L923.5,48.0L923.5,78.0L893.5,78.0ZM880,60L894,48M910,60L924,48M910,90L924,78M880,90L894,78" stroke="#a5f3fc" stroke-opacity=".6" stroke-width="1.6" fill="none"/><circle cx="880" cy="60" r="3.3" fill="#5eead4"/><circle cx="910" cy="60" r="3.3" fill="#5eead4"/><circle cx="910" cy="90" r="3.3" fill="#5eead4"/><circle cx="880" cy="90" r="3.3" fill="#5eead4"/><circle cx="894" cy="48" r="3.3" fill="#5eead4"/><circle cx="924" cy="48" r="3.3" fill="#5eead4"/><circle cx="924" cy="78" r="3.3" fill="#5eead4"/><circle cx="894" cy="78" r="3.3" fill="#5eead4"/><circle cx="902" cy="69" r="5.1" fill="#fbbf24"/><circle cx="895" cy="75" r="3.3" fill="#818cf8"/><circle cx="908" cy="63" r="3.3" fill="#818cf8"/><circle cx="887" cy="69" r="3.3" fill="#818cf8"/><circle cx="917" cy="69" r="3.3" fill="#818cf8"/><circle cx="902" cy="54" r="3.3" fill="#818cf8"/><circle cx="902" cy="84" r="3.3" fill="#818cf8"/></g><polygon points="-10,200 -10,114 4,92 4,200" fill="#818cf8"/><polygon points="4,200 4,92 18,114 18,200" fill="#4338ca"/><polyline points="4,200 4,92" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="14,200 14,170 26,150 26,200" fill="#a5b4fc"/><polygon points="26,200 26,150 39,170 39,200" fill="#4f46e5"/><polyline points="26,200 26,150" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="34,200 34,167 50,141 50,200" fill="#67e8f9"/><polygon points="50,200 50,141 67,167 67,200" fill="#0e7490"/><polyline points="50,200 50,141" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="57,200 57,138 70,117 70,200" fill="#a5b4fc"/><polygon points="70,200 70,117 83,138 83,200" fill="#4f46e5"/><polyline points="70,200 70,117" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="74,200 74,155 92,125 92,200" fill="#5eead4"/><polygon points="92,200 92,125 111,155 111,200" fill="#115e59"/><polyline points="92,200 92,125" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="100,200 100,109 118,79 118,200" fill="#67e8f9"/><polygon points="118,200 118,79 137,109 137,200" fill="#0e7490"/><polyline points="118,200 118,79" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="132,200 132,127 154,91 154,200" fill="#5eead4"/><polygon points="154,200 154,91 177,127 177,200" fill="#115e59"/><polyline points="154,200 154,91" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="171,200 171,168 190,138 190,200" fill="#a5b4fc"/><polygon points="190,200 190,138 209,168 209,200" fill="#4f46e5"/><polyline points="190,200 190,138" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="200,200 200,167 213,146 213,200" fill="#818cf8"/><polygon points="213,200 213,146 226,167 226,200" fill="#4338ca"/><polyline points="213,200 213,146" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="221,200 221,137 243,102 243,200" fill="#67e8f9"/><polygon points="243,200 243,102 265,137 265,200" fill="#0e7490"/><polyline points="243,200 243,102" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="256,200 256,142 279,105 279,200" fill="#a5b4fc"/><polygon points="279,200 279,105 302,142 302,200" fill="#4f46e5"/><polyline points="279,200 279,105" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="293,200 293,142 314,108 314,200" fill="#67e8f9"/><polygon points="314,200 314,108 335,142 335,200" fill="#0e7490"/><polyline points="314,200 314,108" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="328,200 328,119 352,81 352,200" fill="#67e8f9"/><polygon points="352,200 352,81 376,119 376,200" fill="#0e7490"/><polyline points="352,200 352,81" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="870,200 870,107 889,77 889,200" fill="#2dd4bf"/><polygon points="889,200 889,77 908,107 908,200" fill="#0f766e"/><polyline points="889,200 889,77" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="904,200 904,135 928,97 928,200" fill="#67e8f9"/><polygon points="928,200 928,97 951,135 951,200" fill="#0e7490"/><polyline points="928,200 928,97" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="942,200 942,126 960,97 960,200" fill="#818cf8"/><polygon points="960,200 960,97 978,126 978,200" fill="#4338ca"/><polyline points="960,200 960,97" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="973,200 973,157 988,134 988,200" fill="#67e8f9"/><polygon points="988,200 988,134 1002,157 1002,200" fill="#0e7490"/><polyline points="988,200 988,134" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="993,200 993,109 1007,87 1007,200" fill="#a5b4fc"/><polygon points="1007,200 1007,87 1021,109 1021,200" fill="#4f46e5"/><polyline points="1007,200 1007,87" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1017,200 1017,126 1036,96 1036,200" fill="#2dd4bf"/><polygon points="1036,200 1036,96 1054,126 1054,200" fill="#0f766e"/><polyline points="1036,200 1036,96" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1049,200 1049,145 1066,118 1066,200" fill="#67e8f9"/><polygon points="1066,200 1066,118 1083,145 1083,200" fill="#0e7490"/><polyline points="1066,200 1066,118" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1073,200 1073,128 1096,90 1096,200" fill="#fbbf24"/><polygon points="1096,200 1096,90 1120,128 1120,200" fill="#b45309"/><polyline points="1096,200 1096,90" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1110,200 1110,119 1128,90 1128,200" fill="#2dd4bf"/><polygon points="1128,200 1128,90 1146,119 1146,200" fill="#0f766e"/><polyline points="1128,200 1128,90" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1140,200 1140,154 1154,132 1154,200" fill="#a5b4fc"/><polygon points="1154,200 1154,132 1167,154 1167,200" fill="#4f46e5"/><polyline points="1154,200 1154,132" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1156,200 1156,152 1180,114 1180,200" fill="#a5b4fc"/><polygon points="1180,200 1180,114 1203,152 1203,200" fill="#4f46e5"/><polyline points="1180,200 1180,114" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="1192,200 1192,126 1214,92 1214,200" fill="#a5b4fc"/><polygon points="1214,200 1214,92 1235,126 1235,200" fill="#4f46e5"/><polyline points="1214,200 1214,92" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="330,200 330,169 341,151 341,200" fill="#2dd4bf"/><polygon points="341,200 341,151 352,169 352,200" fill="#0f766e"/><polyline points="341,200 341,151" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="340,200 340,153 362,117 362,200" fill="#67e8f9"/><polygon points="362,200 362,117 385,153 385,200" fill="#0e7490"/><polyline points="362,200 362,117" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="378,200 378,138 389,120 389,200" fill="#a5b4fc"/><polygon points="389,200 389,120 400,138 400,200" fill="#4f46e5"/><polyline points="389,200 389,120" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="393,200 393,129 416,92 416,200" fill="#5eead4"/><polygon points="416,200 416,92 439,129 439,200" fill="#115e59"/><polyline points="416,200 416,92" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="790,200 790,125 802,107 802,200" fill="#a5b4fc"/><polygon points="802,200 802,107 813,125 813,200" fill="#4f46e5"/><polyline points="802,200 802,107" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="801,200 801,106 818,78 818,200" fill="#67e8f9"/><polygon points="818,200 818,78 836,106 836,200" fill="#0e7490"/><polyline points="818,200 818,78" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="824,200 824,168 843,138 843,200" fill="#67e8f9"/><polygon points="843,200 843,138 862,168 862,200" fill="#0e7490"/><polyline points="843,200 843,138" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/><polygon points="858,200 858,151 881,114 881,200" fill="#5eead4"/><polygon points="881,200 881,114 904,151 904,200" fill="#115e59"/><polyline points="881,200 881,114" stroke="#ffffff" stroke-opacity=".35" stroke-width="1" fill="none"/></svg>
        <div class="hero-text"><h1>XtalTrust</h1>
        <p class="subtitle">Predict a crystal's formation energy and band gap, see which atoms drive each value, and learn which predictions to accept and which to send to DFT.</p></div></div>
    <div class="steps"><div class="step"><div class="step-ic"><svg viewBox="0 0 48 48"><path d="M12 4h17l9 9v31H12z" fill="#ccfbf1" stroke="#0d9488" stroke-width="2"/><path d="M29 4v9h9" fill="none" stroke="#0d9488" stroke-width="2"/><text x="24" y="33" font-size="10" font-weight="700" text-anchor="middle" fill="#0f766e">CIF</text></svg></div><div><b>Upload a CIF</b><p>Any ordered inorganic crystal with the 51 supported elements.</p></div></div><div class="step"><div class="step-ic"><svg viewBox="0 0 48 48"><circle cx="24" cy="24" r="19" fill="#ecfdf5" stroke="#0d9488" stroke-width="2"/><path d="M14 25l7 7 13-15" fill="none" stroke="#0d9488" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg></div><div><b>Read the verdict</b><p>Each property is labelled accept, check the explanation, or send to DFT.</p></div></div><div class="step"><div class="step-ic"><svg viewBox="0 0 48 48"><circle cx="14" cy="30" r="8" fill="#60a5fa"/><circle cx="33" cy="16" r="8" fill="#f87171"/><circle cx="35" cy="35" r="5" fill="#bfdbfe"/><path d="M14 30L33 16M14 30L35 35" stroke="#334155" stroke-width="2"/></svg></div><div><b>See why</b><p>Atoms are coloured by how much they raise or lower the value.</p></div></div></div>
    <p class="spec">Relational graph network with four typed bond relations, five-model ensemble, trained on 7,041 Materials Project crystals (formation energy R&sup2; 0.989, band gap MAE 0.315 eV).</p>
    """

def make_welcome_html():
    return """
    <div class="welcome-box">
        <div><svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<g stroke="#5eead4" stroke-opacity=".55" stroke-width="1.6" fill="none"><path d="M40 90H120V170H40Z"/><path d="M80 55H160V135H80Z"/><path d="M40 90L80 55M120 90L160 55M120 170L160 135M40 170L80 135"/></g>
<g stroke="#a5f3fc" stroke-opacity=".8" stroke-width="2.2"><path d="M100 112L80 130M100 112L120 95M100 112L60 112M100 112L140 112M100 112L100 72M100 112L100 152"/></g>
<g fill="#2dd4bf"><circle cx="40" cy="90" r="7"/><circle cx="120" cy="90" r="7"/><circle cx="40" cy="170" r="7"/><circle cx="120" cy="170" r="7"/><circle cx="80" cy="55" r="7"/><circle cx="160" cy="55" r="7"/><circle cx="80" cy="135" r="7"/><circle cx="160" cy="135" r="7"/></g>
<g fill="#818cf8"><circle cx="80" cy="130" r="7"/><circle cx="120" cy="95" r="7"/><circle cx="60" cy="112" r="7"/><circle cx="140" cy="112" r="7"/><circle cx="100" cy="72" r="7"/><circle cx="100" cy="152" r="7"/></g>
<circle cx="100" cy="112" r="12" fill="#fbbf24"/></svg></div>
        <div>
            <h2>Upload a crystal to begin</h2>
            <p>Choose a CIF file on the left and select <b>Predict &amp; Explain</b>. You will get a formation energy and a band gap, a label saying whether each is reliable enough to accept, and the atoms that push each value up or down.</p>
            <p>Not sure where to start? Use one of the example crystals under the upload area, such as calcite (mp-3953).</p>
        </div>
    </div>
    """


def _ef_to_percent(ef):
    pct = (-ef / 3.5) * 100.0
    return max(1, min(99, pct))


def classify_mineral_class(elements):
    """Detect the chemical family of a compound from its element composition.

    Returns a dict with mineral_class and boolean flags for sulfide anions,
    oxide anions, carbonate markers, heavy-metal cations, carbonate-forming
    cations, and arsenic. Used only to label the compound family in the UI.
    """
    elements_set = set(elements)
    non_anion = SULFIDE_ANIONS | OXIDE_ANIONS | HALIDE_ANIONS | {'C', 'N', 'P', 'H'}
    cations = elements_set - non_anion
    anions = elements_set & (SULFIDE_ANIONS | OXIDE_ANIONS | HALIDE_ANIONS)

    result = {
        'mineral_class': 'other',
        'has_sulfide_anion': bool(elements_set & SULFIDE_ANIONS),
        'has_oxide_anion': 'O' in elements_set,
        'has_carbonate': 'C' in elements_set and 'O' in elements_set,
        'has_heavy_metals': bool(cations & HEAVY_METALS),
        'has_carbonate_cations': bool(cations & CARBONATE_CATIONS),
        'has_arsenic': 'As' in elements_set,
    }

    # Classification priority (first match wins)
    if result['has_sulfide_anion'] and result['has_heavy_metals']:
        result['mineral_class'] = 'sulfide'
    elif result['has_sulfide_anion'] and not result['has_heavy_metals']:
        result['mineral_class'] = 'sulfide_other'
    elif result['has_carbonate'] and result['has_carbonate_cations']:
        result['mineral_class'] = 'carbonate'
    elif result['has_oxide_anion'] and not result['has_sulfide_anion']:
        result['mineral_class'] = 'oxide'
    elif anions and anions <= HALIDE_ANIONS:
        result['mineral_class'] = 'halide'
    elif cations and not anions:
        result['mineral_class'] = 'native_metal'
    else:
        result['mineral_class'] = 'other'

    return result


def make_results_html(summary, elements, reduced_formula=""):
    ef = summary['formation_energy_per_atom']
    bg = summary['band_gap']
    ef_val = ef['prediction']
    bg_val = bg['prediction']

    # Unit conversions
    ef_kjmol = ef_val * EV_TO_KJMOL
    bg_kjmol = bg_val * EV_TO_KJMOL

    # Domain-neutral thermodynamic-stability interpretation from formation energy.
    # Formation energy alone sets the stability tier; the compound class is shown
    # separately as chemical context and does not change the tier.
    mineral_info = classify_mineral_class(elements)
    mineral_class = mineral_info['mineral_class']

    if ef_val < -2.5:
        stab_text = "Very high thermodynamic stability"
        stab_detail = (
            "Strongly bound crystal with a formation energy far below the dataset "
            "mean. Expected to be robust and long-lived, a favourable trait for "
            "structural, oxide-electrode, and coating applications."
        )
        risk_label = "Very stable"
        stab_cls, risk_cls, risk_dot = "interp-good", "risk-low", "risk-dot-low"
    elif ef_val < -1.5:
        stab_text = "High thermodynamic stability"
        stab_detail = (
            "Stable crystal under ambient conditions, with a formation energy "
            "below the dataset mean. Suitable where phase durability matters."
        )
        risk_label = "Stable"
        stab_cls, risk_cls, risk_dot = "interp-good", "risk-low", "risk-dot-low"
    elif ef_val < -0.5:
        stab_text = "Moderate thermodynamic stability"
        stab_detail = (
            "Moderately bound crystal with a formation energy near the dataset "
            "mean. Reasonably stable, though more sensitive to processing "
            "conditions than the most stable phases."
        )
        risk_label = "Moderately stable"
        stab_cls, risk_cls, risk_dot = "interp-moderate", "risk-moderate", "risk-dot-moderate"
    else:
        stab_text = "Low thermodynamic stability"
        stab_detail = (
            "Weakly bound crystal with a formation energy above the dataset "
            "mean, comparatively prone to decomposition or transformation. May "
            "be metastable or synthesis-limited."
        )
        risk_label = "Less stable"
        stab_cls, risk_cls, risk_dot = "interp-moderate", "risk-high", "risk-dot-high"

    # Mineral class display labels
    _class_labels = {
        'sulfide': ('Sulfide', 'class-sulfide'),
        'sulfide_other': ('Sulfide', 'class-sulfide'),
        'carbonate': ('Carbonate', 'class-carbonate'),
        'oxide': ('Oxide', 'class-oxide'),
        'halide': ('Halide', 'class-other'),
        'native_metal': ('Native Metal', 'class-other'),
        'other': ('Other', 'class-other'),
    }
    mineral_class_label, mineral_class_css = _class_labels.get(
        mineral_class, ('Other', 'class-other')
    )

    # Band gap interpretation
    if bg_val < 0.1:
        elec_text, elec_detail = "Metallic conductor", "Zero band gap indicates metallic bonding."
    elif bg_val < 1.5:
        elec_text, elec_detail = "Narrow-gap semiconductor", "May enable photocatalytic or electrochemical reactivity."
    elif bg_val < 3.0:
        elec_text, elec_detail = "Wide-gap semiconductor", "Typical of many oxide and sulfide minerals."
    else:
        elec_text, elec_detail = "Electrical insulator", "Strong ionic/covalent bonding. Electrically inert."

    # Scenario tags
    def scenario_tag(s, label):
        return f'<span class="scenario-tag tag-{s.lower()}">{s}: {label}</span>'

    # Confidence warning
    worst_scenario = max(ef['scenario'], bg['scenario'])
    if worst_scenario in ('C', 'D'):
        confidence_html = (
            '<div class="confidence-warning">'
            '<b>Note:</b> High model uncertainty detected. '
            'Physical validation is recommended before using these results for decision-making.'
            '</div>'
        )
    elif worst_scenario == 'B':
        confidence_html = (
            '<div class="confidence-warning">'
            '<b>Note:</b> XAI attributions may not fully align with the prediction direction. '
            'Interpret atom-level explanations with caution.'
            '</div>'
        )
    else:
        confidence_html = ''

    # Gauge
    your_pct = _ef_to_percent(ef_val)
    ticks_html = ""
    for k_, ref in enumerate(REFERENCE_MINERALS):
        pct = _ef_to_percent(ref['ef'])
        drop = "transform:translateY(20px);" if k_ % 2 else ""
        ticks_html += (
            f'<div class="gauge-tick" style="left:{pct}%;"></div>'
            f'<div class="gauge-tick-label" style="left:{pct}%;{drop}">'
            f'{ref["name"]}<br><b>{ref["ef"]:.1f}</b></div>'
        )

    # Metal fraction
    metal_frac = ef['metal_attribution_frac']
    metal_pct = int(metal_frac * 100)
    if metal_frac > 0.6:
        metal_insight = "Metals dominate the stability prediction."
    elif metal_frac < 0.4:
        metal_insight = "Non-metal atoms (anions / network formers) play the larger role."
    else:
        metal_insight = "Metal and non-metal atoms contribute roughly equally."

    # Quality badge: triage per property (accept Scenario A, send the rest to DFT)
    def _triage(name, sc):
        return (f"{name}: accept" if sc == 'A' else f"{name}: send to DFT")
    both_a = ef['scenario'] == 'A' and bg['scenario'] == 'A'
    none_a = ef['scenario'] != 'A' and bg['scenario'] != 'A'
    q_detail = _triage("Formation energy", ef['scenario']) + " &nbsp;&bull;&nbsp; " + _triage("Band gap", bg['scenario'])
    if both_a:
        q_cls, q_icon, q_label = "quality-a", "&#10003;", "Both predictions can be accepted"
    elif none_a:
        q_cls, q_icon, q_label = "quality-cd", "&#9888;", "Both predictions should go to DFT"
    else:
        q_cls, q_icon, q_label = "quality-b", "&#9432;", "Partly reliable: use the per-property labels"

    # Amber border for non-A cards
    def _state(sc):
        return " state-a" if sc == 'A' else (" state-b" if sc == 'B' else " state-cd")
    def _verdict(sc, sigma, unit, rule):
        if sc == 'A':
            return ('verdict-a', '<b>Accept.</b> The five models agree (&sigma; ' + f"{sigma:.3f} {unit}" + ') and the atom attributions point the expected way.')
        if sc == 'B':
            return ('verdict-b', '<b>Check the explanation.</b> The models agree, but the attributions do not point the expected way.')
        return ('verdict-cd', '<b>Send to DFT.</b> The models disagree (&sigma; ' + f"{sigma:.3f} {unit}" + f"; accept below {rule}).")
    ef_warn = _state(ef['scenario']); bg_warn = _state(bg['scenario'])
    ef_vc, ef_vt = _verdict(ef['scenario'], ef['ensemble_std'], 'eV/atom', 'CV 10%')
    bg_vc, bg_vt = _verdict(bg['scenario'], bg['ensemble_std'], 'eV', '0.05 eV')

    html = f"""
    <div class="quality-strip {q_cls}">
        <span class="quality-icon">{q_icon}</span>
        <div>
            <span class="quality-label">{q_label}</span><br>
            <span style="font-size:0.85em;">{q_detail}</span>
        </div>
    </div>

    <div class="pred-grid">
        <div class="pred-card pred-card-ef{ef_warn}">
            <p class="prop-label">Formation Energy</p>
            <p class="value">{ef_val:.3f} <span class="unit">eV/atom</span></p>
            <p class="secondary-value">{ef_kjmol:.1f} kJ/mol</p>
            <p class="meta">
                &sigma; = {ef['ensemble_std']:.4f} eV/atom &nbsp;&bull;&nbsp; CV = {ef['ensemble_cv']:.1%} (confident below 10%)
                &nbsp; {scenario_tag(ef['scenario'], ef['scenario_label'])}
            </p>
            <p class="verdict {ef_vc}">{ef_vt}</p>
            <div class="mineral-class-badge {mineral_class_css}">{mineral_class_label}</div>
            <div class="risk-badge {risk_cls}">
                <span class="risk-dot {risk_dot}"></span> {risk_label}
            </div>
        </div>
        <div class="pred-card pred-card-bg{bg_warn}">
            <p class="prop-label">Band Gap</p>
            <p class="value">{bg_val:.3f} <span class="unit">eV</span></p>
            <p class="secondary-value">{elec_text}</p>
            <p class="meta">
                &sigma; = {bg['ensemble_std']:.4f} eV &nbsp; {scenario_tag(bg['scenario'], bg['scenario_label'])}
            </p>
            <p class="verdict {bg_vc}">{bg_vt}</p>
        </div>
    </div>

    {confidence_html}

    <div class="gauge-container">
        <h3>Stability scale</h3>
        <p class="gauge-hint">Position relative to common reference minerals</p>
        <div class="gauge-bar">
            {ticks_html}
            <div class="gauge-needle" style="left:{your_pct}%;"></div>
            <div class="gauge-needle-label" style="left:{your_pct}%;">{reduced_formula} {ef_val:.2f}</div>
        </div>
        <div class="gauge-endpoints">
            <span>0 eV/atom &mdash; Unstable</span>
            <span>&minus;3.5 eV/atom &mdash; Very Stable</span>
        </div>
    </div>

    <div class="interp-box {stab_cls}">
        <b>{stab_text}</b><br>{stab_detail}
    </div>
    <div class="interp-box interp-elec">
        <b>{elec_text}</b> ({bg_val:.2f} eV)<br>{elec_detail}
    </div>

    <div class="xai-bar-container">
        <h3>Attribution breakdown: metals vs. non-metals</h3>
        <div class="xai-stacked-bar">
            <div class="xai-metal-seg" style="width:{metal_pct}%;"></div>
            <div class="xai-nonmetal-seg" style="width:{100-metal_pct}%;"></div>
        </div>
        <div class="xai-bar-legend">
            <span class="legend-metal">Metals {metal_pct}%</span>
            <span class="legend-nonmetal">Non-metals {100-metal_pct}%</span>
        </div>
        <p style="font-size:0.82em; color:#9ca3af; margin:6px 0 0 0;">{metal_insight}</p>
    </div>
    """
    return html


def make_element_table_html(summary, prop):
    info = summary[prop]
    if not info['element_table']:
        return ""

    max_abs = max(e['abs_mean'] for e in info['element_table']) or 0.01
    rows = ""
    for entry in info['element_table']:
        attr = entry['mean_attr']
        bar_pct = min(100, int(entry['abs_mean'] / max_abs * 100))
        bar_color = '#3b82f6' if attr < 0 else '#ef4444'
        effect_cls = 'stab-text' if attr < 0 else 'destab-text'
        type_cls = 'type-metal' if entry['is_metal'] else 'type-nonmetal'
        type_label = 'Metal' if entry['is_metal'] else 'Non-metal'

        rows += f"""<tr>
            <td><b>{entry['element']}</b></td>
            <td style="text-align:center;">{entry['count']}</td>
            <td style="text-align:right; font-family:monospace;" class="{effect_cls}">{attr:+.4f}</td>
            <td class="bar-cell">
                <div style="background:#f3f4f6; border-radius:6px; height:12px; overflow:hidden;">
                    <div style="background:{bar_color}; width:{bar_pct}%; height:100%; border-radius:6px;"></div>
                </div>
            </td>
            <td><span class="{type_cls}">{type_label}</span></td>
            <td class="{effect_cls}">{entry['role']}</td>
        </tr>"""

    label = PROPERTY_LABELS[prop]
    return f"""
    <p style="font-weight:700; color:#1f2937; margin:14px 0 6px 0; font-size:0.95em;">
        {label} - Per-Element Attribution
    </p>
    <table class="attr-table">
        <thead><tr>
            <th>Element</th>
            <th style="text-align:center;">Sites</th>
            <th style="text-align:right;">Attribution</th>
            <th>Magnitude</th>
            <th>Type</th>
            <th>Effect</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>
    <p style="font-size:0.75em; color:#d1d5db; margin-top:4px;">
        Blue = stabilizing (negative) &bull; Red = destabilizing (positive). Sorted by importance.
    </p>
    """


def _reduced_formula_html(structure):
    """Get reduced formula with subscripts (e.g. CaCO₃ -> CaCO<sub>3</sub>)."""
    reduced = structure.composition.reduced_formula  # e.g. 'CaCO3'
    # Insert <sub> tags around digit sequences
    html = re.sub(r'(\d+)', r'<sub>\1</sub>', reduced)
    return html, reduced


def make_structure_card_html(structure, elements, crystal_system, n_atoms, edge_counts):
    formula, _ = _reduced_formula_html(structure)

    lattice = structure.lattice
    volume = lattice.volume

    total_edges = sum(edge_counts.values())
    edge_parts = []
    for etype, count in sorted(edge_counts.items()):
        pct = count / total_edges * 100 if total_edges > 0 else 0
        edge_parts.append(f"{etype}: {count} ({pct:.0f}%)")
    edge_html = " &bull; ".join(edge_parts)

    n_metals = sum(1 for e in elements if e in METALS)

    return f"""
    <div class="struct-card">
        <div class="formula">{formula}</div>
        <div class="struct-grid">
            <span class="label">System</span><span class="val">{crystal_system.capitalize()}</span>
            <span class="label">Atoms</span><span class="val">{n_atoms} ({n_metals} metals, {n_atoms - n_metals} non-metals)</span>
            <span class="label">Lattice</span><span class="val">a={lattice.a:.2f} b={lattice.b:.2f} c={lattice.c:.2f} &Aring;</span>
            <span class="label">Angles</span><span class="val">{lattice.alpha:.1f}&deg; {lattice.beta:.1f}&deg; {lattice.gamma:.1f}&deg;</span>
            <span class="label">Volume</span><span class="val">{volume:.1f} &Aring;&sup3;</span>
        </div>
        <p style="font-size:0.78em; color:#9ca3af; margin:10px 0 0 0;">
            <b>Bonds</b> ({total_edges}): {edge_html}
        </p>
    </div>
    """


# ==============================================================================
# SUMMARY REPORT GENERATOR
# ==============================================================================

def generate_summary_report(formula, crystal_system, n_atoms, elements, structure,
                            predictions, summary, edge_counts):
    """Generate a plain-text summary report for download."""
    ef = summary['formation_energy_per_atom']
    bg = summary['band_gap']
    lattice = structure.lattice

    lines = []
    lines.append("=" * 68)
    lines.append("  XtalTrust PREDICTION REPORT")
    lines.append("=" * 68)
    lines.append("")
    lines.append(f"  Material:        {formula}")
    lines.append(f"  Crystal System:  {crystal_system.capitalize()}")
    lines.append(f"  Atoms:           {n_atoms}")
    lines.append(f"  Lattice:         a={lattice.a:.4f}  b={lattice.b:.4f}  c={lattice.c:.4f} A")
    lines.append(f"  Angles:          alpha={lattice.alpha:.2f}  beta={lattice.beta:.2f}  gamma={lattice.gamma:.2f}")
    lines.append(f"  Volume:          {lattice.volume:.2f} A^3")
    lines.append("")

    total_edges = sum(edge_counts.values())
    for etype, count in sorted(edge_counts.items()):
        pct = count / total_edges * 100 if total_edges > 0 else 0
        lines.append(f"  Bond: {etype:20s}  {count:5d} ({pct:.0f}%)")
    lines.append("")

    lines.append("-" * 68)
    lines.append("  PREDICTIONS")
    lines.append("-" * 68)
    lines.append("")
    ef_val = ef['prediction']
    lines.append(f"  Formation Energy:   {ef_val:.4f} eV/atom  ({ef_val * EV_TO_KJMOL:.1f} kJ/mol)")
    lines.append(f"    Ensemble std:     {ef['ensemble_std']:.4f} eV/atom")
    lines.append(f"    Ensemble CV:      {ef['ensemble_cv']:.1%}")
    lines.append(f"    Scenario:         {ef['scenario']} ({ef['scenario_label']})")
    lines.append("")
    lines.append(f"  Band Gap:           {bg['prediction']:.4f} eV")
    lines.append(f"    Ensemble std:     {bg['ensemble_std']:.4f} eV")
    lines.append(f"    Ensemble CV:      {bg['ensemble_cv']:.1%}")
    lines.append(f"    Scenario:         {bg['scenario']} ({bg['scenario_label']})")
    lines.append("")

    # Thermodynamic-stability assessment (domain-neutral, from formation energy)
    mineral_info = classify_mineral_class(elements)
    mineral_class = mineral_info['mineral_class']

    _class_display = {
        'sulfide': 'Chalcogenide (heavy-metal)', 'sulfide_other': 'Chalcogenide',
        'carbonate': 'Carbonate', 'oxide': 'Oxide', 'halide': 'Halide',
        'native_metal': 'Metal / intermetallic', 'other': 'Other',
    }
    lines.append(f"  Compound Class:     {_class_display.get(mineral_class, mineral_class)}")

    if ef_val < -2.5:
        stab = "Very high thermodynamic stability"
    elif ef_val < -1.5:
        stab = "High thermodynamic stability"
    elif ef_val < -0.5:
        stab = "Moderate thermodynamic stability"
    else:
        stab = "Low thermodynamic stability"
    lines.append(f"  Stability:          {stab}")
    lines.append("  Basis:              Formation energy relative to the training-set")
    lines.append("                      distribution (more negative = more stable).")
    lines.append("")

    lines.append("-" * 68)
    lines.append("  XAI ATTRIBUTIONS (per element)")
    lines.append("-" * 68)
    lines.append("")
    for prop_key, prop_label in [('formation_energy_per_atom', 'Formation Energy'),
                                  ('band_gap', 'Band Gap')]:
        info = summary[prop_key]
        lines.append(f"  {prop_label}:")
        lines.append(f"  {'Element':<8} {'Sites':>5}  {'Attribution':>12}  {'Type':<10}  {'Effect'}")
        lines.append(f"  {'-'*8:<8} {'-'*5:>5}  {'-'*12:>12}  {'-'*10:<10}  {'-'*13}")
        for entry in info['element_table']:
            lines.append(
                f"  {entry['element']:<8} {entry['count']:>5}  {entry['mean_attr']:>+12.4f}  "
                f"{'Metal' if entry['is_metal'] else 'Non-metal':<10}  {entry['role']}"
            )
        lines.append(f"  Metal attribution fraction: {info['metal_attribution_frac']:.1%}")
        lines.append("")

    lines.append("-" * 68)
    lines.append("  MODEL INFORMATION")
    lines.append("-" * 68)
    lines.append("")
    lines.append("  Model:      XtalTrust v1.0")
    lines.append("  Ensemble:   Top 5 of 15 cross-validation folds")
    lines.append("  Training:   7,041 crystal structures from Materials Project")
    lines.append("  Ef MAE:     0.073 eV/atom (R^2 = 0.989)")
    lines.append("  Eg MAE:     0.315 eV (R^2 = 0.871)")
    lines.append("  Reference:  Onawole, A. T. (2026)")
    lines.append("")
    lines.append("=" * 68)

    return "\n".join(lines)


# ==============================================================================
# PREDICTION
# ==============================================================================

def predict_mineral(cif_file, progress=gr.Progress()):
    if MODELS is None:
        return (
            "<div class='interp-box interp-caution'><b>Error:</b> Models not loaded.</div>",
            "", "", "", None, None, "Error: models not loaded", None
        )
    if cif_file is None:
        return ("", "", "", "", None, None, "", None)

    try:
        cif_path = cif_file if isinstance(cif_file, str) else str(cif_file)
        print(f"[Predict] Processing: {cif_path}")

        progress(0.1, desc="Reading crystal structure...")
        data, structure, elements, crystal_system = cif_to_graph(cif_path)
        n_atoms = len(elements)
        print(f"[Predict] Parsed: {n_atoms} atoms, {crystal_system}")

        edge_type_names = {v: k.replace('_', ' ').title() for k, v in EDGE_TYPES.items()}
        edge_counts = {}
        for et in data.edge_type.numpy():
            name = edge_type_names.get(et, f"Type {et}")
            edge_counts[name] = edge_counts.get(name, 0) + 1

        structure_html = make_structure_card_html(
            structure, elements, crystal_system, n_atoms, edge_counts
        )

        progress(0.3, desc=f"Running ensemble ({len(MODELS)} models)...")
        predictions = ensemble_predict(data, MODELS, device='cpu')

        progress(0.5, desc=f"Computing XAI attributions ({n_atoms} atoms)...")
        attributions = compute_attributions(data, BEST_MODEL, device='cpu')

        progress(0.7, desc="Generating results...")
        summary = summarize_xai(elements, attributions, predictions)
        _, reduced_formula = _reduced_formula_html(structure)
        results_html = make_results_html(summary, elements, reduced_formula=reduced_formula)
        ef_table = make_element_table_html(summary, 'formation_energy_per_atom')
        bg_table = make_element_table_html(summary, 'band_gap')

        progress(0.85, desc="Rendering 3D structures...")
        formula = reduced_formula

        ef_fig = create_3d_visualization(
            structure, elements, attributions, 'formation_energy_per_atom',
            title=f"{formula} - Formation Energy Attribution (blue=stabilizing, red=destabilizing)"
        )
        bg_fig = create_3d_visualization(
            structure, elements, attributions, 'band_gap',
            title=f"{formula} - Band Gap Attribution (blue=narrowing, red=widening)"
        )

        # Generate downloadable summary
        report_text = generate_summary_report(
            formula, crystal_system, n_atoms, elements, structure,
            predictions, summary, edge_counts
        )
        report_path = os.path.join(tempfile.gettempdir(), f"{formula}_report.txt")
        with open(report_path, 'w') as f:
            f.write(report_text)

        progress(1.0, desc="Done!")
        status = (
            f"Ef = {predictions['formation_energy_per_atom']['pred']:.3f} eV/atom | "
            f"Eg = {predictions['band_gap']['pred']:.3f} eV | "
            f"{n_atoms} atoms | {crystal_system.capitalize()}"
        )
        print(f"[Predict] Success: {status}")
        return results_html, structure_html, ef_table, bg_table, ef_fig, bg_fig, status, report_path

    except ValueError as e:
        print(f"[Predict] ValueError: {e}")
        traceback.print_exc()
        return (
            f"<div class='interp-box interp-caution'><b>Input Error:</b> {e}</div>",
            "", "", "", None, None, f"Error: {e}", None
        )
    except Exception as e:
        print(f"[Predict] Exception: {e}")
        traceback.print_exc()
        return (
            f"<div class='interp-box interp-caution'><b>Error:</b> {e}<br>"
            f"<pre style='font-size:0.7em; white-space:pre-wrap;'>{traceback.format_exc()}</pre></div>",
            "", "", "", None, None, f"Error: {e}", None
        )


# ==============================================================================
# EXAMPLES
# ==============================================================================

def get_examples():
    if not os.path.isdir(EXAMPLE_DIR):
        return []
    cifs = sorted(f for f in os.listdir(EXAMPLE_DIR) if f.endswith('.cif'))
    return [[os.path.join(EXAMPLE_DIR, f)] for f in cifs]


# ==============================================================================
# INTERFACE
# ==============================================================================

with gr.Blocks(css=CUSTOM_CSS, title="XtalTrust: Crystal Property & XAI Predictor", theme=gr.themes.Soft(primary_hue="teal", secondary_hue="indigo", neutral_hue="slate")) as demo:

    gr.HTML(make_header_html())

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=280):
            cif_input = gr.File(
                label="Upload crystal CIF",
                file_types=['.cif'],
                type='filepath',
            )
            predict_btn = gr.Button("Predict & Explain", variant="primary", size="lg")
            status_box = gr.Textbox(label="Status", interactive=False, value="Upload a CIF file to begin.")
            structure_info = gr.HTML()

            examples = get_examples()
            if examples:
                gr.Examples(
                    examples=examples,
                    inputs=[cif_input],
                    label="Example minerals",
                )

        with gr.Column(scale=3):
            # Zone 1: Executive Summary
            results_output = gr.HTML(value=make_welcome_html())

            # Download report
            report_file = gr.File(label="Download Summary Report", visible=False)

            # Zone 2: Deep Dive (XAI)
            gr.Markdown("### Atom-Level Explanations")
            with gr.Tabs():
                with gr.TabItem("Formation Energy XAI"):
                    ef_3d_plot = gr.Plot()
                    ef_table = gr.HTML()
                with gr.TabItem("Band Gap XAI"):
                    bg_3d_plot = gr.Plot()
                    bg_table = gr.HTML()

    def run_and_show_download(cif_file, progress=gr.Progress()):
        """Wrapper that makes the download file visible when results are ready."""
        out = predict_mineral(cif_file, progress)
        # out has 8 elements; the 8th is the report file path
        report_path = out[7]
        if report_path is not None:
            return *out[:7], gr.File(value=report_path, visible=True)
        return *out[:7], gr.File(value=None, visible=False)

    predict_btn.click(
        fn=run_and_show_download,
        inputs=[cif_input],
        outputs=[results_output, structure_info, ef_table, bg_table, ef_3d_plot, bg_3d_plot, status_box, report_file],
    )

    with gr.Accordion("About this tool", open=False):
        gr.Markdown("""
**What it does:** XtalTrust predicts DFT formation energy and band gap from any inorganic-crystal
CIF file using a Relational Graph Convolutional Network with 4 chemically-typed edge types.
Per-atom XAI attributions identify which atoms raise or lower each predicted property, and a
per-prediction trust framework (Scenario A to D) flags when a prediction and its explanation
can be relied on.

**Where it applies:** The architecture and trust framework are property-agnostic. Formation
energy and band gap are the two case-study properties here, but the same approach extends to
other crystal properties across solid-state chemistry, energy materials (battery electrodes,
solid electrolytes), catalysis, electronics, and environmental geochemistry.

**What it does NOT do:** It predicts intrinsic, ground-state properties of an ordered crystal.
It does not model temperature, pressure, defects, or solution-phase behaviour.

**Performance:** Formation energy MAE = 0.073 eV/atom (R\u00b2 = 0.989), Band gap MAE = 0.315 eV
(R\u00b2 = 0.871) on 705 held-out structures.

**Supported elements (51):** H, Li, Be, B, C, N, O, F, Na, Mg, Al, Si, P, S, Cl, K, Ca, Sc, Ti, V,
Cr, Mn, Fe, Co, Ni, Cu, Zn, Ga, Ge, As, Se, Br, Rb, Sr, Y, Zr, Nb, Mo, Ag, Cd, Sn, Sb, Te, I,
Ba, La, Ce, W, Pb, Bi, U

**Citation:** Onawole, A. T. (2026). *Identifying Reliable Predictions in High-Throughput Crystal Screening Using Bond-Aware Graph Networks.*
Source code: https://github.com/MujeebOnawole/xtaltrust
        """)

    gr.HTML("""
    <div class="author-card">
        <p><b>Abdulmujeeb T. Onawole</b></p>
        <p>Source code: <a href="https://github.com/MujeebOnawole/xtaltrust" target="_blank" rel="noopener">https://github.com/MujeebOnawole/xtaltrust</a></p>
    </div>
    <div class="model-footer">
        XtalTrust v1.0 &bull; Trained on Materials Project (7,041 crystal structures) &bull;
        3&times;5 repeated K-fold CV &bull; PyTorch Geometric + Gradio &bull;
        <a href="https://github.com/MujeebOnawole/xtaltrust" target="_blank" rel="noopener">GitHub</a>
    </div>
    """)


demo.launch(
    share=False,
    server_name="127.0.0.1",
    server_port=7860,
    show_error=True,
)
