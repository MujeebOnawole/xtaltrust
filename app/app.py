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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

.gradio-container {
    max-width: 1400px !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ---- App header ---- */
.app-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #2d3548 40%, #3d4f6a 100%) !important;
    padding: 36px 40px 30px !important;
    border-radius: 16px !important;
    margin-bottom: 22px !important;
    position: relative; overflow: hidden;
    border-bottom: 3px solid #e67e22;
}
.app-header::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: url("data:image/svg+xml,%3Csvg width='40' height='40' viewBox='0 0 40 40' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='%23ffffff' fill-opacity='0.03'%3E%3Cpath d='M0 0h20v20H0zM20 20h20v20H20z'/%3E%3C/g%3E%3C/svg%3E");
}
.app-header h1 {
    color: #ffffff !important; font-size: 2.0em !important; margin: 0 0 8px 0 !important;
    position: relative; font-weight: 800 !important; letter-spacing: -0.02em;
    font-family: 'Inter', sans-serif !important;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5) !important;
}
.app-header .subtitle {
    color: #b0c4d8 !important; font-size: 0.98em !important; margin: 0 0 18px 0 !important;
    position: relative; line-height: 1.6; max-width: 700px;
}
.pill-row { display: flex; gap: 8px; flex-wrap: wrap; position: relative; }
.pill {
    padding: 4px 14px; border-radius: 50px; font-size: 0.75em; font-weight: 600;
    letter-spacing: 0.03em; font-family: 'Inter', sans-serif;
}
.pill-ef { background: rgba(46,204,113,0.2); color: #7ddfaa !important; border: 1px solid rgba(46,204,113,0.35); }
.pill-data { background: rgba(100,149,237,0.2); color: #92b4e8 !important; border: 1px solid rgba(100,149,237,0.35); }
.pill-edge { background: rgba(230,126,34,0.2); color: #e8a96a !important; border: 1px solid rgba(230,126,34,0.35); }
.pill-ens { background: rgba(155,89,182,0.2); color: #c49adb !important; border: 1px solid rgba(155,89,182,0.35); }
.pill-elem { background: rgba(26,188,156,0.2); color: #6dd4be !important; border: 1px solid rgba(26,188,156,0.35); }

/* ---- Quality badge ---- */
.quality-strip {
    display: flex; align-items: center; gap: 14px; padding: 12px 20px;
    border-radius: 12px; margin-bottom: 16px; font-size: 0.88em;
}
.quality-a {
    background: linear-gradient(90deg, #ecfdf5 0%, #d1fae5 100%);
    border: 1px solid #6ee7b7; color: #065f46;
}
.quality-b {
    background: linear-gradient(90deg, #fffbeb 0%, #fef3c7 100%);
    border: 1px solid #fbbf24; color: #92400e;
}
.quality-cd {
    background: linear-gradient(90deg, #fef2f2 0%, #fee2e2 100%);
    border: 1px solid #fca5a5; color: #991b1b;
}
.quality-icon { font-size: 1.4em; }
.quality-label { font-weight: 800; font-size: 1.05em; }

/* ---- Prediction cards ---- */
.pred-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
.pred-card {
    border-radius: 14px; padding: 22px 26px; position: relative; overflow: hidden;
    border: 2px solid transparent;
}
.pred-card-ef {
    background: linear-gradient(135deg, #e8edf5 0%, #d5dde8 100%);
    border-color: #94a3b8;
}
.pred-card-bg {
    background: linear-gradient(135deg, #f5f0e8 0%, #e8dfd0 100%);
    border-color: #b8a894;
}
.pred-card-warn { border-color: #f59e0b !important; box-shadow: 0 0 0 1px #fbbf24; }
.pred-card .prop-label {
    font-size: 0.75em; font-weight: 700; text-transform: uppercase; letter-spacing: 0.12em;
    margin: 0 0 6px 0; font-family: 'Inter', sans-serif;
}
.pred-card-ef .prop-label { color: #334155 !important; }
.pred-card-bg .prop-label { color: #57534e !important; }
.pred-card .value {
    font-size: 2.8em; font-weight: 800; line-height: 1.05; margin: 0 0 2px 0;
    font-family: 'Inter', sans-serif;
}
.pred-card-ef .value { color: #0f172a !important; }
.pred-card-bg .value { color: #292524 !important; }
.pred-card .value .unit { font-size: 0.30em; font-weight: 400; opacity: 0.5; }
.pred-card .secondary-value {
    font-size: 0.88em; color: #64748b; margin: 2px 0 6px 0;
    font-family: 'JetBrains Mono', monospace;
}
.pred-card .meta { font-size: 0.78em; color: #94a3b8; margin: 0; line-height: 1.5; }
.scenario-tag {
    display: inline-block; padding: 2px 10px; border-radius: 12px;
    font-size: 0.75em; font-weight: 700;
}
.tag-a { background: #d1fae5; color: #065f46; }
.tag-b { background: #fef3c7; color: #92400e; }
.tag-c { background: #dbeafe; color: #1e40af; }
.tag-d { background: #fee2e2; color: #991b1b; }

/* Risk badge */
.risk-badge {
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 14px;
    border-radius: 10px; font-weight: 700; font-size: 0.85em; margin-top: 6px;
}
.risk-low { background: #d1fae5; color: #065f46; }
.risk-moderate { background: #fef3c7; color: #92400e; }
.risk-high { background: #fee2e2; color: #991b1b; }
.risk-dot { width: 10px; height: 10px; border-radius: 50%; }
.risk-dot-low { background: #10b981; }
.risk-dot-moderate { background: #f59e0b; }
.risk-dot-high { background: #ef4444; }

/* Mineral class badge */
.mineral-class-badge {
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 12px;
    border-radius: 8px; font-weight: 700; font-size: 0.78em; margin-top: 4px;
    letter-spacing: 0.03em;
}
.class-sulfide { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.class-carbonate { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
.class-oxide { background: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }
.class-other { background: #f3f4f6; color: #374151; border: 1px solid #d1d5db; }

/* Confidence warning */
.confidence-warning {
    background: #fffbeb; border: 1px solid #fbbf24; border-radius: 10px;
    padding: 10px 16px; margin: 8px 0; font-size: 0.85em; color: #92400e;
}

/* Gauge */
.gauge-container {
    background: #fff; border-radius: 14px; padding: 20px 24px 58px;
    border: 1px solid #e5e7eb; margin-bottom: 16px;
}
.gauge-container h3 { margin: 0 0 4px 0; font-size: 0.95em; font-weight: 700; color: #1f2937; }
.gauge-hint { font-size: 0.78em; color: #9ca3af; margin: 0 0 14px 0; }
.gauge-bar {
    position: relative; height: 28px; border-radius: 14px;
    background: linear-gradient(to right,
        #fca5a5 0%, #fdba74 18%, #fde047 36%, #86efac 60%, #4ade80 80%, #22c55e 100%);
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.08);
}
.gauge-tick {
    position: absolute; top: 0; width: 2px; height: 28px;
    background: rgba(0,0,0,0.15); border-radius: 1px;
}
.gauge-tick-label {
    position: absolute; top: 34px; font-size: 0.62em; color: #9ca3af;
    transform: translateX(-50%); white-space: nowrap; line-height: 1.2; text-align: center;
}
.gauge-needle {
    position: absolute; top: -10px; width: 6px; height: 48px;
    background: #e11d48; border-radius: 3px; z-index: 10;
    box-shadow: 0 0 0 3px rgba(225,29,72,0.25);
    transform: translateX(-50%);
}
.gauge-needle-label {
    position: absolute; top: -36px; font-size: 0.82em; font-weight: 800;
    color: #fff; transform: translateX(-50%); white-space: nowrap;
    background: #e11d48; padding: 4px 14px; border-radius: 10px;
    box-shadow: 0 2px 8px rgba(225,29,72,0.35);
    z-index: 11;
}
.gauge-needle-label::after {
    content: ''; position: absolute; bottom: -6px; left: 50%;
    transform: translateX(-50%);
    border-left: 6px solid transparent; border-right: 6px solid transparent;
    border-top: 6px solid #e11d48;
}
.gauge-endpoints {
    display: flex; justify-content: space-between;
    font-size: 0.72em; color: #d1d5db; margin-top: 48px;
}

/* Interpretation */
.interp-box {
    border-radius: 12px; padding: 14px 18px; margin: 8px 0;
    border-left: 5px solid; font-size: 0.9em; line-height: 1.5;
}
.interp-good { background: #ecfdf5; border-color: #10b981; }
.interp-moderate { background: #fffbeb; border-color: #f59e0b; }
.interp-caution { background: #fef2f2; border-color: #ef4444; }
.interp-elec { background: #f5f3ff; border-color: #8b5cf6; }

/* XAI stacked bar */
.xai-bar-container {
    background: #fff; border-radius: 14px; padding: 18px 24px;
    border: 1px solid #e5e7eb; margin: 12px 0;
}
.xai-bar-container h3 { margin: 0 0 10px 0; font-size: 0.95em; font-weight: 700; color: #1f2937; }
.xai-stacked-bar {
    display: flex; height: 24px; border-radius: 12px; overflow: hidden;
    box-shadow: inset 0 1px 3px rgba(0,0,0,0.06);
}
.xai-metal-seg { background: #f87171; }
.xai-nonmetal-seg { background: #60a5fa; }
.xai-bar-legend { display: flex; gap: 20px; margin-top: 8px; font-size: 0.8em; color: #6b7280; }
.xai-bar-legend span::before {
    content: ''; display: inline-block; width: 10px; height: 10px;
    border-radius: 3px; margin-right: 5px; vertical-align: middle;
}
.legend-metal::before { background: #f87171; }
.legend-nonmetal::before { background: #60a5fa; }

/* Element table */
.attr-table {
    width: 100%; border-collapse: separate; border-spacing: 0;
    margin: 10px 0; font-size: 0.88em; border-radius: 10px; overflow: hidden;
    border: 1px solid #cbd5e1;
}
.attr-table thead th {
    background: #1e293b !important; color: #e2e8f0 !important; padding: 10px 12px; text-align: left;
    font-weight: 600; font-size: 0.82em; letter-spacing: 0.05em; text-transform: uppercase;
    font-family: 'Inter', sans-serif;
}
.attr-table tbody td {
    padding: 8px 12px; border-bottom: 1px solid #f1f5f9;
    font-family: 'JetBrains Mono', monospace; font-size: 0.92em;
}
.attr-table tbody tr:last-child td { border-bottom: none; }
.attr-table tbody tr:hover { background: #f8fafc; }
.attr-table .bar-cell { width: 25%; }
.stab-text { color: #2563eb; font-weight: 700; }
.destab-text { color: #dc2626; font-weight: 700; }
.type-metal {
    display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 0.82em;
    background: #fee2e2; color: #991b1b; font-weight: 600;
}
.type-nonmetal {
    display: inline-block; padding: 2px 8px; border-radius: 8px; font-size: 0.82em;
    background: #dbeafe; color: #1e40af; font-weight: 600;
}

/* Structure card */
.struct-card {
    background: #fff; border: 1px solid #cbd5e1; border-radius: 14px;
    padding: 18px 22px; margin: 8px 0;
}
.struct-card .formula {
    font-size: 1.5em; font-weight: 800; color: #0f172a; margin: 4px 0 12px 0;
    font-family: 'JetBrains Mono', monospace;
}
.struct-grid {
    display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; font-size: 0.88em;
}
.struct-grid .label { color: #94a3b8; font-family: 'Inter', sans-serif; font-size: 0.9em; }
.struct-grid .val {
    font-weight: 600; color: #334155;
    font-family: 'JetBrains Mono', monospace;
}

/* Welcome */
.welcome-box {
    text-align: center; padding: 60px 30px; color: #9ca3af;
    border: 2px dashed #e5e7eb; border-radius: 16px; margin: 10px 0;
}
.welcome-box h2 { color: #6b7280; margin: 0 0 8px 0; font-size: 1.3em; }
.welcome-box p { margin: 4px 0; font-size: 0.95em; }

/* Footer */
.model-footer {
    text-align: center; font-size: 0.75em; color: #9ca3af; margin-top: 8px;
    padding: 10px 0; border-top: 1px solid #f3f4f6;
}
"""


# ==============================================================================
# HTML GENERATORS
# ==============================================================================

def make_header_html():
    return """
    <div class="app-header">
        <h1>XtalTrust</h1>
        <p class="subtitle">
            Predict formation energy and electronic band gap of any inorganic crystal from a CIF file,
            with per-atom explainable AI and a per-prediction trust self-check. A general tool for
            structure-to-property screening across materials chemistry, energy materials, and beyond.
        </p>
        <div class="pill-row">
            <span class="pill pill-ef">E<sub>f</sub> R&sup2; = 0.989</span>
            <span class="pill pill-data">7,041 Minerals</span>
            <span class="pill pill-edge">4 Bond Types</span>
            <span class="pill pill-ens">5-Model Ensemble</span>
            <span class="pill pill-elem">51 Elements</span>
        </div>
    </div>
    """


def make_welcome_html():
    return """
    <div class="welcome-box">
        <h2>Ready to analyze</h2>
        <p>Upload a mineral CIF file on the left, then click <b>Predict &amp; Explain</b>.</p>
        <p style="margin-top:14px; font-size:0.85em; color:#d1d5db;">
            Or select one of the example minerals below the upload area.
        </p>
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
    for ref in REFERENCE_MINERALS:
        pct = _ef_to_percent(ref['ef'])
        ticks_html += (
            f'<div class="gauge-tick" style="left:{pct}%;"></div>'
            f'<div class="gauge-tick-label" style="left:{pct}%;">'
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

    # Quality badge
    best_scenario = min(ef['scenario'], bg['scenario'])  # A < B < C < D
    if best_scenario == 'A':
        q_cls, q_icon, q_label, q_detail = (
            "quality-a", "&#10003;", "Trustworthy Prediction",
            "Ensemble consensus and XAI attributions align with physics."
        )
    elif best_scenario == 'B':
        q_cls, q_icon, q_label, q_detail = (
            "quality-b", "&#9888;", "Prediction Confident, XAI Uncertain",
            "Models agree, but attribution direction may not match expectation."
        )
    else:
        q_cls, q_icon, q_label, q_detail = (
            "quality-cd", "&#9888;", "Elevated Uncertainty",
            "High model variance detected. Physical validation recommended."
        )

    # Amber border for non-A cards
    ef_warn = " pred-card-warn" if ef['scenario'] not in ('A',) else ""
    bg_warn = " pred-card-warn" if bg['scenario'] not in ('A',) else ""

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
                &sigma; = {ef['ensemble_std']:.4f} eV/atom &nbsp;&bull;&nbsp; CV = {ef['ensemble_cv']:.1%}
                &nbsp; {scenario_tag(ef['scenario'], ef['scenario_label'])}
            </p>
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
                &sigma; = {bg['ensemble_std']:.4f} eV &nbsp;&bull;&nbsp; CV = {bg['ensemble_cv']:.1%}
                &nbsp; {scenario_tag(bg['scenario'], bg['scenario_label'])}
            </p>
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

with gr.Blocks(css=CUSTOM_CSS, title="XtalTrust: Crystal Property & XAI Predictor", theme=gr.themes.Soft()) as demo:

    gr.HTML(make_header_html())

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=280):
            cif_input = gr.File(
                label="Upload Mineral CIF",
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
per-prediction trust self-check (Scenario A to D) flags when a prediction and its explanation
can be relied on.

**Where it applies:** The architecture and trust self-check are property-agnostic. Formation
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

**Citation:** Onawole, A. T. (2026). *XtalTrust: Knowing When to Trust Machine-Learned Crystal
Properties.*
        """)

    gr.HTML("""
    <div class="model-footer">
        XtalTrust v1.0 &bull; Trained on Materials Project (7,041 crystal structures) &bull;
        3&times;5 Repeated K-Fold CV &bull; Model date: March 2026 &bull;
        PyTorch Geometric + Gradio
    </div>
    """)


demo.launch(
    share=False,
    server_name="0.0.0.0",
    server_port=7860,
    show_error=True,
)
