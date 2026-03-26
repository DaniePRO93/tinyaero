"""
app.py
------
Gradio web app for TinyAero exoplanet classifier.

Usage
-----
  python app.py
  # Opens at http://127.0.0.1:7860
"""

import pickle
import sys
from pathlib import Path

import gradio as gr
import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).parent
sys.path.insert(0, str(REPO_ROOT))

from model.transformer import TinyAero

# ── Feature metadata: (column_name, human_label, units) ──────────────────────

FEATURES = [
    ("koi_period",    "Orbital period",          "days"),
    ("koi_time0bk",   "Epoch of first transit",  "days"),
    ("koi_impact",    "Impact parameter",        ""),
    ("koi_duration",  "Transit duration",        "hours"),
    ("koi_depth",     "Transit depth",           "ppm"),
    ("koi_prad",      "Planet radius",           "Earth radii"),
    ("koi_teq",       "Equilibrium temperature", "K"),
    ("koi_insol",     "Insolation flux",         "Earth flux"),
    ("koi_model_snr", "Signal-to-noise ratio",   ""),
    ("koi_steff",     "Stellar effective temp",  "K"),
    ("koi_slogg",     "Stellar surface gravity", "log g"),
    ("koi_srad",      "Stellar radius",          "Solar radii"),
    ("koi_score",     "Disposition score",       "0–1"),
]

# Example: KOI-1.01 — a confirmed planet
EXAMPLE = [14.65, 134.45, 0.16, 3.06, 6261.0, 12.3, 1200.0, 370.0, 125.0, 5196.0, 4.45, 0.94, 1.0]

# ── Load model & scaler once at startup ──────────────────────────────────────

print("Loading scaler...")
with open(REPO_ROOT / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print("Loading model weights...")
model = TinyAero(n_features=13, d_model=64, n_heads=4, ffn_dim=256, n_layers=2)
model.load_weights(str(REPO_ROOT / "checkpoints/best.npz"))
model.eval()
mx.eval(model.parameters())
print("Ready.")


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(*values):
    x_raw = np.array(values, dtype=np.float32).reshape(1, -1)
    x_scaled = scaler.transform(x_raw).astype(np.float32)
    x_mx = mx.array(x_scaled)

    # Forward pass
    logit = model(x_mx)
    mx.eval(logit)
    prob = float(mx.sigmoid(logit).item())

    label = "PLANET" if prob >= 0.5 else "FALSE POSITIVE"
    confidence = prob if prob >= 0.5 else 1.0 - prob
    confidence_str = f"{confidence * 100:.1f}%"

    # Gradient attribution: d(output)/d(x_scaled) for each feature
    grad_fn = mx.grad(lambda x: model(x).sum())
    grads = grad_fn(x_mx)
    mx.eval(grads)
    attrs = np.array(grads).flatten()  # shape (13,)

    # Top 3 by absolute attribution
    top_idx = np.argsort(np.abs(attrs))[::-1][:3]
    lines = []
    for i in top_idx:
        col, human, units = FEATURES[i]
        val = values[i]
        unit_str = f" {units}" if units else ""
        if attrs[i] > 0:
            direction = "pushed toward PLANET"
        else:
            direction = "pushed toward FALSE POSITIVE"
        lines.append(f"• {human} = {val}{unit_str}  →  {direction}")

    explanation = "\n".join(lines)
    return label, confidence_str, explanation


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def make_label(col, human, units):
    return f"{human} ({col})" + (f"  [{units}]" if units else "")


with gr.Blocks(title="TinyAero — Exoplanet Classifier") as demo:
    gr.Markdown("# TinyAero\n**Exoplanet classifier** — enter Kepler transit measurements to predict whether a star has an orbiting planet.")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Input features")
            inputs = [
                gr.Number(label=make_label(*f), value=EXAMPLE[i])
                for i, f in enumerate(FEATURES)
            ]
            predict_btn = gr.Button("Predict", variant="primary")

        with gr.Column():
            gr.Markdown("### Result")
            out_label = gr.Textbox(label="Classification", interactive=False)
            out_conf  = gr.Textbox(label="Confidence", interactive=False)
            out_expl  = gr.Textbox(label="Top contributing features", lines=4, interactive=False)

    predict_btn.click(fn=predict, inputs=inputs, outputs=[out_label, out_conf, out_expl])

    gr.Markdown("---\n*Pre-filled example: KOI-1.01 — a confirmed Kepler planet.*")


if __name__ == "__main__":
    demo.launch()
