"""Lightweight local Web UI (zero extra dependencies) for uploading a waste photo
and viewing Recyclable vs Non-Recyclable + Material Category output in the browser.

Usage:
    python app.py
    # Then open http://127.0.0.1:7860 in your browser
"""

import argparse
import base64
import io
import json
import os
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import clip
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
STAGE1_WEIGHTS = MODELS_DIR / "stage1_yolo11n_waste.pt"
CONVNEXT_FT_WEIGHTS = MODELS_DIR / "stage2_convnext_best.pt"
YOLO_CLS_WEIGHTS = MODELS_DIR / "yolo11s_cls_best.pt"
ENSEMBLE_PKL = MODELS_DIR / "ensemble_artifacts.pkl"
REC_GATE_PKL = MODELS_DIR / "opt1_recyclability_gate.pkl"

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>EcoSort — Waste Recyclability Scanner</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --card-2: #f8fafc;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --green: #16a34a;
    --green-soft: #dcfce7;
    --green-border: #86efac;
    --red: #dc2626;
    --red-soft: #fee2e2;
    --red-border: #fca5a5;
    --accent: #0284c7;
    --accent-soft: #e0f2fe;
  }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; }
  body {
    margin: 0; min-height: 100vh; color: var(--text);
    background: var(--bg);
    padding: 24px 20px 40px;
  }
  .container { max-width: 1120px; margin: 0 auto; }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; padding: 18px 22px; margin-bottom: 22px;
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    box-shadow: 0 2px 10px rgba(15,23,42,0.04);
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .logo {
    width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center;
    background: linear-gradient(135deg, #16a34a, #0284c7); color: #ffffff; font-weight: 800; font-size: 1.25rem;
    box-shadow: 0 4px 14px rgba(22,163,74,0.22);
  }
  .brand h1 { margin: 0; font-size: 1.32rem; letter-spacing: -0.02em; color: var(--text); }
  .brand p { margin: 3px 0 0; color: var(--muted); font-size: 0.86rem; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill strong { color: var(--text); }

  /* Main Layout */
  .grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 20px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 20px; box-shadow: 0 4px 18px rgba(15,23,42,0.05);
  }
  .card-title {
    font-size: 0.95rem; font-weight: 700; color: var(--text); margin: 0 0 14px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .card-title span.tag { font-size: 0.75rem; font-weight: 600; color: var(--muted); }

  /* Dropzone */
  .drop {
    border: 2px dashed #cbd5e1; border-radius: 14px;
    padding: 32px 18px; text-align: center; cursor: pointer;
    background: var(--card-2); transition: all 0.2s ease;
  }
  .drop:hover, .drop.drag {
    border-color: var(--accent); background: var(--accent-soft); transform: translateY(-1px);
  }
  .drop svg { width: 40px; height: 40px; stroke: var(--accent); margin-bottom: 10px; }
  .drop-title { font-size: 1rem; font-weight: 600; color: var(--text); }
  .drop-sub { color: var(--muted); font-size: 0.82rem; margin-top: 5px; }
  .btn-primary {
    margin-top: 14px; background: var(--accent);
    color: #ffffff; border: none; padding: 10px 20px; border-radius: 10px;
    font-weight: 600; font-size: 0.9rem; cursor: pointer; transition: background 0.15s;
  }
  .btn-primary:hover { background: #0369a1; }
  .btn-ghost {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 8px; font-size: 0.78rem; font-weight: 600;
    cursor: pointer; transition: all 0.15s; text-decoration: none;
  }
  .btn-ghost:hover { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
  .btn-ghost.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }

  /* Quick Samples */
  .samples-wrap { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); }
  .samples-label { font-size: 0.8rem; color: var(--muted); font-weight: 600; margin-bottom: 8px; }
  .samples-row { display: flex; flex-wrap: wrap; gap: 6px; }

  /* Threshold Box */
  .threshold-box {
    margin-top: 16px; padding: 14px; border-radius: 12px;
    background: var(--card-2); border: 1px solid var(--border);
  }
  .th-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .th-top label { font-size: 0.86rem; font-weight: 600; color: var(--text); }
  .th-val { font-size: 0.9rem; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; }
  .preset-row { display: flex; gap: 6px; margin-bottom: 10px; }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .th-hint { color: var(--muted); font-size: 0.76rem; margin-top: 6px; line-height: 1.4; }

  /* Output Image Panel */
  .preview-frame {
    position: relative; min-height: 360px; border-radius: 12px; overflow: hidden;
    background: #f1f5f9; border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
  }
  .preview-frame img { width: 100%; max-height: 480px; object-fit: contain; display: none; }
  .empty-state { text-align: center; color: var(--muted); padding: 30px; }
  .empty-state svg { width: 46px; height: 46px; stroke: #94a3b8; margin-bottom: 10px; }
  .spinner-overlay {
    position: absolute; inset: 0; background: rgba(255,255,255,0.82); backdrop-filter: blur(4px);
    display: none; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
    font-size: 0.9rem; font-weight: 600; color: var(--accent);
  }
  .spinner {
    width: 34px; height: 34px; border: 3px solid #bae6fd;
    border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Detection Cards */
  .results-list { margin-top: 16px; display: flex; flex-direction: column; gap: 10px; }
  .det-card {
    border-radius: 12px; padding: 14px 16px; background: var(--card-2);
    border: 1px solid var(--border); border-left-width: 4px;
  }
  .det-card.rec { border-left-color: var(--green); }
  .det-card.non { border-left-color: var(--red); }
  .det-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.03em;
  }
  .badge.rec { background: var(--green-soft); color: #15803d; border: 1px solid var(--green-border); }
  .badge.non { background: var(--red-soft); color: #b91c1c; border: 1px solid var(--red-border); }
  .cat-name { font-size: 1.06rem; font-weight: 700; color: var(--text); margin-left: 6px; }
  .bar-track {
    height: 7px; border-radius: 999px; background: #e2e8f0;
    overflow: hidden; margin: 10px 0 8px;
  }
  .bar-fill.rec { height: 100%; background: #16a34a; }
  .bar-fill.non { height: 100%; background: #dc2626; }
  .metrics-mini {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
    font-size: 0.78rem; color: var(--muted);
  }
  .metrics-mini strong { display: block; color: var(--text); font-size: 0.88rem; margin-top: 2px; }

  .footer {
    margin-top: 22px; text-align: center; color: var(--muted); font-size: 0.8rem;
  }
</style>
</head>
<body>
<div class="container">
  <header class="topbar">
    <div class="brand">
      <div class="logo">♻</div>
      <div>
        <h1>EcoSort — Waste Recyclability Scanner</h1>
        <p>Upload any waste photo to check recyclability and identify material category</p>
      </div>
    </div>
    <div class="pills">
      <div class="pill">Recyclable Materials: <strong>5</strong></div>
      <div class="pill">Non-Recyclable Check: <strong>Active</strong></div>
      <div class="pill">Categories: <strong>6</strong></div>
    </div>
  </header>

  <div class="grid">
    <!-- Left Column: Upload & Threshold -->
    <div class="card">
      <div class="card-title">
        <span>1. Upload Waste Photo</span>
        <span class="tag" id="fileLabel">No file selected</span>
      </div>

      <div id="drop" class="drop">
        <svg fill="none" viewBox="0 0 24 24" stroke-width="1.8">
          <path stroke-linecap="round" stroke-linejoin="round" d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" />
        </svg>
        <div class="drop-title">Drag & drop image here</div>
        <div class="drop-sub">Supports JPG, PNG, WEBP</div>
        <input id="fileInput" type="file" accept="image/*" style="display:none" />
        <button class="btn-primary" type="button" onclick="document.getElementById('fileInput').click()">Choose Photo</button>
      </div>

      <div class="samples-wrap">
        <div class="samples-label">Or quick-test a built-in sample:</div>
        <div id="sampleRow" class="samples-row"></div>
      </div>

      <div class="threshold-box">
        <div class="th-top">
          <label>Recyclability Purity Threshold</label>
          <span id="thVal" class="th-val">0.80</span>
        </div>
        <div class="preset-row">
          <button type="button" class="btn-ghost active" id="btnBal" onclick="setPreset(0.80)">Balanced (0.80)</button>
          <button type="button" class="btn-ghost" id="btnPur" onclick="setPreset(0.86)">High-Purity (0.86)</button>
        </div>
        <input id="thSlider" type="range" min="0.50" max="0.92" step="0.02" value="0.80"
               oninput="onSliderInput(this.value)" />
        <div class="th-hint">
          <strong>Balanced (0.80):</strong> Best overall accuracy.<br/>
          <strong>High-Purity (0.86):</strong> Stricter filter for multi-layer cups and tubes.
        </div>
      </div>
    </div>

    <!-- Right Column: Visual Output & Results -->
    <div class="card">
      <div class="card-title">
        <span>2. Detection Output</span>
        <a id="dlBtn" class="btn-ghost" style="display:none" download="waste_detection.jpg">Download Output</a>
      </div>

      <div class="preview-frame">
        <div id="emptyState" class="empty-state">
          <svg fill="none" viewBox="0 0 24 24" stroke-width="1.5">
            <path stroke-linecap="round" stroke-linejoin="round" d="M3 16l5-5a2 2 0 012.8 0L15 15m-2-2l1.6-1.6a2 2 0 012.8 0L21 15M3 6a2 2 0 012-2h14a2 2 0 012 2v12a2 2 0 01-2 2H5a2 2 0 01-2-2V6z" />
          </svg>
          <div>Upload a photo or click a sample to view results</div>
        </div>
        <img id="outImg" alt="Annotated output" />
        <div id="spinner" class="spinner-overlay">
          <div class="spinner"></div>
          <div>Analyzing photo...</div>
        </div>
      </div>

      <div id="results" class="results-list"></div>
    </div>
  </div>

  <div class="footer">
    Supported Categories: <strong>Cardboard</strong> · <strong>Glass</strong> · <strong>Metal</strong> · <strong>Paper</strong> · <strong>Plastic</strong> · <strong>Non-Recyclable</strong>
  </div>
</div>

<script>
const drop = document.getElementById("drop");
const fileInput = document.getElementById("fileInput");
const thSlider = document.getElementById("thSlider");
const thVal = document.getElementById("thVal");
const fileLabel = document.getElementById("fileLabel");
const resultsEl = document.getElementById("results");
const outImg = document.getElementById("outImg");
const emptyState = document.getElementById("emptyState");
const spinner = document.getElementById("spinner");
const dlBtn = document.getElementById("dlBtn");
const btnBal = document.getElementById("btnBal");
const btnPur = document.getElementById("btnPur");

let lastDataUrl = null;

function syncPresetButtons(val) {
  const v = Number(val).toFixed(2);
  thVal.textContent = v;
  btnBal.classList.toggle("active", v === "0.80");
  btnPur.classList.toggle("active", v === "0.86");
}

function setPreset(val) {
  thSlider.value = val;
  syncPresetButtons(val);
  if (lastDataUrl) runPredict(lastDataUrl);
}

function onSliderInput(val) {
  syncPresetButtons(val);
}

function handleFile(file) {
  if (!file) return;
  fileLabel.textContent = file.name;
  const reader = new FileReader();
  reader.onload = () => {
    lastDataUrl = reader.result;
    runPredict(lastDataUrl);
  };
  reader.readAsDataURL(file);
}

async function loadSample(name) {
  fileLabel.textContent = name;
  spinner.style.display = "flex";
  const resp = await fetch("/sample?name=" + encodeURIComponent(name));
  const data = await resp.json();
  lastDataUrl = data.image;
  runPredict(lastDataUrl);
}

async function runPredict(dataUrl) {
  spinner.style.display = "flex";
  resultsEl.innerHTML = "";
  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, rec_threshold: parseFloat(thSlider.value) })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Prediction failed");
    emptyState.style.display = "none";
    outImg.style.display = "block";
    outImg.src = data.annotated_image;
    dlBtn.href = data.annotated_image;
    dlBtn.style.display = "inline-block";

    resultsEl.innerHTML = data.detections.map((d, i) => `
      <div class="det-card ${d.recyclable ? 'rec' : 'non'}">
        <div class="det-head">
          <div>
            <span class="badge ${d.recyclable ? 'rec' : 'non'}">${d.status}</span>
            <span class="cat-name">${d.category}</span>
          </div>
          <span style="color:var(--muted);font-size:0.78rem;">Object #${i + 1}</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${d.recyclable ? 'rec' : 'non'}" style="width:${Math.min(100, Math.max(5, d.category_confidence * 100)).toFixed(0)}%"></div>
        </div>
        <div class="metrics-mini">
          <div>Category Confidence<strong>${(d.category_confidence * 100).toFixed(1)}%</strong></div>
          <div>Recyclability Score<strong>${d.recyclability_score.toFixed(3)}</strong></div>
          <div>Detection Confidence<strong>${(d.det_conf * 100).toFixed(0)}%</strong></div>
        </div>
      </div>
    `).join("");
  } catch (err) {
    resultsEl.innerHTML = `<div class="det-card non"><strong>Error:</strong> ${err.message}</div>`;
  } finally {
    spinner.style.display = "none";
  }
}

fetch("/samples").then(r => r.json()).then(list => {
  const row = document.getElementById("sampleRow");
  row.innerHTML = list.map(name => {
    const short = name.split("_")[0];
    return `<button type="button" class="btn-ghost" onclick="loadSample('${name}')">${short}</button>`;
  }).join("");
});

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
thSlider.addEventListener("change", () => { if (lastDataUrl) runPredict(lastDataUrl); });
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("drag");
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
</script>
</body>
</html>
"""


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def letterbox_square(img: Image.Image, size: int = 224, fill=(128, 128, 128)) -> Image.Image:
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def iomin_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    denom = min(max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]), max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
    return inter / denom if denom > 0 else 0.0


def crop_with_padding(img: Image.Image, box, pad: float) -> Image.Image:
    w, h = img.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px1, py1 = max(0, int(round(x1 - pad * bw))), max(0, int(round(y1 - pad * bh)))
    px2, py2 = min(w, int(round(x2 + pad * bw))), min(h, int(round(y2 + pad * bh)))
    if px2 - px1 < 16 or py2 - py1 < 16:
        return img
    return img.crop((px1, py1, px2, py2))


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-7
    lp = np.log(np.clip(probs, eps, 1.0)) / T
    lp -= lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def logsumexp_np(x: np.ndarray, axis: int = 1, temp: float = 0.05) -> np.ndarray:
    z = x / temp
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis) * temp


class WasteInferenceEngine:
    def __init__(self, device: str = "auto", conf: float = 0.30):
        self.device = pick_device(device)
        self.conf = conf
        self.lock = threading.Lock()

        with open(ENSEMBLE_PKL, "rb") as f:
            self.art = pickle.load(f)
        with open(REC_GATE_PKL, "rb") as f:
            self.gate = pickle.load(f)

        self.classes_5 = self.art["classes"]
        self.weights = self.art["weights"]
        self.opt_T = self.art["temperature_T"]
        self.alpha_mb = self.gate["alpha_mb"]
        self.default_th = self.gate["threshold"]

        self.det_model = YOLO(str(STAGE1_WEIGHTS))
        self.yolo_cls = YOLO(str(YOLO_CLS_WEIGHTS))
        self.cls_order = [next(k for k, v in self.yolo_cls.names.items() if v == c) for c in self.classes_5]

        clip_root = os.environ.get("CLIP_CACHE_DIR")
        self.m_clip, _ = clip.load("ViT-B/32", device=self.device, download_root=clip_root)
        self.m_clip.eval()
        self.clip_norm_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.m_eff = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).to(self.device).eval()
        self.m_cnx_feat = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0).to(self.device).eval()
        self.m_cnx_ft = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=len(self.classes_5))
        self.m_cnx_ft.load_state_dict(torch.load(CONVNEXT_FT_WEIGHTS, map_location=self.device))
        self.m_cnx_ft.to(self.device).eval()

        self.norm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.vw2 = torch.tensor([0.55, 0.45], dtype=torch.float32, device=self.device).view(2, 1)

    def predict_pil(self, im: Image.Image, rec_th: float | None = None) -> tuple[Image.Image, list[dict]]:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        w, h = im.size
        th = self.default_th if rec_th is None else float(rec_th)

        with self.lock:
            res = self.det_model.predict(im, conf=self.conf, iou=0.50, agnostic_nms=True, imgsz=416, verbose=False, device=self.device)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                cands = sorted(zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()), key=lambda x: x[1], reverse=True)
                kept = []
                for b, cf in cands:
                    if all(iou_xyxy(b, kb) < 0.55 and iomin_xyxy(b, kb) < 0.65 for kb, _ in kept):
                        kept.append((b, cf))
                filtered = [(b, cf) for b, cf in kept if cf >= 0.50 * kept[0][1]][:2]
            else:
                filtered = [([0.08 * w, 0.08 * h, 0.92 * w, 0.92 * h], 0.30)]

            annotated = im.copy()
            draw = ImageDraw.Draw(annotated)
            dets = []

            with torch.no_grad():
                for box, det_conf in filtered:
                    tc = crop_with_padding(im, box, 0.03)
                    tc_med = crop_with_padding(im, box, 0.10)
                    lb_224 = letterbox_square(tc, 224)
                    lb_224_f = lb_224.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    lb_256 = letterbox_square(tc, 256)
                    lb_256_f = lb_256.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

                    c_in = torch.stack([self.clip_norm_tf(lb_224), self.clip_norm_tf(lb_224_f)]).to(self.device)
                    t256 = torch.stack([self.norm_tf(lb_256), self.norm_tf(lb_256_f)]).to(self.device)
                    t224 = torch.stack([self.norm_tf(lb_224), self.norm_tf(lb_224_f)]).to(self.device)

                    fc = F.normalize((F.normalize(self.m_clip.encode_image(c_in).float(), dim=-1) * self.vw2).sum(0), dim=-1).cpu().numpy().reshape(1, -1)
                    fe = F.normalize((F.normalize(self.m_eff(t256), dim=-1) * self.vw2).sum(0), dim=-1).cpu().numpy().reshape(1, -1)
                    fn = F.normalize((F.normalize(self.m_cnx_feat(t256), dim=-1) * self.vw2).sum(0), dim=-1).cpu().numpy().reshape(1, -1)
                    mb = np.hstack([fc, fe, fn])

                    p_cnx_ft = F.softmax(self.m_cnx_ft(t224).mean(0, keepdim=True), dim=-1).cpu().numpy()
                    y_res = self.yolo_cls.predict([tc, tc_med], imgsz=224, verbose=False, device=self.device)
                    p_yolo = (0.60 * y_res[0].probs.data.cpu().numpy()[self.cls_order] + 0.40 * y_res[1].probs.data.cpu().numpy()[self.cls_order]).reshape(1, -1)
                    p_clip = sum(clf.predict_proba(sc.transform(fc)) for sc, clf in self.art["clip_models"]) / len(self.art["clip_models"])
                    p_mb_lr = sum(clf.predict_proba(sc.transform(mb)) for sc, clf in self.art["mb_lr_models"]) / len(self.art["mb_lr_models"])
                    p_mb_mlp = sum(clf.predict_proba(sc.transform(mb)) for sc, clf in self.art["mb_mlp_models"]) / len(self.art["mb_mlp_models"])

                    wt = self.weights
                    blend5 = wt[0] * p_cnx_ft + wt[1] * p_yolo + wt[2] * p_clip + wt[3] * p_mb_lr + wt[4] * p_mb_mlp
                    cal5 = apply_temperature(blend5, self.opt_T)[0]
                    mat_id = int(cal5.argmax())
                    mat_conf = float(cal5[mat_id])

                    p_mb_rec = float(sum(clf.predict_proba(sc.transform(mb))[:, 1][0] for sc, clf in self.gate["bin_models"]) / len(self.gate["bin_models"]))
                    sr = logsumexp_np(fc @ self.gate["rec_text_emb"].T, axis=1, temp=0.05)
                    sn = logsumexp_np(fc @ self.gate["nonrec_text_emb"].T, axis=1, temp=0.05)
                    logit_cl = float(np.clip((sr[0] - sn[0]) * 18.0, -20.0, 20.0))
                    p_cl_rec = float(1.0 / (1.0 + np.exp(-logit_cl)))
                    rec_score = float(self.alpha_mb * p_mb_rec + (1.0 - self.alpha_mb) * p_cl_rec)
                    is_rec = rec_score >= th

                    if is_rec:
                        status = "RECYCLABLE"
                        category = self.classes_5[mat_id]
                        col = (40, 220, 90)
                        label_str = f"RECYCLABLE | {category} ({mat_conf*100:.0f}%)"
                    else:
                        status = "NON-RECYCLABLE"
                        category = "Non-Recyclable"
                        col = (240, 55, 55)
                        label_str = f"NON-RECYCLABLE ({rec_score:.2f})"

                    x1, y1, x2, y2 = box
                    draw.rectangle([x1, y1, x2, y2], outline=col, width=4)
                    draw.rectangle([x1, max(0, y1 - 24), min(w, x1 + max(230, len(label_str) * 8)), max(24, y1)], fill=col)
                    draw.text((x1 + 5, max(4, y1 - 19)), label_str, fill=(0, 0, 0))

                    dets.append({
                        "recyclable": bool(is_rec),
                        "status": status,
                        "category": category,
                        "category_confidence": round(mat_conf, 4) if is_rec else round(1.0 - rec_score, 4),
                        "recyclability_score": round(rec_score, 4),
                        "det_conf": round(det_conf, 4),
                    })
        return annotated, dets


def make_handler(engine: WasteInferenceEngine):
    from urllib.parse import parse_qs, urlparse

    sample_dir = ROOT / "sample_images"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/samples":
                names = sorted(p.name for p in sample_dir.glob("*.jpg")) if sample_dir.exists() else []
                body = json.dumps(names).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/sample":
                name = parse_qs(parsed.query).get("name", [""])[0]
                target = (sample_dir / Path(name).name)
                if not target.is_file():
                    self.send_error(404)
                    return
                b64 = "data:image/jpeg;base64," + base64.b64encode(target.read_bytes()).decode("ascii")
                body = json.dumps({"image": b64}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                img_data = payload["image"].split(",", 1)[-1]
                raw = base64.b64decode(img_data)
                im = Image.open(io.BytesIO(raw))
                annotated, dets = engine.predict_pil(im, rec_th=payload.get("rec_threshold"))
                buf = io.BytesIO()
                annotated.save(buf, format="JPEG", quality=92)
                b64_out = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                resp = json.dumps({"annotated_image": b64_out, "detections": dets}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

        def log_message(self, format, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web UI for Recyclable Waste Detection.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Verify engine loads and predicts on a sample image.")
    args = parser.parse_args()

    print(f"Loading models on device={pick_device(args.device)}...", flush=True)
    engine = WasteInferenceEngine(device=args.device)
    print("Models loaded cleanly.", flush=True)

    if args.dry_run:
        sample = next((ROOT / "sample_images").glob("*.jpg"))
        with Image.open(sample) as im:
            _, dets = engine.predict_pil(im)
        print(f"Dry-run OK on {sample.name}: {dets}")
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Web UI running at: http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
