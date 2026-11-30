# ZoomLens — Hybrid CV + Selective VLM Vehicle Damage Inspection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Vision-YOLOv11%20%2B%20SuperPoint%20%2B%20LightGlue-0ea5e9.svg)](https://github.com/cvg/LightGlue)
[![VLM](https://img.shields.io/badge/VLM-Groq%20Qwen3.8--27B%20%7C%20OpenRouter-8b5cf6.svg)](https://console.groq.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b.svg)](app.py)

**ZoomLens** is a 5-step hybrid computer-vision and Vision-Language Model (VLM) pipeline that detects **new vehicle damage** between **Check-in (BEFORE)** and **Check-out (AFTER)** photos.

Instead of sending every image pair to an expensive VLM, ZoomLens runs fast, local CV stages (YOLO11, SuperPoint, LightGlue, RANSAC homography/affine alignment, and pixel-mask delta matching) and invokes the VLM **only when actionable new or worsened damage candidates are detected**—eliminating external API calls on **78.8%** of evaluated pairs.

---

## End-to-End Pipeline Architecture

```mermaid
flowchart TD
    IN(["Input Pair: Check-in BEFORE + Check-out AFTER"]) --> S1

    S1["Step 1: Quality Gate\nYOLO11n Car + Laplacian Blur + Exposure\nCore: ~37-110 ms | Plots: ~2.3-4.5 s | API: $0.00"]
    S1 -->|"Fail: Low res / blurry / bad exposure / no car"| QG_FAIL(["QUALITY_GATE_FAILED\nTotal: ~0.01-0.10 s | API: $0.00\nClassified: NOT DAMAGED"])
    S1 -->|"Pass"| CROP["Car Crop + Normalization\n5% Padding, 1024px Max Side\nCore: ~10-35 ms | API: $0.00"]

    CROP --> S3["Step 3: Damage & Part Localization\ncar-damage-yolo11m-ft + Spatial Zone\nCore: ~69-459 ms | Plots: ~1.2-1.8 s | API: $0.00"]
    S3 -->|"Outputs dmg_mask_out\n(damage-aware RANSAC)"| S2["Step 2: Geometric Alignment\nSuperPoint + LightGlue + USAC_MAGSAC\nHomography with 6-DoF Affine Fallback\nCore: ~153-494 ms | Plots: ~3.2-7.6 s | API: $0.00"]

    S2 --> S4["Step 4: Dual-Instance Delta Classification\n18px Mask Dilation + FOV & IoU Matching\nCore: ~3-16 ms | Plots: ~1.2-2.3 s | API: $0.00"]

    S4 -->|"REJECT_MISMATCH\n(Unaligned & no severe bypass)"| REUP(["REUPLOAD_REQUIRED\nVLM Skipped | Total: ~0.36 s | API: $0.00\nClassified: NOT DAMAGED"])
    S4 -->|"ALIGNED_DELTA\n0 actionable candidates"| CLEAN(["NO_NEW_DAMAGE (Zero-Cost Fast-Path)\nVLM Skipped | Total: ~0.26-0.44 s | API: $0.00\nClassified: NOT DAMAGED"])
    S4 -->|"ALIGNED_DELTA (>=1 candidate)\nor SEVERE_DAMAGE_BYPASS"| SHEET["Composite Single-Image Sheet\nBEFORE + AFTER + Zoomed ROI (JPEG 1120px)"]

    SHEET --> S5["Step 5: Selective VLM Verification\nGroq qwen/qwen3.8-27b (~2.5K in / ~200 out tokens)\nAPI: ~0.64-1.73 s (+TPM pace if burst) | ~$0.0028 paid / $0 free"]

    S5 -->|"CONFIRMED_NEW_DAMAGE"| DMG(["CONFIRMED_NEW_DAMAGE\nClassified: DAMAGED (y_pred = 1)\nAvg: 6.04 s (no plots) | ~$0.0028 paid / $0 free"])
    S5 -->|"PRE_EXISTING_DAMAGE\nor FALSE_POSITIVE_ARTIFACT"| NODMG_VLM(["PRE_EXISTING / FALSE_POSITIVE\nClassified: NOT DAMAGED (y_pred = 0)\nAvg: 2.53 s (no plots) | ~$0.0028 paid / $0 free"])
    S5 -->|"MISMATCHED_PAIR"| MISMATCH(["MISMATCHED_PAIR\nClassified: Review Required (y_pred = 0)"])

    style DMG fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    style CLEAN fill:#dcfce7,stroke:#16a34a,color:#14532d
    style NODMG_VLM fill:#dcfce7,stroke:#16a34a,color:#14532d
    style QG_FAIL fill:#f3f4f6,stroke:#6b7280,color:#1f2937
    style REUP fill:#fef3c7,stroke:#d97706,color:#78350f
    style MISMATCH fill:#fef3c7,stroke:#d97706,color:#78350f
    style S5 fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
```

> [!NOTE]
> When `damage_aware_alignment=True` (the default in both `app.py` and `Detect_and_classify`), **Step 3 executes before Step 2** so crushed check-out body panels (`dmg_mask_out`) are masked out prior to RANSAC homography/affine fitting.

---

## API Latency & Cost per Step

### Pricing Basis
* **Steps 1–4** run **100% locally** (PyTorch + Ultralytics YOLO11 + SuperPoint/LightGlue + OpenCV). External API cost is **$0.00**.
* **Step 5** defaults to **Groq** (`qwen/qwen3.8-27b`, `reasoning_effort="none"`, `max_tokens=512`, `response_format={"type": "json_object"}`), with **OpenRouter** (`openrouter/free`) or Hugging Face `InferenceClient` as optional alternatives.
  * **Free Tier Cost:** **$0.00 / call**. To stay within Groq's **8K TPM free-tier limit**, `ZoomLens.ipynb` / `zoomlens.py` paces consecutive VLM calls with `vlm_min_interval_sec = 18.0` for `~2.5K`-token vision requests.
  * **Paid Tier Cost Estimate (Groq `qwen/qwen3.8-27b`):** At `$0.80 / 1M` input tokens and `$4.00 / 1M` output tokens, a single composite comparison sheet + prompt (`~2,500` input tokens, `~200` JSON output tokens) costs **`~$0.0028`** (`$0.0020` input + `$0.0008` output), or up to `~$0.0040` at the full `512`-token output cap.

### Step-by-Step Breakdown

Measured directly from `PipelineTracer` span logs in [`ZoomLens.ipynb`](ZoomLens.ipynb) (Colab GPU runtime, warm cache):

| Step | Component & Model / Operation | Core Compute / API Latency | Step Total w/ Plot Artifacts (`visualize=True`) | External API Calls | Cost / Pair (Free Tier) | Cost / Pair (Paid Tier Est.) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Step 1** | **Quality Gate** (`yolo11n.pt` + Laplacian blur + brightness/contrast) | **37 – 111 ms** *(1.9s on 1st cold call)* | **2,271 – 4,466 ms** | `0` (Local) | `$0.00` | `$0.00` |
| **Crop** | **Car Crop & Normalization** (5% padding, `1024px` max side) | **10 – 35 ms** | **10 – 35 ms** | `0` (Local) | `$0.00` | `$0.00` |
| **Step 3** | **Damage & Part Detection** (`shanexf/car-damage-yolo11m-ft`) | **69 – 459 ms** | **1,182 – 1,819 ms** | `0` (Local) | `$0.00` | `$0.00` |
| **Step 2** | **Alignment** (`SuperPoint` + `LightGlue` + `USAC_MAGSAC` / Affine) | **153 – 494 ms** | **3,230 – 7,650 ms** | `0` (Local) | `$0.00` | `$0.00` |
| **Step 4** | **Dual-Instance Delta** (Warp + 18px dilation + FOV & IoU match) | **3 – 16 ms** | **1,176 – 2,308 ms** | `0` (Local) | `$0.00` | `$0.00` |
| **Step 5** | **VLM Adjudication** (`groq:qwen/qwen3.8-27b` on 1 composite JPEG) | **642 – 1,732 ms** *(or `0 ms` on fast-path)* | **4,161 – 6,175 ms** *(or `1,611 ms` fast-path plot)* | `0` or `1` | `$0.00` | **`$0.00`** (skip) / **`~$0.0028`** (called) |

> [!TIP]
> In production headless mode (`visualize=False, save_artifacts=False`), matplotlib figure rendering overhead (~8–13s per pair) is eliminated completely—reducing the entire CV pipeline (Steps 1–4) to **~0.26s–0.44s**.

---

## Overall Time & Cost: Classified Damaged vs. Not Damaged

The table below summarizes end-to-end latency and cost across all **52 evaluated pairs** in [`ZoomLens.ipynb`](ZoomLens.ipynb) (`plots=OFF`, GPU runtime, `SLEEP_PER_PAIR_SEC=10.0` between pairs with `vlm_min_interval_sec=18.0` free-tier pacing):

```mermaid
flowchart LR
    subgraph DMG_PATH["Classified DAMAGED (y_pred = 1)"]
        D1["CONFIRMED_NEW_DAMAGE\nn = 5 / 52 (9.6%)\nVLM Always Called (100%)\nLatency: 1.03s - 9.46s (avg 6.04s)\nCost: $0 free | ~$0.0028 paid"]
    end

    subgraph NODMG_PATH["Classified NOT DAMAGED (y_pred = 0 | n = 47 / 52)"]
        N1["NO_NEW_DAMAGE (Fast-Path)\nn = 23 | VLM Skipped\nLatency: 0.26s - 0.44s (avg 0.32s)\nCost: $0.00"]
        N2["QUALITY_GATE / REUPLOAD\nn = 18 | VLM Skipped\nLatency: 0.01s - 0.36s (avg 0.06s)\nCost: $0.00"]
        N3["FALSE_POSITIVE_ARTIFACT\nn = 6 | VLM Overturned\nLatency: 0.89s - 8.97s (avg 2.53s)\nCost: $0 free | ~$0.0028 paid"]
    end
```

### Detailed Outcome Comparison

| Final Classification | Outcome Path | Share in Eval (`n=52`) | VLM Called? | Headless Latency (Min / Avg / Max) | Latency w/ Plot Artifacts (`visualize=True`) | API Cost (Free Tier) | API Cost (Paid Tier Est.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DAMAGED** (`y_pred = 1`) | `CONFIRMED_NEW_DAMAGE` | `5` (9.6%) | **Yes (100%)** | `1.03s` / **`6.04s`** / `9.46s`* | `13.40s – 14.26s` | `$0.00` | **`~$0.0028` / pair** |
| **NOT DAMAGED** (`y_pred = 0`) | `NO_NEW_DAMAGE` *(Fast-Path)* | `23` (44.2%) | **No (0%)** | `0.26s` / **`0.32s`** / `0.44s` | `16.77s` *(incl. 1st-run cold warmup)* | `$0.00` | **`$0.00` / pair** |
| **NOT DAMAGED** (`y_pred = 0`) | `QUALITY_GATE_FAILED` *(Step 1 Stop)* | `17` (32.7%) | **No (0%)** | `0.01s` / **`0.04s`** / `0.10s` | `—` *(Step 1 plot only)* | `$0.00` | **`$0.00` / pair** |
| **NOT DAMAGED** (`y_pred = 0`) | `REUPLOAD_REQUIRED` *(Step 4 Stop)* | `1` (1.9%) | **No (0%)** | `0.36s` / **`0.36s`** / `0.36s` | `—` *(Steps 1–5 fast-path plots)* | `$0.00` | **`$0.00` / pair** |
| **NOT DAMAGED** (`y_pred = 0`) | `FALSE_POSITIVE_ARTIFACT` *(VLM Rejected)* | `6` (11.5%) | **Yes (100%)** | `0.89s` / **`2.53s`** / `8.97s`* | `—` *(Steps 1–5 + VLM plots)* | `$0.00` | **`~$0.0028` / pair** |
| **NOT DAMAGED (Blended)** | **All `y_pred = 0` pairs combined** | **`47` (90.4%)** | **12.8% (6/47)** | `0.01s` / **`0.50s`** / `8.97s` | — | **`$0.00`** | **`~$0.00036` / pair** |

*\*Why some VLM calls are ~1s while others are ~9s:* When consecutive VLM calls happen within `18.0s` (`CONFIG["vlm_min_interval_sec"]`), [`_call_vlm_with_retry`](zoomlens.py#L1318-L1379) automatically sleeps for the remaining interval (`~7–8s`) to respect Groq's 8K TPM free-tier cap. On a paid tier (with `vlm_min_interval_sec = 0.0`), unthrottled VLM requests complete in **~0.64s–1.73s**, keeping **Damaged** total runtime at **~1.0s–2.1s**.

### Key Takeaways
1. **If Classified DAMAGED:** Every confirmed damage claim goes through **all 5 steps + 1 VLM call** (~1.0s–2.1s unthrottled, `6.04s` average with free-tier rate pacing; `~$0.0028` paid / `$0.00` free). The VLM receives a **single composite comparison sheet** (Before + After + zoomed ROI) instead of multiple high-res images, keeping vision input tokens to `~2.5K`.
2. **If Classified NOT DAMAGED:** **87.2%** of non-damaged pairs never touch the VLM API at all—exiting either at Step 1 (`0.04s` avg), Step 4 mismatch (`0.36s`), or Step 4 clean fast-path (`0.32s` avg) for **$0.00 API cost**. Only noisy YOLO false positives (`12.8%`) escalate to Step 5 for VLM adjudication, yielding a blended cost of **`~$0.00036` per non-damaged pair** on paid APIs (`$0.00` on free tier) and **`0.50s` average latency**.

---

## Benchmark Performance (52 Image Pairs)

Evaluated across `clean_clean` (32 pairs), `clean_damage` (11 pairs), and `both_damage` (9 pairs) in [`ZoomLens.ipynb`](ZoomLens.ipynb):

| Scope | Pairs | Accuracy | Precision | Recall | F1 Score | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **All Evaluated Pairs** | `52` | **84.62%** (`44/52`) | 80.00% | 36.36% | 50.00% | `TN=40 \| FP=1 \| FN=7 \| TP=4` |
| **Accepted Pairs** *(excl. Quality Gate / Reupload)* | `34` | **97.06%** (`33/34`) | **80.00%** | **100.00%** | **88.89%** | `TN=29 \| FP=1 \| FN=0 \| TP=4` |

**Operational Stats (52-pair batch run):**
* **VLM Call Rate:** `11 / 52` (**21.2%**) → **78.8% fast-path API savings**
* **Transform Usage:** `homography: 33`, `none: 18`, `affine: 1`
* **Total Batch Runtime:** `9.4 min` (including `10s/pair` inter-pair sleep + `18s` VLM TPM pacing)
* **Errors:** `0`

---

## Quickstart

### 1. Install Dependencies
```bash
# System packages (Linux / Streamlit Cloud; see packages.txt)
# libgl1 libglib2.0-0 git

pip install -r requirements.txt
```

### 2. Configure API Keys
Copy [`.env.example`](.env.example) to `.env` and add your API key (Groq is configured by default):
```env
GROQ_API_KEY="gsk_your_groq_api_key_here"
# Optional backup / alternative providers:
# OPENROUTER_API_KEY="sk-or-..."
# HF_TOKEN="hf_..."
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```
Upload a **Check-in (BEFORE)** and **Check-out (AFTER)** vehicle image to inspect Step 1–5 metrics, warped alignment overlays, dual-instance delta bounding boxes, VLM verdict & confidence, and the span timing waterfall.

### 4. Run from Python
```python
from zoomlens_backend import load_notebook_backend

backend = load_notebook_backend()
result = backend["Detect_and_classify"](
    checkin_img="path/checkin_image.png",
    checkout_img="path/checkout_image.png",
    damage_aware_alignment=True,
    visualize=False,
    save_artifacts=True,
)
print(result["final_decision"], result["vlm_called"])
```

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| [`app.py`](app.py) | Interactive Streamlit UI with step-by-step cards, alignment toggle, and span timing waterfall |
| [`zoomlens_backend.py`](zoomlens_backend.py) | Loads pipeline symbols from `ZoomLens.ipynb` and syncs `.env` / `st.secrets` keys |
| [`ZoomLens.ipynb`](ZoomLens.ipynb) | Primary 5-step pipeline notebook with saved execution traces and 52-pair evaluation outputs |
| [`zoomlens.py`](zoomlens.py) | Exported Python script mirror of the notebook pipeline (`CONFIG`, `QualityGate`, `Detect_and_classify`) |
| [`requirements.txt`](requirements.txt) | Python dependencies (`torch`, `ultralytics`, `lightglue`, `streamlit`, `pydantic`, etc.) |
| [`packages.txt`](packages.txt) | System-level dependencies for headless OpenCV & git installs |
| [`.env.example`](.env.example) | Template for `GROQ_API_KEY` |
