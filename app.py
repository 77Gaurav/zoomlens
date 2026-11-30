"""Streamlit UI for ZoomLens step-by-step vehicle check-in/check-out damage classification."""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from zoomlens_backend import (
    DEFAULT_NOTEBOOK_PATH,
    DEMO_DIR,
    VLM_PROVIDERS,
    build_vlm_client,
    decode_uploaded_image,
    list_demo_images,
    load_notebook_backend,
    load_project_env,
    resolve_vlm_credentials,
)

st.set_page_config(
    page_title="ZoomLens — Vehicle Damage Classification",
    page_icon="🚗",
    layout="wide",
)

DEMO_PAIR_PRESETS: list[dict[str, str]] = [
    {
        "label": "3.png → 4.png | Clean Pair (Fast-Path: No New Damage)",
        "checkin": "3.png",
        "checkout": "4.png",
        "tag": "Clean / Clean",
    },
    {
        "label": "7.png → 8.png | Glare / Artifact Test (VLM False-Positive Rescue)",
        "checkin": "7.png",
        "checkout": "8.png",
        "tag": "Clean / Artifact",
    },
    {
        "label": "35.png → 36.png | Clean Pair (Fast-Path: No New Damage)",
        "checkin": "35.png",
        "checkout": "36.png",
        "tag": "Clean / Clean",
    },
    {
        "label": "67.png → 68.png | Severe Front Damage (6-DoF Affine + VLM)",
        "checkin": "67.png",
        "checkout": "68.png",
        "tag": "New Damage (Front)",
    },
    {
        "label": "71.png → 72.png | Severe Rear Damage (Homography + VLM)",
        "checkin": "71.png",
        "checkout": "72.png",
        "tag": "New Damage (Rear)",
    },
]


@st.cache_resource(show_spinner="Loading ZoomLens.ipynb backend models (YOLO, SuperPoint, LightGlue)...")
def get_backend() -> dict[str, Any]:
    """Caches the ZoomLens.ipynb namespace so heavy vision models load only once."""
    return load_notebook_backend(DEFAULT_NOTEBOOK_PATH)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "image_source_mode": None,
        "checkin_payload": None,
        "checkout_payload": None,
        "show_source_dialog": True,
        "byok_provider": "groq",
        "byok_api_key": "",
        "byok_model": VLM_PROVIDERS["groq"]["default_model"],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _on_dialog_dismiss() -> None:
    st.session_state["show_source_dialog"] = False


def _format_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _load_demo_pair(checkin_name: str, checkout_name: str) -> None:
    p_in = DEMO_DIR / checkin_name
    p_out = DEMO_DIR / checkout_name
    if not p_in.exists() or not p_out.exists():
        st.error(f"Demo image missing in {DEMO_DIR}: {checkin_name} / {checkout_name}")
        return
    st.session_state["checkin_payload"] = {
        "name": checkin_name,
        "bytes": p_in.read_bytes(),
        "source": "Demo",
    }
    st.session_state["checkout_payload"] = {
        "name": checkout_name,
        "bytes": p_out.read_bytes(),
        "source": "Demo",
    }
    st.session_state["image_source_mode"] = "demo"


def _sync_byok_from(key_prefix: str, has_model: bool) -> None:
    """Syncs BYOK provider, key, and model across dialog and sidebar widgets."""
    new_provider = st.session_state[f"{key_prefix}_provider"]
    if new_provider != st.session_state["byok_provider"]:
        st.session_state["byok_provider"] = new_provider
        st.session_state["byok_model"] = VLM_PROVIDERS[new_provider]["default_model"]

    st.session_state["byok_api_key"] = st.session_state[f"{key_prefix}_api_key"]
    if has_model and st.session_state.get(f"{key_prefix}_model", "").strip():
        st.session_state["byok_model"] = st.session_state[f"{key_prefix}_model"].strip()

    for other in ("sidebar_byok", "dialog_byok"):
        if other == key_prefix:
            continue
        if f"{other}_provider" in st.session_state:
            st.session_state[f"{other}_provider"] = st.session_state["byok_provider"]
        if f"{other}_api_key" in st.session_state:
            st.session_state[f"{other}_api_key"] = st.session_state["byok_api_key"]
        if f"{other}_model" in st.session_state:
            st.session_state[f"{other}_model"] = st.session_state["byok_model"]


def _render_byok_controls(key_prefix: str, compact: bool = False) -> None:
    """Renders provider selector, BYOK API key input, and model input bound to session state."""
    provider_keys = list(VLM_PROVIDERS.keys())
    st.session_state.setdefault(f"{key_prefix}_provider", st.session_state["byok_provider"])
    st.session_state.setdefault(f"{key_prefix}_api_key", st.session_state["byok_api_key"])
    st.session_state.setdefault(f"{key_prefix}_model", st.session_state["byok_model"])

    provider = st.selectbox(
        "VLM Provider",
        options=provider_keys,
        format_func=lambda p: f"{VLM_PROVIDERS[p]['label']} ({VLM_PROVIDERS[p]['default_model']})",
        key=f"{key_prefix}_provider",
        on_change=_sync_byok_from,
        args=(key_prefix, not compact),
    )

    env_var = VLM_PROVIDERS[provider]["env_var"]
    st.text_input(
        f"Enter {VLM_PROVIDERS[provider]['label']} API Key (BYOK)",
        type="password",
        placeholder=f"Paste your {env_var} (stored only in this browser session)",
        key=f"{key_prefix}_api_key",
        on_change=_sync_byok_from,
        args=(key_prefix, not compact),
    )

    if not compact:
        st.text_input(
            "VLM Model ID",
            key=f"{key_prefix}_model",
            on_change=_sync_byok_from,
            args=(key_prefix, True),
        )

    resolved_key, source_label = resolve_vlm_credentials(
        st.session_state["byok_provider"], st.session_state["byok_api_key"]
    )
    if resolved_key:
        st.caption(f"Key Status: `{source_label}`")
    else:
        st.warning(
            f"No `{env_var}` configured. Steps 1–4 & clean fast-path run free; "
            "Step 5 VLM verification requires a BYOK key."
        )


@st.dialog("Choose Vehicle Images & API Key (BYOK)", width="large", on_dismiss=_on_dialog_dismiss)
def _open_image_source_dialog() -> None:
    """Modal popup letting the user either pick from the 10 demo images or upload their own."""
    demo_files = list_demo_images(DEMO_DIR)
    demo_names = [p.name for p in demo_files]

    tab_demo, tab_upload = st.tabs(["Use Demo Images (10 Samples)", "Upload Your Own Images"])

    with tab_demo:
        if not demo_names:
            st.error(f"No demo images found in `{DEMO_DIR}`.")
        else:
            pick_mode = st.radio(
                "Demo Selection Mode",
                options=["Curated Pairs (5 Pairs)", "Custom Pick from All 10 Demo Images"],
                horizontal=True,
                key="dialog_demo_mode",
            )
            if pick_mode == "Curated Pairs (5 Pairs)":
                preset_labels = [p["label"] for p in DEMO_PAIR_PRESETS]
                chosen_label = st.selectbox("Select a Curated Pair", options=preset_labels, key="dialog_preset")
                preset = next(p for p in DEMO_PAIR_PRESETS if p["label"] == chosen_label)
                demo_in_name, demo_out_name = preset["checkin"], preset["checkout"]
            else:
                d1, d2 = st.columns(2)
                demo_in_name = d1.selectbox("Check-in (BEFORE)", options=demo_names, index=0, key="dialog_custom_in")
                default_out_idx = 1 if len(demo_names) > 1 else 0
                demo_out_name = d2.selectbox("Check-out (AFTER)", options=demo_names, index=default_out_idx, key="dialog_custom_out")

            p1, p2 = st.columns(2)
            p_in_path, p_out_path = DEMO_DIR / demo_in_name, DEMO_DIR / demo_out_name
            if p_in_path.exists():
                p1.image(str(p_in_path), caption=f"Demo Check-in: {demo_in_name}", width="stretch")
            if p_out_path.exists():
                p2.image(str(p_out_path), caption=f"Demo Check-out: {demo_out_name}", width="stretch")

            if st.button("Use Selected Demo Images", type="primary", width="stretch", key="btn_confirm_demo"):
                _load_demo_pair(demo_in_name, demo_out_name)
                st.session_state["show_source_dialog"] = False
                st.rerun()

    with tab_upload:
        u1, u2 = st.columns(2)
        up_in = u1.file_uploader(
            "Upload Check-in Image (BEFORE)",
            type=["png", "jpg", "jpeg", "webp"],
            key="dialog_upload_in",
        )
        up_out = u2.file_uploader(
            "Upload Check-out Image (AFTER)",
            type=["png", "jpg", "jpeg", "webp"],
            key="dialog_upload_out",
        )
        if up_in is not None or up_out is not None:
            pv1, pv2 = st.columns(2)
            if up_in is not None:
                _, pil_in = decode_uploaded_image(up_in.getvalue())
                pv1.image(pil_in, caption=f"Check-in: {up_in.name}", width="stretch")
            if up_out is not None:
                _, pil_out = decode_uploaded_image(up_out.getvalue())
                pv2.image(pil_out, caption=f"Check-out: {up_out.name}", width="stretch")

        if st.button(
            "Use Uploaded Images",
            type="primary",
            width="stretch",
            disabled=(up_in is None or up_out is None),
            key="btn_confirm_upload",
        ):
            st.session_state["checkin_payload"] = {
                "name": up_in.name,
                "bytes": up_in.getvalue(),
                "source": "Upload",
            }
            st.session_state["checkout_payload"] = {
                "name": up_out.name,
                "bytes": up_out.getvalue(),
                "source": "Upload",
            }
            st.session_state["image_source_mode"] = "upload"
            st.session_state["show_source_dialog"] = False
            st.rerun()

    st.divider()
    has_any_key = resolve_vlm_credentials(
        st.session_state["byok_provider"], st.session_state["byok_api_key"]
    )[0] is not None
    with st.expander("Bring Your Own Key (BYOK) — Optional VLM API Key", expanded=not has_any_key):
        _render_byok_controls("dialog_byok", compact=True)


def _render_step1_side(col: Any, title: str, res: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Renders Step 1 quality gate metrics for a single image (check-in or check-out)."""
    with col:
        badge = "✅ PASS" if res["passed"] else f"❌ FAIL ({res['reason']})"
        st.markdown(f"**{title}:** {badge}")
        car = res.get("car") or {}
        m1, m2, m3 = st.columns(3)
        m1.metric("Car Confidence", _format_pct(car.get("conf")) if car.get("box") else "None")
        m2.metric("Car Area Ratio", _format_pct(car.get("area_ratio")), delta=f"min {cfg['min_car_area_ratio']:.0%}")
        blur = res.get("blur_score")
        m3.metric(
            "Laplacian Blur",
            f"{blur:.1f}" if blur is not None else "N/A",
            delta=f"min {cfg['blur_thresh']:.0f}" if blur is not None else None,
        )
        if res.get("brightness") is not None and res.get("contrast") is not None:
            st.caption(
                f"Brightness: `{res['brightness']:.1f}` (allowed `{cfg['min_brightness']:.0f}–{cfg['max_brightness']:.0f}`) | "
                f"Contrast (std): `{res['contrast']:.1f}` (min `{cfg['min_contrast']:.0f}`)"
            )


def _render_figure(save_path: Path, caption: str) -> None:
    if save_path.exists():
        st.image(str(save_path), caption=caption, width="stretch")


def _run_step3(
    backend: dict[str, Any],
    crop_in: Any,
    crop_out: Any,
    tracer: Any,
    out_dir: Path,
    log_buf: io.StringIO,
) -> dict[str, Any]:
    """Executes and renders Step 3 (YOLO Damage + Part Detection)."""
    step3_path = out_dir / "step3_damage_and_parts.png"
    with st.status("Step 3: Running YOLO Damage & Part Localization...", expanded=True) as status:
        with contextlib.redirect_stdout(log_buf):
            s3 = backend["step3_detect_damage_and_parts"](
                crop_in, crop_out, tracer, visualize=False, save_path=step3_path
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Check-in Detections", len(s3["det_in"]))
        c2.metric("Check-out Detections", len(s3["det_out"]))
        c3.metric("Check-in Damage Area", f"{s3['dmg_area_in']:.2%}")
        c4.metric("Check-out Damage Area", f"{s3['dmg_area_out']:.2%}")

        det_rows = []
        for side, dets in (("CHECK-IN", s3["det_in"]), ("CHECK-OUT", s3["det_out"])):
            for d in dets:
                det_rows.append(
                    {
                        "image": side,
                        "label": d["label"],
                        "confidence": round(float(d["conf"]), 4),
                        "part": d["part"],
                        "part_source": d["part_source"],
                        "area_px": d["area"],
                        "bbox": str(d["bbox"]),
                    }
                )
        if det_rows:
            st.dataframe(pd.DataFrame(det_rows), width="stretch", hide_index=True)
        else:
            st.info("No damage instances detected above threshold on either crop.")

        _render_figure(step3_path, "Step 3: YOLO Damage Classification & Damaged Part Localization")
        status.update(
            label=f"Step 3: Damage & Part Detection — {len(s3['det_in'])} check-in / {len(s3['det_out'])} check-out detections",
            state="complete",
            expanded=True,
        )
    return s3


def _run_step2(
    backend: dict[str, Any],
    crop_in: Any,
    crop_out: Any,
    tracer: Any,
    exclude_mask_out: Any,
    out_dir: Path,
    log_buf: io.StringIO,
) -> dict[str, Any]:
    """Executes and renders Step 2 (SuperPoint + LightGlue Geometric Alignment)."""
    step2_path = out_dir / "step2_alignment.png"
    cfg = backend["CONFIG"]
    with st.status("Step 2: Running SuperPoint + LightGlue Geometric Alignment...", expanded=True) as status:
        with contextlib.redirect_stdout(log_buf):
            s2 = backend["step2_align_superpoint_lightglue"](
                crop_in,
                crop_out,
                tracer,
                exclude_mask_out=exclude_mask_out,
                visualize=False,
                save_path=step2_path,
            )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Alignment", "ALIGNED" if s2["is_aligned"] else "UNALIGNED")
        c2.metric("Transform", s2["transform_type"].upper())
        c3.metric("Raw Matches", s2["num_raw_matches"])
        c4.metric("Inliers", s2["num_inliers"], delta=f"min {cfg['min_inliers']}")
        c5.metric("Inlier Ratio", f"{s2['inlier_ratio']:.1%}", delta=f"min {cfg['min_inlier_ratio']:.0%}")

        _render_figure(step2_path, "Step 2: SuperPoint + LightGlue Alignment & 50/50 Warped Overlay")
        status.update(
            label=f"Step 2: Geometric Alignment — {'ALIGNED' if s2['is_aligned'] else 'UNALIGNED'} ({s2['transform_type'].upper()}, {s2['num_inliers']} inliers)",
            state="complete",
            expanded=True,
        )
    return s2


def main() -> None:
    _init_session_state()

    st.title("ZoomLens — Vehicle Damage Inspection")
    st.caption("Select a Check-in (before) and Check-out (after) vehicle image—or try the built-in demo gallery—to run the 5-step pipeline.")

    present_keys = load_project_env()
    try:
        backend = get_backend()
    except Exception as exc:
        st.error(f"Failed to initialize ZoomLens.ipynb backend: {exc}")
        st.stop()

    cfg = backend["CONFIG"]

    # Open source/BYOK selection popup when active
    if st.session_state["show_source_dialog"]:
        _open_image_source_dialog()

    with st.sidebar:
        st.header("API Key (BYOK)")
        _render_byok_controls("sidebar_byok", compact=False)

        c_test, c_clear = st.columns(2)
        if c_test.button("Ping VLM Key", width="stretch"):
            active_provider = st.session_state["byok_provider"]
            active_model = st.session_state["byok_model"]
            api_key, _ = resolve_vlm_credentials(active_provider, st.session_state["byok_api_key"])
            if not api_key:
                st.error("Enter a BYOK key or configure server env first.")
            else:
                try:
                    t0 = time.perf_counter()
                    client = build_vlm_client(active_provider, api_key)
                    resp = client["session"].post(
                        client["endpoint"],
                        json={
                            "model": active_model,
                            "messages": [{"role": "user", "content": 'Return JSON: {"ok": true}'}],
                            "max_tokens": 32,
                            "response_format": {"type": "json_object"},
                            **({"reasoning_effort": "none"} if active_provider == "groq" and "qwen3.8" in active_model else {}),
                        },
                        timeout=20,
                    )
                    resp.raise_for_status()
                    st.success(f"Connected ({(time.perf_counter() - t0) * 1000:.0f} ms)")
                except Exception as exc:
                    st.error(f"Ping failed: {exc}")

        if c_clear.button("Clear BYOK", width="stretch", disabled=not st.session_state["byok_api_key"]):
            st.session_state["byok_api_key"] = ""
            for prefix in ("sidebar_byok", "dialog_byok"):
                if f"{prefix}_api_key" in st.session_state:
                    st.session_state[f"{prefix}_api_key"] = ""
            st.rerun()

        st.divider()
        st.header("Backend Status")
        active_provider = st.session_state["byok_provider"]
        active_model = st.session_state["byok_model"]
        _, key_source = resolve_vlm_credentials(active_provider, st.session_state["byok_api_key"])
        st.markdown(f"- **Notebook:** `{DEFAULT_NOTEBOOK_PATH.name}`")
        st.markdown(f"- **Device:** `{backend['DEVICE']}`")
        st.markdown(f"- **Active VLM:** `{active_provider}:{active_model}`")
        st.markdown(f"- **Active Key Source:** `{key_source}`")
        st.markdown(f"- **Env Keys Loaded:** `{', '.join(present_keys) if present_keys else 'None'}`")
        damage_aware = st.checkbox(
            "Damage-aware alignment (Step 3 before Step 2)",
            value=True,
            help="Masks detected checkout damage pixels before RANSAC homography/affine fitting.",
        )

    # Top bar to trigger the Upload/Demo popup anytime or switch inline
    bar1, bar2, bar3 = st.columns([1.4, 1.4, 3.2])
    if bar1.button("Choose Images (Upload or Demo Popup)", type="secondary", width="stretch"):
        st.session_state["show_source_dialog"] = True
        st.rerun()
    if bar2.button("Load Sample Damage Pair (67 → 68)", width="stretch"):
        _load_demo_pair("67.png", "68.png")
        st.rerun()

    checkin_payload = st.session_state.get("checkin_payload")
    checkout_payload = st.session_state.get("checkout_payload")
    if checkin_payload and checkout_payload:
        bar3.info(
            f"Loaded **{checkin_payload['source']}** pair: "
            f"`{checkin_payload['name']}` → `{checkout_payload['name']}`"
        )
    else:
        bar3.warning("No image pair loaded yet. Use the popup or upload files below.")

    # Direct inline uploaders remain available even if the user closes the popup
    with st.expander("Direct File Upload (or use the Demo/Upload popup above)", expanded=(checkin_payload is None)):
        col_in, col_out = st.columns(2)
        with col_in:
            checkin_file = st.file_uploader(
                "Check-in Image (BEFORE)",
                type=["png", "jpg", "jpeg", "webp"],
                key="main_checkin_uploader",
            )
            if checkin_file is not None:
                st.session_state["checkin_payload"] = {
                    "name": checkin_file.name,
                    "bytes": checkin_file.getvalue(),
                    "source": "Upload",
                }
                st.session_state["image_source_mode"] = "upload"
        with col_out:
            checkout_file = st.file_uploader(
                "Check-out Image (AFTER)",
                type=["png", "jpg", "jpeg", "webp"],
                key="main_checkout_uploader",
            )
            if checkout_file is not None:
                st.session_state["checkout_payload"] = {
                    "name": checkout_file.name,
                    "bytes": checkout_file.getvalue(),
                    "source": "Upload",
                }
                st.session_state["image_source_mode"] = "upload"

    checkin_payload = st.session_state.get("checkin_payload")
    checkout_payload = st.session_state.get("checkout_payload")

    img_in_bgr = img_out_bgr = None
    if checkin_payload is not None or checkout_payload is not None:
        p1, p2 = st.columns(2)
        if checkin_payload is not None:
            img_in_bgr, pil_in = decode_uploaded_image(checkin_payload["bytes"])
            p1.image(
                pil_in,
                caption=f"Check-in [{checkin_payload['source']}]: {checkin_payload['name']} ({pil_in.width}x{pil_in.height})",
                width="stretch",
            )
        if checkout_payload is not None:
            img_out_bgr, pil_out = decode_uploaded_image(checkout_payload["bytes"])
            p2.image(
                pil_out,
                caption=f"Check-out [{checkout_payload['source']}]: {checkout_payload['name']} ({pil_out.width}x{pil_out.height})",
                width="stretch",
            )

    run_clicked = st.button(
        "Run Step-by-Step Classification",
        type="primary",
        width="stretch",
        disabled=(img_in_bgr is None or img_out_bgr is None),
    )

    if not run_clicked:
        return

    t_pipeline_start = time.perf_counter()
    tracer = backend["PipelineTracer"]()
    out_dir = Path(cfg["output_dir"]) / f"pair_{tracer.trace_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_buf = io.StringIO()

    st.divider()
    st.subheader(f"Step-by-Step Execution (Trace `{tracer.trace_id}`)")

    # ------------------------------------------------------------------
    # STEP 1: Quality Gate
    # ------------------------------------------------------------------
    step1_path = out_dir / "step1_quality_gate.png"
    with st.status("Step 1: Running Quality Gate (YOLO Vehicle + Laplacian Sharpness)...", expanded=True) as status:
        with contextlib.redirect_stdout(log_buf):
            s1 = backend["gate"].run_step1(
                img_in_bgr,
                checkin_payload["name"],
                img_out_bgr,
                checkout_payload["name"],
                tracer,
                visualize=False,
                save_path=step1_path,
            )

        c_in, c_out = st.columns(2)
        _render_step1_side(c_in, "CHECK-IN", s1["checkin"], cfg)
        _render_step1_side(c_out, "CHECK-OUT", s1["checkout"], cfg)
        _render_figure(step1_path, "Step 1: YOLO Vehicle Detection + Laplacian Sharpness Gate")

        if not s1["passed"]:
            status.update(label="Step 1: Quality Gate — QUALITY_GATE_FAILED", state="error", expanded=True)
        else:
            status.update(label="Step 1: Quality Gate — PASSED", state="complete", expanded=True)

    if not s1["passed"]:
        reasons = []
        if not s1["checkin"]["passed"]:
            reasons.append(f"Check-in: {s1['checkin']['reason']}")
        if not s1["checkout"]["passed"]:
            reasons.append(f"Check-out: {s1['checkout']['reason']}")

        st.error(
            "**QUALITY_GATE_FAILED — Pipeline stopped at Step 1.**\n\n"
            "Please stop and upload clearer, well-lit vehicle photos where the car is unobstructed and meets the quality thresholds.\n\n"
            + "\n".join(f"- {r}" for r in reasons)
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Final Decision", "QUALITY_GATE_FAILED")
        m2.metric("Stage Stopped", "Step 1")
        m3.metric("Elapsed Time", f"{time.perf_counter() - t_pipeline_start:.2f}s")
        with st.expander("Pipeline Trace Logs"):
            st.code(log_buf.getvalue() or "No trace logs captured.", language="text")
        st.stop()

    with contextlib.redirect_stdout(log_buf):
        crop_in = backend["crop_and_normalize_car"](img_in_bgr, s1["checkin"]["car"]["box"], tracer)
        crop_out = backend["crop_and_normalize_car"](img_out_bgr, s1["checkout"]["car"]["box"], tracer)

    # ------------------------------------------------------------------
    # STEP 2 & STEP 3
    # ------------------------------------------------------------------
    if damage_aware:
        s3 = _run_step3(backend, crop_in, crop_out, tracer, out_dir, log_buf)
        s2 = _run_step2(backend, crop_in, crop_out, tracer, s3["dmg_mask_out"], out_dir, log_buf)
    else:
        s2 = _run_step2(backend, crop_in, crop_out, tracer, None, out_dir, log_buf)
        s3 = _run_step3(backend, crop_in, crop_out, tracer, out_dir, log_buf)

    # ------------------------------------------------------------------
    # STEP 4: Dual Instance Classification
    # ------------------------------------------------------------------
    step4_path = out_dir / "step4_dual_instance_delta.png"
    with st.status("Step 4: Running Dual-Instance Delta Classification...", expanded=True) as status:
        with contextlib.redirect_stdout(log_buf):
            s4 = backend["step4_dual_instance_classify"](
                crop_in, crop_out, s2, s3, tracer, visualize=False, save_path=step4_path
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Routing Decision", s4["route"])
        c2.metric("Total Findings", len(s4["findings"]))
        c3.metric("Actionable Candidates", len(s4["vlm_candidates"]))

        if s4["findings"]:
            f_rows = [
                {
                    "status": f["status"],
                    "label": f["label"],
                    "part": f["part"],
                    "confidence": round(float(f["conf"]), 4),
                    "max_iou": round(float(f["max_iou"]), 4),
                    "fov_ratio": round(float(f["fov_ratio"]), 4),
                }
                for f in s4["findings"]
            ]
            st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

        _render_figure(step4_path, "Step 4: Dual-Instance Classification & Delta ROIs")
        status.update(
            label=f"Step 4: Dual-Instance Delta — {s4['route']} ({len(s4['vlm_candidates'])} actionable candidates)",
            state="complete",
            expanded=True,
        )

    # ------------------------------------------------------------------
    # STEP 5: VLM Verification
    # ------------------------------------------------------------------
    active_provider = st.session_state["byok_provider"]
    active_model = st.session_state["byok_model"]
    provider_meta = VLM_PROVIDERS[active_provider]
    cfg["vlm_provider"] = active_provider
    cfg["vlm_model"] = active_model
    cfg["vlm_endpoint"] = provider_meta["endpoint"]
    cfg["vlm_min_interval_sec"] = provider_meta["min_interval_sec"]

    needs_vlm = (
        s4["route"] != "REJECT_MISMATCH"
        and bool(s4.get("has_new_damage"))
        and len(s4.get("vlm_candidates", [])) > 0
    )
    api_key, key_source = resolve_vlm_credentials(active_provider, st.session_state["byok_api_key"])
    if needs_vlm and not api_key:
        st.error(
            f"**API Key Required for Step 5 ({active_provider}:{active_model})**\n\n"
            f"Step 4 flagged **{len(s4['vlm_candidates'])}** actionable damage candidate(s) requiring VLM adjudication, "
            f"but no `{provider_meta['env_var']}` is configured. "
            "Please enter your API key in the **API Key (BYOK)** section in the left sidebar and re-run."
        )
        st.stop()

    vlm_client = build_vlm_client(active_provider, api_key) if api_key else None

    step5_path = out_dir / "step5_vlm_verdict.png"
    with st.status(f"Step 5: Running VLM Verification ({active_provider}:{active_model})...", expanded=True) as status:
        with contextlib.redirect_stdout(log_buf):
            s5 = backend["step5_vlm_verify"](
                crop_in,
                crop_out,
                s4,
                tracer,
                vlm_client=vlm_client,
                visualize=False,
                save_path=step5_path,
            )

        adj = s5.get("adjudication")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final Decision", s5["final_decision"])
        c2.metric("VLM Called", f"Yes ({key_source})" if s5["vlm_called"] else "No (Fast-Path)")
        if adj:
            c3.metric("VLM Confidence", f"{adj['confidence']:.1%}")
            c4.metric("Severity", adj["severity"])
            st.progress(float(adj["confidence"]), text=f"VLM Adjudication Confidence: {adj['confidence']:.1%}")
            st.markdown(
                f"- **Same Vehicle & View:** `{adj['same_vehicle_and_view']}`\n"
                f"- **Damaged Parts:** `{', '.join(adj['damaged_parts']) or 'None'}`\n"
                f"- **Damage Types:** `{', '.join(adj['damage_types']) or 'None'}`\n"
                f"- **Reasoning:** {adj['reasoning']}"
            )
        else:
            c3.metric("VLM Confidence", "Fast-Path (Skipped)")
            c4.metric("Severity", "NONE" if s5["final_decision"] == "NO_NEW_DAMAGE" else "N/A")

        _render_figure(step5_path, "Step 5: VLM Comparison Sheet & Final Verdict")
        status.update(
            label=f"Step 5: VLM Verification — {s5['final_decision']}",
            state="complete",
            expanded=True,
        )

    # ------------------------------------------------------------------
    # FINAL SUMMARY, METRICS & CONFIDENCE
    # ------------------------------------------------------------------
    total_sec = time.perf_counter() - t_pipeline_start
    decision = s5["final_decision"]
    adj = s5.get("adjudication") or {}

    st.divider()
    st.subheader("Classification Summary, Metrics & Confidence")

    if decision == "CONFIRMED_NEW_DAMAGE":
        st.error(f"**Final Verdict: {decision}** — New vehicle damage confirmed at check-out.")
    elif decision in ("NO_NEW_DAMAGE", "PRE_EXISTING_DAMAGE", "FALSE_POSITIVE_ARTIFACT"):
        st.success(f"**Final Verdict: {decision}** — No new billable damage confirmed.")
    else:
        st.warning(f"**Final Verdict: {decision}** — Please review or re-upload matching vehicle angles.")

    all_dets = s3["det_in"] + s3["det_out"]
    max_det_conf = max((float(d["conf"]) for d in all_dets), default=None)
    vlm_conf = float(adj["confidence"]) if "confidence" in adj else None

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final Verdict", decision)
    k2.metric("VLM Confidence", _format_pct(vlm_conf) if vlm_conf is not None else "Fast-Path")
    k3.metric("Max YOLO Damage Conf", _format_pct(max_det_conf))
    k4.metric("Alignment Inlier Ratio", f"{s2['inlier_ratio']:.1%}")
    k5.metric("Severity", adj.get("severity", "NONE" if decision == "NO_NEW_DAMAGE" else "N/A"))
    k6.metric("Total Runtime", f"{total_sec:.2f}s")

    result_payload = {
        "trace_id": tracer.trace_id,
        "image_source": checkin_payload["source"],
        "stage_stopped": 5,
        "route": s4["route"],
        "transform_type": s2["transform_type"],
        "num_inliers": s2["num_inliers"],
        "inlier_ratio": round(float(s2["inlier_ratio"]), 4),
        "in_dets": len(s3["det_in"]),
        "out_dets": len(s3["det_out"]),
        "actionable_candidates": len(s4["vlm_candidates"]),
        "vlm_called": s5["vlm_called"],
        "vlm_provider": active_provider if s5["vlm_called"] else None,
        "vlm_model": active_model if s5["vlm_called"] else None,
        "final_decision": decision,
        "y_pred": 1 if decision == "CONFIRMED_NEW_DAMAGE" else 0,
        "adjudication": s5["adjudication"],
        "artifacts_dir": str(out_dir),
    }

    with st.expander("Step Timing Waterfall, JSON Output & Trace Logs"):
        if tracer.spans:
            st.dataframe(pd.DataFrame(tracer.spans), width="stretch", hide_index=True)
        st.json(result_payload)
        st.code(log_buf.getvalue() or "No trace logs captured.", language="text")


if __name__ == "__main__":
    main()
