"""Streamlit operator dashboard for Pipeline Rover Vision AI."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    import streamlit as st  # type: ignore
except ImportError:
    st = None  # type: ignore

from pipeline_rover_ai.agent_workflow import AgentConfig, InspectionAgent
from pipeline_rover_ai.camera import (
    CameraConfig,
    CameraManager,
    ThermalCameraConfig,
    ThermalCameraManager,
    discover_usb_cameras,
)
from pipeline_rover_ai.database import InspectionDatabase
from pipeline_rover_ai.detector import DetectorConfig, PipelineDefectDetector
from pipeline_rover_ai.image_processing import ImageProcessor, ProcessingConfig
from pipeline_rover_ai.report_generator import ReportGenerator
from pipeline_rover_ai.rover_interface import MockRoverInterface, SerialRoverInterface


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    if yaml is not None and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    if st is None:
        raise RuntimeError("Streamlit is not installed. Run `pip install -r requirements.txt` first.")

    st.set_page_config(page_title="Pipeline Rover Vision AI", layout="wide")
    cfg = load_config()

    st.title("Pipeline Rover Surface Inspection Console")
    st.caption("Detections are potential surface anomalies requiring qualified engineering verification.")

    if "db" not in st.session_state:
        db_path = cfg.get("database", {}).get("sqlite_path", "inspection_results/inspections.db")
        st.session_state.db = InspectionDatabase(db_path)
    if "rover" not in st.session_state:
        rover_cfg = cfg.get("rover", {})
        if rover_cfg.get("mode") == "serial":
            st.session_state.rover = SerialRoverInterface(
                port=rover_cfg.get("serial_port", "/dev/ttyUSB0"),
                baud_rate=int(rover_cfg.get("baud_rate", 115200)),
            )
        else:
            st.session_state.rover = MockRoverInterface(
                max_linear_speed_mps=float(rover_cfg.get("max_linear_speed_mps", 0.6)),
                max_angular_speed_radps=float(rover_cfg.get("max_angular_speed_radps", 1.0)),
                watchdog_timeout_sec=float(rover_cfg.get("watchdog_timeout_sec", 2.5)),
            )
        st.session_state.rover.connect()

    db: InspectionDatabase = st.session_state.db
    rover: MockRoverInterface = st.session_state.rover

    with st.sidebar:
        st.header("Camera & Preprocessing")
        available_cams = discover_usb_cameras(4)
        cam_options = available_cams if available_cams else [0]
        cam_idx = st.selectbox("RGB Camera Source Index", options=cam_options, index=0)
        sensor_mode = st.selectbox("Sensor Modality", options=["RGB + Thermal Fusion", "RGB Optical", "Thermal IR"], index=0)
        thermal_idx = st.number_input("Thermal Camera Index", min_value=0, max_value=10, value=1)
        hotspot_delta_c = st.slider("Thermal Hotspot ΔT (°C)", 3.0, 25.0, 8.5, 0.5)
        brightness = st.slider("Brightness Delta", -80, 80, 0)
        contrast = st.slider("Contrast Alpha", 0.5, 2.5, 1.1, 0.05)
        gamma = st.slider("Gamma Correction", 0.4, 2.2, 1.0, 0.05)
        use_clahe = st.checkbox("Enable CLAHE Lighting Equalization", value=True)
        denoise = st.slider("Denoise Strength", 0, 10, 3)

        st.header("AI Detection Thresholds")
        conf_thresh = st.slider("Anomaly Confidence Threshold", 0.10, 0.95, 0.55, 0.05)
        review_thresh = st.slider("Uncertain Review Threshold", 0.10, conf_thresh, min(0.30, conf_thresh), 0.05)

        st.header("Rover Safety & Motion")
        if st.button("EMERGENCY STOP", type="primary", use_container_width=True):
            rover.emergency_stop()
        if st.button("Clear E-Stop", use_container_width=True):
            rover.clear_emergency_stop()

        c1, c2, c3 = st.columns(3)
        if c2.button("Forward"):
            rover.move_forward(0.25)
        if c1.button("Left"):
            rover.turn_left(0.45)
        if c2.button("Stop"):
            rover.stop()
        if c3.button("Right"):
            rover.turn_right(0.45)
        if c2.button("Reverse"):
            rover.move_backward(0.20)

    det_cfg = cfg.get("detector", {})
    detector = PipelineDefectDetector(
        DetectorConfig(
            model_path=det_cfg.get("model_path", "models/pipeline_yolo.pt"),
            confidence_threshold=conf_thresh,
            review_threshold=review_thresh,
            allow_placeholder_fallback=True,
        )
    )
    processor = ImageProcessor(
        ProcessingConfig(
            brightness_delta=brightness,
            contrast_alpha=contrast,
            gamma=gamma,
            enable_clahe=use_clahe,
            denoise_strength=denoise,
        )
    )

    if detector.is_placeholder:
        st.warning(
            f"Active detector: {detector.model_label}. Supply trained YOLO weights at "
            f"'{det_cfg.get('model_path', 'models/pipeline_yolo.pt')}' for production defect classification."
        )

    col_session1, col_session2, col_session3 = st.columns([2, 2, 1])
    segment_name = col_session1.text_input("Pipeline Segment ID", value="SEG-API5L-014")
    operator_name = col_session2.text_input("Inspection Engineer", value="Lead Inspector")

    if "session_id" not in st.session_state:
        st.session_state.session_id = db.create_session(
            pipeline_segment=segment_name,
            operator_name=operator_name,
            camera_source=f"cam:{cam_idx}",
            model_name=detector.model_label,
            is_placeholder_model=detector.is_placeholder,
        )
        st.session_state.agent = InspectionAgent(
            session_id=st.session_state.session_id,
            processor=processor,
            detector=detector,
            database=db,
            config=AgentConfig(),
        )

    agent: InspectionAgent = st.session_state.agent
    agent.processor = processor
    agent.detector = detector

    if col_session3.button("Finalize Session"):
        summary = agent.finalize_session()
        st.success(f"Session #{st.session_state.session_id} finalized.")
        st.json(summary)

    feed_col, metrics_col = st.columns([3, 2])
    with feed_col:
        st.subheader("Live Inspection Feed")
        if st.button("Capture & Inspect Frame"):
            telem = rover.get_telemetry()
            if sensor_mode in ("RGB Optical", "RGB + Thermal Fusion"):
                cam = CameraManager(CameraConfig(source=cam_idx, use_synthetic_fallback=True))
                cam.open()
                packet = cam.read_frame()
                cam.close()
                if packet is not None:
                    outcome = agent.process_frame(packet, telemetry=telem)
                    if cv2 is not None and hasattr(outcome.annotated_frame, "shape"):
                        rgb = cv2.cvtColor(outcome.annotated_frame, cv2.COLOR_BGR2RGB)
                        st.image(rgb, caption=f"RGB Frame #{outcome.frame_index} ({packet.source_label})")
                    st.write(
                        f"Quality Gate: {'PASS' if outcome.quality_metrics.passed else 'REJECTED'} | "
                        f"Sharpness: {outcome.quality_metrics.sharpness_laplacian} | "
                        f"Brightness: {outcome.quality_metrics.mean_brightness}"
                    )

            if sensor_mode in ("Thermal IR", "RGB + Thermal Fusion"):
                tcam = ThermalCameraManager(ThermalCameraConfig(source=int(thermal_idx), use_synthetic_fallback=True))
                tcam.open()
                tpkt = tcam.read_frame()
                tcam.close()
                if tpkt is not None:
                    tbatch = detector.detect_thermal_anomalies(
                        tpkt.temp_matrix_c,
                        ambient_temp_c=tpkt.ambient_temp_c,
                        hotspot_delta_c=hotspot_delta_c,
                        is_synthetic=tpkt.is_synthetic,
                    )
                    t_overlay = detector.draw_overlays(tpkt.frame, tbatch)
                    if cv2 is not None and hasattr(t_overlay, "shape"):
                        trgb = cv2.cvtColor(t_overlay, cv2.COLOR_BGR2RGB)
                        st.image(
                            trgb,
                            caption=(
                                f"Thermal IR #{tpkt.frame_index} | Min {tpkt.min_temp_c:.1f}°C · "
                                f"Ambient {tpkt.ambient_temp_c:.1f}°C · Peak {tpkt.max_temp_c:.1f}°C"
                            ),
                        )

    with metrics_col:
        telem = rover.get_telemetry()
        st.subheader("Session & Rover Telemetry")
        st.metric("Distance Traveled (m)", f"{telem.distance_traveled_m:.2f}")
        st.metric("Axial Station (m)", f"{telem.position_m:.2f}")
        st.metric("Frames Processed", agent.frames_processed)
        st.metric("Saved Anomalies", agent.saved_count)
        st.metric("Uncertain Review Queue", agent.review_queue_count)
        st.metric("E-Stop State", "ACTIVE" if telem.estop_active else "READY")

    st.subheader("Anomaly Verification Queue & Export")
    detections = db.list_detections(session_id=st.session_state.session_id)
    for det in detections[:25]:
        with st.expander(
            f"#{det['id']} | {det['defect_category']} ({det['confidence']:.0%}) | {det['review_status']}"
        ):
            c_a, c_b, c_c = st.columns(3)
            if c_a.button("Confirm Defect", key=f"conf_{det['id']}"):
                db.update_review_status(det["id"], "confirmed_defect", "Verified by engineer")
                st.rerun()
            if c_b.button("Mark False Positive", key=f"fp_{det['id']}"):
                db.update_review_status(det["id"], "false_positive", "False positive")
                st.rerun()
            if c_c.button("Inconclusive", key=f"inc_{det['id']}"):
                db.update_review_status(det["id"], "inconclusive", "Needs manual re-scan")
                st.rerun()

    rep = ReportGenerator(db)
    exp1, exp2 = st.columns(2)
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = rep.export_csv(st.session_state.session_id, os.path.join(tmpdir, "report.csv"))
        pdf_path = rep.export_pdf(st.session_state.session_id, os.path.join(tmpdir, "report.pdf"))
        with open(csv_path, "rb") as f_csv:
            exp1.download_button("Download CSV Report", f_csv.read(), file_name="pipeline_inspection.csv")
        with open(pdf_path, "rb") as f_pdf:
            exp2.download_button("Download PDF Report", f_pdf.read(), file_name="pipeline_inspection.pdf")


if __name__ == "__main__":
    main()
