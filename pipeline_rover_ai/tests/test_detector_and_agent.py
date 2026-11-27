import os
import tempfile
import unittest

from pipeline_rover_ai.agent_workflow import AgentConfig, InspectionAgent, compute_iou
from pipeline_rover_ai.camera import FramePacket
from pipeline_rover_ai.database import InspectionDatabase
from pipeline_rover_ai.detector import (
    DetectorConfig,
    PipelineDefectDetector,
    compute_pipe_clock_location,
)
from pipeline_rover_ai.image_processing import ImageProcessor, ProcessingConfig
from pipeline_rover_ai.rover_interface import RoverTelemetry


def _make_rusty_textured_frame(w: int = 32, h: int = 32):
    frame = []
    for r in range(h):
        row = []
        for c in range(w):
            if 8 <= r <= 22 and 8 <= c <= 22:
                # High-red / low-blue rust-like patch with texture
                delta = 35 if (r + c) % 2 == 0 else 0
                row.append([28, 80 + delta, 185 + delta])  # BGR
            else:
                v = 145 if (r + c) % 2 == 0 else 75
                row.append([v, v, v])
        frame.append(row)
    return frame


class TestDetectorAndAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = InspectionDatabase(os.path.join(self.tmpdir.name, "agent.db"))
        self.processor = ImageProcessor(ProcessingConfig(min_sharpness_laplacian=15.0))
        self.detector = PipelineDefectDetector(
            DetectorConfig(
                model_path=os.path.join(self.tmpdir.name, "nonexistent.pt"),
                confidence_threshold=0.60,
                review_threshold=0.30,
                allow_placeholder_fallback=True,
            )
        )
        self.sid = self.db.create_session(
            pipeline_segment="SEG-AGENT",
            operator_name="Tester",
            camera_source="synthetic",
            model_name=self.detector.model_label,
            is_placeholder_model=self.detector.is_placeholder,
        )
        self.agent = InspectionAgent(
            session_id=self.sid,
            processor=self.processor,
            detector=self.detector,
            database=self.db,
            config=AgentConfig(
                dedup_cooldown_sec=5.0,
                dedup_iou_threshold=0.50,
                dedup_odometry_delta_m=0.25,
                save_raw_and_annotated=False,
                output_dir=self.tmpdir.name,
            ),
        )

    def tearDown(self) -> None:
        self.db.close()
        self.tmpdir.cleanup()

    def test_placeholder_detector_flags_and_agent_deduplicates(self) -> None:
        self.assertTrue(self.detector.is_placeholder)
        frame = _make_rusty_textured_frame()
        telem = RoverTelemetry(position_m=1.0, heading_deg=0.0, connected=True)

        # Frame 1: saves anomaly
        out1 = self.agent.process_frame(
            FramePacket(frame=frame, timestamp=100.0, frame_index=1, source_label="test"),
            telemetry=telem,
        )
        self.assertFalse(out1.quality_rejected, f"Quality issues: {out1.quality_metrics.issues}")
        self.assertGreaterEqual(len(out1.saved_detection_ids), 1)

        # Frame 2 shortly after at same position: suppressed as duplicate
        out2 = self.agent.process_frame(
            FramePacket(frame=frame, timestamp=101.0, frame_index=2, source_label="test"),
            telemetry=telem,
        )
        self.assertEqual(len(out2.saved_detection_ids), 0)
        self.assertGreaterEqual(out2.suppressed_duplicates, 1)

        # Frame 3 after moving past odometry delta: saved as new observation
        telem_moved = RoverTelemetry(position_m=1.6, heading_deg=0.0, connected=True)
        out3 = self.agent.process_frame(
            FramePacket(frame=frame, timestamp=102.0, frame_index=3, source_label="test"),
            telemetry=telem_moved,
        )
        self.assertGreaterEqual(len(out3.saved_detection_ids), 1)

        # Frame 4 low-contrast flat frame: rejected by quality gate
        flat = [[[100, 100, 100] for _ in range(16)] for _ in range(16)]
        out4 = self.agent.process_frame(
            FramePacket(frame=flat, timestamp=103.0, frame_index=4, source_label="test"),
            telemetry=telem_moved,
        )
        self.assertTrue(out4.quality_rejected)

        summary = self.agent.finalize_session()
        self.assertEqual(summary["agent_metrics"]["frames_processed"], 4)
        self.assertEqual(summary["agent_metrics"]["frames_rejected_quality"], 1)
        self.assertGreaterEqual(summary["agent_metrics"]["duplicates_suppressed"], 1)

    def test_iou_calculation(self) -> None:
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_pipe_clock_location_and_gps_persistence(self) -> None:
        clk_top, ang_top = compute_pipe_clock_location((45, 5, 55, 15), 100, 100)
        self.assertEqual(clk_top, "12:00")
        self.assertAlmostEqual(ang_top, 0.0)

        clk_bot, ang_bot = compute_pipe_clock_location((45, 85, 55, 95), 100, 100)
        self.assertEqual(clk_bot, "6:00")
        self.assertAlmostEqual(ang_bot, 180.0)

        frame = _make_rusty_textured_frame()
        telem = RoverTelemetry(
            position_m=25.5,
            heading_deg=45.0,
            latitude=29.7604,
            longitude=-95.3698,
            weld_joint_id="JNT-208",
            connected=True,
        )
        out = self.agent.process_frame(
            FramePacket(frame=frame, timestamp=200.0, frame_index=10, source_label="test"),
            telemetry=telem,
        )
        self.assertGreaterEqual(len(out.saved_detection_ids), 1)
        saved = self.db.list_detections(session_id=self.sid)[0]
        self.assertEqual(saved["weld_joint"], "JNT-208")
        self.assertAlmostEqual(saved["latitude"], 29.7604)
        self.assertIsNotNone(saved["clock_position"])


if __name__ == "__main__":
    unittest.main()
