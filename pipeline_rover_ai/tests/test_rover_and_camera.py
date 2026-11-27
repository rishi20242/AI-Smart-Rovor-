import time
import unittest

from pipeline_rover_ai.camera import (
    CameraConfig,
    CameraManager,
    ThermalCameraConfig,
    ThermalCameraManager,
)
from pipeline_rover_ai.detector import DetectorConfig, PipelineDefectDetector
from pipeline_rover_ai.rover_interface import MockRoverInterface


class TestRoverAndCamera(unittest.TestCase):
    def test_camera_synthetic_fallback_returns_frames(self) -> None:
        cam = CameraManager(CameraConfig(source=99, width=320, height=240, use_synthetic_fallback=True))
        self.assertTrue(cam.open())
        self.assertTrue(cam.is_synthetic)
        pkt = cam.read_frame()
        self.assertIsNotNone(pkt)
        assert pkt is not None
        self.assertEqual(pkt.frame_index, 1)
        cam.close()
        self.assertFalse(cam.is_open)

    def test_thermal_camera_and_hotspot_detection(self) -> None:
        tcam = ThermalCameraManager(ThermalCameraConfig(source=98, width=64, height=48, use_synthetic_fallback=True))
        self.assertTrue(tcam.open())
        pkt = tcam.read_frame()
        self.assertIsNotNone(pkt)
        assert pkt is not None
        self.assertGreater(pkt.max_temp_c, pkt.ambient_temp_c + 8.5)

        det = PipelineDefectDetector(DetectorConfig(allow_placeholder_fallback=True))
        batch = det.detect_thermal_anomalies(
            pkt.temp_matrix_c,
            ambient_temp_c=pkt.ambient_temp_c,
            hotspot_delta_c=8.5,
            is_synthetic=pkt.is_synthetic,
        )
        self.assertGreaterEqual(len(batch.detections), 1)
        self.assertEqual(batch.detections[0].label, "thermal_hotspot")
        tcam.close()

    def test_rover_safety_estop_and_clamping(self) -> None:
        rover = MockRoverInterface(max_linear_speed_mps=0.5, max_angular_speed_radps=0.8, watchdog_timeout_sec=1.0)
        self.assertFalse(rover.move_forward(0.2))  # disconnected

        self.assertTrue(rover.connect())
        self.assertTrue(rover.send_velocity(5.0, 0.0))  # clamped to max
        telem = rover.get_telemetry()
        self.assertEqual(telem.linear_speed_mps, 0.5)

        rover.emergency_stop()
        telem_estop = rover.get_telemetry()
        self.assertTrue(telem_estop.estop_active)
        self.assertEqual(telem_estop.linear_speed_mps, 0.0)
        self.assertFalse(rover.move_forward(0.2))  # blocked while E-stop active

        rover.clear_emergency_stop()
        self.assertTrue(rover.move_forward(0.2))
        time.sleep(0.06)
        self.assertTrue(rover.move_backward(0.2))
        time.sleep(0.06)
        rover.stop()
        final_telem = rover.get_telemetry()
        self.assertEqual(final_telem.linear_speed_mps, 0.0)
        self.assertGreater(final_telem.distance_traveled_m, 0.0)
        self.assertGreaterEqual(final_telem.distance_traveled_m, final_telem.position_m)


if __name__ == "__main__":
    unittest.main()
