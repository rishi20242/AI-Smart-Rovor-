import os
import tempfile
import unittest

from pipeline_rover_ai.database import InspectionDatabase


class TestInspectionDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_inspections.db")
        self.db = InspectionDatabase(self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        self.tmpdir.cleanup()

    def test_session_detection_and_review_lifecycle(self) -> None:
        sid = self.db.create_session(
            pipeline_segment="SEG-01",
            operator_name="Tester",
            camera_source="cam:0",
            model_name="placeholder",
            is_placeholder_model=True,
        )
        self.assertGreater(sid, 0)

        det_id = self.db.record_detection(
            session_id=sid,
            frame_index=12,
            defect_category="crack",
            confidence=0.44,
            bbox=(10, 20, 110, 45),
            needs_review=True,
            is_placeholder_model=True,
            position_m=1.25,
            heading_deg=90.0,
            sharpness_score=110.5,
            brightness_score=115.0,
        )
        self.assertGreater(det_id, 0)

        rows = self.db.list_detections(session_id=sid)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_status"], "pending_review")
        self.assertEqual(rows[0]["needs_review"], 1)

        updated = self.db.update_review_status(det_id, "confirmed_defect", "Verified weld toe crack")
        self.assertTrue(updated)

        summary = self.db.get_session_summary(sid)
        self.assertEqual(summary["total_detections"], 1)
        self.assertEqual(summary["by_review_status"]["confirmed_defect"], 1)
        self.assertEqual(summary["uncertain_for_review"], 0)

        with self.assertRaises(ValueError):
            self.db.update_review_status(det_id, "invalid_status")


if __name__ == "__main__":
    unittest.main()
