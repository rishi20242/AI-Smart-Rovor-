import csv
import os
import tempfile
import unittest

from pipeline_rover_ai.database import InspectionDatabase
from pipeline_rover_ai.report_generator import ReportGenerator
from pipeline_rover_ai.train_pipeline import (
    SampleRecord,
    assert_no_group_leakage,
    evaluate_predictions,
    split_dataset_by_group,
)


class TestReportAndTraining(unittest.TestCase):
    def test_csv_and_pdf_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = InspectionDatabase(os.path.join(tmpdir, "rep.db"))
            sid = db.create_session("SEG-RPT", "Engineer A", "cam:0", "yolo:test", False)
            db.record_detection(
                session_id=sid,
                frame_index=5,
                defect_category="coating_damage",
                confidence=0.82,
                bbox=(5, 5, 60, 60),
                needs_review=False,
                is_placeholder_model=False,
                position_m=4.5,
            )

            gen = ReportGenerator(db)
            csv_path = gen.export_csv(sid, os.path.join(tmpdir, "out.csv"))
            pdf_path = gen.export_pdf(sid, os.path.join(tmpdir, "out.pdf"))

            self.assertTrue(os.path.isfile(csv_path))
            self.assertTrue(os.path.isfile(pdf_path))

            with open(csv_path, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["defect_category"], "coating_damage")

            with open(pdf_path, "rb") as f:
                header = f.read(5)
            self.assertEqual(header, b"%PDF-")
            db.close()

    def test_leakage_free_split_and_evaluation_metrics(self) -> None:
        samples = [
            SampleRecord(f"img_{g}_{i}.jpg", f"lbl_{g}_{i}.txt", segment_group_id=f"spool_{g}")
            for g in range(10)
            for i in range(4)
        ]
        splits = split_dataset_by_group(samples, 0.70, 0.15, 0.15, seed=7)
        assert_no_group_leakage(splits)
        self.assertEqual(len(splits["train"]) + len(splits["val"]) + len(splits["test"]), 40)

        summary = evaluate_predictions(
            ground_truth_labels=["crack", "crack", "corrosion", "scratch"],
            predicted_labels=["crack", "scratch", "corrosion", "scratch"],
        )
        self.assertEqual(summary.true_positives, 3)
        self.assertEqual(summary.false_positives, 1)
        self.assertEqual(summary.false_negatives, 1)
        self.assertAlmostEqual(summary.per_class_metrics["crack"]["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
