"""Unit tests for Stage 6 Phase 12 blinded human evaluation & multi-shape tracer (`src/human_eval.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.human_eval import (
    AnnotationRecord,
    compute_inter_annotator_agreement,
    export_blinded_study_package,
    rasterize_annotation_shapes,
    save_annotation_record,
)
from src.preprocessing import compute_letterbox_geometry, compute_mask_topology


class TestHumanEval(unittest.TestCase):
    def test_rasterize_multi_component_hole_and_open_curve(self) -> None:
        geom = compute_letterbox_geometry(1500, 1000, 128)
        valid = geom.build_valid_mask()
        y0, y1, x0, x1 = geom.valid_box

        rec = AnnotationRecord(
            blind_file="img_0000.png",
            annotator_id="R1",
            image_shape=(128, 128),
            # Component 1: ring with hole; Component 2: separate island
            outer_polygons=[
                [(30, 50), (60, 50), (60, 82), (30, 82)],
                [(96, 60), (112, 60), (112, 76), (96, 76)],
            ],
            hole_polygons=[
                [(40, 58), (50, 58), (50, 72), (40, 72)],
            ],
            # Open curve anchored along top valid boundary y0
            open_curves=[
                [(48, float(y0)), (56, float(y0 + 14)), (68, float(y0 + 14)), (76, float(y0))],
            ],
            open_curve_interior_points=[(62.0, float(y0 + 6))],
            tip_landmarks=[(60.0, 50.0)],
            notch_landmarks=[(56.0, float(y0 + 14))],
        )
        m = rasterize_annotation_shapes(rec, valid_mask=valid)
        self.assertFalse(bool((m & ~valid).any()), "Rasterized human annotation must obey valid_mask")
        topo = compute_mask_topology(m)
        self.assertEqual(topo["cc_8"], 3)
        self.assertEqual(topo["holes_4"], 1)

        # Serialization roundtrip
        rt = AnnotationRecord.from_dict(rec.to_dict())
        m_rt = rasterize_annotation_shapes(rt, valid_mask=valid)
        self.assertTrue(np.array_equal(m, m_rt))

    def test_blinded_package_pending_and_two_annotator_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "study"
            items = []
            for iid in ("ISIC_0000001", "ISIC_0000002", "ISIC_0000003"):
                for mod in ("B", "D", "H"):
                    arr = np.full((64, 64, 3), 180, dtype=np.uint8)
                    items.append(
                        {
                            "image_id": iid,
                            "model": mod,
                            "seed": 42,
                            "stratum": "clean_core",
                            "rgb_array": arr,
                            "valid_box": (0, 64, 0, 64),
                        }
                    )
            meta = export_blinded_study_package(pkg_dir, items, models=("B", "D"), seed=7, display_scale=4)
            self.assertEqual(meta["n_blinded_items"], 6)
            self.assertEqual(meta["status"], "pending_human_annotation")
            self.assertTrue((pkg_dir / "sealed" / "key_do_not_open.csv").exists())
            self.assertTrue((pkg_dir / "ANNOTATOR_INSTRUCTIONS.md").exists())
            self.assertEqual(len(list((pkg_dir / "blind_images").glob("img_*.png"))), 6)

            # Confirm instructions forbid diagnostic scoring
            instr = (pkg_dir / "ANNOTATOR_INSTRUCTIONS.md").read_text(encoding="utf-8").lower()
            self.assertIn("do not score or record clinical diagnoses", instr)

            # Before annotators trace: agreement helper must stay cleanly pending (never fabricate!)
            pending = compute_inter_annotator_agreement(pkg_dir / "annotations" / "R1", pkg_dir / "annotations" / "R2")
            self.assertEqual(pending["status"], "pending_human_annotation")
            self.assertEqual(pending["n_paired"], 0)

            # Simulate real saved traces from two annotators (1 close agreement, 1 sharp disagreement)
            for idx, fname in enumerate(["img_0000.png", "img_0001.png"]):
                rec1 = AnnotationRecord(
                    blind_file=fname,
                    annotator_id="R1",
                    image_shape=(64, 64),
                    outer_polygons=[[(16, 16), (48, 16), (48, 48), (16, 48)]],
                    tip_landmarks=[(16.0, 16.0), (48.0, 16.0)],
                    notch_landmarks=[],
                )
                save_annotation_record(rec1, pkg_dir / "annotations" / "R1")

                # R2 agrees closely on img_0000, adds an island + hole & shifted box on img_0001
                outer2 = [[(16, 16), (48, 16), (48, 48), (16, 48)]] if idx == 0 else [
                    [(16, 16), (48, 16), (48, 48), (16, 48)],
                    [(4, 4), (10, 4), (10, 10), (4, 10)],
                ]
                holes2 = [] if idx == 0 else [[(26, 26), (38, 26), (38, 38), (26, 38)]]
                rec2 = AnnotationRecord(
                    blind_file=fname,
                    annotator_id="R2",
                    image_shape=(64, 64),
                    outer_polygons=outer2,
                    hole_polygons=holes2,
                    tip_landmarks=[(16.0, 16.0)],
                    notch_landmarks=[],
                )
                save_annotation_record(rec2, pkg_dir / "annotations" / "R2")

            agree = compute_inter_annotator_agreement(pkg_dir / "annotations" / "R1", pkg_dir / "annotations" / "R2")
            self.assertEqual(agree["status"], "evaluated")
            self.assertEqual(agree["n_paired"], 2)
            self.assertEqual(agree["summary"]["n_disagreements"], 1)
            self.assertEqual(agree["disagreements"].iloc[0]["blind_file"], "img_0001.png")
            self.assertAlmostEqual(agree["per_item"].iloc[0]["pixel_kappa"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
