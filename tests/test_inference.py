"""Unit and CLI integration tests for Stage 7 Phase 14 (`src/inference.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from src.config import DEFAULT_PROJECT_ROOT
from src.inference import load_generator_for_inference, run_inference, validate_mask_input
from src.training import atomic_torch_save, make_generator


class TestInferencePipelineAndCLI(unittest.TestCase):
    def test_validate_mask_input_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Valid binary grayscale mask
            m = np.zeros((48, 64), dtype=np.uint8)
            m[12:36, 16:48] = 255
            valid_p = td_p / "valid_mask.png"
            Image.fromarray(m, mode="L").save(valid_p)
            arr, info = validate_mask_input(valid_p)
            self.assertEqual(arr.shape, (48, 64))
            self.assertTrue(info.is_strict_binary)
            self.assertGreater(info.foreground_pixels, 0)

            # 2. Chromatic RGB photo rejected as non-mask
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            rgb[..., 0] = 210
            rgb[..., 1] = 80
            rgb[..., 2] = 60
            rgb_p = td_p / "photo.png"
            Image.fromarray(rgb, mode="RGB").save(rgb_p)
            with self.assertRaises(ValueError):
                validate_mask_input(rgb_p)

            # 3. Empty mask rejected by default
            empty_p = td_p / "empty.png"
            Image.fromarray(np.zeros((48, 64), dtype=np.uint8), mode="L").save(empty_p)
            with self.assertRaises(ValueError):
                validate_mask_input(empty_p)

            # 4. Missing file raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                validate_mask_input(td_p / "missing.png")

    def test_rich_ckpt_and_cli_execution_with_letterbox_and_native_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            G = make_generator(gen_width=8).eval()
            rich_ckpt = td_p / "best.pt"
            atomic_torch_save(
                {
                    "checkpoint_format_version": "c311_remediation_v1_ckpt_1.0",
                    "experiment_id": "test_inf_64",
                    "variant": "C",
                    "seed": 42,
                    "epoch": 1,
                    "image_size": 64,
                    "gen_width": 8,
                    "mask_outside_valid": True,
                    "config_hash": "deadbeef",
                    "generator_state_dict": G.state_dict(),
                },
                rich_ckpt,
            )

            # Landscape non-square input mask (96x144 -> padded top/bottom strips at 64x64)
            in_dir = td_p / "masks"
            in_dir.mkdir()
            m_native = np.zeros((96, 144), dtype=np.uint8)
            m_native[24:72, 36:108] = 255
            Image.fromarray(m_native, mode="L").save(in_dir / "ISIC_TEST_01.png")

            # CLI run at model resolution (64x64)
            out_64 = td_p / "out_64"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.inference",
                    "--checkpoint",
                    str(rich_ckpt),
                    "--input",
                    str(in_dir / "ISIC_TEST_01.png"),
                    "--output",
                    str(out_64),
                    "--device",
                    "cpu",
                ],
                cwd=str(DEFAULT_PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"CLI stderr: {proc.stderr}")
            img_64 = np.asarray(Image.open(out_64 / "ISIC_TEST_01.png"))
            self.assertEqual(img_64.shape, (64, 64, 3))
            # Verify top/bottom zero padding stripes outside valid_box are strictly black (0, 0, 0)
            self.assertEqual(int(img_64[:10].max()), 0)
            self.assertEqual(int(img_64[-10:].max()), 0)
            self.assertGreater(int(img_64[20:44, 16:48].max()), 0)

            man = json.loads((out_64 / "inference_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["n_images"], 1)
            self.assertEqual(man["checkpoint"]["variant"], "C")

            # Python API run restoring original 96x144 size
            out_nat = td_p / "out_native"
            run_inference(
                checkpoint_path=rich_ckpt,
                input_path=in_dir,
                output_dir=out_nat,
                device="cpu",
                restore_native_size=True,
            )
            img_nat = np.asarray(Image.open(out_nat / "ISIC_TEST_01.png"))
            self.assertEqual(img_nat.shape, (96, 144, 3))

    def test_legacy_state_dict_loader_compatibility(self) -> None:
        legacy_ckpt = DEFAULT_PROJECT_ROOT / "checkpoints" / "finetuned_128_d1d67463fe" / "C_42" / "mae.pt"
        if not legacy_ckpt.exists():
            self.skipTest("Historical C_42/mae.pt not present")
        model, meta = load_generator_for_inference(legacy_ckpt, device=torch.device("cpu"))
        self.assertEqual(meta["checkpoint_format"], "legacy_state_dict")
        self.assertEqual(meta["param_count"], 3_920_899)
        x = torch.zeros(1, 1, 128, 128)
        with torch.no_grad():
            y = model(x)
        self.assertEqual(tuple(y.shape), (1, 3, 128, 128))


if __name__ == "__main__":
    unittest.main()
