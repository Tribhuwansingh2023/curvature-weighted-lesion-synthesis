"""Unit and integration tests for Stage 7 reproducible valid-masked training (`src/training.py`)."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from src.config import (
    DEFAULT_PROJECT_ROOT,
    ExperimentConfig,
    apply_reproducibility,
    load_experiment_config,
)
from src.evaluation import precompute_gt_cache
from src.training import (
    build_dataloader,
    calibrate_kappa_refs_from_masks,
    compute_discriminator_loss,
    compute_generator_loss,
    compute_weight_stack_for_masks,
    load_dev_split_dataframe,
    make_discriminator,
    make_generator,
    make_lesion_dataset,
    mask_tensor_to_valid,
    train_single_run,
)


def _make_synthetic_dataset_arrays(n: int, size: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, size, size), dtype=bool)
    photos = np.zeros((n, size, size, 3), dtype=np.uint8)
    valid = np.zeros((n, size, size), dtype=bool)
    # Landscape valid region leaving top/bottom padding strips to test ~valid masking
    valid[:, 8 : size - 8, :] = True

    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        cx = int(rng.integers(size // 3, 2 * size // 3))
        cy = int(rng.integers(size // 4, 3 * size // 4))
        rad = int(rng.integers(size // 6, size // 3))
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
        # Add an outward tip and a small notch
        pts = np.array([[cx + rad - 1, cy - 3], [cx + rad + 5, cy], [cx + rad - 1, cy + 3]], dtype=np.int32)
        m_u8 = m.astype(np.uint8)
        cv2.fillPoly(m_u8, [pts], 1)
        m = (m_u8 > 0) & valid[i]
        masks[i] = m
        img = np.full((size, size, 3), 185, dtype=np.uint8)
        img[m] = np.array([75, 50, 45], dtype=np.uint8)
        img[~valid[i]] = 0
        photos[i] = img
    return masks, photos, valid


def _make_test_cfg(tmp_dir: Path, size: int = 64, epochs: int = 2, device: str = "cpu") -> ExperimentConfig:
    cfg = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_128_abc.yaml", validate=False)
    cfg.experiment_id = f"test_stage7_{size}"
    cfg.run_name = f"unit_{size}"
    cfg.output_root = str(tmp_dir / "results")
    cfg.checkpoint_root = str(tmp_dir / "checkpoints")
    cfg.log_root = str(tmp_dir / "logs")
    cfg.dataset.allow_custom_size = True
    cfg.dataset.image_size = size
    cfg.dataset.batch_size = 4
    cfg.dataset.num_workers = 0
    cfg.model.gen_width = 8
    cfg.model.disc_base_width = 8
    cfg.training.variants = ("A", "B", "C")
    cfg.training.seeds = (42,)
    cfg.training.smoke_mode = True
    cfg.training.epochs = epochs
    cfg.training.device = device
    cfg.reproducibility.deterministic_algorithms = True
    cfg.reproducibility.deterministic_warn_only = False
    return cfg


class TestTrainingAndReproducibility(unittest.TestCase):
    def test_split_v2_quarantine_zero_confirmation_leakage(self) -> None:
        cfg = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_128_abc.yaml")
        dev_df = load_dev_split_dataframe(cfg, repo_root=DEFAULT_PROJECT_ROOT)
        counts = dev_df["split_v2"].value_counts().to_dict()
        self.assertEqual(counts, {"train": 1385, "validation": 297, "internal_test": 298, "off_val_clean": 144})
        # Check cluster isolation across all dev splits
        cluster_splits = dev_df.groupby("cluster_id")["split_v2"].nunique()
        self.assertTrue((cluster_splits == 1).all())

    def test_weight_conservation_b_equals_c_and_zero_padding_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_test_cfg(Path(td), size=64)
            masks, _, valid = _make_synthetic_dataset_arrays(4, size=64, seed=7)
            krefs = calibrate_kappa_refs_from_masks(masks, valid, cfg)
            weights = compute_weight_stack_for_masks(masks, valid, cfg, krefs)
            self.assertEqual(weights.shape, (4, 4, 64, 64))
            for i in range(4):
                v = valid[i]
                self.assertEqual(float(np.max(weights[i, :, ~v])), 0.0)
                for ch in range(4):
                    self.assertAlmostEqual(float(weights[i, ch, v].sum()), 1.0, places=5)
                # Spatial redistribution only: C differs from uniform U while sums match 1.0
                self.assertGreater(float(np.max(np.abs(weights[i, 1] - weights[i, 0]))), 0.0)

    def test_valid_masked_losses_and_equal_border_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_test_cfg(Path(td), size=64)
            masks, photos, valid = _make_synthetic_dataset_arrays(2, size=64, seed=11)
            krefs = calibrate_kappa_refs_from_masks(masks, valid, cfg)
            w_np = compute_weight_stack_for_masks(masks, valid, cfg, krefs)

            x = torch.from_numpy(masks[:, None].astype(np.float32))
            y = torch.from_numpy(photos.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1.0)
            v = torch.from_numpy(valid[:, None])
            w_t = torch.from_numpy(w_np)
            disc = make_discriminator(8, use_spectral_norm=True).eval()

            # Uniform constant pixel error = 0.25 everywhere inside valid -> B edge_term == C edge_term == 0.25
            fake_const = torch.where(v.expand(-1, 3, -1, -1), (y + 0.25).clamp(-1.0, 1.0), -torch.ones_like(y))
            raw_clean = fake_const.clone().requires_grad_(True)
            fake_masked_1 = mask_tensor_to_valid(raw_clean, v, fill_value=-1.0)

            # Corrupt ~valid pixels strongly before mask_tensor_to_valid -> gradients & loss must stay identical
            raw_dirty = fake_const.clone()
            raw_dirty[~v.expand(-1, 3, -1, -1)] = 0.99
            raw_dirty.requires_grad_(True)
            fake_masked_2 = mask_tensor_to_valid(raw_dirty, v, fill_value=-1.0)

            loss_1, parts_1 = compute_generator_loss("C", disc, x, y, fake_masked_1, v, w_t, cfg)
            loss_2, parts_2 = compute_generator_loss("C", disc, x, y, fake_masked_2, v, w_t, cfg)
            self.assertAlmostEqual(float(loss_1), float(loss_2), places=6)
            self.assertAlmostEqual(parts_1["edge"], parts_2["edge"], places=6)
            g1 = torch.autograd.grad(loss_1, raw_clean)[0]
            g2 = torch.autograd.grad(loss_2, raw_dirty)[0]
            self.assertTrue(torch.allclose(g1, g2, atol=1e-6))
            self.assertEqual(float(g1[~v.expand(-1, 3, -1, -1)].abs().max()), 0.0)

            # Compare equal constant-error edge loss between B and C
            const_err_fake = y + 0.20
            const_err_fake = mask_tensor_to_valid(const_err_fake, v, fill_value=-1.0)
            _, parts_b = compute_generator_loss("B", disc, x, y, const_err_fake, v, w_t, cfg)
            _, parts_c = compute_generator_loss("C", disc, x, y, const_err_fake, v, w_t, cfg)
            _, parts_a = compute_generator_loss("A", disc, x, y, const_err_fake, v, w_t, cfg)
            self.assertEqual(parts_a["edge"], 0.0)
            self.assertAlmostEqual(parts_b["edge"], parts_c["edge"], places=6)

            # Discriminator loss bounded and finite
            d_loss = compute_discriminator_loss(disc, x, y, const_err_fake, v, valid_patch_weighting=True)
            self.assertTrue(torch.isfinite(d_loss))

    def test_dataloader_worker_parity_0_vs_2(self) -> None:
        masks, photos, valid = _make_synthetic_dataset_arrays(8, size=64, seed=5)
        ds0 = make_lesion_dataset(masks, photos, valid, horizontal_flip=True)
        ds2 = make_lesion_dataset(masks, photos, valid, horizontal_flip=True)

        l0 = build_dataloader(ds0, batch_size=4, shuffle=True, seed=123, epoch=3, num_workers=0)
        l2 = build_dataloader(ds2, batch_size=4, shuffle=True, seed=123, epoch=3, num_workers=2)
        b0 = list(l0)
        b2 = list(l2)
        self.assertEqual(len(b0), len(b2))
        for t0, t2 in zip(b0, b2):
            for a, b in zip(t0, t2):
                self.assertTrue(torch.equal(a, b))

    def test_end_to_end_step_validation_checkpoint_and_exact_resume_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tr_m, tr_p, tr_v = _make_synthetic_dataset_arrays(6, size=64, seed=21)
            va_m, va_p, va_v = _make_synthetic_dataset_arrays(4, size=64, seed=22)

            # Run A: 2 epochs continuously
            cfg_cont = _make_test_cfg(td_p / "cont", size=64, epochs=2, device="cpu")
            cfg_cont.training.grad_accum_steps = 2
            krefs = calibrate_kappa_refs_from_masks(tr_m, tr_v, cfg_cont)
            weights = compute_weight_stack_for_masks(tr_m, tr_v, cfg_cont, krefs)
            tr_ds = make_lesion_dataset(tr_m, tr_p, tr_v, weights=weights, horizontal_flip=True)
            va_ds = make_lesion_dataset(va_m, va_p, va_v, weights=None, horizontal_flip=False)
            va_loader = build_dataloader(va_ds, batch_size=2, shuffle=False, seed=0, num_workers=0)
            va_cache = precompute_gt_cache(va_m, va_v, method="retr_tree", border_buffer_px=2)

            res_cont = train_single_run(
                cfg=cfg_cont,
                variant="C",
                seed=42,
                train_dataset=tr_ds,
                val_loader=va_loader,
                val_gt_cache=va_cache,
                repo_root=td_p / "cont",
                verbose=False,
            )

            # Verify rich checkpoint metadata
            best_ckpt = torch.load(res_cont["best_checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(best_ckpt["variant"], "C")
            self.assertEqual(best_ckpt["seed"], 42)
            self.assertEqual(best_ckpt["image_size"], 64)
            self.assertIn("config_hash", best_ckpt)
            self.assertIn("environment_metadata", best_ckpt)
            self.assertIn("training_duration_sec", best_ckpt)

            # Run B: pause cleanly after epoch 1 (with same T_max=2 config), then resume to epoch 2
            cfg_res = _make_test_cfg(td_p / "res", size=64, epochs=2, device="cpu")
            cfg_res.training.grad_accum_steps = 2
            train_single_run(
                cfg=cfg_res,
                variant="C",
                seed=42,
                train_dataset=tr_ds,
                val_loader=va_loader,
                val_gt_cache=va_cache,
                repo_root=td_p / "res",
                verbose=False,
                stop_after_epoch=1,
            )
            res_resumed = train_single_run(
                cfg=cfg_res,
                variant="C",
                seed=42,
                train_dataset=tr_ds,
                val_loader=va_loader,
                val_gt_cache=va_cache,
                repo_root=td_p / "res",
                verbose=False,
            )

            r_cont = torch.load(res_cont["resume_checkpoint"], map_location="cpu", weights_only=True)
            r_res = torch.load(res_resumed["resume_checkpoint"], map_location="cpu", weights_only=True)
            for k in r_cont["generator_state_dict"]:
                self.assertTrue(
                    torch.equal(r_cont["generator_state_dict"][k], r_res["generator_state_dict"][k]),
                    msg=f"Resume generator weight mismatch at {k}",
                )
            self.assertAlmostEqual(
                res_cont["history"][-1]["loss_g"],
                res_resumed["history"][-1]["loss_g"],
                places=6,
            )
            self.assertAlmostEqual(
                res_cont["history"][-1]["selection_score"],
                res_resumed["history"][-1]["selection_score"],
                places=6,
            )

            # Verify mismatched config_hash is strictly blocked on resume
            cfg_bad = _make_test_cfg(td_p / "res", size=64, epochs=3, device="cpu")
            with self.assertRaises(RuntimeError):
                train_single_run(
                    cfg=cfg_bad,
                    variant="C",
                    seed=42,
                    train_dataset=tr_ds,
                    val_loader=va_loader,
                    val_gt_cache=va_cache,
                    repo_root=td_p / "res",
                    verbose=False,
                )

    def test_cuda_strict_determinism_and_amp_grad_unscale(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_test_cfg(Path(td), size=64, epochs=1, device="cuda")
            apply_reproducibility(cfg.reproducibility, 42)
            G = make_generator(8).cuda()
            D = make_discriminator(8, use_spectral_norm=True).cuda()
            opt_g = torch.optim.Adam(G.parameters(), lr=2e-4)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=True)

            x = torch.zeros(2, 1, 64, 64, device="cuda")
            x[:, :, 16:48, 16:48] = 1.0
            y = torch.full((2, 3, 64, 64), -0.5, device="cuda")
            v = torch.ones(2, 1, 64, 64, dtype=torch.bool, device="cuda")

            with torch.amp.autocast("cuda", enabled=True):
                fake = mask_tensor_to_valid(G(x), v, fill_value=-1.0)
                loss, _ = compute_generator_loss("A", D, x, y, fake, v, None, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt_g)
            norm = torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
            self.assertTrue(torch.isfinite(norm))
            scaler.step(opt_g)
            scaler.update()
            for p in G.parameters():
                self.assertTrue(torch.isfinite(p).all())
            del G, D, opt_g, scaler, x, y, v, fake, loss
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
