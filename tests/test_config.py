"""Unit tests for Stage 7 configuration, fairness invariants, and reproducibility metadata."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from src.config import (
    DEFAULT_PROJECT_ROOT,
    collect_environment_metadata,
    collect_source_snapshot,
    compute_config_hash,
    config_from_dict,
    config_to_dict,
    estimate_vram_and_runtime,
    load_experiment_config,
    resolve_training_device,
    validate_experiment_config,
)


class TestConfigAndReproducibility(unittest.TestCase):
    def test_official_128_and_256_configs_validate_cleanly(self) -> None:
        cfg128 = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_128_abc.yaml")
        cfg256 = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_256_abc.yaml")

        self.assertEqual(cfg128.dataset.image_size, 128)
        self.assertEqual(cfg256.dataset.image_size, 256)
        self.assertEqual(cfg128.training.variants, ("A", "B", "C"))
        self.assertEqual(cfg256.training.variants, ("A", "B", "C"))
        self.assertFalse(cfg128.model.use_critic)
        self.assertFalse(cfg256.model.use_critic)
        self.assertGreaterEqual(len(cfg128.training.seeds), 3)
        self.assertGreaterEqual(len(cfg256.training.seeds), 3)
        self.assertNotEqual(compute_config_hash(cfg128), compute_config_hash(cfg256))

        est128 = estimate_vram_and_runtime(cfg128)
        est256 = estimate_vram_and_runtime(cfg256)
        self.assertTrue(est128["fits_vram_budget"])
        self.assertTrue(est256["fits_vram_budget"])
        self.assertEqual(est128["effective_batch_size"], 8)
        self.assertEqual(est256["effective_batch_size"], 8)
        self.assertGreater(est256["estimated_total_hours_mx330"], est128["estimated_total_hours_mx330"])

    def test_fairness_and_immutability_validators_reject_bad_configs(self) -> None:
        base = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_128_abc.yaml")

        # 1. Protected historical path
        bad_hist = config_from_dict(config_to_dict(base))
        bad_hist.output_root = "results/finetuned_128_d1d67463fe"
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_hist)

        # 2. Confirmation split leakage
        bad_leak = config_from_dict(config_to_dict(base))
        bad_leak.dataset.train_split = "confirm_clean_n573"
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_leak)

        # 3. Under-powered seeds without explicit smoke_mode
        bad_seeds = config_from_dict(config_to_dict(base))
        bad_seeds.training.seeds = (42, 43)
        bad_seeds.training.smoke_mode = False
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_seeds)

        # 4. Variants G/H blocked unless use_critic=True
        bad_critic = config_from_dict(config_to_dict(base))
        bad_critic.training.variants = ("A", "B", "G")
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_critic)

        # 5. Resolution conflict
        bad_res = config_from_dict(config_to_dict(base))
        bad_res.dataset.image_size = 256
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_res)

        # 6. Non-canonical preprocessing blocked
        bad_prep = config_from_dict(config_to_dict(base))
        bad_prep.dataset.preprocess_method = "pad_nearest"
        with self.assertRaises(ValueError):
            validate_experiment_config(bad_prep)

    def test_no_silent_cpu_fallback_when_cuda_requested(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                resolve_training_device(requested="cuda", require_cuda=False)
            with self.assertRaises(RuntimeError):
                resolve_training_device(requested="auto", require_cuda=True)
            dev, info = resolve_training_device(requested="auto", require_cuda=False)
            self.assertEqual(str(dev), "cpu")
            self.assertFalse(info["cuda_available"])

    def test_environment_and_source_provenance_capture(self) -> None:
        cfg = load_experiment_config(DEFAULT_PROJECT_ROOT / "configs" / "remediation_v1" / "exp_128_abc.yaml")
        snap1 = collect_source_snapshot(DEFAULT_PROJECT_ROOT)
        snap2 = collect_source_snapshot(DEFAULT_PROJECT_ROOT)
        self.assertEqual(snap1["source_tree_sha256"], snap2["source_tree_sha256"])
        self.assertGreater(snap1["tracked_file_count"], 5)

        meta = collect_environment_metadata(cfg, DEFAULT_PROJECT_ROOT)
        for key in (
            "python_version",
            "pytorch_version",
            "cuda_version",
            "gpu_name",
            "nvidia_driver_version",
            "packages",
            "config_hash",
            "manifest_hashes",
            "source_tree_sha256",
        ):
            self.assertIn(key, meta)
        self.assertIsNotNone(meta["manifest_hashes"][cfg.dataset.split_manifest])
        self.assertIsNotNone(meta["manifest_hashes"][cfg.dataset.confirm_manifest])


if __name__ == "__main__":
    unittest.main()
