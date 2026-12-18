"""Unit and integration tests verifying historical baseline assets remain unmodified."""

import hashlib
import json
import os
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "reports" / "C311_REMEDIATION_V1" / "BASELINE_SHA256_MANIFEST.json"


class TestHistoricalImmutability(unittest.TestCase):
    """Asserts historical datasets, notebooks, checkpoints, and reports are untouched."""

    @classmethod
    def setUpClass(cls) -> None:
        if not MANIFEST_PATH.exists():
            raise unittest.SkipTest(f"Baseline manifest not found yet: {MANIFEST_PATH}")
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_all_historical_files_exist_with_unchanged_size_and_mtime(self) -> None:
        missing = []
        changed = []
        for rec in self.manifest["files"]:
            p = REPO_ROOT / rec["path"]
            if not p.exists():
                missing.append(rec["path"])
                continue
            st = p.stat()
            if st.st_size != rec["size"] or st.st_mtime_ns != rec["mtime_ns"]:
                changed.append((rec["path"], st.st_size, rec["size"]))
        self.assertEqual(missing, [], f"Missing historical files: {missing[:5]}")
        self.assertEqual(changed, [], f"Modified historical metadata: {changed[:5]}")

    def test_sha256_historical_code_configs_reports_and_checkpoints(self) -> None:
        verify_large_zips = os.environ.get("C311_VERIFY_FULL_ZIP_SHA", "0") == "1"
        mismatches = []
        for rec in self.manifest["files"]:
            if rec["sha256"] is None:
                continue
            rel = rec["path"]
            p = REPO_ROOT / rel
            if not verify_large_zips and (p.suffix.lower() == ".zip" or rel.startswith("data/cache/")):
                continue
            with open(p, "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != rec["sha256"]:
                mismatches.append(rel)
        self.assertEqual(mismatches, [], f"SHA-256 mismatch detected: {mismatches[:5]}")


if __name__ == "__main__":
    unittest.main()
