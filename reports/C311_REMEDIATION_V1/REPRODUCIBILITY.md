# Reproducibility & Environment Verification (`C311_REMEDIATION_V1`)

---

## 1. Verified Execution Environment

| Component | Verified Value |
| --- | --- |
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python Interpreter | `3.12.0` (`d:\MLPP project\.venv\Scripts\python.exe`) |
| GPU Hardware / Driver | NVIDIA GeForce MX330 (`2,048 MiB` VRAM, 3 SMs, Driver `581.95`) |
| Deep Learning Stack | PyTorch `2.6.0+cu124`, CUDA `12.4`, `torchvision 0.21.0+cu124` |
| Scientific & Vision Stack | `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `opencv-python 5.1.0.95`, `scikit-image 0.26.0`, `pillow 13.0.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `PyYAML 6.0.5`, `nbformat 5.11.1`, `nbclient`, `ipykernel` |
| Absent / Offline Tools | `lpips` (not installed), `torchmetrics` (not installed), `pytest` (use `python -m unittest discover -s tests -v`), InceptionV3 hub weights (not cached offline) |

> **Windows WDAC Note:** Calling `jupyter nbconvert` CLI imports `nbconvert.filters.strings` -> `turbohtml._html`, whose compiled extension is blocked by Windows Application Control policy on this host. Notebook execution therefore uses **`nbclient.NotebookClient`** directly against the active `python3` `.venv` kernel cleanly.

---

## 2. Historical Immutability Verification

All historical baseline files remain preserved byte-for-byte via [`BASELINE_SHA256_MANIFEST.json`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/BASELINE_SHA256_MANIFEST.json) (`17,446` tracked pre-existing files, `254` SHA-256 hashes covering `REPORT.md`, `C311_Curvature_Research_FineTuned.ipynb`, `C311_Curvature_Research_v3.ipynb`, `config.yaml`, `data/split.csv`, `src/trace.py`, checkpoints, logs, and results). Verification is automated inside [`tests/test_historical_immutability.py`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/tests/test_historical_immutability.py).

---

## 3. Deterministic Seeds & Commands Used in `C311_REMEDIATION_V1`

| Pipeline Stage | Module / Entrypoint | Fixed Seeds / Config | Key Artifacts Produced |
| --- | --- | --- | --- |
| Stage 1 Audit | Read-only inspection | `BASELINE_SHA256_MANIFEST.json` | [`BASELINE_AUDIT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/BASELINE_AUDIT.md) |
| Stage 2 Leakage & Split | `python -m src.data_audit` | `split_seed = 20261217` | [`split_v2.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/split_v2.csv), [`test_v2_manifest.csv`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/data/C311_REMEDIATION_V1/test_v2_manifest.csv), `duplicate_*.csv` |
| Stage 3 Preprocessing | `python -m src.preprocessing` | `128 & 256`, `pad_area_t05` | `preprocessing_comparison.csv`, `preprocessing_per_image.csv`, [`topology_preservation_report.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/topology_preservation_report.md) |
| Stage 4 Contours | `python -m src.curvature` | `retr_tree`, `sigma=1.5/3.0` | `stage4_*_comparison.csv`, [`CONTOUR_AND_CURVATURE_REPORT.md`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/reports/C311_REMEDIATION_V1/CONTOUR_AND_CURVATURE_REPORT.md) |
| Stage 5 Borders & Vignettes | `python -m src.border_handling`, `python -m src.vignette` | `border_buffer_px=2`, `visual_sample seed=20261217` | `border_clipped_manifest.csv`, `vignette_manifest.csv`, `vignette_audit_evaluation.csv` |
| Stage 6 Re-Evaluation | `python -m src.evaluation`, `python -m src.human_eval` | `5000` bootstrap draws, `human_study seed=20261218` | `stage6_eval/*.csv`, `subgroup_metrics.csv`, `blinded_human_study/` |
| Remediated Notebook | `nbclient.NotebookClient` | `timeout=240`, `python3` | [`C311_Curvature_Research_Remediation_V1.ipynb`](file:///d:/MLPP%20project/C311_RESEARCH_V3/C311_RESEARCH_V3/C311_Curvature_Research_Remediation_V1.ipynb) |
| Full Verification Suite | `python -u -m unittest discover -s tests -v` | Unskipped full test suite | **`53 / 53` tests passing** (`data_audit`, `preprocessing`, `curvature`, `border_handling`, `vignette`, `metrics`, `evaluation`, `human_eval`, `historical_immutability`) |

---

## 4. Stage 7–9 Reproducibility Requirements (Pending Training Modules)

- Modules remaining for Stage 7–8 (Phases 13–14): `src/config.py`, `src/inference.py` CLI, training wrapper enforcing `torch.use_deterministic_algorithms`, seeded `DataLoader` workers (`worker_init_fn` + `torch.Generator`), checkpoint metadata embedding (`python/torch/cuda/gpu/git/config_hash/manifest_hash/seed/peak_vram_mb`), and GPU smoke tests.
- Historical note: `finetuned_128_d1d67463fe` had `cudnn.benchmark = True`, `cudnn.deterministic = False`, `num_workers = 0`, and ignored `config.yaml` via hardcoded Cell 4 `CFG`.
