# Docker Files & Images Reference

All three custom Dockerfiles used by Team Web Warriors are stored here.

## 1. `Dockerfile.fakeshield`
- **Base image:** `zhipeixu/mflm:v1.0` (official FakeShield authors' image)
- **What it does:** Sets `PYTHONPATH=/workspace/FakeShield/DTE-FDM` and compiles `mmcv v1.5.0` from source with `MMCV_WITH_OPS=1`.
- **Referenced runtime tag in `webwarriors/baseline/run.sh`:** `fakeshield-mflm-runtime:1.1`
- **Example build command:**
  ```bash
  docker build --no-cache -f webwarriors/docker/Dockerfile.fakeshield -t fakeshield-mflm-runtime:1.1 .
  ```

## 2. `Dockerfile.dffd_extractor`
- **Also copied at:** `webwarriors/phase3/DFFD_Extractor/Dockerfile`
- **Base image:** `nvidia/cuda:12.2.0-base-ubuntu22.04`
- **What it does:** Installs Python 3, build tools, OpenCV dependencies, `numpy<2`, and `opencv-python-headless`.
- **Example build command:**
  ```bash
  docker build -f webwarriors/phase3/DFFD_Extractor/Dockerfile -t dffd-extractor:0.1 webwarriors/phase3/DFFD_Extractor
  ```

## 3. `Dockerfile.dffd_runtime`
- **Also copied at:** `webwarriors/phase3/DFFD_Extractor/Dockerfile.runtime`
- **Base image:** `dffd-extractor:0.1`
- **What it does:** Installs `numpy==1.23.5` and `mxnet==1.9.1`, copies `scripts/extract_faces/` and compiled Cython `.so` modules (`bbox`, `anchors`, `cpu_nms`).
- **Weights note:** Obtain `R50-0000.params` separately and place it into `webwarriors/phase3/DFFD_Extractor/scripts/extract_faces/model/R50-0000.params` (or bind-mount it) before running RetinaFace extraction.

## Official Authors' Base Images (not stored in this repo)
- `zhipeixu/dte-fdm:v1.0`
- `zhipeixu/mflm:v1.0`
