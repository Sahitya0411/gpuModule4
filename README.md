# GPU Image Processing Capstone

This project is a GPU-accelerated image processing and benchmarking pipeline built for the Coursera "CUDA at Scale for the Enterprise" capstone.

It uses Python and PyTorch to run common image operations (grayscale conversion, Gaussian blur, Sobel edge detection, sharpening, and simple texture descriptors) both on CPU and on GPU, using image data from the USC SIPI textures dataset (already included in `textures/`).

You can use this repository URL directly for peer review. Proof of execution is provided via generated CSV timing files, log files, and processed images saved under `outputs/`.

## 1. Environment setup

### 1.1. Prerequisites

- Python 3.9+ (3.10/3.11 also fine)
- A GPU with CUDA support (NVIDIA) and recent drivers
- `pip` or `conda`

> Note: If you run on CPU only, the code still works, but the main focus of the project is on GPU execution and CPU vs GPU timing.

### 1.2. Install dependencies

From the repository root (same folder as this README):

```bash
pip install -r requirements.txt
```

If you use conda:

```bash
conda create -n gpu-capstone python=3.10 -y
conda activate gpu-capstone
pip install -r requirements.txt
```

To verify PyTorch sees your GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count())"
```

## 2. Data

This project uses the USC SIPI image database (textures subset), which is recommended in the assignment:

- Source: https://sipi.usc.edu/database/
- In this repo: all `.tiff` files are placed under `textures/`.

You can add or remove images in `textures/`; the scripts automatically discover all `.tiff` files.

## 3. Project structure

- `textures/` – input TIFF images from the SIPI textures dataset
- `src/`
  - `gpu_image_pipeline.py` – core image loading, preprocessing, and GPU pipeline
  - `benchmark_cpu_gpu.py` – benchmarking script that compares CPU vs GPU performance and writes CSV + logs
- `outputs/`
  - `logs/` – text logs for proof of execution
  - `images/` – example processed images (edges, blurred, sharpened, etc.)
  - `metrics/` – CSV timing and summary metric files
- `requirements.txt` – Python dependencies
- `README.md` – this document

## 4. How the GPU is used

- All heavy tensor operations are implemented using PyTorch tensors.
- When you pass `--device cuda`, images are moved to the GPU:
  - Convolutions for blur and edge detection
  - Per-pixel operations such as grayscale and normalization
  - Small texture descriptors (e.g., mean/variance of local patches)
- The benchmark script measures the time for CPU vs GPU processing for the same operations and writes results to CSV.

There is **no multithreaded-only CPU implementation**; the focus is on leveraging the GPU via PyTorch (which uses CUDA/cuDNN under the hood when available).

## 5. Running the project

### 5.1. Generate processed images (GPU pipeline)

Run the main GPU image processing pipeline (this will also work on CPU if you do not have a GPU):

```bash
python -m src.gpu_image_pipeline \
  --input_dir textures \
  --output_dir outputs/images \
  --device cuda
```

If you need to force CPU:

```bash
python -m src.gpu_image_pipeline \
  --input_dir textures \
  --output_dir outputs/images \
  --device cpu
```

This script will:

- Load each `.tiff` from `textures/`
- Convert to grayscale
- Apply Gaussian blur, Sobel edge detection, and sharpening using GPU tensor operations
- Save side-by-side comparison images into `outputs/images/`

### 5.2. Benchmark CPU vs GPU performance

To collect timing and simple accuracy/quality metrics:

```bash
python -m src.benchmark_cpu_gpu \
  --input_dir textures \
  --output_dir outputs \
  --num_runs 5
```

This will produce:

- `outputs/metrics/benchmark_results.csv` – per-image CPU vs GPU timing, speedup, and image size
- `outputs/logs/benchmark.log` – log output with configuration, device info, etc.
- A small set of processed sample images under `outputs/images/`

These files are what you can upload / reference as **proof of code execution**.

## 6. What to show in the 5–10 minute presentation

You can structure your demo as follows:

1. **Motivation & goal**
   - Show that basic image filters can be computationally expensive on many high-resolution textures.
   - Explain that GPUs are good at parallel per-pixel operations.

2. **Architecture overview**
   - Briefly explain the flow: load TIFF → convert to tensor → send to GPU → apply convolutional filters → bring back to CPU and save images.
   - Mention that PyTorch handles CUDA kernels and memory management under the hood.

3. **Code walkthrough (short)**
   - Show how `--device` is passed and how tensors are moved between CPU and GPU.
   - Show one or two convolution kernels (e.g., Sobel).

4. **Results**
   - Open `outputs/metrics/benchmark_results.csv` and highlight the GPU speedup column.
   - Show a few before/after images from `outputs/images/` (edges, blur, sharpen).

5. **Takeaways**
   - Discuss when GPU gives big benefits (larger images, batch processing).
   - Mention tradeoffs (data transfer cost, GPU memory, dependency on CUDA).

## 7. Short text description (for Coursera submission)

> This project implements a GPU-accelerated image processing pipeline for the USC SIPI textures dataset using Python and PyTorch. The code loads TIFF images, runs common filters such as grayscale, Gaussian blur, Sobel edge detection, and sharpening using GPU tensor operations, and saves processed images. A separate benchmarking script compares CPU vs GPU performance and writes timing and quality metrics to CSV and log files under `outputs/`. The project demonstrates how to offload per-pixel operations to the GPU and quantifies the performance benefits compared to CPU-only execution.

You can copy/paste the paragraph above directly into the Coursera "short description" field.
