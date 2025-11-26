import argparse
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as F
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs GPU image processing")
    parser.add_argument("--input_dir", type=str, default="textures", help="Directory with input .tiff images")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Base output directory")
    parser.add_argument("--num_runs", type=int, default=3, help="Number of repeated runs per device")
    return parser.parse_args()


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "benchmark.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w"),
            logging.StreamHandler(),
        ],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tensor = F.to_tensor(img)
    return tensor


def make_kernels(device: torch.device) -> dict:
    gaussian = torch.tensor(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    gaussian = gaussian / gaussian.sum()

    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )

    sharpen = torch.tensor(
        [[0.0, -1.0, 0.0],
         [-1.0, 5.0, -1.0],
         [0.0, -1.0, 0.0]],
        dtype=torch.float32,
    )

    kernels = {
        "gaussian": gaussian.to(device),
        "sobel_x": sobel_x.to(device),
        "sobel_y": sobel_y.to(device),
        "sharpen": sharpen.to(device),
    }
    return kernels


def conv2d_single_channel(img: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    c, h, w = img.shape
    assert c == 1
    k = kernel.unsqueeze(0).unsqueeze(0)
    img_b = img.unsqueeze(0)
    out = torch.nn.functional.conv2d(img_b, k, padding=1)
    return out.squeeze(0)


def process_image(tensor: torch.Tensor, kernels: dict, device: torch.device) -> torch.Tensor:
    tensor = tensor.to(device)

    r, g, b = tensor[0], tensor[1], tensor[2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gray = gray.unsqueeze(0)

    blurred = conv2d_single_channel(gray, kernels["gaussian"])
    gx = conv2d_single_channel(gray, kernels["sobel_x"])
    gy = conv2d_single_channel(gray, kernels["sobel_y"])
    edges = torch.sqrt(gx ** 2 + gy ** 2)
    sharpened = conv2d_single_channel(gray, kernels["sharpen"])

    # Simple aggregated value so that work is not optimized away
    stat = (blurred.mean() + edges.mean() + sharpened.mean()).item()
    return tensor, stat


def benchmark_device(image_paths, device: torch.device, num_runs: int) -> list:
    logging.info("Benchmarking on device %s", device)
    kernels = make_kernels(device)

    results = []
    for img_path in image_paths:
        tensor = load_image(img_path)
        h, w = tensor.shape[1], tensor.shape[2]

        # Warm-up for GPU
        if device.type == "cuda":
            _ = process_image(tensor, kernels, device)
            torch.cuda.synchronize()

        times = []
        for _ in range(num_runs):
            start = perf_counter()
            _, stat = process_image(tensor, kernels, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = perf_counter()
            times.append(end - start)

        avg_time = float(np.mean(times))
        std_time = float(np.std(times))

        logging.info(
            "Device=%s, image=%s, H=%d, W=%d, avg=%.6f s, std=%.6f s, stat=%.6f",
            device,
            img_path.name,
            h,
            w,
            avg_time,
            std_time,
            stat,
        )

        results.append(
            {
                "image": img_path.name,
                "height": h,
                "width": w,
                "device": device.type,
                "avg_time_sec": avg_time,
                "std_time_sec": std_time,
                "stat": stat,
            }
        )
    return results


def main() -> None:
    args = parse_args()

    output_base = Path(args.output_dir)
    log_dir = output_base / "logs"
    metrics_dir = output_base / "metrics"
    ensure_dir(log_dir)
    ensure_dir(metrics_dir)

    setup_logging(log_dir)

    input_dir = Path(args.input_dir)
    image_paths = sorted(p for p in input_dir.glob("*.tiff"))
    if not image_paths:
        logging.warning("No .tiff images found in %s", input_dir)
        return

    logging.info("Found %d images", len(image_paths))
    logging.info("PyTorch version: %s", torch.__version__)
    logging.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logging.info("CUDA device count: %d", torch.cuda.device_count())
        logging.info("Current CUDA device: %s", torch.cuda.get_device_name(0))

    all_results = []

    # CPU benchmark
    cpu_device = torch.device("cpu")
    all_results.extend(benchmark_device(image_paths, cpu_device, args.num_runs))

    # GPU benchmark (if available)
    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
        all_results.extend(benchmark_device(image_paths, gpu_device, args.num_runs))
    else:
        logging.warning("CUDA not available; skipping GPU benchmark")

    if not all_results:
        logging.warning("No benchmark results to save")
        return

    df = pd.DataFrame(all_results)

    # Pivot to have CPU vs GPU columns when both are present
    try:
        pivot = df.pivot_table(
            index=["image", "height", "width"],
            columns="device",
            values="avg_time_sec",
        )
        if {"cpu", "cuda"}.issubset(pivot.columns):
            pivot["speedup_gpu_over_cpu"] = pivot["cpu"] / pivot["cuda"]
        pivot.to_csv(metrics_dir / "benchmark_results_pivot.csv")
    except Exception as e:
        logging.warning("Could not create pivot table: %s", e)

    out_csv = metrics_dir / "benchmark_results.csv"
    df.to_csv(out_csv, index=False)
    logging.info("Saved raw benchmark results to %s", out_csv)


if __name__ == "__main__":
    main()
