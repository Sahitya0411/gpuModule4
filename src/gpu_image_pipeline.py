import argparse
import os
from pathlib import Path

import torch
import torchvision.transforms.functional as F
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU image processing pipeline (grayscale, blur, edges, sharpen)")
    parser.add_argument("--input_dir", type=str, default="textures", help="Directory with input .tiff images")
    parser.add_argument("--output_dir", type=str, default="outputs/images", help="Directory for processed outputs")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to use")
    return parser.parse_args()


def get_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tensor = F.to_tensor(img)  # (C, H, W), float32 [0, 1]
    return tensor


def save_image(tensor: torch.Tensor, path: Path) -> None:
    tensor = tensor.clamp(0.0, 1.0).cpu()
    img = F.to_pil_image(tensor)
    img.save(path)


def make_kernels(device: torch.device) -> dict:
    # Simple 3x3 Gaussian blur kernel
    gaussian = torch.tensor(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    gaussian = gaussian / gaussian.sum()

    # Sobel kernels for edge detection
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

    # Sharpen kernel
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
    # img: (1, H, W), kernel: (3, 3)
    c, h, w = img.shape
    assert c == 1
    k = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)
    img_b = img.unsqueeze(0)  # (1, 1, H, W)
    out = torch.nn.functional.conv2d(img_b, k, padding=1)
    return out.squeeze(0)


def process_image(tensor: torch.Tensor, kernels: dict, device: torch.device) -> dict:
    # Move to device
    tensor = tensor.to(device)

    # Convert to grayscale
    r, g, b = tensor[0], tensor[1], tensor[2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gray = gray.unsqueeze(0)  # (1, H, W)

    # Blur
    blurred = conv2d_single_channel(gray, kernels["gaussian"])

    # Sobel edges
    gx = conv2d_single_channel(gray, kernels["sobel_x"])
    gy = conv2d_single_channel(gray, kernels["sobel_y"])
    edges = torch.sqrt(gx ** 2 + gy ** 2)

    # Sharpen on grayscale
    sharpened = conv2d_single_channel(gray, kernels["sharpen"])

    # Normalize to [0, 1]
    def norm(x: torch.Tensor) -> torch.Tensor:
        x_min = x.min()
        x_max = x.max()
        if (x_max - x_min) < 1e-6:
            return torch.zeros_like(x)
        return (x - x_min) / (x_max - x_min)

    gray_n = norm(gray)
    blurred_n = norm(blurred)
    edges_n = norm(edges)
    sharpened_n = norm(sharpened)

    return {
        "gray": gray_n,
        "blurred": blurred_n,
        "edges": edges_n,
        "sharpened": sharpened_n,
    }


def make_composite(original: torch.Tensor, processed: dict, device: torch.device) -> torch.Tensor:
    # All tensors are on device; move to CPU only at the end
    orig = original.to(device)
    gray = processed["gray"]
    blurred = processed["blurred"]
    edges = processed["edges"]
    sharpened = processed["sharpened"]

    # Convert single-channel outputs to 3-channel for visualization
    def to_rgb(x: torch.Tensor) -> torch.Tensor:
        return x.repeat(3, 1, 1)

    gray_rgb = to_rgb(gray)
    blurred_rgb = to_rgb(blurred)
    edges_rgb = to_rgb(edges)
    sharpened_rgb = to_rgb(sharpened)

    # Concatenate horizontally: [orig | gray | edges | blur | sharpen]
    row = torch.cat([orig, gray_rgb, edges_rgb, blurred_rgb, sharpened_rgb], dim=2)
    return row


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"[INFO] Using device: {device}")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    ensure_dir(output_dir)

    kernels = make_kernels(device)

    image_paths = sorted(p for p in input_dir.glob("*.tiff"))
    if not image_paths:
        print(f"[WARN] No .tiff images found in {input_dir}")
        return

    for path in image_paths:
        print(f"[INFO] Processing {path.name}")
        tensor = load_image(path)
        processed = process_image(tensor, kernels, device)
        composite = make_composite(tensor, processed, device)

        out_path = output_dir / f"{path.stem}_composite.png"
        save_image(composite, out_path)
        print(f"[INFO] Saved {out_path}")


if __name__ == "__main__":
    main()
