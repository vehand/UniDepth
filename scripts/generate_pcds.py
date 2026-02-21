"""Generate PCD files from images using UniDepth V2 (L model).

Outputs colored point clouds as .pcd files to /home/vehan/UniDepth_ws/pcds/
"""

import glob
import os
import struct

import numpy as np
import torch
from PIL import Image

from unidepth.models import UniDepthV2


INPUT_DIR = "/home/vehan/Documents/10x/images_anno"
OUTPUT_DIR = "/home/vehan/UniDepth_ws/pcds"


def write_pcd(path, points, colors):
    """Write a binary PCD file with XYZRGB fields."""
    n = points.shape[0]

    # Pack RGB into a single float (PCL convention)
    r, g, b = colors[:, 0], colors[:, 1], colors[:, 2]
    rgb_packed = np.zeros(n, dtype=np.float32)
    for i in range(n):
        rgb_int = (int(r[i]) << 16) | (int(g[i]) << 8) | int(b[i])
        rgb_packed[i] = struct.unpack("f", struct.pack("I", rgb_int))[0]

    header = (
        f"# .PCD v0.7 - Point Cloud Data file format\n"
        f"VERSION 0.7\n"
        f"FIELDS x y z rgb\n"
        f"SIZE 4 4 4 4\n"
        f"TYPE F F F F\n"
        f"COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        f"HEIGHT 1\n"
        f"VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        f"DATA binary\n"
    )

    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n):
            f.write(struct.pack("ffff", points[i, 0], points[i, 1], points[i, 2], rgb_packed[i]))


def depth_to_pointcloud(depth, rgb, intrinsics):
    """Back-project depth to 3D points using intrinsics."""
    h, w = depth.shape
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # Filter out invalid points
    mask = z > 0.01
    points = np.stack([x[mask], y[mask], z[mask]], axis=-1)
    colors = rgb[mask]

    return points, colors


def run(model, image_path, output_path):
    rgb = np.array(Image.open(image_path).convert("RGB"))
    rgb_torch = torch.from_numpy(rgb).permute(2, 0, 1)

    predictions = model.infer(rgb_torch)

    depth = predictions["depth"].squeeze().cpu().numpy()
    intrinsics = predictions["intrinsics"].squeeze().cpu().numpy()

    # Resize rgb to match depth if needed
    dh, dw = depth.shape
    if rgb.shape[0] != dh or rgb.shape[1] != dw:
        rgb = np.array(Image.fromarray(rgb).resize((dw, dh), Image.BILINEAR))

    points, colors = depth_to_pointcloud(depth, rgb, intrinsics)

    # Subsample if too many points (keep RViz responsive)
    max_points = 500_000
    if points.shape[0] > max_points:
        idx = np.random.choice(points.shape[0], max_points, replace=False)
        points = points[idx]
        colors = colors[idx]

    write_pcd(output_path, points, colors)
    print(f"  Saved: {output_path} ({points.shape[0]} points)")


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    name = "unidepth-v2-vitl14"
    model = UniDepthV2.from_pretrained(f"lpiccinelli/{name}")
    model.interpolation_mode = "bilinear"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    images = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))
    print(f"Found {len(images)} images\n")

    for img_path in images:
        fname = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(OUTPUT_DIR, f"{fname}.pcd")
        print(f"Processing: {os.path.basename(img_path)}")
        run(model, img_path, out_path)

    print(f"\nDone! All PCD files in: {OUTPUT_DIR}")
