import glob
import os
import numpy as np
import torch
from PIL import Image

from unidepth.models import UniDepthV2
from unidepth.utils import colorize, image_grid


INPUT_DIR = "/home/vehan/Documents/10x/images_anno"
OUTPUT_DIR = "/home/vehan/UniDepth_ws/outputs"


def run(model, image_path, output_path):
    rgb = np.array(Image.open(image_path).convert("RGB"))
    rgb_torch = torch.from_numpy(rgb).permute(2, 0, 1)

    # no intrinsics — let the model predict them
    predictions = model.infer(rgb_torch)

    depth_pred = predictions["depth"].squeeze().cpu().numpy()
    depth_pred_col = colorize(depth_pred, vmin=0.01, vmax=10.0, cmap="magma_r")

    artifact = image_grid([rgb, depth_pred_col], 1, 2)
    Image.fromarray(artifact).save(output_path)
    print(f"  Saved: {output_path}")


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
        out_path = os.path.join(OUTPUT_DIR, f"{fname}_depth.png")
        print(f"Processing: {os.path.basename(img_path)}")
        run(model, img_path, out_path)

    print(f"\nDone! All outputs in: {OUTPUT_DIR}")
