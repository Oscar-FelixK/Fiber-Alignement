"""
Fibre alignment analysis for microscopy images (structure tensor method).

Usage:
    python main.py path/to/images
    python main.py path/to/images --output results --sigma 8 --no-show
    python main.py --help

Requires: numpy, opencv-python, pandas, matplotlib
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


# --------------------------------------------------------------------------
# Core analysis
# --------------------------------------------------------------------------
def analyse_image(path, sigma=8, bg_sigma=25, denoise_sigma=1.0,
                  energy_percentile=50, return_maps=False):
    """Compute alignment metrics for one image using the structure tensor."""
    img0 = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img0 is None:
        raise ValueError("could not read image")
    if img0.ndim == 3:
        img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    img0 = img0.astype(np.float32)
    img0 = (img0 - img0.min()) / (img0.max() - img0.min() + 1e-12)  # 0-1

    # Background flattening and light denoising
    img = img0 - cv2.GaussianBlur(img0, (0, 0), bg_sigma)
    img = cv2.GaussianBlur(img, (0, 0), denoise_sigma)

    # Gradients and smoothed structure tensor
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    Jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    Jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)

    # Fibre direction is perpendicular to the dominant gradient direction
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    energy = Jxx + Jyy
    coherence = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (energy + 1e-12)

    # Keep only high-energy (sharp, in-focus) pixels
    mask = energy > np.percentile(energy, energy_percentile)
    w, th = energy[mask], theta[mask]

    # Order parameter and mean direction (doubled-angle method)
    C = np.sum(w * np.cos(2 * th)) / np.sum(w)
    S_ = np.sum(w * np.sin(2 * th)) / np.sum(w)

    result = {
        "order_parameter_S": float(np.hypot(C, S_)),
        "mean_angle_deg": float(np.degrees(0.5 * np.arctan2(S_, C)) % 180),
        "mean_coherence": float(coherence[mask].mean()),
        "masked_fraction": float(mask.mean()),
    }
    if return_maps:
        maps = {"image": img0, "theta": theta, "energy": energy, "mask": mask}
        return result, maps
    return result


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def orientation_colormap(theta, energy, mask):
    """HSV map: hue = fibre angle, brightness = energy, masked-out = black."""
    hue = (theta % np.pi) / np.pi
    val = np.clip(energy / (np.percentile(energy[mask], 99) + 1e-12), 0, 1) * mask
    return hsv_to_rgb(np.dstack([hue, np.ones_like(hue), val]))


def show_image_result(path, save_dir=None, show=True, **kwargs):
    """Analyse one image, draw original + orientation map + values, optionally save."""
    res, maps = analyse_image(path, return_maps=True, **kwargs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    axes[0].imshow(maps["image"], cmap="gray")
    axes[0].set_title(Path(path).name)
    axes[1].imshow(orientation_colormap(maps["theta"], maps["energy"], maps["mask"]))
    axes[1].set_title("Orientation (hue = angle, masked = black)")
    for ax in axes:
        ax.axis("off")

    text = (f"S = {res['order_parameter_S']:.3f}    "
            f"mean angle = {res['mean_angle_deg']:.1f}°    "
            f"coherence = {res['mean_coherence']:.3f}    "
            f"masked fraction = {res['masked_fraction']:.2f}")
    fig.text(0.5, 0.04, text, ha="center", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_dir / f"{Path(path).stem}_result.png", dpi=150)

    if show:
        plt.show()
    plt.close(fig)
    return res


# --------------------------------------------------------------------------
# Batch processing
# --------------------------------------------------------------------------
def analyse_folder(folder, output_dir="alignment_output", recursive=True,
                   show=True, extensions=None, **kwargs):
    """Process every image in a folder; save figures and a CSV into output_dir."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder.resolve()}")

    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    exts = {e.lower() for e in (extensions or IMAGE_EXTS)}
    all_files = [p for p in (folder.rglob("*") if recursive else folder.glob("*"))
                 if p.is_file()]
    files = sorted(p for p in all_files if p.suffix.lower() in exts)

    print(f"Looking in: {folder.resolve()}")
    print(f"{len(all_files)} files found, {len(files)} match {sorted(exts)}")
    if not files:
        present = sorted({p.suffix.lower() for p in all_files})
        print(f"File types actually in the folder: {present}")
        print("Use --extensions to include yours, e.g. --extensions .czi")
        return pd.DataFrame()

    rows = []
    for p in files:
        try:
            res = show_image_result(p, save_dir=fig_dir, show=show, **kwargs)
        except Exception as e:
            print(f"Skipping {p.name}: {e}")
            continue
        rows.append({"image": p.name, **res})

    df = pd.DataFrame(rows)
    if not df.empty:
        csv_path = output_dir / "alignment_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved results to {output_dir.resolve()}")
    return df


# --------------------------------------------------------------------------
# Command line entry point
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Quantify fibre alignment in microscopy images "
                    "(structure tensor method).")
    parser.add_argument("folder", help="Folder containing the images")
    parser.add_argument("-o", "--output", default="alignment_output",
                        help="Output folder for CSV and figures (default: alignment_output)")
    parser.add_argument("--sigma", type=float, default=8,
                        help="Structure tensor window size in pixels (default: 8)")
    parser.add_argument("--bg-sigma", type=float, default=25,
                        help="Gaussian width for background subtraction (default: 25)")
    parser.add_argument("--denoise-sigma", type=float, default=1.0,
                        help="Gaussian width for denoising (default: 1.0)")
    parser.add_argument("--energy-percentile", type=float, default=50,
                        help="Exclude pixels below this energy percentile (default: 50)")
    parser.add_argument("--no-recursive", action="store_true",
                        help="Do not search subfolders")
    parser.add_argument("--no-show", action="store_true",
                        help="Save figures without displaying them")
    parser.add_argument("--extensions", nargs="+", default=None,
                        help="File extensions to process, e.g. --extensions .tif .png")
    args = parser.parse_args()

    df = analyse_folder(
        args.folder,
        output_dir=args.output,
        recursive=not args.no_recursive,
        show=not args.no_show,
        extensions=args.extensions,
        sigma=args.sigma,
        bg_sigma=args.bg_sigma,
        denoise_sigma=args.denoise_sigma,
        energy_percentile=args.energy_percentile,
    )
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
