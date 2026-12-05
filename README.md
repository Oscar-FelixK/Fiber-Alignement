AI Declaration: Claude was used to generate the code and readme. 

# Fibre Alignment Analysis

Quantify fibre alignment in microscopy images using a **structure tensor** (gradient-based orientation analysis). The method needs no fibre segmentation or tracing, so it works on dense, overlapping fibres in many orientations, including images where some fibres are out of focus.

Point the script at a folder of images and it will:

- compute a per-image alignment score and dominant fibre direction,
- save an annotated figure for each image (original + orientation map + values),
- write all results to a single CSV table.

## How it works

1. **Preprocessing**: convert to grayscale, normalise to 0-1, subtract a large Gaussian blur (background flattening) and apply a light Gaussian blur (denoising).
2. **Gradients**: Sobel derivatives in x and y.
3. **Structure tensor**: the products `Ixx`, `Iyy`, `Ixy` are smoothed with a Gaussian window of width `sigma`.
4. **Per-pixel quantities**: local fibre orientation, coherence and energy are derived from the tensor.
5. **Masking**: only pixels with high gradient energy (sharp, in-focus structure) are used. Blurry regions have weak gradients and are excluded or down-weighted.
6. **Summary statistics**: energy-weighted order parameter and mean direction, calculated with the doubled-angle method (fibre orientation is axial, so 0° and 180° are equivalent).

## Installation

Requires Python 3.8+.

```bash
pip install numpy opencv-python pandas matplotlib
```

## Usage

```python
from fibre_alignment import analyse_folder   # adjust to your file name

df = analyse_folder(
    "path/to/images",
    output_dir="results",
    sigma=8,
)
print(df)
```

Or run the script directly after editing the folder path in the `__main__` block:

```bash
python fibre_alignment.py
```

### Output

```
results/
├── alignment_results.csv
└── figures/
    ├── image1_result.png
    ├── image2_result.png
    └── ...
```

Each figure shows the original image next to an orientation map (hue = fibre angle, brightness = signal strength, black = masked out), with the calculated values printed underneath.

Example CSV:

| image | order_parameter_S | mean_angle_deg | mean_coherence | masked_fraction |
|---|---|---|---|---|
| sample_01.tif | 0.71 | 34.2 | 0.58 | 0.50 |

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `folder` | - | Folder containing the images |
| `output_dir` | `"alignment_output"` | Where the CSV and figures are saved |
| `recursive` | `True` | Also search subfolders |
| `show` | `True` | Display each figure on screen (set `False` to only save) |
| `extensions` | `.tif .tiff .png .jpg .jpeg .bmp` | File types to process |
| `sigma` | `8` | Structure tensor window size in pixels. **The most important parameter** |
| `bg_sigma` | `25` | Gaussian width for background subtraction |
| `denoise_sigma` | `1.0` | Gaussian width for denoising |
| `energy_percentile` | `50` | Pixels below this energy percentile are excluded |

## Metrics explained

**Order parameter S (0 to 1)**: global alignment of the fibres in the image.
0 means fibre directions are spread evenly in all directions, 1 means all fibres point the same way. It is energy-weighted, so sharp, strong fibres count more than faint ones. Two perpendicular fibre populations give a low S.

**Mean angle (0° to 180°)**: the dominant fibre direction, measured from the image x-axis. Because image y points downward, angles increase clockwise on screen. Only meaningful when S is reasonably high; near S = 0 it is essentially arbitrary.

**Mean coherence (0 to 1)**: *local* alignment within each `sigma`-sized neighbourhood. High values mean the structure looks like parallel lines locally; low values mean isotropic, noisy or locally crossing structure.

**Masked fraction**: the fraction of pixels used for the calculation. With the default percentile mask this is about 0.5 by construction. It becomes informative if you switch to an absolute energy threshold.

### Reading S and coherence together

| S | Coherence | Interpretation |
|---|---|---|
| high | high | Well aligned locally and globally |
| low | high | Locally parallel but different regions point in different directions (domains, swirls, two populations) |
| low | low | Random, noisy, or `sigma` poorly matched to the fibre size |

Rough guide for S: below 0.2 essentially random, 0.3-0.6 partially aligned, above 0.7 strongly aligned. Treat these as rules of thumb and compare relative to your own samples.

## Tips

- **Tune `sigma` first.** Too small and you measure noise, too large and distinct fibre domains blur together. Try a few values and check that the results are stable.
- **Use identical settings** (especially `sigma`) and the same magnification for all images you want to compare, so `sigma` corresponds to the same physical length.
- **Check the figures**, particularly that the black (masked) areas correspond to out-of-focus regions.
- **Out-of-focus handling**: the default percentile mask is relative to each image. For stricter exclusion of blurry images or regions, use an absolute energy threshold on the normalised images.

## Alternatives

If the structure tensor does not suit your data:

- **FFT-based**: angular distribution of the 2D power spectrum. Fast and robust for a global measure, but not spatially resolved.
- **Ridge filters (Frangi/Sato) + skeletonisation**: for per-fibre length, count and individual orientations. More sensitive to focus and overlaps.
- **Hough / line segment detection**: suited to sparse, straight fibres.

## Limitations

- Measures orientation of image structure; it does not count or trace individual fibres.
- 2D analysis only: it gives no information about out-of-plane fibre orientation.
- Results depend on `sigma`, the mask and image quality. Compare only images processed with the same settings.

## License

Add your preferred license here (e.g. MIT).
