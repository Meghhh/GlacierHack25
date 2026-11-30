# GlacierHack 2025: Glacier & Supraglacial Feature Segmentation

**Team MeSa** (Megha Negi, Saurabh Rawat) · IIIT Hyderabad
**Finalist (top 15 teams)**, GlacierHack, IEEE InGARSS 2025, Bhubaneswar · poster presented at the venue

Pixel-wise segmentation of Himalayan glaciers and supraglacial features from 5-band satellite tiles, evaluated by the Matthews Correlation Coefficient (MCC) on the organisers' hidden test regions.

---

## Task

| Phase | Classes | Our model | Leaderboard MCC |
|---|---|---|---|
| 1 | Glacier vs non-glacier (binary) | U-Net from scratch, BCE + Dice loss | 0.64 |
| 2 | Background, clean glacier, debris-covered ice, supraglacial lake | U-Net + ResNet34 encoder + scSE attention | 0.78 |

Phase 1 and Phase 2 are different tasks (2-class vs 4-class), so their MCCs are not directly comparable.

## Method (Phase 2, final submission)

- **Input:** 5 bands per tile, each z-score normalised per tile.
- **Model:** `segmentation_models_pytorch` U-Net with a ResNet34 encoder (ImageNet-pretrained during training) and **scSE** (spatial + channel squeeze-excitation) attention in the decoder; 4 output classes.
- **Training:** class-weighted cross-entropy + Focal + Dice loss to handle strong class imbalance; flips, 90° rotations and small brightness/contrast changes as augmentation; AdamW with LR reduced on MCC plateau.
- **Inference:** test-time augmentation (original + horizontal + vertical flip, logits averaged); output masks coded 0 / 85 / 170 / 255.

## What we learned

- Adding an explicit **debris** class reduced glacier over-prediction on rock and debris surfaces.
- **Supraglacial lakes** (~0.05% of pixels) were not learned: an extreme class-imbalance failure. Next steps: oversampling lake-rich tiles, stronger focal weighting, or a water index as an extra input.
- Our internal validation used only 5 tiles; a spatially grouped split would better predict performance on unseen regions.

## Repository contents

| File | Description |
|---|---|
| `solution.py` | Final inference script (Phase 2), compatible with the organisers' evaluation runner |
| `model.pth` | Trained Phase-2 weights |

## How to run

```bash
pip install torch torchvision segmentation-models-pytorch tifffile numpy
python solution.py --data /path/to/test_bands --masks /path/to/masks --out /path/to/predictions
```

`--data` should contain one folder per band (`Band1` … `Band5`) with tiles named `imgNNN.tif`. `model.pth` must be in the working directory.

## Data

The data were provided to participants by the GlacierHack 2025 organisers (IEEE GRSS / InGARSS 2025) and are **not redistributed** here.

## Credits

- Team MeSa: Megha Negi and Saurabh Rawat
- The `main()` entry point follows the organisers' required template
- Developed with AI coding assistance
