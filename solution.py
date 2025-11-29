
# solution.py
# GlacierHack 2025 – Robust solution (supports both runner styles)
# - If second arg is a *.pth file → treat as model_path and RETURN dict[tile_id->mask]
# - If second arg is a directory  → treat as out_dir, load "model.pth" from CWD and SAVE TIFs
#
# Allowed libraries: torch, torchvision, tqdm, opencv-python, pillow,
#                    scikit-learn, numpy, tifffile, segmentation_models_pytorch

from typing import Dict
import os, re, argparse
import numpy as np
import torch
import tifffile as tiff
import segmentation_models_pytorch as smp


# -----------------------------
# Helpers
# -----------------------------
def _get_tile_id(fname: str) -> str:
    # Returns "001" for "img001.tif" or "001.tif"; else None.
    f = fname.lower()
    if not f.endswith(".tif"):
        return None
    m = re.match(r"img(\d+)\.tif$", f)
    if m:
        return m.group(1)
    m = re.match(r"(\d+)\.tif$", f)
    if m:
        return m.group(1)
    return None


def _normalize(arr: np.ndarray) -> np.ndarray:
    """
    Per-image, per-band normalization.

    This MUST match the training-time normalization you used:
    here we do z-score per tile & band: (x - mean) / std.
    """
    arr = arr.astype(np.float32)
    std = float(arr.std())
    if std <= 0.0:
        std = 1.0
    return (arr - float(arr.mean())) / std


def _build_model(device: torch.device, weights_path: str) -> torch.nn.Module:
    """
    Build the model and load weights.

    Must match training:
    - Unet
    - ResNet34 encoder
    - decoder_attention_type="scse"
    - in_channels = 5
    - classes = 4
    """
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,   # <<< IMPORTANT: do NOT request imagenet here
        in_channels=5,
        classes=4,
        decoder_attention_type="scse",
    )
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def _band_order(band_tile_map: Dict[str, Dict[str, str]]) -> list:
    """
    Enforce a stable band order. This must be consistent with training.
    """
    preferred = ["Band1", "Band2", "Band3", "Band4", "Band5"]
    avail = list(band_tile_map.keys())
    order = [b for b in preferred if b in avail]
    return order if order else sorted(avail)


def _predict_masks(imagepath: Dict[str, str], model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """
    Core prediction helper.

    imagepath: dict[band_name -> folder_path]
    returns: dict[tile_id -> HxW uint8 mask with values in {0,85,170,255}]
    """
    # Build band -> tile_id -> filename
    band_tile_map: Dict[str, Dict[str, str]] = {}
    for band, folder in imagepath.items():
        if not os.path.isdir(folder):
            continue
        mapping = {}
        for fname in os.listdir(folder):
            if not fname.lower().endswith(".tif"):
                continue
            tid = _get_tile_id(fname)
            if tid:
                mapping[tid] = fname
        if mapping:
            band_tile_map[band] = mapping

    if not band_tile_map:
        return {}

    bands = _band_order(band_tile_map)
    ref_band = bands[0]
    tile_ids = sorted(band_tile_map[ref_band].keys())

    outputs: Dict[str, np.ndarray] = {}
    device = next(model.parameters()).device

    with torch.no_grad():
        for tid in tile_ids:
            arrs = []
            missing = False
            H = W = None

            for b in bands:
                m = band_tile_map[b]
                if tid not in m:
                    missing = True
                    break
                path = os.path.join(imagepath[b], m[tid])
                arr = tiff.imread(path)
                if arr.ndim == 3:
                    # If there is a dummy band dimension, squeeze it
                    arr = arr[..., 0]
                H, W = arr.shape
                arrs.append(_normalize(arr))

            if missing or not arrs:
                continue

            # Stack to [1, C, H, W]
            x = np.stack(arrs, axis=0)
            x = torch.from_numpy(x).unsqueeze(0).float().to(device)

            with torch.no_grad():
                # Original
                logits0 = model(x)

                # Horizontal flip TTA
                x_h = torch.flip(x, dims=[3])
                logits_h = model(x_h)
                logits_h = torch.flip(logits_h, dims=[3])

                # Vertical flip TTA
                x_v = torch.flip(x, dims=[2])
                logits_v = model(x_v)
                logits_v = torch.flip(logits_v, dims=[2])

                # Average
                logits = (logits0 + logits_h + logits_v) / 3.0

            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)



            # Map class indices to grayscale codes 0/85/170/255
            out = np.zeros_like(pred, dtype=np.uint8)
            out[pred == 1] = 85
            out[pred == 2] = 170
            out[pred == 3] = 255

            outputs[tid] = out

    return outputs


# -----------------------------
# Main API – robust to both runner variants
# -----------------------------
def maskgeration(imagepath, second_arg):
    """
    Variant A (sample-solution style): second_arg is a model_path (.pth)
      -> return dict[tile_id -> uint8 mask with values in {0,85,170,255}]

    Variant B (readme style): second_arg is an out_dir
      -> load "model.pth" from CWD and save TIFs to out_dir (no return needed)
    """
    is_file = os.path.isfile(second_arg)
    is_dir = os.path.isdir(second_arg)

    if is_file and second_arg.lower().endswith(".pth"):
        # A) model_path mode → return dict
        device = torch.device("cpu")
        model = _build_model(device, second_arg)
        return _predict_masks(imagepath, model)

    if is_dir:
        # B) out_dir mode → save files using weights from CWD
        out_dir = second_arg
        os.makedirs(out_dir, exist_ok=True)
        weights_path = "model.pth"
        if not os.path.isfile(weights_path):
            raise FileNotFoundError("Expected 'model.pth' in current working directory.")
        device = torch.device("cpu")
        model = _build_model(device, weights_path)

        # Build band map to recover reference filenames
        band_tile_map: Dict[str, Dict[str, str]] = {}
        for band, folder in imagepath.items():
            if not os.path.isdir(folder):
                continue
            mapping = {}
            for fname in os.listdir(folder):
                if not fname.lower().endswith(".tif"):
                    continue
                tid = _get_tile_id(fname)
                if tid:
                    mapping[tid] = fname
            if mapping:
                band_tile_map[band] = mapping

        if not band_tile_map:
            return

        bands = _band_order(band_tile_map)
        ref_band = bands[0]
        ref_map = band_tile_map[ref_band]

        preds = _predict_masks(imagepath, model)
        for tid, mask in preds.items():
            ref_fname = ref_map[tid]  # e.g., "img001.tif"
            out_path = os.path.join(out_dir, ref_fname)
            tiff.imwrite(out_path, mask, dtype=np.uint8)
        return

    raise ValueError(
        f"Second argument must be a model .pth file or an output directory, got: {second_arg}"
    )


# -----------------------------
# Do not update this section  (verbatim from README)
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to test images folder")
    parser.add_argument("--masks", required=True, help="Path to masks folder (unused)")
    parser.add_argument("--out", required=True, help="Path to output predictions")
    args = parser.parse_args()

    # Build band → folder map
    imagepath = {}
    for band in os.listdir(args.data):
        band_path = os.path.join(args.data, band)
        if os.path.isdir(band_path):
            imagepath[band] = band_path

    print(f"Processing bands: {list(imagepath.keys())}")

    # Run mask generation and save predictions
    maskgeration(imagepath, args.out)


if __name__ == "__main__":
    main()
