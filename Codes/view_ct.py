#!/usr/bin/env python3
"""
Lightweight CT viewer (DICOM series or NIfTI).

Features
- Supports DICOM series (DICOMDIR-style folders) and NIfTI (.nii/.nii.gz)
- Scroll slices (mouse wheel or arrow/WASD keys)
- Window/Level controls:
    '[' ']'  -> decrease/increase window
    ';' "'"  -> decrease/increase level
    'r'      -> reset W/L to defaults
- Print basic metadata to console
- Optional montage export to PNG

Usage
  DICOM folder (parent that contains the series):
    python view_ct.py --mode dicom --input /path/to/DICOM_parent

  DICOM with multiple series (choose by index):
    python view_ct.py --mode dicom --input /path/to/DICOM_parent --series-index 0

  NIfTI:
    python view_ct.py --mode nifti --input ct.nii.gz

  Export montage:
    python view_ct.py --mode dicom --input /path/to/DICOM_parent --save-montage ct_montage.png

  Set initial window/level:
    python view_ct.py --mode nifti --input ct.nii.gz --window 2000 --level 300
"""

import os
import argparse
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import matplotlib.pyplot as plt


def load_ct_dicom(dicom_root: str, series_index: int = 0) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_root)
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in: {dicom_root}")
    if series_index < 0 or series_index >= len(series_ids):
        raise IndexError(f"series_index {series_index} out of range [0, {len(series_ids)-1}]")
    file_names = reader.GetGDCMSeriesFileNames(dicom_root, series_ids[series_index])
    reader.SetFileNames(file_names)
    img = reader.Execute()
    img = sitk.Cast(img, sitk.sitkFloat32)  # ensure float
    return img


def load_ct_nifti(path: str) -> sitk.Image:
    nii = nib.load(path)
    data = nii.get_fdata(dtype=np.float32)  # (X,Y,Z)
    data = np.transpose(data, (2,1,0))      # -> (Z,Y,X) for SimpleITK
    img = sitk.GetImageFromArray(data)
    sx, sy, sz = nii.header.get_zooms()[:3]
    img.SetSpacing((float(sx), float(sy), float(sz)))
    img = sitk.Cast(img, sitk.sitkFloat32)
    return img


def sitk_to_numpy(img: sitk.Image):
    arr = sitk.GetArrayFromImage(img)   # (Z,Y,X), float32
    spacing = img.GetSpacing()          # (sx, sy, sz) mm
    size = img.GetSize()                # (X, Y, Z)
    origin = img.GetOrigin()
    direction = img.GetDirection()
    return arr, spacing, size, origin, direction


def default_window_level(arr: np.ndarray):
    """
    Reasonable default for CT body windowing if unknown:
    window ~ 1500, level ~ -300 (soft tissue to bone-ish)
    If data looks already HU, these are fine; otherwise derive from percentiles.
    """
    # Try heuristic: if min < -500 and max > 1500, assume HU and return typical WL
    if arr.min() < -500 and arr.max() > 1500:
        return 1500.0, -300.0
    # Otherwise derive conservatively from 1st/99th percentiles
    p1, p99 = np.percentile(arr, [1, 99])
    window = float(p99 - p1)
    level = float((p99 + p1) / 2.0)
    return window, level


def apply_window_level(img2d: np.ndarray, window: float, level: float):
    vmin = level - window/2.0
    vmax = level + window/2.0
    return np.clip(img2d, vmin, vmax), vmin, vmax


def print_metadata(path: str, mode: str, spacing, size, origin, direction, n_series: int = None, series_index: int = None):
    print("==== CT Metadata ====")
    print(f"Source        : {mode.upper()}  ->  {path}")
    if n_series is not None:
        print(f"Series count  : {n_series}")
    if series_index is not None:
        print(f"Series index  : {series_index}")
    print(f"Size (X,Y,Z)  : {size}")
    print(f"Spacing (mm)  : {spacing}")
    print(f"Origin        : {origin}")
    print(f"Direction     : {tuple(round(d,3) for d in direction)}")
    print("=====================")


def export_montage(vol: np.ndarray, out_path: str, cols: int = 6, window: float = 1500, level: float = -300):
    import math
    z = vol.shape[0]
    rows = math.ceil(z / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2*cols, 2*rows))
    axes = np.atleast_2d(axes)
    for i in range(rows*cols):
        ax = axes[i // cols, i % cols]
        ax.axis('off')
        if i < z:
            img2d, vmin, vmax = apply_window_level(vol[i], window, level)
            ax.imshow(img2d, cmap='gray', vmin=vmin, vmax=vmax)
    plt.tight_layout(pad=0.1)
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved montage -> {out_path}")


def interactive_view(vol: np.ndarray, window: float, level: float):
    idx = vol.shape[0] // 2
    img2d, vmin, vmax = apply_window_level(vol[idx], window, level)

    fig, ax = plt.subplots(figsize=(6,6))
    fig.canvas.manager.set_window_title("CT Viewer (scroll or arrows; [ ] window; ; ' level; r reset)")
    im = ax.imshow(img2d, cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(f"Slice {idx+1}/{vol.shape[0]}  |  W:{window:.0f} L:{level:.0f}")
    ax.axis('off')

    state = {"i": idx, "W": window, "L": level}

    def refresh():
        img2d, vmin, vmax = apply_window_level(vol[state["i"]], state["W"], state["L"])
        im.set_data(img2d)
        im.set_clim(vmin=vmin, vmax=vmax)
        ax.set_title(f"Slice {state['i']+1}/{vol.shape[0]}  |  W:{state['W']:.0f} L:{state['L']:.0f}")
        fig.canvas.draw_idle()

    def on_scroll(event):
        if event.button == 'up':
            state["i"] = min(vol.shape[0]-1, state["i"] + 1)
        elif event.button == 'down':
            state["i"] = max(0, state["i"] - 1)
        refresh()

    def on_key(event):
        key = event.key
        if key in ['up', 'right', 'w', 'd']:
            state["i"] = min(vol.shape[0]-1, state["i"] + 1)
        elif key in ['down', 'left', 's', 'a']:
            state["i"] = max(0, state["i"] - 1)
        elif key == '[':
            state["W"] = max(1, state["W"] * 0.9)
        elif key == ']':
            state["W"] = state["W"] * 1.1
        elif key == ';':
            state["L"] = state["L"] - max(1, state["W"] * 0.05)
        elif key == "'":
            state["L"] = state["L"] + max(1, state["W"] * 0.05)
        elif key == 'r':
            state["W"], state["L"] = default_window_level(vol)
        refresh()

    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="Simple CT viewer (DICOM or NIfTI).")
    ap.add_argument("--mode", choices=["dicom", "nifti"], required=True, help="Input type")
    ap.add_argument("--input", required=True, help="DICOM parent folder or NIfTI path")
    ap.add_argument("--series-index", type=int, default=0, help="Which DICOM series to load (if multiple)")
    ap.add_argument("--window", type=float, default=None, help="Initial window width")
    ap.add_argument("--level", type=float, default=None, help="Initial window level")
    ap.add_argument("--save-montage", default=None, help="Optional path to save a montage PNG")
    args = ap.parse_args()

    if args.mode == "dicom":
        # Count series for metadata print
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(args.input) or []
        img = load_ct_dicom(args.input, args.series_index)
        vol, spacing, size, origin, direction = sitk_to_numpy(img)
        print_metadata(args.input, args.mode, spacing, size, origin, direction,
                       n_series=len(ids), series_index=args.series_index)
    else:
        img = load_ct_nifti(args.input)
        vol, spacing, size, origin, direction = sitk_to_numpy(img)
        print_metadata(args.input, args.mode, spacing, size, origin, direction)

    # Decide initial window/level
    W, L = default_window_level(vol)
    if args.window is not None:
        W = float(args.window)
    if args.level is not None:
        L = float(args.level)

    # Optional montage export
    if args.save_montage:
        export_montage(vol, args.save_montage, cols=6, window=W, level=L)

    # Launch interactive viewer
    interactive_view(vol, window=W, level=L)


if __name__ == "__main__":
    main()
