#!/usr/bin/env python3
"""
Visualize a binary calcium mask over a CT volume.

Supports:
  - CT as DICOM series folder  (e.g., the DICOMDIR-style layout you described)
  - CT as NIfTI (.nii / .nii.gz)
Mask must be a NIfTI file aligned to the CT. If spacing/size/origin differ, the
script will resample the mask to the CT grid automatically (nearest-neighbor).

Usage examples:
  python visualize_calcium_overlay.py --ct-mode dicom --ct /path/to/ct_folder \
      --mask calcium_mask.nii.gz

  python visualize_calcium_overlay.py --ct-mode nifti --ct ct.nii.gz \
      --mask calcium_mask.nii.gz --save-montage montage.png
"""

import os
import argparse
import numpy as np
import SimpleITK as sitk
import nibabel as nib
import matplotlib.pyplot as plt


def load_ct(ct_mode: str, ct_path: str) -> sitk.Image:
    if ct_mode == "dicom":
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(ct_path)
        if not series_ids:
            raise RuntimeError(f"No DICOM series found in: {ct_path}")
        # Use first series by default
        file_names = reader.GetGDCMSeriesFileNames(ct_path, series_ids[0])
        reader.SetFileNames(file_names)
        img = reader.Execute()
        # Ensure float (HU); SimpleITK applies rescale slope/intercept for CT
        img = sitk.Cast(img, sitk.sitkFloat32)
        return img
    elif ct_mode == "nifti":
        nii = nib.load(ct_path)
        data = nii.get_fdata(dtype=np.float32)  # nib: (X,Y,Z)
        data = np.transpose(data, (2,1,0))      # -> (Z,Y,X)
        # Build SimpleITK image with spacing from header
        sx, sy, sz = nii.header.get_zooms()[:3]
        img = sitk.GetImageFromArray(data)      # expects (Z,Y,X)
        img.SetSpacing((float(sx), float(sy), float(sz)))
        img = sitk.Cast(img, sitk.sitkFloat32)
        return img
    else:
        raise ValueError("ct-mode must be 'dicom' or 'nifti'")


def load_mask(mask_path: str) -> sitk.Image:
    nii = nib.load(mask_path)
    data = nii.get_fdata(dtype=np.float32)  # (X,Y,Z)
    data = np.transpose(data, (2,1,0))      # -> (Z,Y,X)
    img = sitk.GetImageFromArray(data)      # scalar float
    # Spacing from mask header
    sx, sy, sz = nii.header.get_zooms()[:3]
    img.SetSpacing((float(sx), float(sy), float(sz)))
    return img


def resample_mask_to_ct(mask_img: sitk.Image, ref_ct: sitk.Image) -> sitk.Image:
    # Copy geometry from CT
    res = sitk.ResampleImageFilter()
    res.SetReferenceImage(ref_ct)
    res.SetInterpolator(sitk.sitkNearestNeighbor)  # keep binary mask crisp
    res.SetDefaultPixelValue(0.0)
    # If the mask lacks origin/direction (common with simple NIfTIs), align them to CT
    if not mask_img.GetMetaDataKeys():
        mask_img.CopyInformation(ref_ct)
    # Use identity transform
    res.SetTransform(sitk.Transform())
    out = res.Execute(mask_img)
    # Binarize (0/1)
    out = sitk.BinaryThreshold(out, lowerThreshold=0.5, upperThreshold=1e9, insideValue=1, outsideValue=0)
    return out


def sitk_to_numpy(img: sitk.Image):
    arr = sitk.GetArrayFromImage(img)  # (Z,Y,X)
    spacing = img.GetSpacing()         # (sx,sy,sz) in mm
    return arr, spacing


def make_montage(ct_z, mask_z, vmin=-1000, vmax=1000, cols=6, out_path=None):
    import math
    n = ct_z.shape[0]
    rows = math.ceil(n / cols)
    h = 2.0 * rows
    w = 2.0 * cols
    fig, axes = plt.subplots(rows, cols, figsize=(w, h))
    axes = np.atleast_2d(axes)
    for i in range(rows*cols):
        r = i // cols
        c = i % cols
        ax = axes[r, c]
        ax.axis('off')
        if i < n:
            ax.imshow(ct_z[i], cmap='gray', vmin=vmin, vmax=vmax)
            # Overlay: outline mask for clarity
            m = mask_z[i] > 0
            if m.any():
                # draw semi-transparent overlay
                ax.imshow(np.ma.masked_where(~m, m), alpha=0.35)
    plt.tight_layout(pad=0.1)
    if out_path:
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        print(f"Saved montage: {out_path}")
        plt.close(fig)
    else:
        plt.show()


def interactive_viewer(ct_z, mask_z, vmin=-1000, vmax=1000):
    # Simple scrollable viewer
    idx = ct_z.shape[0] // 2

    fig, ax = plt.subplots(figsize=(6,6))
    fig.canvas.manager.set_window_title("CT + Calcium Mask (scroll to change slice)")
    im_ct = ax.imshow(ct_z[idx], cmap='gray', vmin=vmin, vmax=vmax)
    im_mask = ax.imshow(np.ma.masked_where(~(mask_z[idx] > 0), mask_z[idx] > 0), alpha=0.35)
    ax.set_title(f"Slice {idx+1}/{ct_z.shape[0]}")
    ax.axis('off')

    def update(i):
        i = max(0, min(ct_z.shape[0]-1, i))
        im_ct.set_data(ct_z[i])
        im_mask.set_data(np.ma.masked_where(~(mask_z[i] > 0), mask_z[i] > 0))
        ax.set_title(f"Slice {i+1}/{ct_z.shape[0]}")
        fig.canvas.draw_idle()
        return i

    state = {'i': idx}

    def on_scroll(event):
        if event.button == 'up':
            state['i'] = update(state['i'] + 1)
        elif event.button == 'down':
            state['i'] = update(state['i'] - 1)

    def on_key(event):
        if event.key in ['up', 'right', 'w', 'd']:
            state['i'] = update(state['i'] + 1)
        elif event.key in ['down', 'left', 's', 'a']:
            state['i'] = update(state['i'] - 1)

    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


def main():
    ap = argparse.ArgumentParser(description="Overlay & visualize a calcium mask on CT.")
    ap.add_argument("--ct-mode", choices=["dicom", "nifti"], required=True,
                    help="CT source type")
    ap.add_argument("--ct", required=True, help="Path to DICOM folder or NIfTI file")
    ap.add_argument("--mask", required=True, help="Path to calcium mask NIfTI")
    ap.add_argument("--vmin", type=float, default=-1000, help="CT window min (HU)")
    ap.add_argument("--vmax", type=float, default=1000, help="CT window max (HU)")
    ap.add_argument("--save-montage", default=None, help="Optional path to save a montage PNG")
    args = ap.parse_args()

    # Load CT and mask
    ct_img = load_ct(args.ct_mode, args.ct)
    mask_img = load_mask(args.mask)

    # If geometry differs, resample mask -> CT
    need_resample = (ct_img.GetSize() != mask_img.GetSize() or
                     ct_img.GetSpacing() != mask_img.GetSpacing())
    if need_resample:
        print("Resampling mask to CT grid...")
        mask_img = resample_mask_to_ct(mask_img, ct_img)

    # Convert to numpy for display
    ct_np, _ = sitk_to_numpy(ct_img)          # (Z,Y,X) float
    mask_np, _ = sitk_to_numpy(mask_img)      # (Z,Y,X) 0/1

    # Clip CT to reasonable HU window for viewing
    ct_np = np.clip(ct_np, args.vmin, args.vmax)

    # Optional montage save (all slices)
    if args.save_montage:
        make_montage(ct_np, mask_np, vmin=args.vmin, vmax=args.vmax, cols=6, out_path=args.save_montage)

    # Interactive viewer
    interactive_viewer(ct_np, mask_np, vmin=args.vmin, vmax=args.vmax)


if __name__ == "__main__":
    main()

# End of file