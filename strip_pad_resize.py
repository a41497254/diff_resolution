"""Strip zero-padding, resize >256 keeping aspect, center-pad to 256x256.
RGB: PIL bilinear. HSI: cv2 bilinear (multi-band).
Reads output_dual/, writes output_dual_256/.
"""
import os, glob, shutil
import numpy as np
import scipy.io as sio
from scipy.ndimage import zoom as nd_zoom
from PIL import Image

SRC = "/mnt/d/diff_resolution/output_dual"
DST = "/mnt/d/diff_resolution/output_dual_256"
TGT = 256


def tight_bbox(mask2d):
    nz_c = np.where(mask2d.any(axis=0))[0]
    nz_r = np.where(mask2d.any(axis=1))[0]
    if len(nz_c) == 0 or len(nz_r) == 0:
        return None
    return int(nz_r.min()), int(nz_r.max()) + 1, int(nz_c.min()), int(nz_c.max()) + 1


def _resize_keep_aspect(arr, target):
    h, w = arr.shape[:2]
    scale = target / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
        return np.array(Image.fromarray(arr).resize((nw, nh), Image.BILINEAR))
    # multi-band (HSI) or generic: scipy zoom bilinear per first 2 dims
    if arr.ndim == 3:
        return nd_zoom(arr, (nh / h, nw / w, 1.0), order=1)
    return nd_zoom(arr, (nh / h, nw / w), order=1)


def fit_and_pad(arr, target=TGT):
    h, w = arr.shape[:2]
    if h > target or w > target:
        arr = _resize_keep_aspect(arr, target)
        h, w = arr.shape[:2]
    pad_t = (target - h) // 2
    pad_b = target - h - pad_t
    pad_l = (target - w) // 2
    pad_r = target - w - pad_l
    if arr.ndim == 2:
        return np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r)))
    return np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)))


def process_rgb(path_in, path_out):
    arr = np.array(Image.open(path_in))  # HxWxC uint8 (or HxW)
    proj = arr.sum(axis=-1) if arr.ndim == 3 else arr
    bb = tight_bbox(proj != 0)
    if bb is None:
        out = np.zeros((TGT, TGT, arr.shape[2]) if arr.ndim == 3 else (TGT, TGT), dtype=arr.dtype)
    else:
        r0, r1, c0, c1 = bb
        cropped = arr[r0:r1, c0:c1]
        out = fit_and_pad(cropped)
    Image.fromarray(out.astype(np.uint8)).save(path_out)


def process_hsi(path_in, path_out):
    m = sio.loadmat(path_in)
    cube = m['cube']  # H,W,B
    proj = cube.sum(axis=-1)
    bb = tight_bbox(proj != 0)
    if bb is None:
        out = np.zeros((TGT, TGT, cube.shape[2]), dtype=cube.dtype)
    else:
        r0, r1, c0, c1 = bb
        cropped = cube[r0:r1, c0:c1].astype(np.float32)
        out = fit_and_pad(cropped).astype(cube.dtype)
    sio.savemat(path_out, {'cube': out}, do_compression=True)


def main():
    for domain in ["MaiLiao_5", "MaiLiao_6", "MaiLiao_7"]:
        # RGB
        for fin in glob.glob(f"{SRC}/{domain}/RGB/*/*.png"):
            fout = fin.replace(SRC, DST)
            os.makedirs(os.path.dirname(fout), exist_ok=True)
            process_rgb(fin, fout)
        # HSI
        for fin in glob.glob(f"{SRC}/{domain}/HSI/*/*.mat"):
            fout = fin.replace(SRC, DST)
            os.makedirs(os.path.dirname(fout), exist_ok=True)
            process_hsi(fin, fout)
        # Copy pairs.csv + _calibration
        shutil.copy2(f"{SRC}/{domain}/pairs.csv", f"{DST}/{domain}/pairs.csv")
        cal_src = f"{SRC}/{domain}/_calibration"
        cal_dst = f"{DST}/{domain}/_calibration"
        if os.path.isdir(cal_src):
            if os.path.isdir(cal_dst): shutil.rmtree(cal_dst)
            shutil.copytree(cal_src, cal_dst)
        print(f"done {domain}")


if __name__ == "__main__":
    main()
