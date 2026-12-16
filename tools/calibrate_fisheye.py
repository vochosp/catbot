"""Measure this bot's lens (fisheye model) from chessboard pictures and store it in camera_fix.npz.

Runs ON the bot (needs OpenCV), from the project folder:
    python tools/jetbot.py run tools/calibrate_fisheye.py

Input: snaps/chess_*.npz, each made with `python tools/jetbot.py grab chess_01 1`
(one raw camera frame per file, key "raw"). Take 30-50 of them: 10x7-square chessboard (9x6
inner corners) shown on a tablet or printed, whole board in the picture, many tilts and
distances, and cover the whole picture including the corners. Measure one square with a ruler
(5 squares / 5) and set SQUARE_M below.

Method and checks follow the "purple tint and fisheye" guide (equidistant fisheye model,
cv2.fisheye.calibrate; RMS should be below 0.5 px). Result: K, D and the picture size are
added to camera_fix.npz, so CameraFix(...).load() uses them. Colour settings are kept.
"""
import glob
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, "/workspace/catbot")
from camera_fix import CameraFix

COLS, ROWS, SQUARE_M = 9, 6, 0.0173      # inner corners; measured square [m] (only sets the scale)
FRAMES = "snaps/chess_*.npz"
OUT = "camera_fix.npz"


def find_corners(frames):
    obj = np.zeros((COLS * ROWS, 1, 3), np.float64)
    obj[:, 0, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_M
    objs, imgs, size = [], [], None
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ok, c = cv2.findChessboardCornersSB(
            gray, (COLS, ROWS), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            objs.append(obj)
            imgs.append(c.reshape(-1, 1, 2).astype(np.float64))
    return objs, imgs, size


def calibrate(objs, imgs, size):
    flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_CHECK_COND
             | cv2.fisheye.CALIB_FIX_SKEW)
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-7)
    for _ in range(5):
        for _ in range(len(objs)):          # old OpenCV names an ill-conditioned picture: drop it
            try:
                rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
                    objs, imgs, size, np.zeros((3, 3)), np.zeros((4, 1)), flags=flags, criteria=crit)
                break
            except cv2.error as e:
                m = re.search(r"input array (\d+)", str(e))
                if not m:
                    raise
                del objs[int(m.group(1))], imgs[int(m.group(1))]
        else:
            raise RuntimeError("calibration failed: too few usable pictures")
        errs = []                           # drop pictures whose own error is far above the rest
        for o, i, r, t in zip(objs, imgs, rvecs, tvecs):
            proj, _ = cv2.fisheye.projectPoints(o, r, t, K, D)
            errs.append(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2))))
        errs = np.array(errs)
        bad = (errs > 2 * np.median(errs)) & (errs > 0.3)
        if not bad.any():
            break
        objs = [o for o, b in zip(objs, bad) if not b]
        imgs = [i for i, b in zip(imgs, bad) if not b]
    return rms, K, D, len(imgs)


def main():
    frames = []
    for path in sorted(glob.glob(FRAMES)):
        frames.extend(list(np.load(path)["raw"][:1]))
    print("pictures:", len(frames))
    objs, imgs, size = find_corners(frames)
    print("chessboard found in", len(objs))
    if len(objs) < 15:
        sys.exit("Too few usable pictures (need 15+, better 30-50).")
    rms, K, D, used = calibrate(objs, imgs, size)
    print("used %d, RMS %.3f px, size %s" % (used, rms, size))
    print("fx %.2f fy %.2f cx %.2f cy %.2f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("D", D.ravel())
    if rms >= 0.5:
        sys.exit("RMS is not below 0.5 px - not saved. Take sharper pictures with more tilts.")
    fix = CameraFix.load(OUT)
    fix.use_calibration(K, D.ravel(), size)
    fix.save(OUT)
    print("saved", OUT, "- restart the notebook kernel to use it")


if __name__ == "__main__":
    main()
