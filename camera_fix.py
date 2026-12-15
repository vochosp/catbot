"""
camera_fix.py
=============
Software fixes for the JetBot's wide-angle (160 deg) IMX219 camera, applied to
every frame before the cat looks at it:

    * colour shading: the Jetson ISP has no lens calibration for this lens,
      so the picture is green in the middle and pink/purple at the edges.
      The tint depends only on the distance from the image centre, so a
      smooth per-channel gain (polynomial in r^2) is fitted once from frames
      of a plain white/grey surface and multiplied in.
    * fisheye: the lens bends straight lines (the floor/wall line becomes an
      arc). An equidistant fisheye model is undone with cv2.remap.
      `focal_scale` tunes the strength, `balance` how much of the edges to
      keep (0 = crop to the clean middle, 1 = keep everything).

Both are cheap at 224x224 (one multiply + one remap per frame).

    fix = CameraFix.load("camera_fix.npz")      # or CameraFix()
    frame = fix.apply(frame)
    fix.calibrate_colour(frames_of_white_paper); fix.save("camera_fix.npz")
"""
import os

import cv2
import numpy as np

# The JetBot camera runs sensor mode 3 (1640x1232, full field of view),
# squeezed to the output size. 160 deg diagonal, equidistant model:
# f = half diagonal / 80 deg = 1025.6 px / 1.396 rad.
_SENSOR = (1640.0, 1232.0)
_FOCAL_SENSOR_PX = 734.0

# Colour shading measured on this JetBot (fixtures/laser_frames.npz "empty",
# plain floor). Recalibrate with white paper for a better fit.
DEFAULT_COEFFS = [[1.019, -0.1347, 0.1127],     # B
                  [0.8434, 0.9465, -0.773],     # G
                  [1.1637, -0.8984, 0.7804]]    # R


class CameraFix(object):
    def __init__(self, colour=True, fisheye=True, focal_scale=1.0, balance=0.5, coeffs=None):
        self.colour = colour
        self.fisheye = fisheye
        self.focal_scale = focal_scale
        self.balance = balance
        # per channel (B, G, R): gain(r2) = c0 + c1*r2 + c2*r2^2, r2 = (r / half diagonal)^2
        self.coeffs = np.asarray(DEFAULT_COEFFS if coeffs is None else coeffs, np.float64)
        self._cache = {}

    # -- per frame ---------------------------------------------------------
    def apply(self, frame):
        out = frame
        if self.colour:
            gains = self._gains(frame.shape[:2])
            out = cv2.multiply(out.astype(np.float32), gains)
            out = np.clip(out, 0, 255).astype(np.uint8)
        if self.fisheye:
            m1, m2 = self._maps(frame.shape[:2])
            # nearest pixel: keeps the tiny laser dot saturated (smoothing dims it)
            out = cv2.remap(out, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        return out

    # -- calibration -------------------------------------------------------
    def calibrate_colour(self, frames):
        """Fit the colour shading from raw frames of a plain, evenly lit
        white/grey surface filling the view (paper, wall). Afterwards that
        surface comes out neutral grey everywhere."""
        img = np.mean([f.astype(np.float64) for f in frames], axis=0)
        img = cv2.GaussianBlur(img, (0, 0), 3)
        luma = img.mean(axis=2)
        r2 = self._r2(img.shape[:2])
        ok = (luma > 30) & (luma < 240)                    # skip dark/clipped pixels
        A = np.stack([np.ones_like(r2[ok]), r2[ok], r2[ok] ** 2], axis=1)
        coeffs = []
        for c in range(3):
            ratio = luma[ok] / np.maximum(img[..., c][ok], 1.0)   # gain that makes it grey
            coeffs.append(np.linalg.lstsq(A, ratio, rcond=None)[0])
        self.coeffs = np.array(coeffs)
        self._cache.clear()
        return self.coeffs

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        np.savez(path, colour=self.colour, fisheye=self.fisheye, focal_scale=self.focal_scale,
                 balance=self.balance,
                 coeffs=self.coeffs)

    @classmethod
    def load(cls, path, **defaults):
        if not os.path.exists(path):
            return cls(**defaults)
        d = np.load(path)
        return cls(bool(d["colour"]), bool(d["fisheye"]), float(d["focal_scale"]),
                   float(d["balance"]), d["coeffs"])

    # -- internals -----------------------------------------------------------
    def _r2(self, shape):
        h, w = shape
        # back to square sensor pixels before measuring the radius
        sx, sy = _SENSOR[0] / w, _SENSOR[1] / h
        y, x = np.mgrid[0:h, 0:w]
        dx, dy = (x - (w - 1) / 2.0) * sx, (y - (h - 1) / 2.0) * sy
        return (dx ** 2 + dy ** 2) / ((_SENSOR[0] / 2) ** 2 + (_SENSOR[1] / 2) ** 2)

    def _gains(self, shape):
        key = ("gains", shape, self.coeffs.tobytes())
        if key not in self._cache:
            r2 = self._r2(shape)
            g = [c[0] + c[1] * r2 + c[2] * r2 ** 2 for c in self.coeffs]
            g = np.clip(np.stack(g, axis=2), 0.5, 2.0)
            self._cache[key] = g.astype(np.float32)
        return self._cache[key]

    def _maps(self, shape):
        key = ("maps", shape, round(self.focal_scale, 3), round(self.balance, 3))
        if key not in self._cache:
            h, w = shape
            f = _FOCAL_SENSOR_PX * self.focal_scale
            K = np.array([[f * w / _SENSOR[0], 0, (w - 1) / 2.0],
                          [0, f * h / _SENSOR[1], (h - 1) / 2.0],
                          [0, 0, 1]])
            D = np.zeros(4)
            Kn = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D, (w, h), np.eye(3), balance=self.balance)
            self._cache = {k: v for k, v in self._cache.items() if k[0] != "maps"}
            self._cache[key] = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), Kn, (w, h), cv2.CV_16SC2)
        return self._cache[key]
