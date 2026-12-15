"""
beacon_tracker.py
=================
Optical Beacon Autonomous Target Tracker (Flashlight / Laser Chaser)
NVIDIA JetBot - assignment: "Autíčko sledující předmět s kontrolou proti
najetí do překážky" (object-following car with collision prevention).

The module contains the complete vision + control logic so that the Jupyter
notebook only wires widgets to it.

Pipeline per frame (224x224 BGR):
    1. grayscale + Gaussian blur (15x15)           -> noise suppression
    2. cv2.minMaxLoc                               -> brightest point
    3. cv2.threshold + findContours                -> blob area (proximity cue)
    4. Canny edge density in bottom 20 % ROI       -> obstacle cue
    5. decide()                                    -> motor command + status
    6. draw_hud()                                  -> overlay for live preview

If the `jetbot` package is not installed the module falls back to a mock
camera (laptop webcam or synthetic moving spot) and a mock robot that only
prints commands, so the OpenCV pipeline can be tested on a laptop.
"""

# Python 3.6 compatible (JetBot image): no `from __future__ import annotations`,
# no `dataclasses` - small _Record base class is used instead.
import threading
import time
import traceback
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Hardware abstraction with mock fallback
# --------------------------------------------------------------------------
try:  # pragma: no cover - only on a real JetBot
    from jetbot import Camera, Robot, bgr8_to_jpeg
    SIMULATION = False
except Exception:  # ImportError or missing hardware libs
    SIMULATION = True

    def bgr8_to_jpeg(value, quality: int = 75) -> bytes:
        ok, buf = cv2.imencode(".jpg", value, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    class Robot:
        """Mock robot: remembers the last command and prints changes."""

        _instance = None

        @classmethod
        def instance(cls):
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

        def __init__(self):
            self.last = "stop"

        def _log(self, name, speed=None):
            text = name if speed is None else f"{name}({speed:.2f})"
            if text != self.last:
                print(f"[MockRobot] {text}")
                self.last = text

        def forward(self, speed=0.4):
            self._log("forward", speed)

        def backward(self, speed=0.4):
            self._log("backward", speed)

        def left(self, speed=0.3):
            self._log("left", speed)

        def right(self, speed=0.3):
            self._log("right", speed)

        def set_motors(self, left_speed, right_speed):
            self._log("set_motors(%.2f, %.2f)" % (left_speed, right_speed))

        def stop(self):
            self._log("stop")

    class Camera:
        """Mock camera: laptop webcam if available, else a synthetic frame
        with a bright spot moving left-right and slowly growing."""

        _instance = None

        @classmethod
        def instance(cls, width=224, height=224, **kwargs):
            if cls._instance is None:
                cls._instance = cls(width=width, height=height)
            return cls._instance

        def __init__(self, width=224, height=224, **kwargs):
            self.width, self.height = width, height
            self.value = np.zeros((height, width, 3), dtype=np.uint8)
            self._callbacks = []
            self._running = True
            self._cap = cv2.VideoCapture(0)
            if not self._cap.isOpened():
                self._cap = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

        def _synthetic(self, t: float) -> np.ndarray:
            frame = np.full((self.height, self.width, 3), 40, np.uint8)
            x = int(self.width / 2 + (self.width / 2 - 20) * np.sin(t * 0.6))
            r = int(8 + 3 * (t % 20))
            cv2.circle(frame, (x, self.height // 2), r, (255, 255, 255), -1)
            return frame

        def _loop(self):
            t0 = time.time()
            while self._running:
                if self._cap is not None:
                    ok, frame = self._cap.read()
                    if not ok:
                        time.sleep(0.03)
                        continue
                    frame = cv2.resize(frame, (self.width, self.height))
                else:
                    frame = self._synthetic(time.time() - t0)
                self.value = frame
                for cb, names in list(self._callbacks):
                    try:
                        cb({"new": frame, "name": "value"})
                    except Exception:
                        traceback.print_exc()
                time.sleep(0.03)

        def observe(self, callback, names="value"):
            self._callbacks.append((callback, names))

        def unobserve(self, callback, names="value"):
            self._callbacks = [(c, n) for c, n in self._callbacks if c is not callback]

        def unobserve_all(self, names="value"):
            self._callbacks = []

        def stop(self):
            self._running = False
            if self._cap is not None:
                self._cap.release()
            Camera._instance = None


# --------------------------------------------------------------------------
# Configuration (all fields are live-tunable from the notebook sliders)
# --------------------------------------------------------------------------
class _Record(object):
    """Minimal dataclass replacement (works on Python 3.6 without backport).

    Fields are the annotated class attributes, in definition order; the
    class-level values are the defaults.
    """

    def __init__(self, *args, **kwargs):
        names = list(type(self).__annotations__)
        if len(args) > len(names):
            raise TypeError("too many positional arguments")
        for n, v in zip(names, args):
            setattr(self, n, v)
        for n, v in kwargs.items():
            if n not in names:
                raise TypeError("unknown field: %s" % n)
            setattr(self, n, v)

    def __repr__(self):
        body = ", ".join("%s=%r" % (n, getattr(self, n)) for n in type(self).__annotations__)
        return "%s(%s)" % (type(self).__name__, body)


class TrackerConfig(_Record):
    min_brightness: float = 220.0       # beacon detection threshold (0-255)
    max_proximity_area: float = 4000.0   # blob area [px^2] -> target reached
    forward_speed: float = 0.28
    turn_speed: float = 0.25
    tracking_enabled: bool = False       # autonomous mode switch

    # Extra safety parameters
    max_mean_brightness: float = 170.0   # whole frame blinded -> wall / lamp
    roi_fraction: float = 0.20           # bottom part of frame used as ROI
    roi_edge_density_limit: float = 0.22 # fraction of Canny edge pixels
    roi_confirm_frames: int = 2          # debounce: consecutive hits needed
    blur_kernel: int = 15
    frame_size: int = 224

    @property
    def zone_left(self) -> int:
        return int(self.frame_size * 75 / 224)

    @property
    def zone_right(self) -> int:
        return int(self.frame_size * 149 / 224)


# --------------------------------------------------------------------------
# Vision
# --------------------------------------------------------------------------
class Detection(_Record):
    max_val: float = 0.0
    max_loc: Tuple[int, int] = (0, 0)
    blob_area: float = 0.0
    mean_brightness: float = 0.0
    roi_edge_density: float = 0.0
    beacon_found: bool = False


def analyze_frame(frame: np.ndarray, cfg: TrackerConfig) -> Detection:
    """Run the full vision pipeline on one BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cfg.blur_kernel | 1  # kernel size must be odd
    blur = cv2.GaussianBlur(gray, (k, k), 0)

    _, max_val, _, max_loc = cv2.minMaxLoc(blur)

    # Binary mask of everything brighter than the threshold -> blob area.
    _, mask = cv2.threshold(blur, cfg.min_brightness, 255, cv2.THRESH_BINARY)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(biggest)
        if area == 0:  # degenerate 1-px contour: fall back to pixel count
            area = float(cv2.countNonZero(mask))
        # minMaxLoc returns an arbitrary pixel of a saturated plateau; refine
        # the lock point to the centroid of the brightest blob so that steering
        # is not biased for large / close light sources.
        m = cv2.moments(biggest)
        if m["m00"] > 0:
            max_loc = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
    else:
        area = 0.0

    # Bottom ROI obstacle cue: Canny edge density.
    h = gray.shape[0]
    roi = blur[int(h * (1.0 - cfg.roi_fraction)):, :]
    edges = cv2.Canny(roi, 50, 150)
    density = float(cv2.countNonZero(edges)) / edges.size

    return Detection(
        max_val=float(max_val),
        max_loc=(int(max_loc[0]), int(max_loc[1])),
        blob_area=float(area),
        mean_brightness=float(gray.mean()),
        roi_edge_density=density,
        beacon_found=bool(max_val >= cfg.min_brightness),
    )


# --------------------------------------------------------------------------
# Decision logic
# --------------------------------------------------------------------------
STATUS_IDLE = "IDLE - Searching for beacon"
STATUS_STOPPED = "STOPPED - Target Reached / Obstacle Proximity"
STATUS_OBSTACLE = "STOPPED - Obstacle in front of wheels"


class Decision(_Record):
    command: str = "stop"   # 'stop' | 'left' | 'right' | 'forward'
    speed: float = 0.0
    status: str = ""
    zone: str = "-"
    danger: bool = False    # True -> red banner on HUD


def zone_of(x: int, cfg: TrackerConfig) -> str:
    if x < cfg.zone_left:
        return "LEFT"
    if x >= cfg.zone_right:
        return "RIGHT"
    return "CENTER"


def decide(det: Detection, cfg: TrackerConfig, obstacle: bool) -> Decision:
    """Map a detection to a motor command (3-zone steering + safety)."""
    if not det.beacon_found:
        return Decision("stop", 0.0, STATUS_IDLE)

    zone = zone_of(det.max_loc[0], cfg)

    # a) Proximity stop: bright blob too large / frame blinded.
    if det.blob_area > cfg.max_proximity_area or det.mean_brightness > cfg.max_mean_brightness:
        return Decision("stop", 0.0, STATUS_STOPPED, zone, danger=True)

    if zone == "LEFT":
        return Decision("left", cfg.turn_speed, "TRACKING - turning left", zone)
    if zone == "RIGHT":
        return Decision("right", cfg.turn_speed, "TRACKING - turning right", zone)

    # b) Bottom-ROI obstacle override applies to forward motion.
    if obstacle:
        return Decision("stop", 0.0, STATUS_OBSTACLE, zone, danger=True)
    return Decision("forward", cfg.forward_speed, "TRACKING - forward", zone)


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------
def draw_hud(frame: np.ndarray, det: Detection, dec: Decision, cfg: TrackerConfig) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Steering zones
    cv2.line(out, (cfg.zone_left, 0), (cfg.zone_left, h), (255, 200, 0), 1)
    cv2.line(out, (cfg.zone_right, 0), (cfg.zone_right, h), (255, 200, 0), 1)
    cv2.putText(out, "L", (cfg.zone_left // 2 - 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
    cv2.putText(out, "C", ((cfg.zone_left + cfg.zone_right) // 2 - 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
    cv2.putText(out, "R", ((cfg.zone_right + w) // 2 - 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

    # Bottom obstacle ROI
    y0 = int(h * (1.0 - cfg.roi_fraction))
    cv2.rectangle(out, (0, y0), (w - 1, h - 1), (120, 120, 120), 1)

    # Lock-on marker
    if det.beacon_found:
        x, y = det.max_loc
        cv2.circle(out, (x, y), 14, (0, 255, 0), 2)
        cv2.line(out, (x - 20, y), (x + 20, y), (0, 255, 0), 1)
        cv2.line(out, (x, y - 20), (x, y + 20), (0, 255, 0), 1)

    # Warning banner
    if dec.danger:
        cv2.rectangle(out, (0, h // 2 - 22), (w, h // 2 + 22), (0, 0, 255), -1)
        cv2.putText(out, "STOP: TARGET / OBSTACLE", (8, h // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # Text readout
    cv2.putText(out, f"maxVal:{det.max_val:.0f} area:{det.blob_area:.0f}", (4, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.putText(out, f"edges:{det.roi_edge_density:.2f}", (4, h - 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    state = dec.command.upper() if cfg.tracking_enabled else f"{dec.command.upper()} (manual/off)"
    cv2.putText(out, f"motor: {state}", (4, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------
class BeaconTracker:
    """Connects camera -> vision -> decision -> motors.

    Usage:
        tracker = BeaconTracker(camera, robot, cfg, image_widget=widget)
        tracker.start()
        ...
        tracker.shutdown()
    """

    def __init__(self, camera, robot, cfg: Optional[TrackerConfig] = None,
                 image_widget=None, on_status: Optional[Callable[[str], None]] = None):
        self.camera = camera
        self.robot = robot
        self.cfg = cfg or TrackerConfig()
        self.image_widget = image_widget
        self.on_status = on_status
        self.last_decision = Decision("stop", 0.0, STATUS_IDLE)
        self.last_detection = Detection()
        self._obstacle_hits = 0
        self._last_cmd = None
        self._lock = threading.Lock()
        self._observing = False

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        if not self._observing:
            self.camera.observe(self.on_frame, names="value")
            self._observing = True

    def stop_tracking(self):
        """Disable autonomous mode and stop motors (camera preview stays)."""
        self.cfg.tracking_enabled = False
        self._safe_stop()

    def emergency_stop(self):
        """Unhook camera observer and stop motors immediately."""
        self.cfg.tracking_enabled = False
        self._observing = False
        try:
            self.camera.unobserve_all()
        finally:
            self._safe_stop()

    def shutdown(self):
        """Full teardown: observer off, motors stopped, camera released."""
        try:
            self.emergency_stop()
        finally:
            try:
                self.robot.stop()
            finally:
                try:
                    self.camera.stop()
                except Exception:
                    pass

    # -- internals ---------------------------------------------------------
    def _safe_stop(self):
        try:
            self.robot.stop()
        except Exception:
            traceback.print_exc()
        self._last_cmd = "stop"

    def _apply(self, dec: Decision):
        key = (dec.command, round(dec.speed, 3))
        if key == self._last_cmd:
            return
        self._last_cmd = key
        if dec.command == "left":
            self.robot.left(dec.speed)
        elif dec.command == "right":
            self.robot.right(dec.speed)
        elif dec.command == "forward":
            self.robot.forward(dec.speed)
        else:
            self.robot.stop()

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Analyse a frame, drive motors if enabled, return HUD frame."""
        det = analyze_frame(frame, self.cfg)

        if det.roi_edge_density > self.cfg.roi_edge_density_limit:
            self._obstacle_hits += 1
        else:
            self._obstacle_hits = 0
        obstacle = self._obstacle_hits >= self.cfg.roi_confirm_frames

        dec = decide(det, self.cfg, obstacle)
        if self.cfg.tracking_enabled:
            self._apply(dec)
        elif self._last_cmd != "stop":
            self._safe_stop()

        self.last_detection, self.last_decision = det, dec
        if self.on_status:
            self.on_status(dec.status if self.cfg.tracking_enabled else f"OFF - {dec.status}")
        return draw_hud(frame, det, dec, self.cfg)

    def on_frame(self, change):
        """Camera observer callback. Never lets an error leave motors running."""
        if not self._lock.acquire(blocking=False):
            return  # drop frame if previous one is still processing
        try:
            hud = self.process(change["new"])
            if self.image_widget is not None:
                self.image_widget.value = bgr8_to_jpeg(hud)
        except Exception:
            traceback.print_exc()
            self.emergency_stop()
        finally:
            self._lock.release()


# --------------------------------------------------------------------------
# Laptop test: python beacon_tracker.py
# --------------------------------------------------------------------------
def _demo():  # pragma: no cover
    print(f"Simulation mode: {SIMULATION}")
    cam, robot = Camera.instance(width=224, height=224), Robot.instance()
    cfg = TrackerConfig(tracking_enabled=True)
    tracker = BeaconTracker(cam, robot, cfg)
    try:
        while True:
            frame = cam.value
            if frame is not None and frame.any():
                hud = tracker.process(frame)
                cv2.imshow("Beacon tracker (q to quit)", cv2.resize(hud, (448, 448)))
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _demo()
