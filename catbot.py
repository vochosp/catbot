"""
catbot.py
=========
JetBot that chases a light spot on the floor like a cat.

    camera -> perceive() -> CatBrain.step() -> robot.set_motors()

Eyes (perceive) fix two problems found in the camera test with
beacon_tracker.analyze_frame:
    * room glare above the floor was picked up as the beacon
      -> everything above `horizon_fraction` of the frame is ignored and a
         spot must have at least `min_spot_area` pixels;
    * a spot close to the bot slides off the bottom of the frame, so its
      area never reaches the proximity limit
      -> the spot's height in the image is used as the distance cue
         (`near`: 0 at the horizon, 1 at the wheels).

Behaviour lives in cat_brain.py. Safety here: a wall/obstacle check (a line
where something meets the plain floor, close ahead; debounced), a stall check (wheels driven but the camera
view does not change -> stuck against something), a watchdog that stops the
motors when camera frames stop arriving, and stopping the motors on any error.
"""
import threading
import time
import traceback

import cv2
import numpy as np

import beacon_tracker as bt
from beacon_tracker import _Record, Camera, Robot, bgr8_to_jpeg
from cat_brain import (Action, CatBrain, CatConfig, Spot, POUNCE, NAP, BORED, SETTLE, ZOOMIES,
                       UNSTUCKING, AVOID, RAMPAGE)


class EyesConfig(_Record):
    min_brightness: float = 220.0       # spot threshold (0-255)
    min_spot_area: float = 20.0         # smaller blobs are noise [px^2]
    horizon_fraction: float = 0.25      # ignore the top part of the frame (walls, lamps)
    max_mean_brightness: float = 170.0  # whole frame washed out -> blinded
    # Obstacle check: the floor is plain, so a line close ahead is where a wall or
    # object meets it. Measured: open floor 0.00-0.12 of the path width, wall 0.9-1.0.
    obstacle_zone: float = 0.25         # height of the "close ahead" zone (share of the frame)
    obstacle_bottom: float = 0.10       # strip under the zone that is ignored (bottom edge)
    obstacle_full: float = 0.55         # share of the whole path width -> blocked completely
    obstacle_part: float = 0.40         # share of the left / middle / right third -> partly
    obstacle_side_margin: float = 0.15  # columns ignored left and right (not in the path)
    obstacle_confirm_frames: int = 2
    # Learned alternative to the line rules (see obstacle_net.py): chance of "obstacle" at or above this
    # counts as blocked completely. Lower = more careful (more needless stops), higher = bolder.
    net_threshold: float = 0.5
    # The network must say "blocked" this many frames in a row (a passing shadow lasts only a few). Rules use
    # obstacle_confirm_frames. About 0.3-0.4 s at the bot's frame rate.
    net_confirm_frames: int = 5
    # A wall base in the floor's own colour only leaves a faint, long, level line.
    # It is thin; a shadow's edge fades over many pixels and must not count.
    obstacle_faint_step: float = 1.0    # min difference from the rows around it [grey levels]
    obstacle_faint_length: int = 55     # shorter pieces are floor speckle [px]
    # A wall seen at an angle meets the floor in a slanted line: look at these slopes too.
    obstacle_faint_slopes: tuple = (0.0, -0.35, 0.35, -0.7, 0.7)
    blur_kernel: int = 15
    frame_timeout: float = 0.5          # watchdog: no frame this long -> motors off [s]
    # Laser mode (red_min > 0): a tiny saturated core with a red rim, no blur.
    red_min: float = 0.0                # min redness R - max(G, B) of the rim; 0 = flashlight mode
    max_spot_area: float = 0.0          # larger blobs are not a laser dot [px]; 0 = no limit
    # Stall check: wheels driven but the camera view does not change -> stuck.
    stall_enabled: bool = True
    stall_min_drive: float = 0.10       # forward command (L+R)/2 that should move the bot
    stall_check_time: float = 0.6       # compare camera snapshots this far apart [s]
    stall_still_limit: float = 0.3      # picture growth [%] per check below this = not moving
    stall_confirm_checks: int = 7       # still snapshots in a row before declaring stuck (7 x 0.6 s = 4.2 s)
    stall_hold_time: float = 0.3        # "stuck" pulse length; the brain then runs UNSTUCKING [s]


def laser_eyes(**overrides):
    """Eyes tuned for a red laser pointer (measured on the JetBot camera:
    core 238-255 grey, about 3x4 px). With camera_fix colour correction the
    rim redness is >= 30 and the plain floor <= 12 (the raw pink tint pushed
    the floor to 38), so red_min 25 sits in the gap."""
    cfg = EyesConfig(min_brightness=230.0, red_min=25.0, min_spot_area=1.0, max_spot_area=400.0)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def flashlight_eyes(**overrides):
    """Eyes for a torch pointed at the floor: a big, bright, soft pool of light.
    No red rim is needed. A blob larger than max_spot_area (a patch of sun, a lit
    window reflection) is not taken for the torch."""
    # Measured on the bot (hardware colour fix): bare floor peaks at ~172 (blurred), a torch pool is 230-250,
    # weaker at the picture edge. A far pool sits at ~19 % from the top, so the horizon is lowered to 15 %.
    cfg = EyesConfig(min_brightness=210.0, red_min=0.0, min_spot_area=20.0, max_spot_area=6000.0,
                     horizon_fraction=0.15)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


LIGHT_MODES = ("laser", "flashlight")


def set_light_mode(cfg, mode):
    """Switch an existing EyesConfig between "laser" and "flashlight" in place
    (the bot and the sliders share the object). Only the five spot-detection
    settings change; obstacle and stall settings are left alone."""
    if mode not in LIGHT_MODES:
        raise ValueError("mode must be one of %s" % (LIGHT_MODES,))
    src = laser_eyes() if mode == "laser" else flashlight_eyes()
    for k in ("min_brightness", "red_min", "min_spot_area", "max_spot_area", "horizon_fraction"):
        setattr(cfg, k, getattr(src, k))
    return cfg


class Sight(_Record):
    spot: Spot = Spot()
    px: tuple = None                    # spot centroid in pixels, for the HUD
    blocked: float = 0.0                # share of the path width with an obstacle close ahead
    base: tuple = ()                    # (x, y) where it meets the floor, for the HUD
    sides: tuple = (0.0, 0.0, 0.0)      # the same share for the left, middle, right third
    mean_brightness: float = 0.0


def perceive(frame, cfg):
    """One BGR frame -> Sight (spot on the floor + obstacle cue)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = int(cfg.blur_kernel) | 1
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    h, w = gray.shape
    top = int(h * cfg.horizon_fraction)

    spot, px = Spot(), None
    if cfg.red_min > 0:
        found = _find_laser(frame[top:], gray[top:], cfg)
    else:
        found = _find_light(blur[top:], cfg)
    if found is not None:
        cx, cy, area = found
        cy += top
        px = (int(cx), int(cy))
        spot = Spot(found=True,
                    x=(cx - w / 2.0) / (w / 2.0),
                    near=min(1.0, max(0.0, (cy - top) / float(h - 1 - top))),
                    area=float(area))

    mean = float(gray.mean())
    spot.blinded = mean > cfg.max_mean_brightness

    blocked, base, sides = _find_obstacle(gray, cfg)
    return Sight(spot, px, blocked, base, sides, mean)


def _zone_rows(h, cfg):
    """(first, end) image row of the obstacle zone."""
    y1 = h - int(h * cfg.obstacle_bottom)
    return max(0, y1 - int(h * cfg.obstacle_zone)), y1


def _find_obstacle(gray, cfg):
    """Look for lines in the floor area close ahead -> (share of the path width
    that has one, nearest (x, y) per such column, share per third). The object's own surface may
    be completely plain (wall, bag); its lower edge is what shows."""
    h, w = gray.shape
    y0, y1 = _zone_rows(h, cfg)
    x0 = int(w * cfg.obstacle_side_margin)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)[y0:]
    edges = edges[:y1 - y0] > 0
    for slope in cfg.obstacle_faint_slopes:
        edges |= _faint_lines(gray, y0, y1, slope, cfg)
    edges = edges[:, x0:w - x0]
    hit = edges.any(axis=0)
    lowest = edges.shape[0] - 1 - np.argmax(edges[::-1], axis=0)
    base = tuple((x0 + int(x), y0 + int(lowest[x])) for x in np.flatnonzero(hit))
    sides = tuple(float(part.mean()) for part in np.array_split(hit, 3))
    return float(hit.mean()), base, sides


def _faint_lines(gray, y0, y1, slope, cfg):
    """Mask of rows y0..y1: weak but long, thin lines of the given slope (rows
    per column, + = falling to the right). The picture is sheared so such a line
    becomes level; averaging sideways then cancels floor speckle and keeps the
    line where the floor meets a wall of almost the same shade. Each row is
    compared with the rows around it: a gradual fade (shadow) cancels out."""
    w = gray.shape[1]
    cx = (w - 1) / 2.0
    reach = int(abs(slope) * w / 2) + 14        # extra rows needed above and below
    top = y0 - reach
    shear = np.float32([[1, 0, 0], [slope, 1, top - slope * cx]])
    band = cv2.warpAffine(gray, shear, (w, y1 - y0 + 2 * reach),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    band = cv2.GaussianBlur(band, (0, 0), sigmaX=5.0, sigmaY=1.0)
    around = cv2.GaussianBlur(band, (1, 13), sigmaX=0.1, sigmaY=2.0)   # vertical only
    mask = (np.abs(band - around) > cfg.obstacle_faint_step).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    long_enough = stats[:, cv2.CC_STAT_WIDTH] >= cfg.obstacle_faint_length
    long_enough[0] = False                      # label 0 is the background
    mask = long_enough[labels].astype(np.uint8)
    back = np.float32([[1, 0, 0], [-slope, 1, y0 - top + slope * cx]])
    return cv2.warpAffine(mask, back, (w, y1 - y0),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0


def _find_light(blur, cfg):
    """Flashlight: biggest blob brighter than min_brightness -> (cx, cy, area)."""
    _, mask = cv2.threshold(blur, cfg.min_brightness, 255, cv2.THRESH_BINARY)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if cfg.max_spot_area > 0:                   # too big = sun patch / window glare, not the torch
        contours = [c for c in contours if cv2.contourArea(c) <= cfg.max_spot_area]
    if not contours:
        return None
    m = cv2.moments(max(contours, key=cv2.contourArea))
    if m["m00"] < cfg.min_spot_area:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"], m["m00"]


def _find_laser(bgr, gray, cfg):
    """Laser: bright core touching red rim pixels -> (cx, cy, core area).

    The camera saturates the centre of the dot to white, only its rim stays
    red. White glare has no red rim, red objects have no saturated core.
    """
    px = bgr.astype(np.int16)
    redness = px[:, :, 2] - np.maximum(px[:, :, 0], px[:, :, 1])
    bright = gray >= cfg.min_brightness
    red = redness >= cfg.red_min
    if not bright.any() or not red.any():
        return None
    mask = cv2.dilate((bright | red).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, labels = cv2.connectedComponents(mask)
    core = np.bincount(labels[bright], minlength=n)
    rim = np.bincount(labels[red], minlength=n)
    core[0] = 0
    ok = (core >= cfg.min_spot_area) & (rim > 0)
    if cfg.max_spot_area > 0:
        ok &= core + rim <= cfg.max_spot_area
    if not ok.any():
        return None
    best = int(np.argmax(np.where(ok, core, -1)))
    ys, xs = np.nonzero(bright & (labels == best))
    return float(xs.mean()), float(ys.mean()), float(core[best])


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------
_STATE_COLOURS = {POUNCE: (0, 0, 255), ZOOMIES: (255, 0, 255), NAP: (180, 120, 60),
                  SETTLE: (180, 120, 60), BORED: (150, 150, 150), UNSTUCKING: (0, 140, 255),
                  AVOID: (0, 140, 255), RAMPAGE: (0, 0, 255)}


class StallDetector(object):
    """Collision check without a bumper: if the wheels drive forward but the
    picture does not grow, the bot is pushing against something.

    Driving forward makes everything in view move outward from the image
    centre (it gets closer). While driving forward, corner points of a
    snapshot are tracked (optical flow) into the snapshot taken
    `stall_check_time` later and their median outward growth is measured, in
    % of their distance from the centre. A sideways slide (turning) is
    removed first, and people walking past move only a few points, so the
    median ignores them. `stall_confirm_checks` checks in a row below
    `stall_still_limit` -> stuck, reported for `stall_hold_time` seconds.
    Turning on the spot and reversing are not checked.

    Measured on this JetBot at speed 0.15: free driving 0.45-1.6 %, nose
    against an obstacle -0.07-0.16 % (fixtures/stall_clips.npz).
    """

    MIN_POINTS = 6

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.change = None          # last measured growth [%], for the HUD
        self.points = 0             # how many tracked points it was based on
        self._ref = None
        self._ref_t = 0.0
        self._still = 0
        self._stuck_until = float("-inf")

    def update(self, frame, left, right, now):
        """frame taken while motors run at (left, right) -> True when stuck."""
        cfg = self.cfg
        if not cfg.stall_enabled:
            self.reset()
            return False
        forward = (left + right) / 2.0 >= cfg.stall_min_drive
        if not forward:
            self._ref, self._still = None, 0
        else:
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._ref is None:
                self._ref, self._ref_t = gray, now
            elif now - self._ref_t >= cfg.stall_check_time:
                self.change, self.points = self.growth(self._ref, gray)
                # Too few points to track (plain wall filling the view) counts as still.
                still = self.change is None or self.change < cfg.stall_still_limit
                self._still = self._still + 1 if still else 0
                self._ref, self._ref_t = gray, now
                if self._still >= cfg.stall_confirm_checks:
                    self._still = 0
                    self._stuck_until = now + cfg.stall_hold_time
        return now < self._stuck_until

    @classmethod
    def growth(cls, a, b):
        """Median outward growth [%] of points from grey frame a to b -> (growth or None, points)."""
        # auto exposure scales brightness; match b to a so it does not look like motion
        b = np.clip(b.astype(np.float32) * (a.mean() / max(float(b.mean()), 1.0)), 0, 255)
        b = b.astype(np.uint8)
        pts = cv2.goodFeaturesToTrack(a, 60, 0.01, 6)
        if pts is None or len(pts) < cls.MIN_POINTS:
            return None, 0 if pts is None else len(pts)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(15, 15), maxLevel=2)
        ok = st.ravel() == 1
        p0, p1 = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
        if len(p0) < cls.MIN_POINTS:
            return None, len(p0)
        p1 = p1 - [np.median(p1[:, 0] - p0[:, 0]), 0.0]   # undo turning (sideways slide)
        h, w = a.shape
        c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        r0 = np.linalg.norm(p0 - c, axis=1)
        r1 = np.linalg.norm(p1 - c, axis=1)
        far = r0 > 0.1 * w                                  # radial motion near the centre is tiny
        if far.sum() < cls.MIN_POINTS:
            return None, int(far.sum())
        return float(np.median((r1[far] - r0[far]) / r0[far]) * 100.0), int(far.sum())


def draw_hud(frame, sight, action, cfg, enabled, stuck=False, view_change=None,
             obstacle=False, partly=False):
    out = frame.copy()
    h, w = out.shape[:2]
    top = int(h * cfg.horizon_fraction)
    cv2.line(out, (0, top), (w, top), (90, 90, 90), 1)
    y0, y1 = _zone_rows(h, cfg)
    cv2.rectangle(out, (int(w * cfg.obstacle_side_margin), y0),
                  (int(w * (1.0 - cfg.obstacle_side_margin)), y1 - 1), (120, 120, 120), 1)
    for p in sight.base:
        cv2.circle(out, p, 1, (0, 0, 255) if obstacle or partly else (0, 200, 255), -1)

    colour = _STATE_COLOURS.get(action.state, (0, 255, 0))
    if sight.px is not None:
        x, y = sight.px
        cv2.circle(out, (x, y), 14, colour, 2)
        cv2.line(out, (x - 20, y), (x + 20, y), colour, 1)
        cv2.line(out, (x, y - 20), (x, y + 20), colour, 1)

    cv2.putText(out, action.state, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    for i, (label, value, c) in enumerate((("E", action.energy, (0, 200, 0)),
                                           ("I", action.interest, (0, 160, 255)))):
        y = 8 + i * 12
        cv2.putText(out, label, (w - 70, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
        cv2.rectangle(out, (w - 58, y), (w - 6, y + 8), (60, 60, 60), -1)
        cv2.rectangle(out, (w - 58, y), (w - 58 + int(52 * value), y + 8), c, -1)

    if stuck:
        cv2.putText(out, "STUCK", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    elif obstacle:
        cv2.putText(out, "BLOCKED", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    elif action.blocked.startswith("dodging"):
        cv2.putText(out, action.blocked.upper(), (4, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
    elif partly:
        cv2.putText(out, "OBSTACLE", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
    elif action.blocked:
        cv2.putText(out, "NO FWD: " + action.blocked, (4, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
    near = sight.spot.near if sight.spot.found else 0.0
    move = "--" if view_change is None else "%.2f%%" % view_change
    cv2.putText(out, "near:%.2f wall:%.2f move:%s" % (near, sight.blocked, move),
                (4, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    motors = "L%+.2f R%+.2f" % (action.left, action.right)
    cv2.putText(out, motors if enabled else motors + " (off)", (4, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------
class CatBot(object):
    """Connects camera -> eyes -> brain -> motors.

    Usage:
        bot = CatBot(camera, robot, image_widget=widget)
        bot.start()       # preview + watchdog, motors stay off
        bot.enable()      # cat takes over the motors
        ...
        bot.shutdown()
    """

    def __init__(self, camera, robot, cat_cfg=None, eyes_cfg=None, image_widget=None,
                 on_status=None, rng=None, clock=time.monotonic, camera_fix=None):
        self.camera = camera
        self.robot = robot
        self.cat_cfg = cat_cfg or CatConfig()
        self.eyes_cfg = eyes_cfg or EyesConfig()
        self.image_widget = image_widget
        self.on_status = on_status
        self.clock = clock
        self.camera_fix = camera_fix    # CameraFix: colour shading + fisheye, or None = raw
        self.brain = CatBrain(self.cat_cfg, rng, now=clock())
        self.enabled = False
        self.last_sight = Sight()
        self.last_action = Action()
        self._obstacle_hits = 0         # frames in a row: blocked completely
        self._part_hits = 0             # frames in a row: something in the path
        self.stall = StallDetector(self.eyes_cfg)
        self.stuck = False
        self.net = None                 # ObstacleNet (or anything with predict(frame) -> 0..1), optional
        self.obstacle_mode = "rules"    # "rules" (line detection) or "network"
        self.net_p = None               # last network answer, for the HUD
        self._test = None             # test-drive recording in progress
        self._last_motors = None
        self._last_frame_t = clock()
        self._frame_lock = threading.Lock()
        self._motor_lock = threading.Lock()
        self._observing = False
        self._alive = False

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        if not self._observing:
            self.camera.observe(self.on_frame, names="value")
            self._observing = True
        if not self._alive:
            self._alive = True
            threading.Thread(target=self._watchdog, daemon=True).start()

    def set_obstacle_mode(self, mode):
        """"rules": line detection only (the original). "network": the learned network decides whether the
        way is blocked; the line rules still say which side is fuller (to pick the turning direction).
        Needs `bot.net`. Any error in the network switches back to the rules by itself."""
        if mode not in ("rules", "network"):
            raise ValueError('mode must be "rules" or "network"')
        if mode == "network" and self.net is None:
            raise ValueError("no network loaded (bot.net is None)")
        self.obstacle_mode = mode
        self._obstacle_hits = self._part_hits = 0

    def enable(self):
        """Hand the motors to the cat (starts as a fresh, rested cat)."""
        self.brain.reset(self.clock())
        self.stall.reset()
        self._last_frame_t = self.clock()
        self.enabled = True

    def disable(self):
        """Motors off, camera preview stays."""
        self.enabled = False
        self._test = None
        self._stop_motors()

    def test_drive(self, path, speed=0.15, seconds=4.0):
        """Drive straight at `speed` for `seconds` (the cat is bypassed) and
        record grey frames + motor commands to `path` (.npz) for stall tuning.
        Emergency stop and the watchdog still work. Cat mode ends up OFF."""
        self.enabled = False
        self.stall.reset()
        self._test = {"path": path, "speed": float(speed), "until": self.clock() + seconds,
                      "t": [], "frames": [], "motors": [], "change": []}
        self.enabled = True

    def _test_step(self, frame, now):
        rec = self._test
        left, right = self._last_motors or (0.0, 0.0)
        rec["t"].append(now)
        rec["frames"].append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        rec["motors"].append((left, right))
        self.stall.update(frame, left, right, now)
        rec["change"].append(np.nan if self.stall.change is None else self.stall.change)
        done = now >= rec["until"] or not self.enabled
        if done:
            self._test = None
            self.enabled = False
            self._stop_motors()
            threading.Thread(target=self._save_clip, args=(rec,), daemon=True).start()
            status = "TEST DRIVE done - saving %d frames to %s" % (len(rec["t"]), rec["path"])
        else:
            self._apply(rec["speed"], rec["speed"])
            status = "TEST DRIVE %.1f s left" % (rec["until"] - now)
        if self.on_status:
            self.on_status(status)
        action = Action(rec["speed"] if not done else 0.0, rec["speed"] if not done else 0.0,
                        "TEST", status)
        return draw_hud(frame, Sight(), action, self.eyes_cfg, True, False, self.stall.change)

    def _save_clip(self, rec):
        np.savez_compressed(rec["path"], t=np.array(rec["t"]), frames=np.array(rec["frames"]),
                            motors=np.array(rec["motors"]), change=np.array(rec["change"]),
                            speed=rec["speed"])
        if self.on_status:
            self.on_status("TEST DRIVE saved %s" % rec["path"])

    def emergency_stop(self):
        """Unhook camera observer and stop motors immediately."""
        self.enabled = False
        self._test = None
        self._observing = False
        try:
            self.camera.unobserve_all()
        finally:
            self._stop_motors()

    def shutdown(self):
        """Full teardown: observer off, watchdog off, motors stopped, camera released."""
        try:
            self.emergency_stop()
        finally:
            self._alive = False
            try:
                self.camera.stop()
            except Exception:
                pass

    # -- internals ---------------------------------------------------------
    def _stop_motors(self):
        with self._motor_lock:
            try:
                self.robot.stop()
            except Exception:
                traceback.print_exc()
            self._last_motors = (0.0, 0.0)

    def _apply(self, left, right):
        key = (round(left, 2), round(right, 2))
        with self._motor_lock:
            if key == self._last_motors or not self.enabled:
                return
            self._last_motors = key
            if key == (0.0, 0.0):
                self.robot.stop()
            else:
                self.robot.set_motors(left, right)

    def _watchdog(self):
        while self._alive:
            time.sleep(0.1)
            if (self.enabled and self._last_motors != (0.0, 0.0)
                    and self.clock() - self._last_frame_t > self.eyes_cfg.frame_timeout):
                self._stop_motors()
                if self.on_status:
                    self.on_status("WATCHDOG - no camera frames, motors stopped")

    def process(self, frame):
        """Analyse a frame, drive motors if enabled, return HUD frame."""
        now = self.clock()
        if self.camera_fix is not None:
            frame = self.camera_fix.apply(frame)
        if self._test is not None:
            self._last_frame_t = now
            return self._test_step(frame, now)
        sight = perceive(frame, self.eyes_cfg)
        if self.obstacle_mode == "network":
            sight = self._apply_network(frame, sight)

        obstacle, dodge, ahead = self._read_obstacle(sight)

        # This frame was taken while the last commanded motor speeds ran.
        left, right = self._last_motors or (0.0, 0.0)
        if not self.enabled:
            left = right = 0.0
        self.stuck = self.stall.update(frame, left, right, now)

        # A stall starts the brain's UNSTUCKING manoeuvre (back up, turn, test forward).
        action = self.brain.step(sight.spot, obstacle, now, stuck=self.stuck,
                                 dodge=dodge, ahead=ahead)
        if self.enabled:
            self._apply(action.left, action.right)
        elif self._last_motors != (0.0, 0.0):
            self._stop_motors()
        self._last_frame_t = now

        self.last_sight, self.last_action = sight, action
        if self.on_status:
            self.on_status(action.status if self.enabled else "OFF - " + action.status)
        hud = draw_hud(frame, sight, action, self.eyes_cfg, self.enabled,
                       self.stuck, self.stall.change, obstacle, dodge != 0)
        if self.obstacle_mode == "network" and self.net_p is not None:
            cv2.putText(hud, "NET %.2f" % self.net_p, (5, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 255) if self.net_p >= self.eyes_cfg.net_threshold else (0, 255, 0), 1)
        return hud

    def _apply_network(self, frame, sight):
        """Let the network decide "blocked completely". The rules' left/right shares are kept only when it says
        blocked, so AVOID still turns towards the emptier side. If the network fails, fall back to the rules."""
        try:
            self.net_p = float(self.net.predict(frame))
        except Exception:
            traceback.print_exc()
            self.obstacle_mode, self.net_p = "rules", None
            if self.on_status:
                self.on_status("NETWORK ERROR - back to line rules")
            return sight
        if self.net_p >= self.eyes_cfg.net_threshold:
            sight.blocked = 1.0
        else:
            sight.blocked, sight.sides = 0.0, (0.0, 0.0, 0.0)
        return sight

    def _read_obstacle(self, sight):
        """Debounced (blocked completely, side to turn to, middle blocked)."""
        cfg = self.eyes_cfg
        full = sight.blocked >= cfg.obstacle_full
        left, middle, right = sight.sides
        part = full or max(sight.sides) >= cfg.obstacle_part
        confirm = cfg.net_confirm_frames if self.obstacle_mode == "network" else cfg.obstacle_confirm_frames
        self._obstacle_hits = self._obstacle_hits + 1 if full else 0
        self._part_hits = self._part_hits + 1 if part else 0
        dodge = 0
        if self._part_hits >= confirm:
            if abs(left - right) > 0.1:
                dodge = 1 if left > right else -1      # turn away from the fuller side
            else:
                dodge = self.brain.rng.choice((-1, 1))
        return (self._obstacle_hits >= confirm, dodge,
                middle >= cfg.obstacle_part)

    def on_frame(self, change):
        """Camera observer callback. Never lets an error leave motors running."""
        if not self._frame_lock.acquire(blocking=False):
            return  # drop frame if previous one is still processing
        try:
            hud = self.process(change["new"])
            if self.image_widget is not None:
                self.image_widget.value = bgr8_to_jpeg(hud)
        except Exception:
            traceback.print_exc()
            self.emergency_stop()
        finally:
            self._frame_lock.release()


# --------------------------------------------------------------------------
# Laptop test: python catbot.py
# --------------------------------------------------------------------------
def _demo():  # pragma: no cover
    print("Simulation mode: %s" % bt.SIMULATION)
    cam, robot = Camera.instance(width=224, height=224), Robot.instance()
    bot = CatBot(cam, robot)
    bot.enable()
    try:
        while True:
            frame = cam.value
            if frame is not None and frame.any():
                hud = bot.process(frame)
                cv2.imshow("Cat bot (q to quit)", cv2.resize(hud, (448, 448)))
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        bot.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _demo()
