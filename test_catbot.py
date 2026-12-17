"""Laptop tests for the cat bot: python -m unittest -v test_catbot"""
import random
import time
import unittest

import cv2
import numpy as np

from cat_brain import (CatBrain, CatConfig, Spot, IDLE, ALERT, STALK, WIGGLE, POUNCE,
                       RECOVER, SEARCH, BORED, NAP, WANDER, AVOID, SETTLE, ZOOMIES,
                       UNSTUCKING, RAMPAGE)
import os

from camera_fix import CameraFix
from catbot import (CatBot, EyesConfig, StallDetector, laser_eyes, flashlight_eyes, set_light_mode,
                    perceive)

DT = 0.05  # 20 fps


class Sim(object):
    """Drives a CatBrain with a fake clock."""

    def __init__(self, seed=1, **cfg):
        self.t = 0.0
        self.brain = CatBrain(CatConfig(**cfg), random.Random(seed), now=0.0)
        self.trace = []

    def run(self, seconds, spot=None, obstacle=False, until=None):
        spot = spot or Spot()
        for _ in range(int(round(seconds / DT))):
            s = spot(self.t) if callable(spot) else spot
            a = self.brain.step(s, obstacle, self.t)
            self.trace.append(a)
            self.t += DT
            if until is not None and a.state == until:
                return a
        return self.trace[-1]

    def states(self):
        return [a.state for a in self.trace]


def moving(x0=0.0, near=0.3, amp=0.3, freq=0.5):
    """Spot sliding left-right: keeps the cat interested."""
    return lambda t: Spot(found=True, x=x0 + amp * np.sin(2 * np.pi * freq * t), near=near)


class BrainTest(unittest.TestCase):
    def test_sitting_cat_stays_put(self):
        sim = Sim(w_wander=0, w_nap=0, w_zoomies=0)
        sim.run(20)
        self.assertTrue(all(s == IDLE for s in sim.states()))
        self.assertTrue(all(a.left + a.right <= 1e-9 for a in sim.trace))

    def test_noticing_freezes_then_stalks_slowly(self):
        sim = Sim()
        sim.run(3, moving(amp=0.1), until=STALK)
        st = sim.states()
        self.assertIn(ALERT, st)
        self.assertLess(st.index(ALERT), st.index(STALK))
        a = sim.run(0.5, moving(amp=0.1))
        self.assertEqual(a.state, STALK)
        fwd = [(x.left + x.right) / 2 for x in sim.trace[-10:]]
        self.assertLessEqual(max(fwd), sim.brain.cfg.stalk_speed + 1e-9)

    def test_steers_towards_spot(self):
        sim = Sim(stalk_pause_rate=0.0)
        sim.run(3, Spot(found=True, x=0.2, near=0.3), until=STALK)
        a = sim.run(0.2, Spot(found=True, x=0.2, near=0.3))
        self.assertGreater(a.left, a.right)  # spot right -> left wheel faster

    def test_close_spot_wiggle_pounce_recover(self):
        sim = Sim()
        sim.run(5, moving(near=0.7, amp=0.05), until=RECOVER)
        st = sim.states()
        for s in (ALERT, WIGGLE, POUNCE, RECOVER):
            self.assertIn(s, st)
        self.assertLess(st.index(WIGGLE), st.index(POUNCE))
        pounce = [a for a in sim.trace if a.state == POUNCE and a.left + a.right > 0]
        self.assertTrue(pounce)
        self.assertGreater(max((a.left + a.right) / 2 for a in pounce), 0.3)
        self.assertLess(sim.brain.energy, 1.0)

    def test_static_spot_gets_boring(self):
        sim = Sim(stalk_pause_rate=0.0, pounce_near=2.0)  # never pounce
        sim.run(30, Spot(found=True, x=0.0, near=0.3), until=BORED)
        self.assertEqual(sim.brain.state, BORED)
        a = sim.run(1.0, Spot(found=True, x=0.0, near=0.3))
        self.assertEqual(a.state, BORED)  # ignores the spot
        self.assertLessEqual(a.left + a.right, 1e-9)

    def test_lost_spot_search_then_idle(self):
        sim = Sim()
        sim.run(3, moving(x0=0.5, amp=0.0), until=ALERT)
        sim.run(1.0)  # spot gone
        self.assertEqual(sim.brain.state, SEARCH)
        a = sim.trace[-1]
        self.assertGreater(a.left, 0)  # turns right, towards where it was
        sim.run(4.0)
        self.assertEqual(sim.brain.state, IDLE)

    def test_tired_cat_naps_and_wakes(self):
        sim = Sim()
        sim.brain.energy = 0.1
        sim.run(0.2)
        self.assertEqual(sim.brain.state, NAP)
        a = sim.run(3, moving())
        self.assertEqual(a.state, NAP)  # too tired to care about the spot
        sim.run(20, until=IDLE)
        self.assertEqual(sim.brain.state, IDLE)
        self.assertGreaterEqual(sim.brain.energy, 0.6)

    def test_obstacle_blocks_forward_in_every_state(self):
        for seed in range(20):
            rng = random.Random(seed)
            sim = Sim(seed=seed)
            for _ in range(400):
                spot = Spot(found=rng.random() < 0.8, x=rng.uniform(-1, 1),
                            near=rng.uniform(0, 1), blinded=rng.random() < 0.05)
                obstacle = rng.random() < 0.3
                a = sim.brain.step(spot, obstacle, sim.t)
                sim.t += DT
                self.assertLessEqual(abs(a.left), 0.5 + 1e-9)
                self.assertLessEqual(abs(a.right), 0.5 + 1e-9)
                if obstacle or spot.blinded:
                    self.assertLessEqual(a.left + a.right, 1e-9, a)

    def test_spot_at_wheels_blocks_forward_except_pounce(self):
        sim = Sim()
        sim.run(10, moving(near=0.95, amp=0.05))
        for a in sim.trace:
            if a.state != POUNCE:
                self.assertLessEqual(a.left + a.right, 1e-9, a)


class IdleLifeTest(unittest.TestCase):
    def test_wanders_slowly_on_a_curvy_path(self):
        sim = Sim(w_sit=0, w_nap=0, w_zoomies=0, wander_pause_rate=0)
        sim.run(30)
        wander = [a for a in sim.trace if a.state == WANDER and a.status.endswith("wandering")]
        self.assertGreater(len(wander), 100)
        fwd = [(a.left + a.right) / 2 for a in wander]
        self.assertTrue(all(0 < f <= sim.brain.cfg.wander_speed + 1e-9 for f in fwd))
        diffs = [a.left - a.right for a in wander]
        self.assertTrue(min(diffs) < -0.01 and max(diffs) > 0.01)  # curves both ways

    def test_wander_turns_away_from_obstacle(self):
        sim = Sim(w_sit=0, w_nap=0, w_zoomies=0)
        sim.run(15, until=WANDER)
        a = sim.run(1.0, obstacle=True)
        self.assertEqual(a.state, AVOID)
        self.assertAlmostEqual(a.left, -a.right)  # turning on the spot
        a = sim.run(2.0)
        self.assertEqual(a.state, WANDER)

    def test_obstacles_do_not_make_walks_endless(self):
        sim = Sim(w_sit=0, w_nap=0, w_zoomies=0)
        sim.run(15, until=WANDER)
        rng = random.Random(0)
        for _ in range(int(60 / DT)):
            sim.trace.append(sim.brain.step(Spot(), rng.random() < 0.05, sim.t))
            sim.t += DT
        self.assertIn(IDLE, sim.states()[-int(60 / DT):])  # the walk ended at some point

    def test_finds_a_place_turns_in_circles_and_naps(self):
        sim = Sim(w_sit=0, w_wander=0, w_zoomies=0)
        sim.run(40, until=NAP)
        st = sim.states()
        self.assertIn(WANDER, st)
        self.assertLess(st.index(WANDER), st.index(SETTLE))
        self.assertLess(st.index(SETTLE), st.index(NAP))
        settle = [a for a in sim.trace if a.state == SETTLE and a.left != 0]
        self.assertTrue(settle and all(abs(a.left + a.right) < 1e-9 for a in settle))

    def test_rested_napper_wakes_for_a_waved_dot(self):
        sim = Sim(w_sit=0, w_wander=0, w_zoomies=0)
        sim.run(40, until=NAP)
        a = sim.run(0.5, moving())
        self.assertEqual(a.state, NAP)  # a short glimpse is not enough
        a = sim.run(3, moving(), until=ALERT)
        self.assertEqual(a.state, ALERT)

    def test_zoomies_are_short_and_fast(self):
        sim = Sim(w_sit=0, w_wander=0, w_nap=0)
        sim.run(15, until=ZOOMIES)
        start = len(sim.trace) - 1
        sim.run(10)
        run = sim.states()[start:]
        length = (run.index(IDLE) if IDLE in run else len(run)) * DT
        self.assertLessEqual(length, sim.brain.cfg.zoomies_time[1] + DT)
        z = [a for a in sim.trace if a.state == ZOOMIES and a.left + a.right > 0]
        self.assertGreater(max((a.left + a.right) / 2 for a in z), 0.2)

    def test_no_zoomies_when_tired(self):
        sim = Sim(w_sit=0, w_wander=0, w_nap=0, rest_regen=0)
        sim.brain.energy = 0.5
        sim.run(60)
        self.assertNotIn(ZOOMIES, sim.states())

    def test_spot_interrupts_idle_activities(self):
        for weights in (dict(w_sit=0, w_nap=0, w_zoomies=0), dict(w_sit=0, w_wander=0, w_nap=0)):
            sim = Sim(**weights)
            sim.run(15, until=WANDER if weights.get("w_wander", 1) else ZOOMIES)
            a = sim.run(1.0, moving(), until=ALERT)
            self.assertEqual(a.state, ALERT)


def floor_frame(spot_xy=None, radius=12, glare=True):
    """Imitates the camera test: grey floor, glare in the top-left corner."""
    f = np.full((224, 224, 3), 125, np.uint8)
    if glare:
        cv2.rectangle(f, (0, 0), (14, 10), (255, 255, 255), -1)
    if spot_xy is not None:
        cv2.circle(f, spot_xy, radius, (255, 255, 255), -1)
    return f


class UnstuckTest(unittest.TestCase):
    """Stall check fired -> back up, turn right, test forward -> IDLE."""

    def setUp(self):
        self.t = 0.0
        self.brain = CatBrain(CatConfig(w_wander=1.0, w_nap=0.0, w_zoomies=0.0, w_sit=0.0),
                              random.Random(2), now=0.0)

    def run_for(self, seconds, stuck_at=(), obstacle=False):
        """Steps the brain; stuck is a short pulse at the given times (like StallDetector)."""
        out = []
        for _ in range(int(round(seconds / DT))):
            stuck = any(t0 <= self.t < t0 + 0.3 for t0 in stuck_at)
            out.append((self.t, self.brain.step(Spot(), obstacle, self.t, stuck=stuck)))
            self.t += DT
        return out

    @staticmethod
    def phase(a):
        if a.left < 0 and a.right < 0:
            return "back"
        if a.left > 0 > a.right:
            return "right"
        if a.right > 0 > a.left:
            return "left"
        if a.left > 0 and a.right > 0:
            return "forward"
        return "stop"

    def phases(self, trace):
        seq = []
        for _, a in trace:
            p = (a.state, self.phase(a))
            if not seq or seq[-1] != p:
                seq.append(p)
        return seq

    def test_back_up_turn_right_test_forward_then_idle(self):
        trace = self.run_for(6.0, stuck_at=(1.0,))
        seq = self.phases([x for x in trace if x[0] >= 1.0])
        self.assertEqual(seq[:4], [(UNSTUCKING, "back"), (UNSTUCKING, "right"),
                                   (UNSTUCKING, "forward"), (IDLE, "stop")])
        free = [a for _, a in trace if a.status.endswith("free!")]
        self.assertTrue(free)

    def test_status_says_unstucking(self):
        _, a = self.run_for(1.2, stuck_at=(1.0,))[-1]
        self.assertEqual(a.state, "UNSTUCKING")
        self.assertIn("backing up", a.status)

    def test_stuck_again_while_testing_forward_repeats_with_longer_turn(self):
        c = self.brain.cfg
        forward_starts = 1.0 + c.unstuck_back_time + c.unstuck_turn_time
        trace = self.run_for(9.0, stuck_at=(1.0, forward_starts + 0.5))
        turns = [t for t, a in trace if a.state == UNSTUCKING and self.phase(a) == "right"]
        first = [t for t in turns if t < forward_starts]
        second = [t for t in turns if t > forward_starts]
        self.assertTrue(first and second)
        self.assertGreater(len(second), len(first))       # turned further the second time
        self.assertEqual(trace[-1][1].state, IDLE)

    def test_obstacle_while_testing_forward_turns_further(self):
        self.run_for(1.0 + 0.8 + 0.8 + 0.1, stuck_at=(1.0,))  # into the forward test
        trace = self.run_for(0.5, obstacle=True)
        self.assertTrue(all(a.left + a.right <= 1e-9 for _, a in trace))
        self.assertTrue(any(self.phase(a) == "right" for _, a in trace))

    def test_overrides_a_chase(self):
        sim = Sim()
        sim.run(3.0, spot=moving(near=0.3))
        self.assertIn(sim.trace[-1].state, (ALERT, STALK, WIGGLE, POUNCE, RECOVER))
        a = sim.brain.step(Spot(found=True, x=0.0, near=0.3), False, sim.t, stuck=True)
        self.assertEqual(a.state, UNSTUCKING)
        self.assertLess(a.left + a.right, 0)

    def test_turn_left_when_configured(self):
        self.brain.cfg.unstuck_turn_dir = -1
        trace = self.run_for(3.0, stuck_at=(1.0,))
        self.assertIn((UNSTUCKING, "left"), self.phases(trace))
        self.assertNotIn((UNSTUCKING, "right"), self.phases(trace))

    def test_never_drives_forward_while_the_stuck_pulse_is_on(self):
        for _, a in self.run_for(4.0, stuck_at=(1.0, 2.0, 3.0)):
            if a.blocked == "stuck":
                self.assertLessEqual(a.left + a.right, 1e-9)


class EyesTest(unittest.TestCase):
    def test_glare_above_horizon_ignored(self):
        s = perceive(floor_frame(), EyesConfig())
        self.assertFalse(s.spot.found)

    def test_spot_position_and_distance(self):
        cfg = EyesConfig()
        left = perceive(floor_frame((65, 114)), cfg).spot
        centre = perceive(floor_frame((112, 147)), cfg).spot
        close = perceive(floor_frame((103, 208)), cfg).spot
        for s in (left, centre, close):
            self.assertTrue(s.found)
        self.assertLess(left.x, -0.3)
        self.assertAlmostEqual(centre.x, 0.0, delta=0.05)
        self.assertLess(left.near, centre.near)
        self.assertLess(centre.near, close.near)
        self.assertGreater(close.near, 0.85)

    def test_tiny_blob_is_noise(self):
        s = perceive(floor_frame((112, 150), radius=1, glare=False), EyesConfig())
        self.assertFalse(s.spot.found)

    def test_blinded(self):
        f = np.full((224, 224, 3), 240, np.uint8)
        self.assertTrue(perceive(f, EyesConfig()).spot.blinded)


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "laser_frames.npz")


def laser_frame(xy, glare=True):
    """Tiny saturated dot with a red rim, like the real laser on the JetBot camera."""
    f = floor_frame(glare=glare)
    cv2.circle(f, xy, 3, (40, 40, 200), -1)
    cv2.rectangle(f, (xy[0] - 1, xy[1] - 1), (xy[0] + 1, xy[1] + 1), (255, 252, 255), -1)
    return f


class LaserEyesTest(unittest.TestCase):
    def test_real_camera_frames(self):
        data = np.load(FIXTURES)
        cfg = laser_eyes()
        for f in data["dots"]:
            self.assertTrue(perceive(f, cfg).spot.found)
        self.assertFalse(perceive(data["empty"], cfg).spot.found)

    def test_flashlight_eyes_miss_the_laser(self):
        # documents why laser mode exists
        data = np.load(FIXTURES)
        self.assertFalse(any(perceive(f, EyesConfig()).spot.found for f in data["dots"]))

    def test_synthetic_dot_position(self):
        s = perceive(laser_frame((160, 150)), laser_eyes())
        self.assertTrue(s.spot.found)
        self.assertAlmostEqual(s.px[0], 160, delta=1)
        self.assertAlmostEqual(s.px[1], 150, delta=1)

    def test_white_glare_without_red_rim_ignored(self):
        f = floor_frame(glare=False)
        cv2.circle(f, (100, 150), 4, (255, 255, 255), -1)  # white reflection on the floor
        self.assertFalse(perceive(f, laser_eyes()).spot.found)

    def test_red_object_without_bright_core_ignored(self):
        f = floor_frame(glare=False)
        cv2.rectangle(f, (100, 120), (110, 200), (40, 40, 200), -1)  # red chair leg
        self.assertFalse(perceive(f, laser_eyes()).spot.found)

    def test_big_bright_red_blob_is_not_a_laser(self):
        f = floor_frame(glare=False)
        cv2.circle(f, (112, 150), 20, (40, 40, 220), -1)
        cv2.circle(f, (112, 150), 14, (255, 255, 255), -1)
        self.assertFalse(perceive(f, laser_eyes()).spot.found)


class LightModeTest(unittest.TestCase):
    """The Laser / Flashlight switch: each mode sees only its own light."""

    def test_flashlight_mode_follows_a_torch_pool(self):
        s = perceive(floor_frame((112, 150), radius=12, glare=False), flashlight_eyes())
        self.assertTrue(s.spot.found)
        self.assertAlmostEqual(s.px[0], 112, delta=2)

    def test_flashlight_mode_ignores_the_laser_dot(self):
        self.assertFalse(perceive(laser_frame((160, 150)), flashlight_eyes()).spot.found)

    def test_laser_mode_ignores_a_torch_pool(self):
        f = floor_frame((112, 150), radius=12, glare=False)
        self.assertFalse(perceive(f, laser_eyes()).spot.found)

    def test_flashlight_mode_ignores_a_big_sun_patch(self):
        f = floor_frame((112, 150), radius=60, glare=False)
        self.assertFalse(perceive(f, flashlight_eyes()).spot.found)

    def test_set_light_mode_switches_in_place_and_keeps_other_settings(self):
        cfg = laser_eyes(obstacle_full=0.7)
        same = set_light_mode(cfg, "flashlight")
        self.assertIs(same, cfg)
        self.assertEqual(cfg.red_min, 0.0)
        self.assertEqual(cfg.obstacle_full, 0.7)
        set_light_mode(cfg, "laser")
        self.assertGreater(cfg.red_min, 0)
        with self.assertRaises(ValueError):
            set_light_mode(cfg, "sun")


def textured_scene(shift=0, exposure=1.0):
    """Random-texture 'room'; shift slides the view like the bot turning,
    exposure scales brightness like the camera's auto exposure."""
    rng = np.random.RandomState(7)
    room = cv2.GaussianBlur(rng.randint(0, 255, (224, 448)).astype(np.uint8), (9, 9), 0)
    view = room[:, shift:shift + 224].astype(np.float32) * exposure
    return cv2.cvtColor(np.clip(view, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def zoomed(frame, z):
    """Centre crop blown up by z: what the camera sees after driving closer."""
    h, w = frame.shape[:2]
    ch, cw = int(h / z), int(w / z)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (w, h))


class StallTest(unittest.TestCase):
    def feed(self, frames, left=0.2, right=0.2, cfg=None):
        det = StallDetector(cfg or EyesConfig(stall_confirm_checks=2))   # quick setting: short synthetic clips
        out = []
        for i, f in enumerate(frames):
            out.append(det.update(f, left, right, i * DT))
        return out

    def test_same_view_while_driving_is_stuck(self):
        out = self.feed([textured_scene()] * 40)        # 2 s
        self.assertFalse(any(out[:20]))                  # needs time to confirm
        self.assertTrue(any(out))

    def test_driving_closer_is_not_stuck(self):
        frames = [zoomed(textured_scene(), 1.0 + 0.004 * i) for i in range(100)]  # ~5 %/0.6 s
        self.assertFalse(any(self.feed(frames)))

    def test_turning_side_to_side_while_pinned_is_still_stuck(self):
        # front pinned against a wall, the cat swings left/right: picture slides, never grows
        frames = [textured_scene(shift=int(10 + 10 * np.sin(i * 0.4))) for i in range(60)]
        self.assertTrue(any(self.feed(frames, 0.25, 0.1)))

    def test_standing_still_with_motors_off_is_not_stuck(self):
        self.assertFalse(any(self.feed([textured_scene()] * 60, 0.0, 0.0)))

    def test_creeping_below_min_drive_is_ignored(self):
        self.assertFalse(any(self.feed([textured_scene()] * 60, 0.05, 0.05)))

    def test_turning_on_the_spot_is_not_checked(self):
        self.assertFalse(any(self.feed([textured_scene()] * 60, -0.2, 0.2)))

    def test_reversing_is_not_checked(self):
        self.assertFalse(any(self.feed([textured_scene()] * 60, -0.2, -0.2)))

    def test_auto_exposure_change_does_not_hide_a_stall(self):
        frames = [textured_scene(exposure=1.0 + (i % 2) * 0.2) for i in range(40)]
        self.assertTrue(any(self.feed(frames)))

    def test_default_waits_several_seconds_before_declaring_stuck(self):
        det = StallDetector(EyesConfig())
        t, first = 0.0, None
        while t < 10.0 and first is None:
            if det.update(textured_scene(), 0.2, 0.2, t):
                first = t
            t += DT
        self.assertIsNotNone(first, "never detected the stall")
        self.assertGreater(first, 3.0)
        self.assertLess(first, 6.0)

    def test_stuck_is_held_then_released(self):
        det = StallDetector(EyesConfig(stall_confirm_checks=2))
        t = 0.0
        while not det.update(textured_scene(), 0.2, 0.2, t):
            t += DT
            self.assertLess(t, 5.0, "never detected the stall")
        # a short pulse (the brain latches UNSTUCKING itself), then it clears
        self.assertTrue(det.update(textured_scene(), 0.0, 0.0, t + 0.1))
        self.assertFalse(det.update(textured_scene(), 0.0, 0.0, t + 0.5))

    def test_snapshots_survive_the_comparison(self):
        # OpenCV 4.1 (JetBot) changes some inputs in place; the detector must not
        a = cv2.cvtColor(textured_scene(), cv2.COLOR_BGR2GRAY)
        a0 = a.copy()
        growth, _ = StallDetector.growth(a, a.copy())
        self.assertLess(abs(growth), 0.05)
        np.testing.assert_array_equal(a, a0)

    def test_plain_wall_filling_the_view_counts_as_stuck(self):
        wall = np.full((224, 224, 3), 140, np.uint8)        # nothing to track
        self.assertTrue(any(self.feed([wall] * 40)))

    def test_disabled(self):
        cfg = EyesConfig(stall_enabled=False)
        self.assertFalse(any(self.feed([textured_scene()] * 60, cfg=cfg)))


class RealStallClipsTest(unittest.TestCase):
    """Test drives recorded on the JetBot at speed 0.15 (camera colour fix on)."""
    CLIPS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "fixtures", "stall_clips.npz"))

    def run_clip(self, name):
        det = StallDetector(EyesConfig(stall_confirm_checks=2))     # the recorded clips are only ~2.6 s long
        frames, ts = self.CLIPS[name + "_frames"], self.CLIPS[name + "_t"]
        out, growth = [], []
        for f, t in zip(frames, ts):
            out.append(det.update(f, 0.15, 0.15, float(t)))
            if det.change is not None and (not growth or growth[-1] != det.change):
                growth.append(det.change)
        return out, growth

    def test_free_driving_is_not_stuck(self):
        for name in ("free_a", "free_b"):
            out, growth = self.run_clip(name)
            self.assertFalse(any(out), name)
            self.assertGreater(min(growth), 0.3, name)

    def test_nose_against_obstacle_is_stuck(self):
        # someone's feet move in this clip: the median must ignore them
        out, growth = self.run_clip("stuck_a")
        self.assertTrue(any(out))
        self.assertLess(max(growth), 0.3)


class CameraFixTest(unittest.TestCase):
    FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "laser_frames.npz")

    def shaded_grey(self):
        """Grey paper as the raw camera shows it: green middle, pink edges."""
        r2 = CameraFix()._r2((224, 224))
        f = np.empty((224, 224, 3), np.float64)
        f[..., 0] = 130 * (1 + 0.3 * r2)          # B up at the edges
        f[..., 1] = 130 * (1.15 - 0.4 * r2)       # G up in the middle
        f[..., 2] = 130 * (0.9 + 0.35 * r2)       # R up at the edges
        return np.clip(f, 0, 255).astype(np.uint8)

    def test_colour_calibration_makes_grey_paper_grey(self):
        raw = self.shaded_grey()
        fix = CameraFix(fisheye=False)
        fix.calibrate_colour([raw] * 3)
        out = fix.apply(raw).astype(int)
        spread = out.max(axis=2) - out.min(axis=2)          # 0 = perfectly neutral
        self.assertGreater((raw.astype(int).max(axis=2) - raw.min(axis=2)).max(), 20)
        self.assertLessEqual(spread.max(), 4)

    def test_default_fix_removes_tint_on_real_frame(self):
        empty = np.load(self.FIX)["empty"]
        def tint(f):
            centre = f[80:144, 80:144].reshape(-1, 3).mean(0)
            corner = f[50:90, 0:40].reshape(-1, 3).mean(0)
            return abs(centre[1] - centre[2]) + abs(corner[2] - corner[1])  # green middle + pink edge
        self.assertLess(tint(CameraFix(fisheye=False).apply(empty)), tint(empty) / 3)

    def test_laser_still_found_through_the_fix(self):
        d = np.load(self.FIX)
        fix = CameraFix()                                   # colour + fisheye
        for f in d["dots"]:
            self.assertTrue(perceive(fix.apply(f), laser_eyes()).spot.found)
        self.assertFalse(perceive(fix.apply(d["empty"]), laser_eyes()).spot.found)

    def test_shape_and_type_kept(self):
        out = CameraFix(focal_scale=1.2, balance=0.0).apply(floor_frame((112, 150)))
        self.assertEqual((out.shape, out.dtype), ((224, 224, 3), np.uint8))

    def test_fisheye_undo_straightens_an_arc(self):
        # a straight line seen through the fisheye model bows; undoing it flattens it
        fix = CameraFix(colour=False, balance=0.0)
        m1, _ = fix._maps((224, 224))
        # m1[y, x] = source pixel for output pixel; a straight output row samples a curved source row
        src_y = m1[40, :, 1].astype(float)
        self.assertGreater(src_y.max() - src_y.min(), 3)

    def test_save_load_roundtrip(self):
        import tempfile
        path = os.path.join(tempfile.mkdtemp(), "fix.npz")
        a = CameraFix(colour=False, focal_scale=1.3, balance=0.2)
        a.calibrate_colour([self.shaded_grey()])
        a.save(path)
        b = CameraFix.load(path)
        self.assertEqual((b.colour, b.fisheye, b.focal_scale, b.balance), (False, True, 1.3, 0.2))
        np.testing.assert_allclose(a.coeffs, b.coeffs)
        self.assertEqual(CameraFix.load(path + ".missing", fisheye=False).fisheye, False)

    def test_measured_model_with_the_datasheet_numbers_matches_the_guess(self):
        # same equidistant model, just handed over as K/D -> same picture as the built-in guess
        guess = CameraFix(colour=False, balance=0.3)
        h = w = 224
        f = 734.0
        K = [[f * 1640.0 / 1640.0, 0, (1640 - 1) / 2.0], [0, f, (1232 - 1) / 2.0], [0, 0, 1]]
        measured = CameraFix(colour=False, balance=0.3, K=K, D=[0, 0, 0, 0], calib_size=(1640, 1232))
        a, b = guess._maps((h, w))[0], measured._maps((h, w))[0]
        self.assertLess(np.abs(a.astype(int) - b.astype(int)).max(), 3)

    def test_measured_model_straightens_a_line_and_scales_to_other_sizes(self):
        from camera_fix import REFERENCE_CALIBRATION as R
        K, D = np.array(R["K"]), np.array(R["D"])
        # a straight line in the world, as the reference lens would draw it (bowed) at 640x480
        pts = np.array([[[x, 0.25, 1.0]] for x in np.linspace(-1.0, 1.0, 80)], np.float64)
        img, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)
        rows = img[:, 0, 1]
        self.assertGreater(rows.max() - rows.min(), 8)               # bowed before the fix
        fix = CameraFix(colour=False, balance=0.0)
        fix.use_calibration(K, D, R["size"])
        for size in ((480, 640), (224, 224)):
            m1, _ = fix._maps(size)
            self.assertEqual(m1.shape[:2], size)
        # undo at 640x480: the output rows of the straight line all sample the bowed line
        m1, _ = fix._maps((480, 640))
        sy = m1[..., 1].astype(float)
        self.assertGreater(sy.max() - sy.min(), 100)                 # real remap, not identity

    def test_calibration_survives_save_and_load_and_can_be_dropped(self):
        import tempfile
        from camera_fix import REFERENCE_CALIBRATION as R
        path = os.path.join(tempfile.mkdtemp(), "fix.npz")
        a = CameraFix()
        a.use_calibration(R["K"], R["D"], R["size"])
        a.save(path)
        b = CameraFix.load(path)
        np.testing.assert_allclose(b.K, a.K)
        np.testing.assert_allclose(b.D, a.D)
        self.assertEqual(b.calib_size, (640, 480))
        b.use_calibration(None, None, None)
        self.assertIsNone(b.K)
        # old files without a calibration still load
        old = os.path.join(tempfile.mkdtemp(), "old.npz")
        CameraFix().save(old)
        self.assertIsNone(CameraFix.load(old).K)

    def test_controller_applies_fix(self):
        seen = []
        class Spy(CameraFix):
            def apply(self, frame):
                seen.append(frame.shape)
                return frame
        bot = CatBot(FakeCamera(), FakeRobot(), camera_fix=Spy())
        bot.process(floor_frame())
        self.assertEqual(seen, [(224, 224, 3)])


class FakeRobot(object):
    def __init__(self):
        self.calls = []

    def set_motors(self, l, r):
        self.calls.append((l, r))

    def stop(self):
        self.calls.append((0.0, 0.0))


class FakeCamera(object):
    value = np.full((224, 224, 3), 90, np.uint8)

    def observe(self, cb, names="value"):
        pass

    def unobserve_all(self, names="value"):
        pass

    def stop(self):
        pass


class ObstacleTest(unittest.TestCase):
    """Real frames from the JetBot; plain light floor."""

    def blocked(self, grey):
        cfg = EyesConfig()
        s = perceive(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), cfg)
        return s.blocked, s.blocked >= cfg.obstacle_full

    def test_open_floor_is_free(self):
        for name in ("free_a", "free_b"):
            for f in RealStallClipsTest.CLIPS[name + "_frames"]:
                self.assertFalse(self.blocked(f)[1], name)

    def test_obstacle_close_ahead_is_seen(self):
        for f in RealStallClipsTest.CLIPS["stuck_a_frames"]:
            self.assertTrue(self.blocked(f)[1])

    WALLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "wall_frames.npz")

    def test_wall_base_in_floor_colour_is_seen(self):
        for f in np.load(self.WALLS)["base_panel"]:
            self.assertTrue(self.blocked(f)[1])

    def test_faint_wall_seen_at_an_angle(self):
        t = [0.0]
        bot = CatBot(FakeCamera(), FakeRobot(), rng=random.Random(3), clock=lambda: t[0])
        for f in np.load(self.WALLS)["angled"]:
            for img, away in ((f, 1), (f[:, ::-1], -1)):    # wall on the left, then right
                sight = perceive(cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2BGR), bot.eyes_cfg)
                bot._read_obstacle(sight)
                obstacle, dodge, ahead = bot._read_obstacle(sight)
                self.assertEqual(dodge, away, sight.sides)

    def test_soft_shadow_on_the_floor_is_not_an_obstacle(self):
        for f in np.load(self.WALLS)["shadow"]:
            self.assertFalse(self.blocked(f)[1])

    def shadowed_floor(self, softness):
        f = np.full((224, 224), 190, np.float32)
        f[185:] = 120
        if softness:
            f = cv2.GaussianBlur(f, (0, 0), softness)
        return f.astype(np.uint8)

    def test_gradual_fade_is_not_an_obstacle(self):
        self.assertFalse(self.blocked(self.shadowed_floor(softness=9))[1])

    def test_known_limit_crisp_shadow_looks_like_an_obstacle(self):
        # one camera cannot tell a sharp shadow from something lying there
        self.assertTrue(self.blocked(self.shadowed_floor(softness=0))[1])

    def test_plain_dark_wall_is_seen_by_its_lower_edge(self):
        f = np.full((224, 224), 200, np.uint8)
        f[:180] = 60                            # no texture at all, only the base line
        self.assertTrue(self.blocked(f)[1])

    def test_distant_wall_is_not_an_obstacle_yet(self):
        f = np.full((224, 224), 200, np.uint8)
        f[:100] = 60
        self.assertFalse(self.blocked(f)[1])

    def test_bottom_edge_of_the_picture_is_ignored(self):
        f = np.full((224, 224), 200, np.uint8)
        f[212:] = 60                            # something right at the bottom edge
        self.assertFalse(self.blocked(f)[1])

    def test_laser_dot_close_ahead_is_not_an_obstacle(self):
        s = perceive(laser_frame((112, 200)), laser_eyes())
        self.assertTrue(s.spot.found)
        self.assertLess(max(s.sides), EyesConfig().obstacle_part)

    def test_idle_walk_turns_away_from_wall(self):
        t = [0.0]
        bot = CatBot(FakeCamera(), FakeRobot(), rng=random.Random(3), clock=lambda: t[0])
        bot.cat_cfg.w_wander, bot.cat_cfg.w_nap, bot.cat_cfg.w_zoomies = 1.0, 0.0, 0.0
        bot.enable()
        wall = np.full((224, 224, 3), 150, np.uint8)
        wall[:180] = 60
        states = set()
        for i in range(400):
            bot.process(wall)
            t[0] += DT
            states.add(bot.last_action.state)
            if i > 2:
                self.assertLessEqual(bot.last_action.left + bot.last_action.right, 1e-9)
        self.assertIn("AVOID", states)


class AvoidanceTest(unittest.TestCase):
    def wandering(self, **cfg):
        sim = Sim(w_sit=0, w_nap=0, w_zoomies=0, wander_pause_rate=0, **cfg)
        sim.run(15, until=WANDER)
        sim.run(0.3)
        return sim

    def step(self, sim, spot=None, **kw):
        a = sim.brain.step(spot or Spot(), kw.pop("obstacle", False), sim.t, **kw)
        sim.t += DT
        return a

    def test_full_block_interrupts_whatever_the_cat_is_doing(self):
        for state in (IDLE, ALERT, STALK, WIGGLE, POUNCE, SEARCH, BORED, WANDER, ZOOMIES):
            sim = Sim()
            sim.brain._last_spot = Spot(found=True, near=0.5)
            sim.brain._enter(state, 0.0, (5, 5))
            a = self.step(sim, obstacle=True, dodge=-1)
            self.assertEqual(a.state, AVOID, state)
            self.assertLess(a.left, 0, state)           # turns towards the free side
            self.assertAlmostEqual(a.left, -a.right)

    def test_keeps_turning_until_the_view_is_completely_clear(self):
        sim = self.wandering()
        self.step(sim, obstacle=True, dodge=1)
        for _ in range(60):                             # still partly in view: keep going
            self.assertEqual(self.step(sim, dodge=1).state, AVOID)
        a = sim.run(1.0)
        self.assertEqual(a.state, WANDER)

    def test_dot_is_ignored_until_there_is_a_way_out(self):
        sim = self.wandering()
        for _ in range(60):
            a = self.step(sim, moving()(sim.t), obstacle=True)
        self.assertEqual(a.state, AVOID)

    def test_no_way_out_rampage_then_try_again(self):
        sim = self.wandering(rampage_chance=1.0)
        trace = [self.step(sim, obstacle=True) for _ in range(int(14 / DT))]
        states = [a.state for a in trace]
        self.assertIn(RAMPAGE, states)
        self.assertIn(AVOID, states[states.index(RAMPAGE):])
        ram = [a for a in trace if a.state == RAMPAGE and a.left != 0]
        self.assertTrue(all(abs(a.left + a.right) < 1e-9 for a in ram))    # on the spot
        self.assertTrue(min(a.left for a in ram) < 0 < max(a.left for a in ram))

    def test_no_way_out_nap_and_stay_asleep(self):
        sim = self.wandering(rampage_chance=0.0)
        trace = [self.step(sim, obstacle=True) for _ in range(int(12 / DT))]
        self.assertEqual(trace[-1].state, NAP)
        self.assertEqual((trace[-1].left, trace[-1].right), (0.0, 0.0))

    def test_obstacle_on_one_side_curves_away(self):
        sim = self.wandering()
        a = self.step(sim, dodge=1)                     # obstacle on the left
        self.assertEqual(a.state, WANDER)
        self.assertGreater(a.left + a.right, 0)         # still moving
        self.assertGreater(a.left, a.right)             # curving right
        self.assertEqual(a.blocked, "dodging right")
        b = self.step(sim, dodge=-1)                    # flicker: keeps its side
        self.assertEqual(b.blocked, "dodging right")

    def test_obstacle_straight_ahead_turns_on_the_spot(self):
        sim = self.wandering()
        a = self.step(sim, dodge=-1, ahead=True)
        self.assertLess(a.left, 0)
        self.assertAlmostEqual(a.left, -a.right)

    def test_sitting_cat_does_not_move_for_a_side_obstacle(self):
        sim = Sim(w_wander=0, w_nap=0, w_zoomies=0)
        sim.brain._next_glance = 1e9
        a = self.step(sim, dodge=1)
        self.assertEqual((a.left, a.right, a.state), (0.0, 0.0, IDLE))

    def test_camera_obstacle_on_one_side_steers_to_the_other(self):
        t = [0.0]
        for cols, side in ((slice(0, 90), 1), (slice(134, 224), -1)):
            bot = CatBot(FakeCamera(), FakeRobot(), rng=random.Random(3), clock=lambda: t[0])
            f = np.full((224, 224, 3), 150, np.uint8)
            f[:180, cols] = 60
            for _ in range(3):
                obstacle, dodge, ahead = bot._read_obstacle(perceive(f, bot.eyes_cfg))
            self.assertEqual((obstacle, dodge, ahead), (False, side, False))


class ControllerTest(unittest.TestCase):
    def make(self):
        self.t = 0.0
        robot = FakeRobot()
        bot = CatBot(FakeCamera(), robot, rng=random.Random(3), clock=lambda: self.t)
        return bot, robot

    def test_motors_untouched_while_disabled(self):
        bot, robot = self.make()
        for i in range(60):
            bot.process(floor_frame((112, 150)))
            self.t += DT
        self.assertTrue(all(c == (0.0, 0.0) for c in robot.calls))

    def test_enabled_cat_moves_and_estop_stops(self):
        bot, robot = self.make()
        bot.enable()
        for i in range(80):
            x = int(112 + 30 * np.sin(i * 0.15))
            bot.process(floor_frame((x, 120)))
            self.t += DT
        self.assertTrue(any(l + r > 0 for l, r in robot.calls))
        bot.emergency_stop()
        self.assertEqual(robot.calls[-1], (0.0, 0.0))
        self.assertFalse(bot.enabled)

    def test_frozen_view_while_driving_stops_forward_motion(self):
        bot, robot = self.make()
        bot.cat_cfg.w_wander, bot.cat_cfg.w_nap, bot.cat_cfg.w_zoomies = 1.0, 0.0, 0.0
        bot.eyes_cfg.obstacle_full = bot.eyes_cfg.obstacle_part = 2.0   # texture is not an obstacle here
        bot.eyes_cfg.stall_confirm_checks = 2   # short test run
        bot.enable()
        frame = textured_scene()            # camera sees the same thing forever
        drove = detected = backed_up = False
        for i in range(600):
            bot.process(frame)
            self.t += DT
            a = bot.last_action
            drove = drove or (not bot.stuck and a.left + a.right > 0)
            if bot.stuck:
                detected = True
                self.assertLessEqual(a.left + a.right, 1e-9, "drove forward while stuck")
            if a.state == UNSTUCKING and a.left < 0 and a.right < 0:
                backed_up = True
        self.assertTrue(drove, "cat never walked")
        self.assertTrue(detected, "never detected the stall")
        self.assertTrue(backed_up, "never backed up out of the stall")

    def test_test_drive_records_then_stops(self):
        import tempfile
        bot, robot = self.make()
        path = os.path.join(tempfile.mkdtemp(), "clip.npz")
        bot.test_drive(path, speed=0.15, seconds=1.0)
        for i in range(30):
            bot.process(textured_scene(shift=i))
            self.t += DT
        self.assertIn((0.15, 0.15), robot.calls)
        self.assertEqual(robot.calls[-1], (0.0, 0.0))
        self.assertFalse(bot.enabled)
        for _ in range(50):                 # saved on a background thread
            if os.path.exists(path):
                break
            time.sleep(0.05)
        time.sleep(0.2)
        clip = np.load(path)
        self.assertEqual(clip["frames"].shape[1:], (224, 224))
        self.assertEqual(len(clip["frames"]), len(clip["motors"]))

    def test_estop_aborts_test_drive(self):
        bot, robot = self.make()
        bot.test_drive("/nonexistent/clip.npz", seconds=5.0)
        bot.process(textured_scene())
        bot.emergency_stop()
        bot.process(textured_scene())
        self.assertEqual(robot.calls[-1], (0.0, 0.0))
        self.assertFalse(bot.enabled)

    def test_no_stall_check_while_disabled(self):
        bot, robot = self.make()
        for i in range(100):
            bot.process(textured_scene())
            self.t += DT
        self.assertFalse(bot.stuck)


class FakeNet(object):
    """Stands in for the learned network: answers a fixed chance of 'obstacle' (or raises)."""
    def __init__(self, p=0.0, fail=False):
        self.p, self.fail, self.calls = p, fail, 0

    def predict(self, frame):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return self.p


class NetworkModeTest(unittest.TestCase):
    def make(self, net):
        self.t = 0.0
        bot = CatBot(FakeCamera(), FakeRobot(), rng=random.Random(3), clock=lambda: self.t)
        bot.net = net
        return bot

    def run_frames(self, bot, n=6):
        for _ in range(n):
            bot.process(floor_frame((112, 150)))
            self.t += DT

    def test_default_is_rules_and_network_is_unused(self):
        net = FakeNet(1.0)
        bot = self.make(net)
        self.run_frames(bot)
        self.assertEqual(bot.obstacle_mode, "rules")
        self.assertEqual(net.calls, 0)

    def test_network_needs_a_model_and_a_known_mode(self):
        bot = self.make(None)
        with self.assertRaises(ValueError):
            bot.set_obstacle_mode("network")
        with self.assertRaises(ValueError):
            bot.set_obstacle_mode("magic")

    def test_network_says_blocked_stops_the_cat(self):
        bot = self.make(FakeNet(0.95))
        bot.set_obstacle_mode("network")
        bot.enable()
        self.run_frames(bot, 10)
        self.assertGreater(bot.last_sight.blocked, 0.99)
        self.assertEqual(bot.brain.state, AVOID)

    def test_network_says_free_overrules_the_rules(self):
        """A plain floor with a line across it: the rules would see a wall, the network says free."""
        bot = self.make(FakeNet(0.05))
        bot.set_obstacle_mode("network")
        frame = floor_frame((112, 150))
        frame[150:154, :] = 20                      # dark stripe across the path
        bot.enable()
        for _ in range(10):
            bot.process(frame)
            self.t += DT
        self.assertEqual(bot.last_sight.blocked, 0.0)
        self.assertNotEqual(bot.brain.state, AVOID)

    def test_a_short_blink_of_the_network_is_ignored(self):
        net = FakeNet(0.05)
        bot = self.make(net)
        bot.set_obstacle_mode("network")
        bot.enable()
        self.run_frames(bot, 10)
        net.p = 0.95                            # a shadow: the network says obstacle for 3 frames only
        self.run_frames(bot, 3)
        net.p = 0.05
        self.run_frames(bot, 10)
        self.assertNotEqual(bot.brain.state, AVOID)
        self.assertEqual(bot._obstacle_hits, 0)

    def test_a_lasting_obstacle_needs_net_confirm_frames(self):
        bot = self.make(FakeNet(0.95))
        bot.set_obstacle_mode("network")
        bot.eyes_cfg.net_confirm_frames = 6
        bot.enable()
        self.run_frames(bot, 5)
        self.assertNotEqual(bot.brain.state, AVOID)
        self.run_frames(bot, 3)
        self.assertEqual(bot.brain.state, AVOID)

    def test_threshold_is_respected(self):
        bot = self.make(FakeNet(0.4))
        bot.set_obstacle_mode("network")
        bot.eyes_cfg.net_threshold = 0.3
        self.run_frames(bot, 3)
        self.assertEqual(bot.last_sight.blocked, 1.0)
        bot.eyes_cfg.net_threshold = 0.5
        self.run_frames(bot, 1)
        self.assertEqual(bot.last_sight.blocked, 0.0)

    def test_network_error_falls_back_to_rules(self):
        msgs = []
        bot = self.make(FakeNet(fail=True))
        bot.on_status = msgs.append
        bot.set_obstacle_mode("network")
        self.run_frames(bot, 3)
        self.assertEqual(bot.obstacle_mode, "rules")
        self.assertTrue(any("NETWORK ERROR" in m for m in msgs))


class ObstacleNetPrepareTest(unittest.TestCase):
    def test_prepare_shape_and_grey(self):
        from obstacle_net import prepare
        x = prepare(np.full((224, 224, 3), 128, np.uint8))
        self.assertEqual(x.shape, (1, 3, 224, 224))
        self.assertAlmostEqual(float(x[0, 0].mean()), (128 / 255.0 - 0.485) / 0.229, places=3)


class _StubWidget(object):
    """Stands in for the notebook's image widget: has .value and observe()."""
    def __init__(self):
        self.value, self._cb = b"", []

    def observe(self, cb, names=None):
        self._cb.append(cb)

    def unobserve(self, cb, names=None):
        self._cb.remove(cb)

    def set(self, v):
        self.value = v
        for cb in list(self._cb):
            cb({"new": v})


class WebUITest(unittest.TestCase):
    def setUp(self):
        import json
        import urllib.request
        from webui import WebUI
        self.json, self.urlopen, self.request = json, urllib.request.urlopen, urllib.request.Request
        self.t = 0.0
        self.bot = CatBot(FakeCamera(), FakeRobot(), rng=random.Random(3), clock=lambda: self.t)
        self.widget = _StubWidget()
        import tempfile
        self.tmp = tempfile.mkdtemp()
        self.ui = WebUI(self.bot, self.widget, port=0, dataset_dir=self.tmp,
                        web_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")).start()
        self.base = "http://127.0.0.1:%d" % self.ui.port

    def tearDown(self):
        import shutil
        self.ui.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def get(self, path):
        return self.urlopen(self.base + path, timeout=5).read()

    def post(self, **msg):
        req = self.request(self.base + "/api/cmd", data=self.json.dumps(msg).encode(), method="POST")
        try:
            return self.json.loads(self.urlopen(req, timeout=5).read().decode())
        except Exception as e:                      # HTTPError carries the JSON body
            return self.json.loads(e.read().decode())

    def test_page_and_style_are_served(self):
        self.assertIn(b"CatBot", self.get("/"))
        self.assertNotIn(b"rounded", self.get("/"))               # square corners only
        self.assertIn(b"api/state", self.get("/app.js"))
        self.assertGreater(len(self.get("/tailwind.js")), 100000)

    def test_state_and_params(self):
        st = self.json.loads(self.get("/api/state").decode())
        self.assertFalse(st["enabled"])
        self.assertIn("state", st)
        self.assertEqual(st["obstacle_mode"], "rules")
        keys = [p["key"] for p in self.json.loads(self.get("/api/params").decode())]
        self.assertIn("min_brightness", keys)

    def test_start_stop_and_estop(self):
        self.post(cmd="start")
        self.assertTrue(self.bot.enabled)
        self.post(cmd="stop")
        self.assertFalse(self.bot.enabled)
        self.post(cmd="start")
        self.post(cmd="estop")
        self.assertFalse(self.bot.enabled)

    def test_switches(self):
        self.post(cmd="light", value="laser")
        self.assertGreater(self.bot.eyes_cfg.red_min, 0)
        self.post(cmd="light", value="flashlight")
        self.assertEqual(self.bot.eyes_cfg.red_min, 0)
        self.assertIn("error", self.post(cmd="obstacle", value="network"))     # no model loaded
        self.post(cmd="idle_life", value=False)
        self.assertEqual(self.bot.cat_cfg.w_nap, 0.0)
        self.post(cmd="idle_life", value=True)
        self.assertGreater(self.bot.cat_cfg.w_nap, 0.0)
        self.post(cmd="stall", value=False)
        self.assertFalse(self.bot.eyes_cfg.stall_enabled)

    def test_parameters_are_clamped_and_unknown_ones_refused(self):
        self.post(cmd="param", key="stalk_speed", value=99)
        self.assertEqual(self.bot.cat_cfg.stalk_speed, 0.3)
        self.post(cmd="param", key="net_confirm_frames", value=6.4)
        self.assertEqual(self.bot.eyes_cfg.net_confirm_frames, 6)
        self.assertIn("error", self.post(cmd="param", key="evil", value=1))
        self.assertIn("error", self.post(cmd="rm -rf"))

    def post_photo(self, cmd):
        req = self.request(self.base + "/api/photo", data=self.json.dumps({"cmd": cmd}).encode(), method="POST")
        try:
            return self.json.loads(self.urlopen(req, timeout=5).read().decode())
        except Exception as e:
            return self.json.loads(e.read().decode())

    def photo_state(self):
        return self.json.loads(self.get("/api/photo/state").decode())

    def test_photo_page_is_served_and_square(self):
        page = self.get("/photos")
        self.assertIn(b"Vyfotit", page)
        self.assertNotIn(b"rounded", page)

    def test_photo_take_label_and_undo(self):
        self.assertFalse(self.photo_state()["pending"])
        self.assertIn("error", self.post_photo("blocked"))            # nothing taken yet
        self.post_photo("take")
        self.assertTrue(self.photo_state()["pending"])
        self.assertTrue(self.get("/api/photo/pending.png").startswith(b"\x89PNG"))
        self.post_photo("blocked")
        st = self.photo_state()
        self.assertFalse(st["pending"])
        self.assertEqual((st["blocked"], st["free"]), (1, 0))
        self.assertTrue(os.listdir(os.path.join(self.tmp, "blocked"))[0].endswith(".png"))
        self.post_photo("take")
        self.post_photo("free")
        self.assertEqual(self.photo_state()["free"], 1)
        self.post_photo("undo")
        self.assertEqual(self.photo_state()["free"], 0)
        self.post_photo("take")
        self.post_photo("drop")
        st = self.photo_state()
        self.assertFalse(st["pending"])
        self.assertEqual(st["blocked"], 1)

    def test_camera_stream_sends_the_notebooks_jpeg(self):
        import threading
        jpeg = b"\xff\xd8TESTJPEG\xff\xd9"
        threading.Timer(0.3, lambda: self.widget.set(jpeg)).start()
        r = self.urlopen(self.base + "/stream.mjpg", timeout=5)
        data = b"".join(r.readline() for _ in range(5))      # boundary, 2 headers, blank line, picture
        r.close()
        self.assertIn(b"multipart/x-mixed-replace", r.headers["Content-Type"].encode())
        self.assertIn(jpeg, data)


if __name__ == "__main__":
    unittest.main()
