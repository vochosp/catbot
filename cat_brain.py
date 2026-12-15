"""
cat_brain.py
============
Cat behaviour for the JetBot light chaser.

Pure decision logic: no camera, no motors, no OpenCV. Every call to
CatBrain.step() gets what the eyes saw in one frame (a Spot), whether the way
is blocked completely or partly, and the current time; it returns wheel speeds plus
the state for the HUD. Time and randomness are injected, so the behaviour can
be unit-tested on a laptop.

States (chasing)
    ALERT    spot noticed: freeze and turn to face it
    STALK    creep towards it, with short freezes
    WIGGLE   butt wiggle before the pounce
    POUNCE   short fast burst that ignores the eyes
    RECOVER  pause after a pounce
    SEARCH   spot lost: turn towards where it was last seen
    BORED    spot has not moved for a while: look away and ignore it

States (idle life, no spot around)
    IDLE     sits, sometimes glances around; afterwards picks a random activity
    WANDER   strolls around on a curvy path with short sniffing stops
    SETTLE   turns in circles before lying down
    NAP      sleeps; a long-seen spot wakes it unless it is exhausted
    ZOOMIES  rare short fast dash, only with plenty of energy

Collision avoidance
    AVOID    the way is blocked completely: drop whatever the cat was doing
             (except napping) and turn on the spot until nothing is in view.
    RAMPAGE  no way out after a while: wild spinning on the spot, then try
             again. Instead of rampaging the cat may also just take a NAP.
    Partly blocked (no state change): while driving, curve away from the
    obstacle; if it is straight ahead, turn on the spot until it is not.

State (collision)
    UNSTUCKING  the stall check says the bot pushes against something: back up,
                turn (right by default), then drive forward to test the way.
                Stuck again or an obstacle -> repeat with a longer turn.
                The test drive passes -> free -> IDLE. Overrides every state.

Moods
    energy    drains while stalking and pouncing, refills while resting
    interest  rises while the spot moves, falls while it sits still

Safety (applied after every state): no forward motion while an obstacle is in
front, the camera is blinded, or the spot is already at the wheels (except
during POUNCE, where the spot is supposed to end up under the bot). Speeds are
always clipped to max_speed.
"""
import math
import random

from beacon_tracker import _Record

IDLE = "IDLE"
ALERT = "ALERT"
STALK = "STALK"
WIGGLE = "WIGGLE"
POUNCE = "POUNCE"
RECOVER = "RECOVER"
SEARCH = "SEARCH"
BORED = "BORED"
NAP = "NAP"
WANDER = "WANDER"
AVOID = "AVOID"
SETTLE = "SETTLE"
ZOOMIES = "ZOOMIES"
UNSTUCKING = "UNSTUCKING"
RAMPAGE = "RAMPAGE"
STATES = (IDLE, ALERT, STALK, WIGGLE, POUNCE, RECOVER, SEARCH, BORED, NAP,
          WANDER, AVOID, SETTLE, ZOOMIES, UNSTUCKING, RAMPAGE)


class Spot(_Record):
    """What the eyes report for one frame."""
    found: bool = False
    x: float = 0.0          # -1 = left edge .. +1 = right edge
    near: float = 0.0       # 0 = at the horizon (far) .. 1 = at the wheels
    area: float = 0.0       # blob area [px^2]
    blinded: bool = False   # whole frame washed out (light shone into the camera)


class Action(_Record):
    """What the brain wants the wheels to do, plus HUD info."""
    left: float = 0.0
    right: float = 0.0
    state: str = IDLE
    status: str = ""
    energy: float = 1.0
    interest: float = 0.6
    blocked: str = ""       # non-empty -> safety removed forward motion (reason)


class CatConfig(_Record):
    # Speeds (JetBot motor units, -1..1)
    max_speed: float = 0.5
    stalk_speed: float = 0.14
    pounce_speed: float = 0.45
    look_speed: float = 0.12         # turning on the spot (alert, wiggle, search)
    turn_gain: float = 0.15          # wheel difference per unit of x error

    # Geometry (x in -1..1, near in 0..1)
    face_deadzone: float = 0.12      # |x| below this counts as "facing the spot"
    aim_tolerance: float = 0.30      # |x| below this is good enough to stalk / pounce
    pounce_near: float = 0.60        # spot this close -> wiggle + pounce
    too_close: float = 0.88          # spot at the wheels -> no forward (except pounce)

    # Perception timing [s]
    confirm_time: float = 0.15       # spot must be seen this long before reacting
    lost_time: float = 0.7           # spot missing this long counts as lost

    # State durations: (min, max) seconds, picked at random each time
    alert_time: tuple = (0.4, 1.2)
    stalk_pause_rate: float = 0.3    # chance per second of a freeze while stalking
    stalk_pause_time: tuple = (0.3, 0.9)
    wiggle_time: tuple = (0.5, 1.0)
    wiggle_period: float = 0.12      # seconds per wiggle direction
    pounce_time: tuple = (0.3, 0.5)
    recover_time: tuple = (0.8, 1.6)
    search_time: tuple = (1.5, 3.0)
    bored_time: tuple = (3.0, 6.0)
    bored_look_away: float = 0.6     # seconds spent turning away when bored
    nap_time: tuple = (8.0, 15.0)
    idle_glance_every: tuple = (3.0, 8.0)
    idle_glance_time: tuple = (0.3, 0.6)

    # Idle life: after sitting for sit_time the cat picks the next activity at
    # random, with these weights (0 disables one). Nap weight grows when tired.
    sit_time: tuple = (3.0, 8.0)
    w_sit: float = 1.5
    w_wander: float = 1.5
    w_nap: float = 1.5               # wander to a random place, then nap there
    w_zoomies: float = 0.3
    wander_time: tuple = (4.0, 12.0)
    wander_speed: float = 0.13
    wander_curve: float = 0.06       # max wheel difference while wandering
    wander_curve_every: tuple = (1.0, 3.0)
    wander_pause_rate: float = 0.15  # chance per second of a sniffing stop
    wander_pause_time: tuple = (0.5, 1.5)
    settle_time: tuple = (1.5, 3.0)
    cat_nap_time: tuple = (10.0, 30.0)
    wake_time: float = 1.5           # spot seen this long wakes a napping cat
    zoomies_time: tuple = (1.5, 3.0)
    zoomies_speed: float = 0.3
    zoomies_turn_every: tuple = (0.3, 0.8)
    zoomies_min_energy: float = 0.7

    # Collision avoidance
    avoid_speed: float = 0.13        # turning on the spot to get away
    avoid_clear_time: float = 0.4    # view must stay clear this long [s]
    avoid_giveup_time: float = 8.0   # no way out after this long -> rampage or nap [s]
    rampage_chance: float = 0.6      # otherwise nap (tired cats always nap)
    rampage_min_energy: float = 0.3
    rampage_time: tuple = (2.0, 3.5)
    rampage_speed: float = 0.25
    rampage_flip_every: tuple = (0.25, 0.6)
    dodge_forward: float = 0.13      # top forward speed while curving around something
    dodge_turn: float = 0.07         # wheel difference / 2 of that curve
    dodge_hold: float = 0.6          # keep the same side this long after it clears [s]

    # Unstucking (stall check fired): back up, turn, test-drive forward
    unstuck_back_speed: float = 0.18
    unstuck_back_time: float = 0.8
    unstuck_turn_dir: int = 1        # +1 = right, -1 = left
    unstuck_turn_speed: float = 0.15
    unstuck_turn_time: float = 0.8   # first try; each retry turns 50 % longer
    unstuck_turn_max: float = 2.0
    unstuck_forward_speed: float = 0.15
    unstuck_forward_time: float = 1.6  # longer than the stall check needs (~1.2 s)

    # Energy (0..1)
    stalk_drain: float = 0.02        # per second of stalking
    wander_drain: float = 0.005      # per second of wandering
    zoomies_drain: float = 0.05      # per second of zoomies
    pounce_cost: float = 0.15        # per pounce
    rest_regen: float = 0.02         # per second idle / bored / recovering
    nap_regen: float = 0.08          # per second napping
    nap_below: float = 0.15          # energy below this -> nap
    wake_energy: float = 0.6         # nap lasts at least until this

    # Interest (0..1)
    start_interest: float = 0.6
    interest_gain: float = 0.6       # per unit of spot speed above the deadzone
    interest_decay: float = 0.08     # per second while the spot is visible
    interest_new_spot: float = 0.15  # bonus when the spot (re)appears
    motion_deadzone: float = 0.15    # spot speed [units/s] treated as "not moving"
    motion_smoothing: float = 0.3    # time constant of the spot-speed filter [s]
    bored_below: float = 0.15        # interest below this -> bored
    interest_after_bored: float = 0.5


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class CatBrain(object):
    def __init__(self, cfg=None, rng=None, now=0.0):
        self.cfg = cfg or CatConfig()
        self.rng = rng or random.Random()
        self.reset(now)

    def reset(self, now):
        """Fresh, fully rested cat sitting in IDLE."""
        self.state = IDLE
        self.state_since = now
        self.state_until = now + self._rand(self.cfg.sit_time)
        self.energy = 1.0
        self.interest = self.cfg.start_interest
        self._last_now = None
        self._dt = 0.0
        self._seen_since = None    # start of the current continuous sighting
        self._last_seen = None     # time the spot was last visible
        self._last_spot = None     # last visible Spot
        self._motion = 0.0         # smoothed spot speed [units/s]
        self._aim = 0.0            # x locked in when a pounce starts
        self._pause_until = now
        self._glance_until = now
        self._glance_dir = 1
        self._next_glance = now + self._rand(self.cfg.idle_glance_every)
        self._obstacle = False
        self._curve = 0.0          # current wander / zoomies curvature (-1..1)
        self._curve_target = 0.0
        self._next_curve = now
        self._after_wander = IDLE  # IDLE, or SETTLE when looking for a nap spot
        self._spin_dir = 1         # direction for AVOID / SETTLE / RAMPAGE
        self._dodge = 0            # side to turn to, as seen in this frame
        self._dodge_dir = 0        # side the cat has committed to while dodging
        self._dodge_until = now
        self._clear_since = None   # AVOID: view clear since
        self._next_flip = now      # RAMPAGE: next change of direction
        self._resume_until = now   # when the walk interrupted by AVOID should end
        self._was_stuck = False
        self._unstuck_phase = None # "back", "turn", "forward" while UNSTUCKING
        self._unstuck_tries = 0

    # -- public ------------------------------------------------------------
    def step(self, spot, obstacle, now, stuck=False, dodge=0, ahead=False):
        """One frame -> Action.

        obstacle: the way is blocked completely.
        dodge:    something is in view; +1 = get away to the right, -1 = left.
        ahead:    that something is straight in front (middle of the path).
        """
        cfg = self.cfg
        dt = 0.0 if self._last_now is None else _clip(now - self._last_now, 0.0, 0.5)
        self._last_now, self._dt = now, dt
        self._obstacle, self._dodge = obstacle, dodge

        self._see(spot, now, dt)
        self._update_moods(spot.found, dt)
        newly_stuck = stuck and not self._was_stuck
        self._was_stuck = stuck
        if newly_stuck:
            left, right, note = self._start_unstucking(now)
        elif obstacle and self.state not in (AVOID, RAMPAGE, NAP, SETTLE, UNSTUCKING):
            left, right, note = self._start_avoid(now)
        else:
            left, right, note = getattr(self, "_" + self.state.lower())(now)

        # Safety: strip the forward component, keep turning on the spot.
        reason = ""
        if stuck:
            reason = "stuck"
        elif obstacle:
            reason = "obstacle"
        elif spot.blinded:
            reason = "blinded"
        elif spot.found and spot.near >= cfg.too_close and self.state != POUNCE:
            reason = "spot at wheels"
        blocked = ""
        fwd = (left + right) / 2.0
        if reason:
            if fwd > 0:
                left, right, blocked = left - fwd, right - fwd, reason
        elif dodge and fwd > 0:
            left, right, blocked = self._steer_around(now, fwd, dodge, ahead)

        left = _clip(left, -cfg.max_speed, cfg.max_speed)
        right = _clip(right, -cfg.max_speed, cfg.max_speed)
        status = "%s - %s" % (self.state, note)
        if blocked.startswith("dodging"):
            status += " [%s]" % blocked
        elif blocked:
            status += " [no forward: %s]" % blocked
        return Action(left, right, self.state, status, self.energy, self.interest, blocked)

    # -- perception memory and moods ---------------------------------------
    def _see(self, spot, now, dt):
        if not spot.found:
            return
        if self._lost(now):  # new sighting
            self._seen_since = now
            self._motion = 0.0
            self.interest = min(1.0, self.interest + self.cfg.interest_new_spot)
        elif dt > 0:
            prev = self._last_spot
            speed = math.hypot(spot.x - prev.x, spot.near - prev.near) / dt
            self._motion += (speed - self._motion) * min(1.0, dt / self.cfg.motion_smoothing)
        self._last_seen = now
        self._last_spot = spot

    def _update_moods(self, visible, dt):
        c = self.cfg
        if visible and self.state not in (BORED, NAP):
            excite = c.interest_gain * max(0.0, self._motion - c.motion_deadzone)
            self.interest += (excite - c.interest_decay) * dt
        if self.state == STALK:
            self.energy -= c.stalk_drain * dt
        elif self.state == WANDER:
            self.energy -= c.wander_drain * dt
        elif self.state in (ZOOMIES, RAMPAGE):
            self.energy -= c.zoomies_drain * dt
        elif self.state == NAP:
            self.energy += c.nap_regen * dt
        elif self.state in (IDLE, BORED, RECOVER):
            self.energy += c.rest_regen * dt
        self.interest = _clip(self.interest, 0.0, 1.0)
        self.energy = _clip(self.energy, 0.0, 1.0)

    def _lost(self, now):
        return self._last_seen is None or now - self._last_seen > self.cfg.lost_time

    def _confirmed(self, now):
        """Spot visible in this frame and continuously for confirm_time."""
        return self._last_seen == now and now - self._seen_since >= self.cfg.confirm_time

    # -- helpers -----------------------------------------------------------
    def _rand(self, span):
        return self.rng.uniform(span[0], span[1])

    def _enter(self, state, now, span=None, note=""):
        self.state = state
        self.state_since = now
        self.state_until = now + (self._rand(span) if span else 0.0)
        return 0.0, 0.0, note or "-> " + state

    def _spin(self, direction, speed=None):
        """Turn on the spot; direction +1 = right, -1 = left."""
        s = (self.cfg.look_speed if speed is None else speed) * direction
        return s, -s

    def _face(self, x):
        if abs(x) < self.cfg.face_deadzone:
            return 0.0, 0.0
        return self._spin(1 if x > 0 else -1)

    def _drive(self, base, x):
        turn = self.cfg.turn_gain * _clip(x, -1.0, 1.0)
        return base + turn, base - turn

    def _spot_interrupt(self, now):
        """Idle activities drop everything when an interesting spot shows up."""
        if self._confirmed(now) and self.interest >= self.cfg.bored_below:
            return self._enter(ALERT, now, self.cfg.alert_time, "spot!")
        return None

    def _steer_randomly(self, now, every, lo, hi, smoothing):
        """Random-walk curvature: new target every `every` s, eased in."""
        if now >= self._next_curve:
            self._curve_target = self.rng.choice((-1, 1)) * self.rng.uniform(lo, hi)
            self._next_curve = now + self._rand(every)
        self._curve += (self._curve_target - self._curve) * min(1.0, self._dt / smoothing)
        return self._curve

    def _start_avoid(self, now):
        # Keep the remaining walk time, so obstacles do not make walks endless.
        if self.state == WANDER:
            self._resume_until = self.state_until
        else:
            self._resume_until, self._after_wander = now + 2.0, IDLE
        self._spin_dir = self._dodge or self.rng.choice((-1, 1))   # towards the freer side
        self._clear_since = None
        self._enter(AVOID, now)
        self.state_until = now + self.cfg.avoid_giveup_time
        return self._spin(self._spin_dir, self.cfg.avoid_speed) + ("blocked - turning away",)

    def _steer_around(self, now, fwd, dodge, ahead):
        """Partly blocked while driving forward -> (left, right, reason)."""
        c = self.cfg
        if not self._dodge_dir or now > self._dodge_until:
            self._dodge_dir = dodge        # then stick to it: no left-right jitter
        self._dodge_until = now + c.dodge_hold
        d = self._dodge_dir
        reason = "dodging " + ("right" if d > 0 else "left")
        if ahead:
            return self._spin(d, c.avoid_speed) + (reason,)
        base = min(fwd, c.dodge_forward)
        return base + d * c.dodge_turn, base - d * c.dodge_turn, reason

    def _pick_activity(self, now):
        c = self.cfg
        options = [(IDLE, c.w_sit), (WANDER, c.w_wander),
                   (SETTLE, c.w_nap * (1.5 - self.energy))]
        if self.energy >= c.zoomies_min_energy:
            options.append((ZOOMIES, c.w_zoomies))
        total = sum(w for _, w in options)
        pick, r = IDLE, self.rng.uniform(0.0, total)
        for state, w in options:
            if r < w:
                pick = state
                break
            r -= w
        if pick == WANDER:
            self._after_wander = IDLE
            return self._enter(WANDER, now, c.wander_time, "wandering off")
        if pick == SETTLE:
            self._after_wander = SETTLE
            return self._enter(WANDER, now, c.wander_time, "looking for a place to nap")
        if pick == ZOOMIES:
            return self._enter(ZOOMIES, now, c.zoomies_time, "ZOOMIES!")
        return self._enter(IDLE, now, c.sit_time, "keeps sitting")

    # -- states (each returns left, right, note) ---------------------------
    def _idle(self, now):
        c = self.cfg
        if self.energy < c.nap_below:
            return self._enter(NAP, now, c.nap_time, "too tired")
        if self._confirmed(now):
            if self.interest >= c.bored_below:
                return self._enter(ALERT, now, c.alert_time, "spot!")
            return 0.0, 0.0, "sees spot, not interested"
        if now >= self.state_until:
            return self._pick_activity(now)
        if now >= self._next_glance:
            self._glance_dir = self.rng.choice((-1, 1))
            self._glance_until = now + self._rand(c.idle_glance_time)
            self._next_glance = now + self._rand(c.idle_glance_every)
        if now < self._glance_until:
            return self._spin(self._glance_dir) + ("looking around",)
        return 0.0, 0.0, "sitting"

    def _alert(self, now):
        c = self.cfg
        if self._lost(now):
            return self._enter(SEARCH, now, c.search_time, "where did it go?")
        sp = self._last_spot
        if now >= self.state_until and abs(sp.x) <= c.aim_tolerance:
            if sp.near >= c.pounce_near:
                return self._enter(WIGGLE, now, c.wiggle_time, "close - get ready")
            return self._enter(STALK, now, None, "start stalking")
        return self._face(sp.x) + ("frozen, watching",)

    def _stalk(self, now):
        c = self.cfg
        if self._lost(now):
            return self._enter(SEARCH, now, c.search_time, "where did it go?")
        if self.interest < c.bored_below:
            return self._enter(BORED, now, c.bored_time, "lost interest")
        if self.energy < c.nap_below:
            return self._enter(NAP, now, c.nap_time, "too tired")
        sp = self._last_spot
        if sp.near >= c.pounce_near and abs(sp.x) <= c.aim_tolerance:
            return self._enter(WIGGLE, now, c.wiggle_time, "close - get ready")
        if now < self._pause_until:
            return 0.0, 0.0, "freeze"
        if self.rng.random() < c.stalk_pause_rate * self._dt:
            self._pause_until = now + self._rand(c.stalk_pause_time)
            return 0.0, 0.0, "freeze"
        return self._drive(c.stalk_speed, sp.x) + ("creeping",)

    def _wiggle(self, now):
        c = self.cfg
        if self._lost(now):
            return self._enter(SEARCH, now, c.search_time, "where did it go?")
        if now >= self.state_until:
            self._aim = self._last_spot.x
            return self._enter(POUNCE, now, c.pounce_time, "POUNCE!")
        phase = int((now - self.state_since) / c.wiggle_period) % 2
        return self._spin(1 if phase else -1) + ("wiggle",)

    def _pounce(self, now):
        c = self.cfg
        if now >= self.state_until:
            self.energy = max(0.0, self.energy - c.pounce_cost)
            return self._enter(RECOVER, now, c.recover_time, "landed")
        return self._drive(c.pounce_speed, self._aim * 0.5) + ("POUNCE!",)

    def _recover(self, now):
        c = self.cfg
        if now >= self.state_until:
            if self._confirmed(now):
                return self._enter(ALERT, now, c.alert_time, "still there!")
            return self._enter(SEARCH, now, c.search_time, "where did it go?")
        return 0.0, 0.0, "catching breath"

    def _search(self, now):
        c = self.cfg
        if self._confirmed(now):
            return self._enter(ALERT, now, c.alert_time, "found it!")
        if now >= self.state_until:
            return self._enter(IDLE, now, c.sit_time, "gave up")
        last_x = self._last_spot.x if self._last_spot is not None else 0.0
        return self._spin(1 if last_x >= 0 else -1) + ("searching",)

    def _bored(self, now):
        c = self.cfg
        if now >= self.state_until:
            self.interest = max(self.interest, c.interest_after_bored)
            return self._enter(IDLE, now, c.sit_time, "ok, maybe")
        if now - self.state_since < c.bored_look_away and self._last_spot is not None:
            away = -1 if self._last_spot.x >= 0 else 1
            return self._spin(away) + ("looks away",)
        return 0.0, 0.0, "bored, ignoring spot"

    def _nap(self, now):
        c = self.cfg
        rested = self.energy >= c.wake_energy
        if rested and self._last_seen == now and now - self._seen_since >= c.wake_time:
            return self._enter(ALERT, now, c.alert_time, "woken by the dot!")
        if now >= self.state_until and rested:
            return self._enter(IDLE, now, c.sit_time, "woke up")
        return 0.0, 0.0, "napping zzz"

    def _wander(self, now):
        c = self.cfg
        hit = self._spot_interrupt(now)
        if hit:
            return hit
        if self.energy < c.nap_below:
            return self._enter(NAP, now, c.nap_time, "too tired")
        if now >= self.state_until:
            if self._after_wander == SETTLE:
                self._spin_dir = self.rng.choice((-1, 1))
                return self._enter(SETTLE, now, c.settle_time, "found a nice spot")
            return self._enter(IDLE, now, c.sit_time, "sits down")
        if now < self._pause_until:
            return 0.0, 0.0, "sniffing"
        if self.rng.random() < c.wander_pause_rate * self._dt:
            self._pause_until = now + self._rand(c.wander_pause_time)
            return 0.0, 0.0, "sniffing"
        curve = self._steer_randomly(now, c.wander_curve_every, 0.0, 1.0, 0.5)
        return (c.wander_speed + curve * c.wander_curve,
                c.wander_speed - curve * c.wander_curve, "wandering")

    def _avoid(self, now):
        # No interest in the dot until there is a way out.
        c = self.cfg
        if self._obstacle or self._dodge:
            self._clear_since = None
        elif self._clear_since is None:
            self._clear_since = now
        if self._clear_since is not None and now - self._clear_since >= c.avoid_clear_time:
            if c.w_wander <= 0:                # idle life switched off: just sit
                return self._enter(IDLE, now, c.sit_time, "way is clear")
            result = self._enter(WANDER, now, None, "way is clear")
            self.state_until = max(self._resume_until, now + 1.5)
            return result
        if now >= self.state_until and self._clear_since is None:
            if self.energy >= c.rampage_min_energy and self.rng.random() < c.rampage_chance:
                self._next_flip = now
                return self._enter(RAMPAGE, now, c.rampage_time, "no way out - RAMPAGE!")
            return self._enter(NAP, now, c.nap_time, "no way out - nap")
        return self._spin(self._spin_dir, c.avoid_speed) + ("blocked - turning away",)

    def _rampage(self, now):
        c = self.cfg
        if now >= self.state_until:
            if self._obstacle:
                return self._start_avoid(now)  # calmer now: look for a way out again
            return self._enter(IDLE, now, c.sit_time, "phew")
        if now >= self._next_flip:
            self._spin_dir = -self._spin_dir
            self._next_flip = now + self._rand(c.rampage_flip_every)
        return self._spin(self._spin_dir, c.rampage_speed) + ("RAMPAGE!",)

    def _settle(self, now):
        c = self.cfg
        hit = self._spot_interrupt(now)
        if hit:
            return hit
        if now >= self.state_until:
            return self._enter(NAP, now, c.cat_nap_time, "curls up")
        return self._spin(self._spin_dir) + ("turning in circles",)

    def _zoomies(self, now):
        c = self.cfg
        hit = self._spot_interrupt(now)
        if hit:
            return hit
        if now >= self.state_until:
            return self._enter(IDLE, now, c.sit_time, "phew")
        curve = self._steer_randomly(now, c.zoomies_turn_every, 0.5, 1.0, 0.15)
        return (c.zoomies_speed + curve * c.turn_gain,
                c.zoomies_speed - curve * c.turn_gain, "ZOOMIES!")

    # -- collision -----------------------------------------------------------
    def _start_unstucking(self, now):
        if self.state == UNSTUCKING and self._unstuck_phase == "forward":
            self._unstuck_tries += 1           # stuck again right away: turn further
        elif self.state != UNSTUCKING:
            self._unstuck_tries = 0
        self._enter(UNSTUCKING, now)
        return self._unstuck_go(now, "back")

    def _unstuck_go(self, now, phase):
        c = self.cfg
        self._unstuck_phase = phase
        self.state_since = now
        if phase == "back":
            self.state_until = now + c.unstuck_back_time
            return -c.unstuck_back_speed, -c.unstuck_back_speed, "stuck - backing up"
        if phase == "turn":
            turn = min(c.unstuck_turn_max, c.unstuck_turn_time * (1.0 + 0.5 * self._unstuck_tries))
            self.state_until = now + turn
            side = "right" if c.unstuck_turn_dir > 0 else "left"
            return self._spin(c.unstuck_turn_dir, c.unstuck_turn_speed) + ("turning " + side,)
        self.state_until = now + c.unstuck_forward_time
        return c.unstuck_forward_speed, c.unstuck_forward_speed, "trying forward"

    def _unstucking(self, now):
        c = self.cfg
        phase = self._unstuck_phase
        if phase == "back":
            if now >= self.state_until:
                return self._unstuck_go(now, "turn")
            return -c.unstuck_back_speed, -c.unstuck_back_speed, "stuck - backing up"
        if phase == "turn":
            if now >= self.state_until:
                return self._unstuck_go(now, "forward")
            return self._spin(c.unstuck_turn_dir, c.unstuck_turn_speed) + ("turning",)
        # forward test drive
        if self._obstacle:                     # way still blocked: turn further
            self._unstuck_tries += 1
            return self._unstuck_go(now, "turn")
        if now >= self.state_until:            # drove without getting stuck: free
            self._unstuck_phase = None
            self._unstuck_tries = 0
            return self._enter(IDLE, now, self.cfg.sit_time, "free!")
        return c.unstuck_forward_speed, c.unstuck_forward_speed, "trying forward"
