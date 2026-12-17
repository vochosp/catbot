# CLAUDE.md - catbot

Read this first. It tells a fresh Claude session what this project is, where it stands, how to work on
it, and what is not finished. **Keep it up to date**: at the end of any work session, update the
"Current state" and "Next ideas" sections and commit it.

## About the owner
Owner is not a programmer by background; this looks like a course assignment (Czech university,
the README is bilingual CZ/EN). The due date was never given. Explain things in plain words, say what you
changed and why, and tell them what to do on the bot (they run the notebook, you cannot press its buttons).
Don't ask them to understand code details; ask only about decisions that are theirs.
GitHub: `vochosp/catbot` (public). Commits use the noreply address `senvo@users.noreply.github.com`.

## What the project is
A NVIDIA JetBot (Jetson Nano, Python 3.6, OpenCV 4.1.1, numpy 1.19) that behaves like a **cat**:
it follows a red laser dot on the floor (alert, stalk, wiggle, pounce), lives its own life when there is
no dot (sits, wanders, naps, zoomies), and never drives into things. Assignment wording: a car that
follows an object *with a collision check*.

Pipeline: `camera -> CameraFix.apply -> perceive() (laser spot + obstacles) + StallDetector -> CatBrain.step() -> motors`.

## Files
| File | What it is |
|---|---|
| `cat_brain.py` | **Behaviour state machine.** Pure logic: no camera, no motors, no OpenCV. Time and randomness are injected so it is unit-testable. All states and tunables (`CatConfig`) are here. |
| `catbot.py` | **Eyes + body.** `perceive()` (laser, obstacles), `StallDetector`, `CatBot` controller (motors, safety, watchdog, HUD, test drive), `EyesConfig` thresholds. |
| `camera_fix.py` | Software fix for the 160 deg lens: green/pink colour shading and fisheye. |
| `catbot.ipynb` | The dashboard that runs on the bot: live view, sliders, Cat mode, camera calibration, test-drive recorder, safe teardown. |
| `beacon_tracker.py/.ipynb` | The original, simpler beacon tracker (first assignment version). `catbot.py` still imports `_Record`, `Camera`, `Robot` from it. |
| `photo_collector.ipynb` | Separate notebook for building a training set: take a photo, label it Free / Obstacle, saved to `dataset/free|blocked/` on the bot (raw 224x224 PNG). Needs the camera, so `catbot.ipynb`'s kernel must be shut down first. |
| `obstacle_net.py` / `train_obstacle.py` | Learned free/obstacle network (ResNet18, trained on `dataset/` photos; `--final` trains on all and writes `obstacle_net.pth` on the bot, not in git). `CatBot.set_obstacle_mode("rules"/"network")`; the notebook has an Obstacles switch and a "Net caution" slider. Network error -> falls back to rules. |
| `test_catbot.py` | 80+ unit tests, many using real frames in `fixtures/`. |
| `fixtures/` | Real camera frames recorded on the bot (laser dots, driving/stuck clips, walls, shadows, angled wall). |
| `presentation/` | Course presentation `CatBot_prezentace.pptx` (Czech) + charts (ROC, confusion, Grad-CAM heat maps). Rebuild: run `tools/eval_report.py` on the bot, download `snaps/eval.npz` here (git-ignored), then `make_charts.py`, `make_deck.py` (needs matplotlib, python-pptx). |
| `webui.py` / `web/` | Web interface served from the notebook's kernel (port 8080, no password; stdlib HTTP server, Tailwind page `web/index.html` + `web/app.js`, square corners, no emoji by owner's wish). Notebook cell "5b" starts it. Page `/photos` takes a photo from the live camera and saves it as free/obstacle into `dataset/` (same as photo_collector.ipynb, but no need to shut the kernel down). Uses the notebook's JPEG preview, no extra encoding. |
| `tools/jetbot.py` | Upload to / run tests on / grab frames from the bot over Jupyter's HTTP API (see "Working with the bot"). |

## Behaviour (cat_brain.py)
States: chasing - ALERT, STALK, WIGGLE, POUNCE, RECOVER, SEARCH, BORED; idle life - IDLE, WANDER, SETTLE,
NAP, ZOOMIES; collision - AVOID, RAMPAGE, UNSTUCKING. Moods: `energy` (drains stalking/pouncing, refills
resting/napping) and `interest` (rises while the dot moves, falls when it sits still).

**Safety layer (applied after every state):** no forward motion when the way is blocked, the camera is
blinded, the stall check fired, or the dot is already at the wheels (except during POUNCE). Turning on
the spot is always allowed. A watchdog stops the motors if frames stop arriving; any error stops the motors.

**Collision handling (the most recent work):**
* `step(spot, obstacle, now, stuck, dodge, ahead)`: `obstacle` = way blocked completely, `dodge` = +1/-1 side
  to turn to when something is in part of the path, `ahead` = it is in the middle third.
* Blocked completely -> **AVOID** from any state except NAP/SETTLE/UNSTUCKING/AVOID/RAMPAGE: turn on the spot
  (towards the emptier side) until nothing is in view for 0.4 s. The laser is ignored meanwhile. After
  `avoid_giveup_time` (8 s) with no way out: **RAMPAGE** (wild spinning in place, never drives) with chance
  0.6, else NAP. After a rampage it tries AVOID again. Clear -> WANDER (or IDLE if idle life is off).
* Partly blocked -> state unchanged, but forward driving curves away from the obstacle (or turns on the
  spot if it is straight ahead). Side is latched 0.6 s to avoid jitter.
* **UNSTUCKING** (stall detector fired): back up 0.8 s, turn right 0.8 s (`unstuck_turn_dir=-1` for left),
  drive forward 1.6 s as a test; stuck again/obstacle -> repeat with a longer turn (max 2 s); passes -> IDLE.
  Overrides everything.

## How perception works (catbot.py) - and what was measured
All numbers below were measured on this bot's frames; do not change them without re-checking the fixtures.

* **Purple tint is now fixed in the Jetson itself** (Waveshare `camera_overrides.isp` installed on the host by the owner,
  2026-12-16, persists across reboots; needs `sudo docker restart jetbot_jupyter` after any change). The notebooks therefore
  force `camera_fix.colour = False` (`catbot.ipynb`) and `photo_collector.ipynb` uses no software fix. `CameraFix.calibrate_colour`
  stays in `camera_fix.py` as a fallback. `red_min` was tuned WITH the software colour fix: re-check it on the real bot.
  Old notes: the Waveshare 160 deg IMX219 lens gives a green centre and pink edges (no ISP lens profile).
  Per-channel radial gains are fitted from a white-paper calibration (`CameraFix.calibrate_colour`) and saved
  to `camera_fix.npz` **on the bot** (not in git). The owner's bot currently runs colour fix on, fisheye off.
  Remap uses nearest-neighbour so the tiny laser dot stays saturated. Colour fix makes a white floor look
  cyan/green; that is expected.
* **Laser:** a saturated core (grey >= 230, about 3x4 px) touching a red rim (`red_min` 25). Everything above
  `horizon_fraction` (25 %) is ignored. `near` (0..1) is the dot's height in the picture = distance cue.
* **Obstacles** (`_find_obstacle`): the floor is plain, so a *line* in the "close ahead" zone means something
  stands on it. The zone is rows 65-90 % of the frame (`obstacle_zone` 0.25 high, `obstacle_bottom` 0.10 ignored
  at the very bottom), columns 15 %-85 %.
  1. Canny 30/90 on the blurred grey image finds strong edges (dark bag, chair).
  2. `_faint_lines` finds *faint but long, thin* lines for a wall base in the floor's own colour: blur sideways
     (sigma 5), compare each row with the rows around it (so soft shadows, which fade slowly, cancel out), keep
     connected pieces >= 55 px wide. Repeated on a sheared picture for slopes 0, +-0.35, +-0.7 so a wall seen at
     an angle (diagonal join) is found too. Costs ~27 ms/frame on the Nano (was 6 ms before slopes).
  * Shares of the path width: **full block >= 0.55** of all columns, **part >= 0.40** of the left/middle/right
    third. Measured: open floor <= 0.12 overall, <= 0.34 in one third; walls/bag/stuck clip 0.6-1.0.
  * Two consecutive frames are needed (`obstacle_confirm_frames`).
* **Stall detector** (`StallDetector`): only checks while driving forward (>= 0.10). Every 0.6 s it tracks
  corner points (goodFeaturesToTrack + calcOpticalFlowPyrLK) and measures the median *outward growth* of the
  picture with sideways shift removed and brightness normalised. Free driving 0.45-1.6 % per check,
  stuck -0.07-0.16 %; limit 0.3 %, 2 checks in a row (~1.2 s). Rotation must NOT count as movement - that was
  the first version's bug (a plain frame difference read 30-50 while stuck and rotating).

## Working with the bot
* The bot's Jupyter Lab is on port 8888. Project folder on the bot: `/workspace/catbot`
  (Jupyter path `catbot/`). The Jupyter server runs in a Docker container: **no sudo**.
* **Its IP changes between networks/days.** Ask the owner for the current one if the bot does not answer.
  The Jupyter password is the owner's (not stored here): use env vars `JETBOT_HOST` and `JETBOT_PASSWORD`.
* `python tools/jetbot.py status | upload | tests | run <script> | grab <name>` (needs `pip install
  websocket-client` for run/tests/grab). **Written during the move to GitHub and only tested against a fake
  server; the first run on the real bot may need small fixes.** Before it existed, files were uploaded with
  `PUT /api/contents/catbot/<file>` + `X-XSRFToken` after logging in at `/login`.
* **After uploading code the owner must restart the notebook kernel and run all cells** to load it.
* If `catbot.ipynb` is uploaded, tell the owner to use *File > Reload Notebook from Disk*: an open browser
  tab saves its own copy over the upload (this has happened).
* The notebook's kernel holds the camera. To look at a live frame, read `camera.value` through that running
  kernel (`tools/jetbot.py grab`); a second process cannot open the camera.
* `bot.test_drive()` / notebook section 7 records raw frames while driving, saved to `snaps/` on the bot.
* Always run the notebook's last cell (safe teardown) when finished; EMERGENCY STOP button exists.

## Testing
`pip install opencv-python numpy`, then `python -m unittest test_catbot` (about 5 s on a laptop). The same
suite also runs on the bot (`python tools/jetbot.py tests`, about 15-45 s). Tests use fixtures recorded on the
bot - when the owner finds a new failure, **grab frames of the exact situation, add them to `fixtures/` and
write a failing test first** (this is how every obstacle fix so far was done: look at the frame, find a
measurable difference, tune against *all* saved frames, add the frame as a test).

## Gotchas (these cost real time)
* **Python 3.6 on the bot:** no f-strings, no `dataclasses`, no walrus. Keep code 3.6-compatible. The laptop
  may run 3.14 - test on the bot too.
* OpenCV 4.1.1: `cv2.phaseCorrelate` modifies its inputs in place (gave bogus readings). Avoid it.
* Never `pkill -f 'unittest test_catbot'` inside a shell command that contains that text: it kills its own shell.
* A test with an unbounded `while` loop will hang the bot's kernel - keep loops bounded.
* The bot's Jupyter websocket also streams *binary* messages (image widget); skip non-text messages when reading.
* Auto-exposure changes the floor's brightness when a dark object fills the view (floor goes near white), so
  never rely on absolute brightness for obstacle detection.
* Motor dead zone: below about 0.1 the JetBot may not move at all.

## Current state (update this)
**Done and verified on the real bot (by the owner):** laser chasing and idle life; camera colour fix;
stall detection ("works fine now"); obstacle detection for dark objects, a wall whose base is the floor's
colour, soft shadows not counted, bottom edge ignored; angled wall found (frames and tests added).

**Implemented and unit-tested, NOT yet physically verified:**
* UNSTUCKING manoeuvre (back, turn right, test forward) - the owner has not reported on a real run.
* AVOID / RAMPAGE / dodging (collision avoidance) - only the detection side was checked on live frames.
* `tools/jetbot.py` against the real bot.

* Learned obstacle network drives the bot (switch Line rules / Network, `net_threshold`, `net_confirm_frames` = 5 frames
  against shadow flicker). Stall detection now needs `stall_confirm_checks` = 7 (~4.2 s). Both have notebook sliders;
  owner has not yet confirmed in real driving that the flicker and false stalls are gone. 100 tests pass on the bot.

* Flashlight tuned on the bot (2026-12, hardware colour fix): bare floor peaks ~172 (blurred), torch pool 230-250
  (weaker at the picture edge); `flashlight_eyes` now min_brightness 210, horizon 0.15 (far pool sits ~19 % from top).
  Grabs in `tools/grabs/fl_*.npz` (git-ignored), scripts `tools/fl_report.py`, `tools/fl_sweep.py`. Notebook starts in
  flashlight mode. Laser (`red_min`) NOT re-tuned yet (owner has no laser).

* Web interface (port 8080) verified by the owner on the real bot, including the `/photos` page.
  If the camera says "Could not read image from camera": two notebooks/kernels hold it, or `nvargus-daemon` is stuck
  (`sudo systemctl restart nvargus-daemon` + `sudo docker restart jetbot_jupyter` on the host, else reboot the bot). Laser/flashlight switch and rules/network switch work from the page.

**Known limits:**
* Thin objects (a single chair leg, ~10 % of the path) can stay below the 0.40 "part" threshold.
* A *crisp* shadow (strong sun / one lamp) looks like an obstacle - one camera cannot tell (test documents it).
* Something touching the lens or starting in the ignored bottom strip has no visible base line; only the stall
  detector catches that.
* Perception is ~27 ms/frame on the Nano; if the preview feels laggy, reduce `obstacle_faint_slopes`.
* The bot cannot see behind it: backing up is blind.

## Next ideas (not requested yet)
* Web interface exists (see Files); owner chose Tailwind. Verified by the owner on the real bot (live picture, switches, sliders, start/stop, space bar emergency stop all work).
  Keep the everyday controls visible (see the Advanced accordion in `catbot.ipynb`). Optional extra slides: large
  error examples, 27 ms vs 35 ms timing bar chart.
* Plan, ask owner before each step: tune `red_min` / flashlight thresholds after the hardware colour fix; more photos
  in varied light (ideally the presentation room) and retrain with `--final`; push to GitHub when the owner asks.
* Steer around obstacles while chasing the laser instead of only stopping/turning (path planning).
* Small notebook sliders for `unstuck_*` settings; make tuned slider values the defaults.
* Narrow-object check straight ahead (chair legs).
* Czech version of the cat-bot README section for the course submission.
* Ask the owner for the assignment's due date and requirements and map them to the code.
