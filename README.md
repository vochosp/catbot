# NVIDIA JetBot: Cat Bot and Optical Beacon Tracker

**CZ | EN** – Semestrální úloha / Course assignment: *Autíčko sledující předmět s kontrolou proti najetí do překážky*

---

## Cat bot (`catbot.py`, `cat_brain.py`, `catbot.ipynb`)

A JetBot (Jetson Nano) that behaves like a cat: it follows a red laser dot on the floor and stops before hitting things.
Idle, it sits, wanders, naps and has zoomies. Python 3.6 compatible, no `jetbot` package needed to run the tests.

| File | Content |
|---|---|
| `cat_brain.py` | behaviour state machine (pure logic, no camera or motors): ALERT, STALK, WIGGLE, POUNCE, SEARCH, BORED, IDLE, WANDER, SETTLE, NAP, ZOOMIES, AVOID, RAMPAGE, UNSTUCKING |
| `catbot.py` | eyes (laser spot, obstacle detection), stall detector, motor safety, watchdog, HUD, controller |
| `camera_fix.py` | software fix for the wide-angle lens: green/pink colour shading and fisheye |
| `catbot.ipynb` | Jupyter dashboard for the JetBot: live view, sliders, Cat mode, calibration, test drive |
| `test_catbot.py`, `fixtures/` | unit tests, with real frames recorded on the bot |

**Pipeline:** camera -> `CameraFix` -> `perceive()` (laser spot, obstacles) + `StallDetector` -> `CatBrain.step()` -> motors.

**Obstacles.** The floor is plain, so a line close ahead is where something meets it. Strong edges are found with Canny; faint, long, thin
lines (a wall base in the floor's colour) with a sideways-averaged line filter tried at several slopes, which ignores soft shadows.
The path ahead is split into left / middle / right:
* blocked completely -> **AVOID**: turn on the spot until nothing is in view; no way out after a while -> **RAMPAGE** (spinning) or **NAP**;
* partly blocked -> keep going but curve away, or turn on the spot if the obstacle is straight ahead.

**Stuck detection.** Wheels drive but the picture does not expand (optical flow) -> **UNSTUCKING**: back up, turn, drive forward to test, back to IDLE.

**Run on the JetBot:** copy the folder to the bot, open `catbot.ipynb` in Jupyter, run the cells in order, switch *Cat mode* on. Always run the last cell (safe teardown) afterwards.
`camera_fix.npz` (colour calibration) is created on the bot with the notebook's *Camera fix* section and is not stored in the repository.

**Tests (laptop):** `pip install opencv-python numpy`, then `python -m unittest test_catbot`.

---

## 🇨🇿 Česky

### Cíl projektu
Robot JetBot sleduje nejjasnější světelný bod (svítilna, laserové ukazovátko) ve videu z kamery a jede směrem k němu. Zároveň pomocí dvou nezávislých bezpečnostních podmínek **zastaví dříve, než by narazil** do držitele svítilny nebo do překážky.

### Zpracování obrazu
1. Snímek 224×224 (BGR) se převede do odstínů šedi a vyfiltruje Gaussovým rozostřením (jádro 15×15), takže osamocené šumové pixely nevyvolají falešnou detekci.
2. Funkce `cv2.minMaxLoc()` určí nejjasnější bod (`maxVal`, `maxLoc`). Beacon je považován za nalezený, pokud `maxVal` ≥ nastavený práh jasu.
3. Prahováním (`cv2.threshold`) vznikne binární maska a z největšího kontura se spočítá plocha světelné skvrny. Plocha roste s klesající vzdáleností, a slouží tedy jako monocukulární odhad blízkosti cíle.

### Proporcionální (zónové) řízení
Šířka obrazu je rozdělena do tří svislých zón: levá (0–75 px), střední (75–149 px) a pravá (149–224 px). Poloha `maxLoc` rozhoduje o povelu: levá zóna → otáčení vlevo, pravá zóna → otáčení vpravo, střední zóna → jízda vpřed. Rychlosti jízdy a otáčení jsou nastavitelné za běhu posuvníky. Pokud beacon není detekován, robot stojí (`IDLE – Searching for beacon`).

### Ochrana proti nárazu
- **Zastavení podle blízkosti:** je-li plocha skvrny větší než `max_proximity_area` (nebo je celý snímek příliš jasný), cíl je dosažen a robot okamžitě zastaví (`STOPPED – Target Reached / Obstacle Proximity`).
- **Kontrola překážky ve spodních 20 % obrazu:** hustota hran (`cv2.Canny`) v oblasti těsně před koly se porovnává s mezí; po potvrzení ve dvou po sobě jdoucích snímcích je pohyb vpřed zablokován.
- Při chybě programu, nouzovém tlačítku nebo ukončení se odpojí pozorovatel kamery a motory se vždy zastaví.

### Soubory
| Soubor | Obsah |
|---|---|
| `beacon_tracker.py` | zpracování obrazu, rozhodování, HUD, řadič; simulační režim bez balíčku `jetbot` |
| `beacon_tracker.ipynb` | Jupyter notebook s živým náhledem, posuvníky a tlačítky |
| `README.md` | tento popis |

### Spuštění
- **JetBot:** otevřete `beacon_tracker.ipynb` a spusťte buňky postupně; autonomní režim se zapne přepínačem. Na konci vždy spusťte buňku „Safe hardware teardown“.
- **Notebook/laptop:** `python beacon_tracker.py` spustí simulaci s webkamerou (nebo syntetickým světelným bodem); ukončení klávesou `q`.

---

## 🇬🇧 English

### Project goal
The JetBot follows the brightest light spot (flashlight, laser pointer) in its camera image and drives towards it. Two independent safety conditions make it **stop before colliding** with the flashlight holder or an obstacle.

### Computer-vision pipeline
1. A 224×224 BGR frame is converted to grayscale and smoothed with a 15×15 Gaussian blur so that isolated noisy pixels cannot trigger false detections.
2. `cv2.minMaxLoc()` returns the brightest point (`maxVal`, `maxLoc`). The beacon counts as detected when `maxVal` reaches the brightness threshold.
3. `cv2.threshold` produces a binary mask; the area of the largest contour is the size of the light blob. The blob grows as the robot approaches, so it serves as a monocular proximity estimate.

### Proportional (zone-based) steering
The image width is split into three vertical zones: Left (0–75 px), Center (75–149 px) and Right (149–224 px). The x-position of `maxLoc` selects the command: left zone → turn left, right zone → turn right, center zone → drive forward. Forward and turn speeds are tunable at runtime via sliders. With no beacon the robot stops (`IDLE – Searching for beacon`).

### Collision avoidance
- **Proximity stop:** if the blob area exceeds `max_proximity_area` (or the whole frame is saturated with light) the target is considered reached and the robot stops immediately (`STOPPED – Target Reached / Obstacle Proximity`).
- **Bottom-ROI obstacle check (lowest 20 % of the frame):** the Canny edge density directly in front of the wheels is compared with a limit; after confirmation in two consecutive frames forward motion is blocked.
- On any software error, emergency-stop press or shutdown, the camera observer is removed and the motors are always stopped.

### Files
| File | Content |
|---|---|
| `beacon_tracker.py` | vision, decision logic, HUD, controller; mock mode when `jetbot` is missing |
| `beacon_tracker.ipynb` | Jupyter notebook with live preview, sliders and buttons |
| `README.md` | this overview |

### Running
- **JetBot:** open `beacon_tracker.ipynb` and run the cells in order; enable autonomous mode with the toggle. Always finish with the "Safe hardware teardown" cell.
- **Laptop:** `python beacon_tracker.py` runs the simulation with a webcam (or a synthetic moving light spot); press `q` to quit.

### Limitations
Blob area is only a proxy for distance (depends on light source size and exposure), and edge density in the bottom ROI can be affected by textured floors. Thresholds should therefore be calibrated per environment using the provided sliders.
