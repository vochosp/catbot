# Runs ON the bot: how well does the flashlight detector see the saved fl_*.npz grabs?
import glob, os, sys
import numpy as np, cv2
HZ = 0.12
sys.path.insert(0, "/workspace/catbot")
from catbot import flashlight_eyes, perceive
for p in sorted(glob.glob("/workspace/catbot/snaps/fl_*.npz")):
    d = np.load(p)["raw"]
    cfg = flashlight_eyes(horizon_fraction=HZ)
    hits = [perceive(f, cfg).spot for f in d]
    found = [s for s in hits if s.found]
    top = int(224 * cfg.horizon_fraction)
    bl = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (15, 15), 0)[top:].max() for f in d]
    line = "%-14s found %2d/%2d  blurred max %3d-%3d" % (os.path.basename(p)[:-4], len(found), len(d), min(bl), max(bl))
    if found:
        line += "  x %.2f  near %.2f  area %.0f" % (np.mean([s.x for s in found]), np.mean([s.near for s in found]), np.mean([s.area for s in found]))
    print(line)
