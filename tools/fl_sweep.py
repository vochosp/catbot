# Runs ON the bot: sweep flashlight min_brightness / horizon over the fl_*.npz grabs and the dataset photos.
import glob, os, sys
import numpy as np, cv2
sys.path.insert(0, "/workspace/catbot")
from catbot import flashlight_eyes, perceive
sets = {os.path.basename(p)[:-4]: np.load(p)["raw"] for p in sorted(glob.glob("/workspace/catbot/snaps/fl_*.npz"))}
photos = [cv2.imread(p) for p in sorted(glob.glob("/workspace/catbot/dataset/*/*.png"))]
print("photos", len(photos))
for hz in (0.12, 0.18):
    for mb in (190, 200, 210, 225):
        cfg = flashlight_eyes(horizon_fraction=hz, min_brightness=mb)
        row = ["hz %.2f min %d:" % (hz, mb)]
        for n, d in sets.items():
            if n == "fl_none":
                row.append("none FP %d/%d" % (sum(perceive(f, cfg).spot.found for f in d), len(d)))
            else:
                row.append("%s %d/%d" % (n[3:], sum(perceive(f, cfg).spot.found for f in d), len(d)))
        row.append("photos with spot %d/%d" % (sum(perceive(f, cfg).spot.found for f in photos), len(photos)))
        print("  ".join(row))
