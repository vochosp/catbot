import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(OUT, "eval.npz"))
photos, y = d["photos"][..., ::-1], d["labels"]
pn, rf, rp, cams, names = d["p_net"], d["rule_full"], d["rule_part"], d["cams"], d["names"]
log = str(d["log"])
C_NET, C_RULE, C_RULE2, C_GRID = "#d1495b", "#2e86ab", "#8d99ae", "#dddddd"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def roc(score):
    thr = np.unique(np.r_[score, 0.0, 1.0 + 1e-9])[::-1]
    tpr = [((score >= t) & (y == 1)).sum() / (y == 1).sum() for t in thr]
    fpr = [((score >= t) & (y == 0)).sum() / (y == 0).sum() for t in thr]
    auc = np.trapz(tpr, fpr)
    return np.array(fpr), np.array(tpr), auc


# 1 ROC
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for s, lab, c in ((pn, "Neuronová síť", C_NET), (rp, "Pravidla (část / celá šířka)", C_RULE), (rf, "Pravidla (celá šířka)", C_RULE2)):
    f, t, a = roc(s)
    ax.plot(f, t, color=c, lw=2.5, label="%s  (AUC %.2f)" % (lab, a))
ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1)
ax.set_xlabel("Falešné poplachy (volno označeno jako překážka)")
ax.set_ylabel("Zachycené překážky")
ax.set_title("ROC křivka na nevidených fotkách")
ax.legend(loc="lower right", fontsize=11, frameon=False); ax.grid(color=C_GRID)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "roc.png"), dpi=170); plt.close(fig)

# 2 confusion matrices
def conf(pred):
    return np.array([[((pred == 0) & (y == 0)).sum(), ((pred == 1) & (y == 0)).sum()],
                     [((pred == 0) & (y == 1)).sum(), ((pred == 1) & (y == 1)).sum()]])
preds = (("Neuronová síť", pn >= 0.5), ("Pravidla (celá šířka)", rf >= 0.55))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (title, pr) in zip(axs, preds):
    m = conf(pr)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=43)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=26,
                    color="white" if m[i, j] > 25 else "#222222")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["řekl: volno", "řekl: překážka"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["bylo volno", "byla překážka"])
    ax.set_title("%s\nsprávně %d z %d" % (title, m[0, 0] + m[1, 1], m.sum()))
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "confusion.png"), dpi=170); plt.close(fig)

# 3 errors bar
fig, ax = plt.subplots(figsize=(7, 4.6))
labels_ = ["Neuronová síť", "Pravidla\n(část nebo celá)", "Pravidla\n(celá šířka)"]
miss = [((pn < .5) & (y == 1)).sum(), ((rp < .40) & (rf < .55) & (y == 1)).sum(), ((rf < .55) & (y == 1)).sum()]
fa = [((pn >= .5) & (y == 0)).sum(), (((rp >= .40) | (rf >= .55)) & (y == 0)).sum(), ((rf >= .55) & (y == 0)).sum()]
x = np.arange(3)
ax.bar(x - 0.2, miss, 0.4, color=C_NET, label="Přehlédnutá překážka (nebezpečné)")
ax.bar(x + 0.2, fa, 0.4, color=C_RULE2, label="Falešný poplach (zbytečné zastavení)")
for xi, v in zip(x - 0.2, miss): ax.text(xi, v + .4, str(v), ha="center")
for xi, v in zip(x + 0.2, fa): ax.text(xi, v + .4, str(v), ha="center")
ax.set_xticks(x); ax.set_xticklabels(labels_); ax.set_ylabel("Počet fotek (z 64)")
ax.set_title("Chyby na nevidených fotkách"); ax.legend(frameon=False, fontsize=11); ax.grid(axis="y", color=C_GRID)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "errors.png"), dpi=170); plt.close(fig)

# 4 training curve
ep = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"epoch\s+(\d+)\s+loss ([\d.]+)\s+test accuracy ([\d.]+)%", log)]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot([e[0] for e in ep], [e[2] for e in ep], color=C_NET, lw=2.5, marker="o", label="Přesnost na testovacích fotkách [%]")
ax.set_ylim(80, 100); ax.set_xlabel("Epocha (průchod fotkami)"); ax.set_ylabel("Přesnost [%]"); ax.grid(color=C_GRID)
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
ax2.plot([e[0] for e in ep], [e[1] for e in ep], color=C_RULE, lw=2.5, marker="s", label="Chyba při učení")
ax2.set_ylabel("Chyba při učení (loss)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", frameon=False, fontsize=11)
ax.set_title("Průběh učení"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "training.png"), dpi=170); plt.close(fig)

# 5 score distribution
fig, ax = plt.subplots(figsize=(7.2, 4.6))
bins = np.linspace(0, 1, 11)
ax.hist(pn[y == 0], bins, color=C_RULE, alpha=.85, label="Volno (21 fotek)")
ax.hist(pn[y == 1], bins, color=C_NET, alpha=.85, label="Překážka (43 fotek)")
ax.axvline(0.5, color="#222", ls="--"); ax.text(0.51, ax.get_ylim()[1] * .92, "práh 0,5", fontsize=11)
ax.set_xlabel("Jistota sítě, že jde o překážku"); ax.set_ylabel("Počet fotek"); ax.legend(frameon=False)
ax.set_title("Síť se rozhoduje jasně"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "scores.png"), dpi=170); plt.close(fig)

# 6 heat maps
def overlay(i):
    cam = cams[i]; cam = cam / (cam.max() + 1e-9)
    big = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255.0
    heat = plt.cm.jet(big)[..., :3]
    return (0.55 * photos[i] / 255.0 + 0.45 * heat).clip(0, 1)

right_obs = [i for i in np.argsort(-pn) if y[i] == 1 and pn[i] > .9]
right_free = [i for i in np.argsort(pn) if y[i] == 0 and pn[i] < .1]
pick = lambda lst, n: [lst[int(k)] for k in np.linspace(0, len(lst) - 1, n)]
rows = [("Překážka – síť ji správně našla", pick(right_obs, 4), "p"),
        ("Volno – síť správně neplašila", pick(right_free, 4), "p")]
wrong = [i for i in range(len(y)) if (pn[i] >= .5) != (y[i] == 1)]
rows.append(("Chyby sítě (%d fotek)" % len(wrong), wrong[:4], "w"))
fig, axs = plt.subplots(3, 8, figsize=(16, 6.6))
for r, (title, idxs, _) in enumerate(rows):
    for c, i in enumerate(idxs):
        axs[r, 2 * c].imshow(photos[i]); axs[r, 2 * c + 1].imshow(overlay(i))
        axs[r, 2 * c + 1].set_title("síť: %.0f %% překážka" % (100 * pn[i]), fontsize=10)
        axs[r, 2 * c].set_title("skutečně: %s" % ("překážka" if y[i] else "volno"), fontsize=10)
    axs[r, 0].set_ylabel(title, fontsize=11, rotation=0, ha="right", va="center", labelpad=8)
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
for r in range(3):
    for c in range(len(rows[r][1]) * 2, 8): axs[r, c].axis("off")
fig.suptitle("Kam se síť dívá (červená = rozhoduje o „překážka“)", fontsize=15)
fig.tight_layout(rect=(0.10, 0, 1, 0.96)); fig.savefig(os.path.join(OUT, "heatmaps.png"), dpi=150); plt.close(fig)

print("acc", ((pn >= .5) == (y == 1)).mean(), "errors", len(wrong), [roc(s)[2] for s in (pn, rp, rf)])
