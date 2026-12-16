"""Train a small 'free / obstacle' network on the photos in dataset/ (runs ON the bot).

    python3 train_obstacle.py            # test run: holds back scenes, prints a report, saves obstacle_net_test.pth
    python3 train_obstacle.py --final    # final model: trains on ALL photos, saves obstacle_net.pth (used by the cat)

Photos: dataset/free/*.png and dataset/blocked/*.png (from photo_collector.ipynb).
Network: ResNet18 pretrained on ImageNet (weights are cached on the bot), last layer replaced by 2 outputs.
Pictures are turned grey (the floor colour differs between places and lights) and shown to the net as 3 equal channels.

The photos are split by *scene*, not randomly: neighbouring photos in time are nearly identical, so they go
into the same group, and whole groups are held back for testing. That way the test result is honest.
The same test photos are also given to the old rule-based detection, so the two can be compared.
Python 3.6 compatible.
"""
import glob
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/workspace/catbot"
sys.path.insert(0, HERE)

EPOCHS = 12
BATCH = 32
GROUP = 8             # this many photos taken one after another count as one scene
TEST_EVERY = 4        # every 4th scene is held back for testing
SEED = 1
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def load():
    items = []
    for label, folder in ((0, "free"), (1, "blocked")):
        for path in glob.glob(os.path.join(HERE, "dataset", folder, "*.png")):
            items.append((os.path.basename(path), label, path))
    items.sort()                                  # names start with the time -> time order
    return items


def to_input(bgr):
    """BGR 224x224 photo -> grey 3-channel float array (3, H, W) in 0..1."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return np.stack([g, g, g])


def normalise(x):
    return (x - torch.from_numpy(MEAN).to(x.device)) / torch.from_numpy(STD).to(x.device)


def augment(x):
    """x: batch (N,3,H,W) in 0..1 on the GPU. Random flip, brightness, contrast, noise."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    contrast = 0.6 + 0.9 * torch.rand(n, 1, 1, 1, device=x.device)
    bright = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.5
    x = (x - 0.5) * contrast + 0.5 + bright
    x = x + 0.03 * torch.randn_like(x)
    return x.clamp(0, 1)


def predict(model, arr, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(arr), 32):
            xb = normalise(torch.from_numpy(arr[i:i + 32]).to(dev))
            out.append(torch.softmax(model(xb), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def report(name, truth, pred):
    tp = int(((pred == 1) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())      # said obstacle, it was free  (needless stop)
    fn = int(((pred == 0) & (truth == 1)).sum())      # said free, it was an obstacle (dangerous)
    print("%-22s right %3d/%d (%.0f%%)   missed obstacles %d   false alarms %d"
          % (name, tp + tn, len(truth), 100.0 * (tp + tn) / max(1, len(truth)), fn, fp))


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    items = load()
    if not items:
        sys.exit("No photos in dataset/free and dataset/blocked.")
    frames = [cv2.imread(p) for _, _, p in items]
    labels = np.array([l for _, l, _ in items])
    X = np.stack([to_input(f) for f in frames])
    scene = np.arange(len(items)) // GROUP
    final = "--final" in sys.argv
    is_test = (scene % TEST_EVERY) == 0
    tr, te = np.where(~is_test)[0], np.where(is_test)[0]
    if final:
        tr = np.arange(len(items))      # final model learns from everything; the 'test' numbers below are then NOT honest
    print("photos %d  (free %d, obstacle %d)   train %d   test %d (held-back scenes)"
          % (len(items), (labels == 0).sum(), (labels == 1).sum(), len(tr), len(te)))
    print("test photos: free %d, obstacle %d" % ((labels[te] == 0).sum(), (labels[te] == 1).sum()))

    model = torchvision.models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    Xtr = torch.from_numpy(X[tr]).to(dev)
    ytr = torch.from_numpy(labels[tr]).to(dev)

    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(tr), device=dev)
        total = 0.0
        for i in range(0, len(tr), BATCH):
            idx = order[i:i + BATCH]
            if len(idx) < 2:
                continue
            xb = normalise(augment(Xtr[idx]))
            opt.zero_grad()
            loss = loss_fn(model(xb), ytr[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        p = predict(model, X[te], dev)
        acc = ((p > 0.5).astype(int) == labels[te]).mean()
        print("epoch %2d  loss %.3f  test accuracy %.1f%%  (%.0f s)" % (epoch + 1, total / len(tr), 100 * acc, time.time() - t0))
        sys.stdout.flush()

    # ---- final comparison on the held-back photos
    p = predict(model, X[te], dev)
    print("\n=== held-back test photos ===")
    report("network (>0.5)", labels[te], (p > 0.5).astype(int))

    from catbot import perceive, laser_eyes
    cfg = laser_eyes()
    full, part = [], []
    for i in te:
        s = perceive(frames[i], cfg)
        full.append(int(s.blocked >= cfg.obstacle_full))
        part.append(int(s.blocked >= cfg.obstacle_full or max(s.sides) >= cfg.obstacle_part))
    report("rules (full block)", labels[te], np.array(full))
    report("rules (full or part)", labels[te], np.array(part))

    print("\nphotos the network got wrong (name, truth, chance of obstacle):")
    for k, i in enumerate(te):
        if int(p[k] > 0.5) != labels[i]:
            print("  %s  truth=%s  p_obstacle=%.2f" % (items[i][0], "obstacle" if labels[i] else "free", p[k]))

    # speed of one decision
    model.eval()
    x1 = normalise(torch.from_numpy(X[:1]).to(dev))
    with torch.no_grad():
        for _ in range(3):
            model(x1)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            model(x1)
        torch.cuda.synchronize()
    print("\none decision takes about %.0f ms" % ((time.time() - t) / 20 * 1000))

    out = os.path.join(HERE, "obstacle_net.pth" if final else "obstacle_net_test.pth")
    torch.save(model.state_dict(), out)
    print("saved", out, "(trained on ALL photos)" if final else "(trained WITHOUT the test scenes)")


if __name__ == "__main__":
    main()
