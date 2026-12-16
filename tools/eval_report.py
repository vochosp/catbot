"""Runs ON the bot: evaluates the test-run network (obstacle_net_test.pth) on the held-back scenes and saves
everything the presentation charts need to snaps/eval.npz: photos, labels, network chance, rule scores,
Grad-CAM heat maps (where the network looks), and the training log text."""
import glob, os, sys
import numpy as np, cv2, torch, torchvision
sys.path.insert(0, "/workspace/catbot")
from catbot import laser_eyes, perceive
from obstacle_net import prepare

HERE = "/workspace/catbot"
items = []
for label, folder in ((0, "free"), (1, "blocked")):
    for p in glob.glob(os.path.join(HERE, "dataset", folder, "*.png")):
        items.append((os.path.basename(p), label, p))
items.sort()
scene = np.arange(len(items)) // 8
te = np.where(scene % 4 == 0)[0]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torchvision.models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(os.path.join(HERE, "obstacle_net_test.pth"), map_location="cpu"))
model = model.to(dev).eval()

store = {}
model.layer4.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))

cfg = laser_eyes()
photos, labels, names, pnet, rfull, rpart, cams = [], [], [], [], [], [], []
for i in te:
    name, lab, path = items[i]
    f = cv2.imread(path)
    x = torch.from_numpy(prepare(f)).to(dev)
    x.requires_grad_(False)
    out = model(x)
    act = store["a"]
    act.retain_grad()
    prob = torch.softmax(out, 1)[0, 1]
    model.zero_grad()
    out[0, 1].backward()
    w = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * act).sum(1))[0].detach().cpu().numpy()
    s = perceive(f, cfg)
    photos.append(f); labels.append(lab); names.append(name)
    pnet.append(float(prob)); rfull.append(float(s.blocked)); rpart.append(float(max(s.sides)))
    cams.append(cam)
np.savez_compressed(os.path.join(HERE, "snaps", "eval.npz"), photos=np.stack(photos), labels=np.array(labels),
                    names=np.array(names), p_net=np.array(pnet), rule_full=np.array(rfull),
                    rule_part=np.array(rpart), cams=np.stack(cams),
                    log=np.array(open(os.path.join(HERE, "train.log")).read()))
print("saved", len(te), "test photos")
