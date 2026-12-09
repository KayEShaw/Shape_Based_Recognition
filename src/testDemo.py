"""demo.py - run the whole pipeline on ONE garment and show every stage.

Run from VS Code's play button (uses PHOTO below), or from the terminal:
    python3 src/demo.py tank_top_09
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt

from processingImage import loadImages
from segmentation import otsuThreshold, morphologicalAssesment, isolateLargestRegion, resizePrep, GrabCutMask
from cleanImage import backgroundDifference, testCuttingShadows
from alignment import fixAlignment
from templateFitting import fitAllTemplates, TEMPLATE_DIR
from measurements import measureGarment, maskLooksOK

# ---- settings ----
PHOTO = sys.argv[1] if len(sys.argv) > 1 else "long_sleeve_05"   # which garment to demo
CLASSES = ["longsleeve", "shortsleeve", "tanktop"]
ROOT = Path(__file__).resolve().parents[1]                         # the finalProject folder


def trueClass(name):
    """'long_sleeve_05' -> 'longsleeve'"""
    return name.rsplit("_", 1)[0].replace("_", "")


def roughMask(segImg, name):
    """Otsu -> morphology -> largest region, same chain as main.py"""
    draft = otsuThreshold([(segImg, name)])
    cleaned = morphologicalAssesment(draft)
    mask, _ = isolateLargestRegion(cleaned)[0]
    return mask


# ---- 0. load the photo ----
start = time.time()
path = ROOT / "data" / "my_photos" / f"{PHOTO}.jpg"
templateName = f"{trueClass(PHOTO)}_{PHOTO.rsplit('_', 1)[1]}"
if (TEMPLATE_DIR / f"{templateName}.json").exists():
    print(f"WARNING: {PHOTO} was used to make a template - pick a test photo for a fair demo")
img, name = loadImages([(str(path), PHOTO)])[0]
print(f"[0] loaded {PHOTO}  ({img.shape[1]}x{img.shape[0]})")

# ---- 1. segmentation: background difference, saturation if that fails ----
segImg = backgroundDifference([(img, name)])[0][0]
mask = roughMask(segImg, name)
ok, why = maskLooksOK(mask)
method = "background difference"
if not ok:
    print(f"    background difference failed ({why}) -> trying saturation")
    segImg = testCuttingShadows([(img, name)])[0][0]
    mask = roughMask(segImg, name)
    method = "saturation"
print(f"[1] segmentation: {method}")

# ---- 2. GrabCut refinement ----
ImgwMask = resizePrep([(img, name)], [(mask, name)])     # [(small_img, small_mask, name)]
GC = GrabCutMask(ImgwMask)                               # [(clean, largest, name)]
small = ImgwMask[0][0]
largest = GC[0][1]
print("[2] GrabCut done")

# ---- 3. alignment ----
aligned_mask, rot, _ = fixAlignment(GC)[0]
print("[3] aligned: neck up, 400 px tall")

# ---- 4. ICP template fitting ----
results = fitAllTemplates(rot, CLASSES)                  # sorted, lowest score first
bestPerClass = {}
for r in results:
    bestPerClass.setdefault(r["class"], r)               # first one seen = that class's best
best = results[0]
print("[4] ICP scores (mean px distance, lower = better):")
for cls in CLASSES:
    tag = "  <-- prediction" if cls == best["class"] else ""
    print(f"      {cls:12} {bestPerClass[cls]['score']:6.1f}{tag}")

# ---- 5. measurements from the landmarks ----
m = measureGarment(best)
print("[5] measurements: " + "  ".join(f"{k}: {v:.2f}" for k, v in m.items()))

correct = best["class"] == trueClass(PHOTO)
print(f"\nPREDICTION: {best['class']}   TRUE: {trueClass(PHOTO)}   "
      f"{'CORRECT' if correct else 'WRONG'}   ({time.time() - start:.1f} s)")

# ---- figure: every stage in one window ----
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
ax = axes.flat
for a in ax:
    a.axis("off")

ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax[0].set_title("1. input photo")

if segImg.ndim == 2:
    ax[1].imshow(segImg, cmap="gray")
else:
    ax[1].imshow(cv2.cvtColor(segImg, cv2.COLOR_BGR2RGB))
ax[1].set_title(f"2. {method}")

ax[2].imshow(mask, cmap="gray")
ax[2].set_title("3. Otsu + morphology + largest region")

pts = largest.reshape(-1, 2)
ax[3].imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
ax[3].plot(pts[:, 0], pts[:, 1], color="lime", linewidth=1.5)
ax[3].set_title("4. GrabCut outline")

ax[4].imshow(aligned_mask, cmap="gray")
ax[4].set_title("5. aligned (neck up, 400 px)")

for a, cls in zip(ax[5:], CLASSES):
    r = bestPerClass[cls]
    win = cls == best["class"]
    a.imshow(aligned_mask, cmap="gray")
    loop = np.vstack([r["outline"], r["outline"][:1]])
    a.plot(loop[:, 0], loop[:, 1], color="lime" if win else "red", linewidth=1.5)
    if win:
        a.scatter(r["corners"][:, 0], r["corners"][:, 1], color="cyan", s=15)
        for (x, y), label in zip(r["corners"], r["names"]):
            a.text(x, y, label, color="yellow", fontsize=6)
    a.set_title(f"6. {cls}: {r['score']:.1f} px" + ("  ✓ best" if win else ""),
                color="green" if win else "black")

fig.suptitle(f"{PHOTO}  →  predicted {best['class']} "
             f"({'correct' if correct else 'wrong'}; true: {trueClass(PHOTO)})", fontsize=14)
plt.tight_layout()
plt.savefig(ROOT / "results" / f"demo_{PHOTO}.png", dpi=150)
plt.show()
