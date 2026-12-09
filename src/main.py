from processingImage import loadImages, displayMyImages, showMaskGrid
from segmentation import otsuThreshold, morphologicalAssesment, isolateLargestRegion, resizePrep, GrabCutMask
from cleanImage import gammaCorrection, bilateralFiltering, testCuttingShadows, backgroundDifference
from alignment import fixAlignment
from templateFitting import fitAllTemplates, loadAligned, TEMPLATE_DIR
from measurements import measureGarment, maskLooksOK
from matplotlib import pyplot as plt
import numpy as np
import math
from pathlib import Path

#load in the images
ROOT = Path(__file__).resolve().parents[1]          # the finalProject folder
photo_dir = ROOT / "data" / "my_photos"
myImage_files = [(str(p), p.stem) for p in sorted(photo_dir.iterdir())
                 if p.suffix.lower() in (".jpg", ".jpeg")]
print("looking in:", photo_dir, "| found:", len(myImage_files))

RERUN_SEGMENTATION = False
"""display personal images"""
if RERUN_SEGMENTATION:
    myImages = loadImages(myImage_files)
    masks, method_used = [], {}
	
    for img, name in myImages:
    	# ---- Option One: background difference ----
        diffImg = backgroundDifference([(img, name)])                       # Segment the image based on the difference between garment and background
        draft = otsuThreshold(diffImg)						#returns tuples (img, names)
        cleaned = morphologicalAssesment(draft)				#got as close as possible, some decay on tank straps
        mask, _ = isolateLargestRegion(cleaned)[0]                    
        ok, why = maskLooksOK(mask)                                   

        if ok:
            method_used[name] = "background diff"

    	# ---- Option Two: only if step 1 failed, try saturation ----
        else:
            print(f"{name}: background diff failed ({why}), trying saturation")
            satImg = testCuttingShadows([(img, name)])                
            draft = otsuThreshold(satImg)
            cleaned = morphologicalAssesment(draft)
            mask, _ = isolateLargestRegion(cleaned)[0]
            ok, why = maskLooksOK(mask)                               

            if ok:
                method_used[name] = "saturation"
            else:
                method_used[name] = f"FAILED ({why})"
                print(f"{name}: saturation also failed ({why})")

        masks.append((mask, name))                                    

    print(method_used)

    ImgwMask = resizePrep(myImages, masks)					#returns tuple (img, mask, name)
    GC_masks = GrabCutMask(ImgwMask)

    aligned = fixAlignment(GC_masks) 					#returns (aligned_mask, rot, name)

    items = [(img, largest, name)
         for (img, _, name), (_, largest, _) in zip(ImgwMask, GC_masks)]

    for cls in ["long_sleeve", "short_sleeve", "tank_top"]:
        group = [it for it in items if it[2].startswith(cls)]
        showMaskGrid(group, cls, save_path=ROOT / "results" / f"masks_{cls}.png")

else:
    aligned = loadAligned(ROOT / "data" / "aligned_masks")


CLASSES = ["longsleeve", "shortsleeve", "tanktop"]

def trueClass(name):                                                   # A
    return name.rsplit("_", 1)[0].replace("_", "")

templateSources = {p.stem for p in TEMPLATE_DIR.glob("*.json")}        # B
tests = [(m, rot, name) for (m, rot, name) in aligned
         if f"{trueClass(name)}_{name.rsplit('_', 1)[1]}" not in templateSources]
print(f"testing {len(tests)} photos ({len(aligned) - len(tests)} used as templates)")

# ---- fit every test photo ----
all_results = []
for aligned_mask, rot, name in tests:
    results = fitAllTemplates(rot, CLASSES)                            # C
    best = results[0]
    all_results.append((name, best, aligned_mask))

    perClass = {}                                                      # D
    for r in results:
        perClass[r["class"]] = min(r["score"], perClass.get(r["class"], math.inf))
    mark = "OK" if best["class"] == trueClass(name) else "XX"
    print(f"{mark} {name:16} " + "  ".join(f"{c}: {s:.1f}" for c, s in perClass.items()))

# ---- accuracy + confusion matrix ----
idx = {c: i for i, c in enumerate(CLASSES)}                            # E
confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
for name, best, _ in all_results:
    confusion[idx[trueClass(name)], idx[best["class"]]] += 1

correct = np.trace(confusion)                                          # F
print(f"\naccuracy: {correct}/{len(all_results)} = {correct / len(all_results):.0%}")
print("rows = true class, columns = predicted")
print(" " * 12 + "".join(f"{c:>12}" for c in CLASSES))
for c in CLASSES:
    print(f"{c:>12}" + "".join(f"{n:>12}" for n in confusion[idx[c]]))

# ---- one grid of fits per class ----
for cls in CLASSES:
    group = [r for r in all_results if trueClass(r[0]) == cls]
    cols = 6
    rows = math.ceil(len(group) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, best, aligned_mask) in zip(axes.flat, group):
        ax.imshow(aligned_mask, cmap="gray")
        loop = np.vstack([best["outline"], best["outline"][:1]])       # G
        ax.plot(loop[:, 0], loop[:, 1], color="red", linewidth=1.5)
        ax.scatter(best["corners"][:, 0], best["corners"][:, 1], color="cyan", s=10)
        color = "green" if best["class"] == cls else "red"             # H
        ax.set_title(f"{name}\n→ {best['class']} ({best['score']:.1f}px)",
                     fontsize=8, color=color)
    fig.suptitle(f"ICP fits: {cls}")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / f"icp_{cls}.png", dpi=150)
    plt.show()

# ---- measurements ----
for name, best, _ in all_results:
    m = measureGarment(best)
    print(f"{name:16} " + "  ".join(f"{k}: {v:.2f}" for k, v in m.items()))



"""#temporary
aligned = loadAligned(ROOT / "data" / "aligned_masks")
#temporary
CLASSES = ["tanktop", "longsleeve"]


all_results = []

fig, axes = plt.subplots(1, len(aligned), figsize = (14, 5))
for ax, (aligned_mask, rot, name) in zip(axes, aligned):
    
	results = fitAllTemplates(rot, CLASSES)
	best = results[0]
	all_results.append((name, best))
	print(name, {r["class"]: round(r["score"], 1) for r in results})
	ax.imshow(aligned_mask, cmap = "gray")
	loop = np.vstack([best["outline"], best["outline"][:1]])
	ax.plot(loop[:, 0], loop[:, 1], color = "red", linewidth = 1.5)
	ax.scatter(best["corners"][:, 0], best["corners"][:, 1], color = "cyan", s = 15)
	for (x, y), label in zip(best["corners"], best["names"]):
	    ax.text(x, y, label, color = "yellow", fontsize = 6)
	ax.set_title(f"{name}\nbest: {best['class']} ({best['score']:.1f}px)")
	ax.axis("off")
plt.tight_layout()
plt.show()

for name, best in all_results:
    m = measureGarment(best)
    print(f"{name:14} " + "  ".join(f"{k}: {v:.2f}" for k, v in m.items()))
    
"""


"""for i, _, _ in aligned:
    plt.imshow(i, cmap="gray")
    plt.show()

fig, axes = plt.subplots(1, len(aligned), figsize=(12, 5))
for ax, (aligned_mask, rot, name) in zip(axes, aligned):
    ax.imshow(aligned_mask, cmap="gray")
    ax.plot(rot[:, 0], rot[:, 1], color="red", linewidth=1)
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.show()"""
