from processingImage import loadImages, showMaskGrid
from cleanImage import testCuttingShadows, backgroundDifference
from segmentation import otsuThreshold, morphologicalAssesment, isolateLargestRegion, resizePrep, GrabCutMask
from measurements import maskLooksOK
from alignment import fixAlignment
from matplotlib import pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
myImage_files_LS = [
    ('data/my_photos/long_sleeve_01.jpg', "Long Sleeve - One"),
    ('data/my_photos/long_sleeve_02.jpg', "Long Sleeve - Two"),
	('data/my_photos/long_sleeve_03.jpg', "Long Sleeve - Three"),
	('data/my_photos/long_sleeve_04.jpg', "Long Sleeve - Four"),
    ('data/my_photos/long_sleeve_05.jpg', "Long Sleeve - Five"),
    ('data/my_photos/long_sleeve_06.jpg', "Long Sleeve - Six"),
	('data/my_photos/long_sleeve_07.jpg', "Long Sleeve - Seven"),
    ('data/my_photos/long_sleeve_08.jpg', "Long Sleeve - Eight"),
    ('data/my_photos/long_sleeve_09.jpg', "Long Sleeve - Nine"),
    ('data/my_photos/long_sleeve_10.jpg', "Long Sleeve - Ten"),
    ('data/my_photos/long_sleeve_11.jpg', "Long Sleeve - Eleven"),
    ('data/my_photos/long_sleeve_12.jpg', "Long Sleeve - Twelve"),
]
myImage_files_SS = [
    ('data/my_photos/short_sleeve_01.jpg', "Short Sleeve - One"),
    ('data/my_photos/short_sleeve_02.jpg', "Short Sleeve - Two"),
    ('data/my_photos/short_sleeve_03.jpg', "Short Sleeve - Three"),
    ('data/my_photos/short_sleeve_04.jpg', "Short Sleeve - Four"),
    ('data/my_photos/short_sleeve_05.jpg', "Short Sleeve - Five"),
    ('data/my_photos/short_sleeve_06.jpg', "Short Sleeve - Six"),
    ('data/my_photos/short_sleeve_07.jpg', "Short Sleeve - Seven"),
    ('data/my_photos/short_sleeve_08.jpg', "Short Sleeve - Eight"),
    ('data/my_photos/short_sleeve_09.jpg', "Short Sleeve - Nine"),
    ('data/my_photos/short_sleeve_10.jpg', "Short Sleeve - Ten"),
]
myImage_files_TT = [
    ('data/my_photos/tank_top_01.jpg', "Tank Top - One"),
    ('data/my_photos/tank_top_02.jpg', "Tank Top - Two"),
    ('data/my_photos/tank_top_03.jpg', "Tank Top - Three"),
    ('data/my_photos/tank_top_04.jpg', "Tank Top - Four"),
    ('data/my_photos/tank_top_05.jpg', "Tank Top - Five"),
    ('data/my_photos/tank_top_06.jpg', "Tank Top - Six"),
    ('data/my_photos/tank_top_07.jpg', "Tank Top - Seven"),
    ('data/my_photos/tank_top_08.jpg', "Tank Top - Eight"),
    ('data/my_photos/tank_top_09.jpg', "Tank Top - Nine"),
    ('data/my_photos/tank_top_10.jpg', "Tank Top - Ten"),
    ('data/my_photos/tank_top_11.jpg', "Tank Top - Eleven"),
    ('data/my_photos/tank_top_12.jpg', "Tank Top - Twelve"),
    ('data/my_photos/tank_top_13.jpg', "Tank Top - Thirteen"),
    ('data/my_photos/tank_top_14.jpg', "Tank Top - Fourteen"),
    ('data/my_photos/tank_top_15.jpg', "Tank Top - Fifteen"),
]

LS_Images = loadImages(myImage_files_LS)
SS_Images = loadImages(myImage_files_SS)
TT_Images = loadImages(myImage_files_TT)

#Automate Segmentaion
masks, method_used = [], {}

for img, name in TT_Images:
    # ---- Step 1: background difference ----
    diffImg = backgroundDifference([(img, name)])                       # 1
    draft = otsuThreshold(diffImg)
    cleaned = morphologicalAssesment(draft)
    mask, _ = isolateLargestRegion(cleaned)[0]                    # 2
    ok, why = maskLooksOK(mask)                                   # 3

    if ok:
        method_used[name] = "background diff"

    # ---- Step 2: only if step 1 failed, try saturation ----
    else:
        print(f"{name}: background diff failed ({why}), trying saturation")
        satImg = testCuttingShadows([(img, name)])                # 4
        draft = otsuThreshold(satImg)
        cleaned = morphologicalAssesment(draft)
        mask, _ = isolateLargestRegion(cleaned)[0]
        ok, why = maskLooksOK(mask)                               # 5

        if ok:
            method_used[name] = "saturation"
        else:
            method_used[name] = f"FAILED ({why})"
            print(f"{name}: saturation also failed ({why})")

    masks.append((mask, name))                                    # 6

print(method_used)

ImgwMask = resizePrep(TT_Images, masks)
GC_masks = GrabCutMask(ImgwMask)

aligned = fixAlignment(GC_masks) #returns (aligned_mask, rot, name)


fig, axes = plt.subplots(1, len(aligned), figsize=(12, 5))
for ax, (img, _, name) in zip(axes, aligned):
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{name}")
    ax.axis("off")
plt.tight_layout()
plt.show()
