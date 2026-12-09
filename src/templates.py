import numpy as np
import matplotlib.pyplot as plt
import cv2
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / "templates"

def collectTemplate(maskPath, className, corner_names):
    mask = cv2.imread(maskPath, cv2.IMREAD_GRAYSCALE)
    plt.imshow(mask)
    plt.title(f"Click in order: {", ".join(corner_names)}")
    pts = plt.ginput(n=len(corner_names), timeout = 0)
    plt.close()

    with open(TEMPLATE_DIR / f"{className}.json", "w") as f:
        json.dump({"names": corner_names, "pts": pts}, f, indent=2)

def loadTemplate(template_id):
    with open(TEMPLATE_DIR / f"{template_id}.json") as f:
        t = json.load(f)
    return t["names"], np.array(t["pts"], dtype=np.float32)

collectTemplate("data/aligned_masks/tank_top_13.png", "tanktop_13", 
                ["neck center", "neck dip L", "strap in L", "shoulder L", "armhole L", "armpit L", "hem L", 
                 "hem R", "armpit R", "armhole R", "shoulder R", "strap in R", "neck dip R"])


"""Long Sleeve :"neck L", "shoulder L", "cuff L top", "cuff L bottom", "armpit L", "hem L", "hem R", "armpit R", "cuff R bottom",  "cuff R top", "shoulder R", "neck R" """

"""Tank Top :"neck center", "neck dip L", "strap in L", "shoulder L", "armhole L", "armpit L", "hem L", "hem R", "armpit R", "armhole R", "shoulder R", "strap in R", "neck dip R" """