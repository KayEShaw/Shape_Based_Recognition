import numpy as np
import matplotlib.pyplot as plt
import cv2
import json

def collectTemplate(maskPath, className, corner_names):
    mask = cv2.imread(maskPath, cv2.IMREAD_GRAYSCALE)
    plt.imshow(mask)
    plt.title(f"Click in order: {"\n, ".join(corner_names)}")
    pts = plt.ginput(n=len(corner_names), timeout = 0)
    plt.close()

    with open(f"finalProject/templates/{className}.json", "w") as f:
        json.dump({"names": corner_names, "pts": pts}, f, indent=2)

def loadTemplate(className):
    with open(f"finalProject/data/templates/{className}.json") as f:
        t = json.load(f)
    return t["names"], np.array(t["pts"], dtype=np.float32)

collectTemplate("finalProject/data/aligned_masks/tank_top_01.png", "tanktop", 
                ["neck center", "neck dip L", "strap in L", "shoulder L", "armhole L", "armpit L", "hem L",
                 "hem R", "armpit R", "armhole R", "shoulder R", "strap in R", "neck dip R"])