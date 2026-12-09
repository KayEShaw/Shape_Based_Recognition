import json
import cv2
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

#Load a template in 
ROOT = Path(__file__).resolve().parents[1]  #goes two directories up from current directory
TEMPLATE_DIR = ROOT / "templates"

def loadTemplate(className):
    """helper tool for retrieving template: Returns (N, 2) array of corner names and points"""
    with open (TEMPLATE_DIR / f"{className}.json") as f:
        t = json.load(f)    #raw json text
    return t["names"], np.array(t["pts"], dtype=np.float32)

def loadAligned(folder):
    """Loads each saved aligned mask, finds outline: Returns list[(mask, contour, name)]"""
    aligned = []
    for p in sorted(Path(folder).glob("*.png")):
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key = cv2.contourArea).reshape(-1, 2).astype(np.float32)
        aligned.append((mask, contour, p.stem))
    return aligned


def resampleOutline(pts, n=300):
    """Makes the template and contour have same number of points"""
    loop = np.vstack([pts, pts[:1]])
    seg = np.diff(loop, axis=0) #edge vectors
    seg_len = np.hypot(seg[:, 0], seg[:, 1])    #edge lengths
    dist = np.concatenate([[0], np.cumsum(seg_len)]) #dist[i] is how far along the outline point(i) is
                                                    #^ dist[-1] is the total perimeter
    targets = np.linspace(0, dist[-1], n, endpoint=False)
    x = np.interp(targets, dist, loop[:, 0])
    y = np.interp(targets, dist, loop[:, 1])
    return np.column_stack([x, y]).astype(np.float32)

def rotatePts(pts, deg, center):
    rot = cv2.getRotationMatrix2D(center, deg, 1.0)
    return pts @ rot[:, :2].T + rot[:, 2]

def placeOnContour(outline, corners, contour):
    s = np.sqrt(cv2.contourArea(contour) / cv2.contourArea(outline))
    cen_out = outline.mean(axis = 0)
    cen_con = contour.mean(axis = 0)
    outline = (outline - cen_out) * s + cen_con
    corners = (corners - cen_out) * s + cen_con
    return outline.astype(np.float32), corners.astype(np.float32)

#Iterative Closest Point
#score the alignment
def ICP(outline, corners, contour, iters=50, full_affine = False):
    tree = cKDTree(contour)
    prev_err = np.inf
    for _ in range(iters):
        dists, idx = tree.query(outline)
        if full_affine:
            M, _=cv2.estimateAffine2D(outline, contour[idx])
        else:
            M, _=cv2.estimateAffinePartial2D(outline, contour[idx])
        if M is None:
            break
        outline = outline @ M[:, :2].T + M[:, 2]
        corners = corners @ M[:, :2].T + M[:, 2]
        err = dists.mean()
        if abs(prev_err - err) < 0.01:
            break
        prev_err = err
    return outline.astype(np.float32), corners.astype(np.float32)

def fitScore(outline, contour):
    d1, _= cKDTree(contour).query(outline)
    d2, _= cKDTree(outline).query(contour)
    return (d1.mean() + d2.mean())/2

def fitAllTemplates(contour, classNames, n=300, full_affine = False):
    contour = resampleOutline(contour, n)
    cv2.setRNGSeed(0)
    results = []
    for path in sorted(TEMPLATE_DIR.glob("*.json")):
        template_id = path.stem
        cls = template_id.split("_")[0]
        names, corners = loadTemplate(template_id)
        outline = resampleOutline(corners, n)
        best = None
        for deg in (0, 90, 180, 270):
            c = tuple(float(v) for v in outline.mean(axis = 0))
            o_rot = rotatePts(outline, deg, c).astype(np.float32)
            k_rot = rotatePts(corners, deg, c).astype(np.float32)
            o_rot, k_rot = placeOnContour(o_rot, k_rot, contour)
            o_fit, k_fit = ICP(o_rot, k_rot, contour, full_affine=full_affine)
            score = fitScore(o_fit, contour)
            if best is None or score < best["score"]:
                best = {"class": cls, "score": score, "outline": o_fit,
                        "corners": k_fit, "names": names}
        results.append(best)
    tree = cKDTree(contour)
    for r in results:
        _, idx = tree.query(r["corners"])
        r["corners"] = contour[idx]
    results.sort(key=lambda r: r["score"])
    return results


