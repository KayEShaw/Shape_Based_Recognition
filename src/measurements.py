import numpy as np

def measureGarment(best):
    names = best["names"]
    pts = best["corners"]

    def get(label):
        return pts[names.index(label)]

    def dist(a, b):
        return float(np.hypot(*(a - b)))

    sleeves = []
    for side in ("L", "R"):
        if f"cuff {side} top" in names:
            sleeves.append(dist(get(f"shoulder {side}"), get(f"cuff {side} top")))
        else:
            sleeves.append(0.0)
    sleeve_len = float(np.mean(sleeves))

    shoulder_mid = (get("shoulder L") + get("shoulder R")) / 2
    hem_mid = (get("hem L") + get("hem R")) / 2
    torso_len = dist(shoulder_mid, hem_mid)

    chest_width = dist(get("armpit L"), get("armpit R"))

    return {
        "sleeve_len": sleeve_len,
        "torso_len": torso_len,
        "chest_width": chest_width,
        "sleeve_ratio": sleeve_len/torso_len,
        "width_ratio": chest_width/torso_len,
    }

def maskLooksOK(mask, min_frac=0.01, max_frac=0.5, margin=5):
    h, w = mask.shape
    frac = np.count_nonzero(mask) / (h * w)                                      # 1
    if frac < min_frac or frac > max_frac:
        return False, f"area {frac:.1%}"
    edges = np.concatenate([mask[:margin].ravel(), mask[-margin:].ravel(),
                            mask[:, :margin].ravel(), mask[:, -margin:].ravel()])  # 2
    if np.any(edges == 255):
        return False, "touches border"
    return True, "ok"