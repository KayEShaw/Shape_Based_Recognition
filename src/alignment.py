import cv2
import os
import numpy as np
from pathlib import Path
"""Positioning of garments:
Position: middle of photo
Rotation: neckline pointed up
Size:
*take the mask and contour and move it to position
"""
ROOT = Path(__file__).resolve().parents[1]          # the finalProject folder
alignment = ROOT / "data" / "aligned_masks"

def getAlignment(clean):
    """Finds the alignment points of image: Returns (centerX, centerY, angle)"""
    #get center of object in image
    M = cv2.moments(clean, binaryImage=True)

    cx = M["m10"] / M["m00"] #m10 is the sum of x coordinates; m00 the area
    cy = M["m01"] / M["m00"] #m01 is the sum of y coordinates; m00 the area

    #mu20(horizontal reach), mu02(vertical reach), mu11(angle of tilt) - the central moments, describe how the shape spreads 
    # out horizontally, vertically and diagonally; they give the main axis angle
    angle = 0.5 * np.degrees(np.arctan2(2 * M["mu11"], M["mu20"] - M["mu02"]))

    return (cx, cy, angle)


os.makedirs("finalProject/data/aligned_masks", exist_ok=True)

def fixAlignment(GC_masks):
    """Aligns the image: Returns list[(alignedMask, alignedContour, name)]"""
    rotatedImages = []
    for clean, largest, name in GC_masks:
        cx, cy, angle = getAlignment(clean)
        centroid = (cx, cy)

        #rotate around the centroid to neckline facing upright
        #IMPORTANT - for this case all images will be rotated by a set degree (based on the photos I took)
        #the idea would be the user would be instructed of how to format their photo to insure their photos work with the manipulation
        pts = largest.reshape(-1, 2).astype(np.float32)
        rot_mat = cv2.getRotationMatrix2D((cx, cy), -90, 1.0)
        rot = pts @ rot_mat[:, :2].T + rot_mat[:, 2]    #rotated the contour points

        pad, fixedHeight = 20, 400
        rot -= rot.min(axis = 0)
        rot *= fixedHeight / rot[:, 1].max()
        rot += pad

        h = int(rot[:, 1].max()) + pad
        w = int(rot[:, 0].max()) + pad
        aligned_mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(aligned_mask, [rot.astype(np.int32).reshape(-1, 1, 2)], -1, 255, cv2.FILLED)

        cv2.imwrite(f"{alignment}/{name}.png", aligned_mask)
        rotatedImages.append((aligned_mask, rot, name))
    return rotatedImages
