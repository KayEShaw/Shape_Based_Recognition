import cv2
import os
import numpy as np
from matplotlib import pyplot as plt
from processingImage import convert_RGB, convert_HSV

#used to fix shadows in image
#takes input of individual photo
def gammaCorrection(myImage, gamma = 1.0):
	inv_gamma = 1.0 / gamma
	table = np.array([
		((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)
	]).astype("uint8")
	gammaImg = cv2.LUT(myImage, table)
	return gammaImg

	"""
	img = cv2.imread("input.jpg")
	brightened = adjust_gamma(img, gamma=1.5)
	darkened = adjust_gamma(img, gamma=0.5) """

#smooth texture in background and emphasize edge
def bilateralFiltering(myImages):
	myImages_RGB = convert_RGB(myImages)
	myBLFImages = []
	for i, (img, name) in enumerate(myImages_RGB):
		imgFilter = cv2.bilateralFilter(img, -1, 100, 50)
		myBLFImages.append((imgFilter, name))
	return myBLFImages

def testCuttingShadows(myImages):
	myImages_HSV = convert_HSV(myImages)
	myCleanImages = []
	for i, (img, name) in enumerate(myImages_HSV):
		h, s, v = cv2.split(img)

		"""
		# Plot 1: Original image
		axes[0].imshow(h)
		axes[0].set_title("Hue")
		axes[0].axis("off")

		# Plot 2: Pixel intensity histogram
		axes[1].imshow(s)
		axes[1].set_title("Saturation")
		axes[1].axis("off")

		# Plot 3: Resulting binary mask
		axes[2].imshow(v)
		axes[2].set_title("Value")
		axes[2].axis("off")

		plt.tight_layout()
		plt.show()"""

		flat_v = np.full_like(v, 255)
		# Merge H, S, and the shadow-free V back together
		hsv_no_shadow = cv2.merge([h, s, flat_v])
		bgr_no_shadow = cv2.cvtColor(hsv_no_shadow, cv2.COLOR_HSV2BGR)
		myCleanImages.append((bgr_no_shadow, name))
	return myCleanImages

def backgroundDifference(myImages, k=3):
	distImages = []
	for myImg, name in myImages:
		blur = cv2.GaussianBlur(myImg, (15, 15), 0)
		lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

		border = np.concatenate([lab[:20].reshape(-1, 3), lab[-20:].reshape(-1, 3), 
		                         lab[:, :20].reshape(-1, 3), lab[:, -20:].reshape(-1, 3)])

		criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
		_, _, centers = cv2.kmeans(border, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS) #uses k means to average multiple background colors

		dists = [np.linalg.norm(lab - c, axis=2) for c in centers] #computes every pixels distance to the three background colors
		dist = np.min(dists, axis=0)

		dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)  # histogram normalization
		distImages.append((dist, name))
	return distImages