import cv2
import numpy as np
from matplotlib import pyplot as plt
from processingImage import convert_Grayscale, convert_RGB, displayMyImages

#Otsu Thresholding - converting the images to binary B&W
#for -> uneven lighting & automatic threshold value
def otsuThreshold(myImages):
	"""Returns binary image: (ReturnedImg, name)"""

	myGrayImages = []
	for i, (img, name) in enumerate(myImages):
		gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
		_, imgThres = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
		flippedImgThres = imgFlip(imgThres)

		myGrayImages.append((flippedImgThres, name))

	return	myGrayImages

#This is a tool used after Thresholding
#for Morphological changes the garment needs to be white and background black for consistency
def imgFlip(mask):
	border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
	if np.mean(border == 255) > 0.5:
		mask = cv2.bitwise_not(mask)
	return mask



#note: looking at the state of the binary masks I currently have I belive I need to dilate the foreground
#		which is mathematically equivalent to eroding the background
#		technically we do want to erode away the white dots in the background
"""idea: could we generalize the kernel size based on how much the image histogram strays from the two thresholds
		ie: they have a lot of noise, or if they dont stray then they stay in their spots"""
def morphologicalAssesment(myImages):
	"""Cleans the binary image: Returns list[(CleanedImg, name),...]"""
	cleanedImages = []
	smallKernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)) #5X5 kernel
	largeKernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
	for i, (img, name) in enumerate(myImages):
		openedImg = opening(img, largeKernel)
		cleanedImg = closing(openedImg, smallKernel)
		cleanedImages.append((cleanedImg, name))
	return cleanedImages

#Erodes->dilates (removes small foreground texture and smooths edges)
def opening(myImage, kernel):
	myImageOpened = cv2.morphologyEx(myImage, cv2.MORPH_OPEN, kernel)
	return myImageOpened

#Dilates->erodes (fill small holes and bridge gaps)
def closing(myImage, kernel):
	myImageClosed = cv2.morphologyEx(myImage, cv2.MORPH_CLOSE, kernel)
	return myImageClosed



#Keep Largest region
#mask must be binary
def isolateLargestRegion(binaryMasks):
	"""Finds the object from clean binary image: Returns list[(MaskImg, name),...]"""
	cleanMask = []
	for i, (mask, name) in enumerate(binaryMasks):
		#contour - the boundry of white region 
		#	stored as list of (x, y) around contour edge
		contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
		largest = max(contours, key=cv2.contourArea)
		
		clean = np.zeros_like(mask)
		cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
		cleanMask.append((clean, name))
	return cleanMask



#tool to resize 
def resizePrep(myImages, myMasks):
	resizedImgs = []
	for i, ((img, name), (mask, _)) in enumerate(zip(myImages, myMasks)):
		scale = 1600 / max(img.shape[:2])
		img_small  = cv2.resize(img,  None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
		mask_small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
		resizedImgs.append((img_small, mask_small, name))
	return resizedImgs

#grabCut implementation
def GrabCutMask(ImgwMask):
	"""GrabCut finds binary mask of image: Returns list[(BinaryImg, OutlineArr, name)]"""
	GC_masks = []
	for i, (img, mask, name) in enumerate(ImgwMask):
		gc_mask = np.where(mask == 255, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
		bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
		cv2.grabCut(img, gc_mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
		final = np.where((gc_mask == cv2.GC_FGD)|(gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

		contours, _ = cv2.findContours(final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
		largest = max(contours, key=cv2.contourArea)
		clean = np.zeros_like(final)
		cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
		GC_masks.append((clean, largest, name))
	return GC_masks



def watershed(myImages):
	myImages_RGB = convert_RGB(myImages)
	myImages_gray = convert_Grayscale(myImages)

