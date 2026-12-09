import cv2
import numpy as np
import math
from matplotlib import pyplot as plt


	#loading in the images then appending them onto the imported list
def loadImages(myImage_files):
	myImages = []
	for i, (path, name) in enumerate(myImage_files):
		img = cv2.imread(path)
		if img is None:
			raise FileNotFoundError(f"Error loading {name} from {path}")
		myImages.append((img, name))
	return myImages

#display the images
def displayMyImages(myImages):
	for i, (img, name) in enumerate(myImages):
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		plt.imshow(img)
		plt.title(name)
		plt.show()


#tool to convert entire list of images to grayscale
def convert_Grayscale(myImages):
	myImages_gray = []
	for i, (img, name) in enumerate(myImages):
		img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
		myImages_gray.append((img, name))
	return myImages_gray

def convert_RGB(myImages):
	myImages_RGB = []
	for i, (img, name) in enumerate(myImages):
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		myImages_RGB.append((img, name))
	return myImages_RGB

def convert_HSV(myImages):
	myImages_HSV = []
	for i, (img, name) in enumerate(myImages):
		img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
		myImages_HSV.append((img, name))
	return myImages_HSV

def showMaskGrid(items, title, save_path=None, cols=6):
    """items: list of (img_bgr, contour, name)"""
    rows = math.ceil(len(items) / cols)                                   # 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5), squeeze=False)  # 2
    for ax in axes.flat:                                                  # 3
        ax.axis("off")
    for ax, (img, contour, name) in zip(axes.flat, items):               # 4
        pts = contour.reshape(-1, 2)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.plot(pts[:, 0], pts[:, 1], color="lime", linewidth=1)         # 5
        ax.set_title(name, fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)                                   # 6
    plt.show()