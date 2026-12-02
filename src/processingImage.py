import cv2
import numpy as np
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