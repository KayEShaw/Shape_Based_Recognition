import cv2
import numpy as np
from matplotlib import pyplot as plt


	#loading in the images then appending them onto the imported list
def loadImages(myImage_files):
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