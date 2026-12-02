from processingImage import loadImages, displayMyImages, convert_Grayscale, convert_RGB
from segmentation import otsuThreshold, morphologicalAssesment, isolateLargestRegion, resizePrep, GrabCutMask
from cleanImage import gammaCorrection, bilateralFiltering, testCuttingShadows
from matplotlib import pyplot as plt

#load in the images
myImage_files = [
	('data/my_photos/longsleeve_01.jpg', "Long Sleeve - One"),
	('data/my_photos/tanktop_01.jpg', "Tank Top - One"),
	('data/my_photos/tanktop_02.jpg', "Tank Top - Two"),
]

"""display personal images"""
myImages = loadImages(myImage_files)
myImagesGray = convert_Grayscale(myImages)
myImagesRGB = convert_RGB(myImages)
#displayMyImages(myImages)
#otsuThreshold(myImages)

"""Maybe there needs to be steps regardless of the image"""
"""1. (remove shadows)"""
noShadowImg = testCuttingShadows(myImages)
"""2. Frequency & Spatial Filtering (remove background texture)"""
"""? which works better Bilateral filtering or Gaussian blur"""
""""Bilateral Filtering + Otsu removes background texture very well
	Note: it does not work well with shadows being in the image"""
#myBLFImages = bilateralFiltering(myImages)
maskDrafts = otsuThreshold(noShadowImg) #returns tuples (img, names)

"""3. Morphology clean up of binary mask"""
cleanedMasks = morphologicalAssesment(maskDrafts) #got as close as possible, some decay on tank straps

"""4. Keep the largest region (blob detection?)"""
masks = isolateLargestRegion(cleanedMasks)

"""5. Resize and GrabCut"""
ImgwMask = resizePrep(myImagesRGB, masks) #returns tuple (img, mask, name)
GC_masks = GrabCutMask(ImgwMask)

fig, axes = plt.subplots(1, 3)
for ax, (clean, largest, name) in zip(axes, GC_masks):
	ax.imshow(clean, cmap="gray")
	ax.set_title("clean")
	ax.axis("off")
plt.tight_layout()
plt.show()
