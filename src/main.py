from processingImage import loadImages and displayMyImages

#load in the images
myImage_files = [
	('data/my_photos/longsleeve_01.jpg', "Long Sleeve - One"),
	('data/my_photos/tanktop_01.jpg', "Tank Top - One"),
	('data/my_photos/tanktop_02.jpg', "Tank Top - Two"),
]

#display personal images
myImages = loadImages(myImage_files)
displayMyImages(myImages)
