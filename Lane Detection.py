import cv2
import numpy as np
import imutils

camera = cv2.VideoCapture('test_video_02.mp4')

def grab_frame(camera):
	ret, frame = camera.read()
	return frame

def snip_image(img):
	snip = img[(img.shape[0] - 300):(img.shape[0] - 50), (0):(img.shape[1])]
	return snip

def mask_image(img):
	mask = np.zeros((img.shape[0], img.shape[1]), dtype="uint8")
	pts = np.array([[90, img.shape[0] - 25], [90, img.shape[0] - 35], [img.shape[1] / 2 - 30, 100], [img.shape[1] / 2 + 30, 100], [img.shape[1] - 90, img.shape[0] - 35], [img.shape[1] - 90, img.shape[0] - 25]], dtype=np.int32)
	cv2.fillConvexPoly(mask, pts, 255)
	cv2.imshow("Mask", mask)
	masked = cv2.bitwise_and(img, img, mask=mask)
	return masked

def thres_image(img):
	hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

	yellowLower = np.array([0, 45, 160])
	yellowUpper = np.array([255, 255, 255])
	whiteLower = np.array([30, 0, 50])
	whiteUpper = np.array([255, 255, 150])

	yellow_mask = cv2.inRange(hsv, yellowLower, yellowUpper)
	white_mask = cv2.inRange(hsv, whiteLower, whiteUpper)
	full_mask = cv2.bitwise_or(yellow_mask, white_mask)
	frame = cv2.bitwise_or(gray, full_mask)
	thres = 100
	thresholded = cv2.threshold(frame, thres, 255, cv2.THRESH_BINARY)[1]

	return thresholded

def blur_image(img):
	return cv2.GaussianBlur(img, (21, 21), 0)

def edge_image(img):
	return cv2.Canny(img, 30, 150)

if __name__== "__main__":
	while True:
		frame = grab_frame(camera)
		cv2.imshow("Original Frame", frame)

		snip = snip_image(frame)
		cv2.imshow("Snip", snip)

		masked = mask_image(snip)
		cv2.imshow("Masked", masked)

		thresholded_image = thres_image(masked)
		cv2.imshow("Thresholded", thresholded_image)

		blurred = blur_image(thresholded_image)
		cv2.imshow("Blurred", blurred)

		edged = edge_image(blurred)
		cv2.imshow("Edged", edged)

		if cv2.waitKey(25) & 0xFF == ord('q'):
			break
