import cv2
# Try different device indexes (0, 1, 2, etc.) if 0 doesn't work
# The correct index depends on how the VDI sees the camera
cap = cv2.VideoCapture(0)

# Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open video stream or file")
    # A common issue on VDI is that the first few frames might be empty;
    # sometimes a small delay or retry logic can help
    exit()
while True:
     # Read frame-by-frame
 ret, frame = cap.read()
 if not ret:
  print("Can't receive frame (stream end?). Exiting ...")
 break
 gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
 edges = cv2.Canny(gray,100,200)
 cv2.imshow("Edge Camera",edges)
 if cv2.waitKey(1) & 0xFF ==27:
  print("Exiting ...")
  break
cap.release()
cv2.destroyAllWindows()