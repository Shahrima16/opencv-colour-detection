import cv2

# Open the external USB webcam
camera = cv2.VideoCapture(0)

# Check if the camera opened
if not camera.isOpened():
    print("Could not open the external webcam.")
    print("Try changing VideoCapture(1) to VideoCapture(0) or VideoCapture(2).")
    exit()

print("External webcam connected successfully!")
print("Press Q to quit.")

while True:

    # Capture a frame
    ret, frame = camera.read()

    if not ret:
        print("Could not read frame from webcam.")
        break

    # Display the camera feed
    cv2.imshow("External Webcam", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam
camera.release()

# Close the OpenCV window
cv2.destroyAllWindows()