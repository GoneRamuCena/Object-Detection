import ObjectDetectorModule as obm
import cv2

# 0 for default laptop web camera
cap = cv2.VideoCapture(1)

# desired camera resolution.
cap.set(3,640)
cap.set(4,480)
# cap.set(10,70)

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    

    if not success:
        break

    result,objectInfo = obm.getObjects(img )
    print(objectInfo)

    img = cv2.resize(img,(700,700))
    cv2.imshow("Image",img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()