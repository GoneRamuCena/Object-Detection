import cv2


# 0 for default laptop web camera
# cap = cv2.VideoCapture(1)


# Threshold for class detection
thres = 0.62


classNames = []
classFile = "coco.names"

with open(classFile,"rt") as f:
    classNames = f.read().rstrip('\n').split("\n")


configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
weightsPath = "frozen_inference_graph.pb"

net = cv2.dnn_DetectionModel(weightsPath,configPath)
net.setInputSize(320,320)
net.setInputScale(1.0/127.5)
net.setInputMean((127.5,127.5,127.5))
net.setInputSwapRB(True)



def getObjects(img,draw = True,objects = []):

    # here lower the nmsthreshold value better will be the result as sir said.
    classIds, confs, bbox = net.detect(img,confThreshold = thres,nmsThreshold = 0.2)
    # print(classIds,confs,bbox)

    if len(objects) == 0 : objects = classNames
    objectInfo = []
    if len(classIds) != 0 :
        for classId, confidence, box in zip(classIds.flatten(),confs.flatten(),bbox):

            className = classNames[classId-1]
            
            if className in objects:
                objectInfo.append([box,className])

                if (draw) :
                    cv2.rectangle(img,box,color=(0,255,0),thickness=2)
                    cv2.putText(img,className.upper(),(box[0]+10,box[1]+30),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),thickness=2)
                    cv2.putText(img,str(round(confidence*100,2)),(box[0]+200,box[1]+30),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),thickness=2)
            
    return img,objectInfo


if __name__ == "__main__":

    # desired camera resolution.
    cap.set(3,640)
    cap.set(4,480)
    # cap.set(10,70)

    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)
        

        if not success:
            break

        result,objectInfo = getObjects(img,draw=False )
        print(objectInfo)

        img = cv2.resize(img,(700,700))
        cv2.imshow("Image",img)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


    cap.release()
    cv2.destroyAllWindows()