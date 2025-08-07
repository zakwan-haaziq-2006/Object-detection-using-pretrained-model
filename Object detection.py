import numpy as np
import cv2
import imutils


prototxt="MobileNetSSD_deploy.prototxt"
model = "MobileNetSSD_deploy.caffemodel"

print("Loading Model....")
net = cv2.dnn.readNetFromCaffe(prototxt,model)
print("Model Loaded Successfully.....")

Classes = ["background",'AeroPlane',"bicycle","Bird","Boat","Bottle","Bus"
           ,"Car","Cat","Chair","cow","dining Table","dog","Horse","Motor Bike","person","Potted Plant","Sheep",
           "sofa","Train","Tv Monitor","Mobile"]


colors = np.random.uniform(0,255,size=(len(Classes),3))

conf_thresh = 0.2

print("Initialising the camera...")

cam = cv2.VideoCapture(0)

while True :
    _,img = cam.read()
    img = imutils.resize(img,width=1000)
    (h,w) = img.shape[:2]
    
    BlobResImg = cv2.resize(img,(300,300))
    blob = cv2.dnn.blobFromImage(BlobResImg,0.007843,(300,300),127.8)
    
    net.setInput(blob)
    
    detection = net.forward()
    
    det_shape = detection.shape[2]
    
    for i in np.arange(0,det_shape):
        confidence = detection[0,0,i,2]
        if confidence > conf_thresh :
            idx = int(detection[0,0,i,1])
            print("id : %d"%(idx))
            box = detection[0,0,i,3:7] * np.array([w,h,w,h])
            (stX,stY,enX,enY) = box.astype("int")
            
            cv2.rectangle(img,(stX,stY),(enX,enY),colors[idx],2)
            label = "{} : {}".format(Classes[idx],confidence*100)
            
            cv2.putText(img,label,(stX,stY),cv2.FONT_HERSHEY_COMPLEX,0.9,colors[idx],1)
            
    cv2.imshow("Object Detection",img)
    key = cv2.waitKey(10)
    if key == 27 :
        break
cam.release()
cv2.destroyAllWindows()