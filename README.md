# Real-Time Object Detection using MobileNetSSD and OpenCV

This project demonstrates real-time object detection using a pre-trained MobileNetSSD deep learning model and OpenCV's DNN module. It captures video from a webcam and identifies objects in real-time with bounding boxes and labels.

## 🚀 Features

- Real-time object detection via webcam.
- Uses lightweight and fast MobileNetSSD.
- Displays object label and confidence score.
- Color-coded bounding boxes for different object classes.

## 🧠 Model Used

- **Model Architecture:** MobileNetSSD (Single Shot Detector)
- **Framework:** Caffe
- **Files Needed:**
  - `MobileNetSSD_deploy.prototxt` – defines the model architecture
  - `MobileNetSSD_deploy.caffemodel` – contains the pre-trained weights

## 📦 Requirements

Make sure the following Python libraries are installed:

```bash
pip install opencv-python imutils numpy
