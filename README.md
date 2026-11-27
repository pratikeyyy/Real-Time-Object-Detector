# 🎯 Real-Time Object Detector

> A high-performance real-time object detection system built using **YOLOv8**, **ByteTrack**, and **OpenCV** for accurate multi-object detection and tracking.

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

---

## 🌐 Live web demo

`app.py` is a Gradio web demo: upload an image (or a short video) and it
draws detection boxes on it. Run it locally with:

```bash
pip install -r requirements.txt
python app.py
```

then open http://localhost:7860

> **Honest label:** this demo runs a **pretrained YOLOv8n model** (COCO 80
> everyday classes: person, car, bus, dog, …). There is **no custom
> helmet / PPE / safety-gear training** in this repo — no training code,
> no dataset, no trained weights — so it cannot detect helmets or safety
> jackets. It is a generic object detection demo, not a PPE checker.

### Deploying it free

- **Hugging Face Spaces (free CPU):** create a Space with SDK `Gradio`,
  upload `app.py`, `requirements.txt` and the `examples/` folder.
  Needs a Hugging Face account + token.
- **Render (free tier):** `render.yaml` in this repo defines the service —
  connect the repo in the Render dashboard. Needs a Render account.

---

## 📌 Overview

**Real-Time Object Detector** is a computer vision application capable of detecting and tracking multiple objects from a webcam or video stream in real time.

Powered by **YOLOv8** for object detection and **ByteTrack** for robust object tracking, the application delivers fast and accurate performance suitable for surveillance, traffic monitoring, smart automation, and AI-based vision systems.

---

## ✨ Features

- 🎥 Real-time webcam object detection
- 🎯 Multi-object detection
- 📍 ByteTrack object tracking
- ⚡ High-speed inference
- 🖥️ Simple Python interface
- 📦 Easy to run locally
- 🚀 Modular project structure

---

## 🛠️ Tech Stack

- Python
- OpenCV
- Ultralytics YOLOv8
- ByteTrack
- NumPy

---

## 📸 Screenshots

### 🏠 Home Screen

![Home](screenshot_1.jpg)

### 🎯 Object Detection

![Detection](screenshot_2.jpg)

### 📊 Detection Result

![Result](screenshot_3.jpg)

## 📂 Project Structure

```text
Real-Time-Object-Detector/
│
├── detector.py
├── main.py
├── utils.py
├── requirements.txt
├── home.png
├── result.png
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/pratikeyyy/Real-Time-Object-Detector.git

cd Real-Time-Object-Detector

pip install -r requirements.txt

python main.py
```

---

## 🚀 Applications

- Smart Surveillance
- Traffic Monitoring
- Retail Analytics
- Security Systems
- AI Vision Projects
- Smart City Solutions

---

## 📈 Future Improvements

- Custom YOLO model support
- GPU optimization
- Video file detection
- Object counting
- Face recognition integration
- Web deployment

---

## 👨‍💻 Author

**Pratik Kumar**

GitHub: https://github.com/pratikeyyy

---

⭐ If you found this project useful, consider giving it a Star.
