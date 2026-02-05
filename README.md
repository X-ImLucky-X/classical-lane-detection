# 🚗 Lane Detection using Machine Vision 

## 1) Project Brief Explanation

This project implements a **classical machine vision–based lane detection system** for road scenes captured using a forward-facing camera. The objective is to **identify and highlight road boundaries** and provide **visual navigation cues** (direction arrows) to assist lane guidance, similar to features found in Advanced Driver Assistance Systems (ADAS).

The system follows a structured image processing pipeline without using any deep learning or neural networks. Each video frame is processed through grayscale conversion, Gaussian smoothing to reduce noise, and Canny edge detection to extract lane boundary edges. A mathematically defined **Region of Interest (ROI)** restricts processing to the road area to minimize false detections. Detected edge features are then transformed into line representations using the **Probabilistic Hough Transform**.

Left and right lane boundaries are separated based on slope and averaged to obtain stable lane lines. To improve visual stability and reduce flickering across frames, **temporal smoothing** is applied to the detected lane boundaries. The final output overlays **dark blue boundary lines** and **red directional arrows** onto the original video, providing clear lane guidance.

The system is computationally lightweight and suitable for near real-time execution on standard CPUs.

**Key Features:**
- No deep learning / no neural networks
- Classical CV pipeline (Canny + Hough Transform)
- Lane boundary highlighting
- Direction arrows for navigation
- Flicker reduction using temporal smoothing
- Works on straight and moderately curved roads

---

## 2) Folder Structure

```text
lane_detection_project/
│
├── data/
│   └── videos/
│       └── test2.mp4              # Input road video
│
├── src/
│   └── lane_detection.py         # Main source code
│
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

**📌 Place your road video inside `data/videos/road.mp4`.**

---

## 3) Requirements & Installation

### ✔ Software Requirements

- Python 3.8 or above
- OpenCV
- NumPy

### ✔ Install Python

Download and install Python from:  
https://www.python.org/downloads/

Make sure Python is added to PATH.

### ✔ Install Dependencies

Create a virtual environment (optional but recommended):

```bash
python -m venv venv
venv\Scripts\activate   # On Windows
```

Install required libraries:

```bash
pip install -r requirements.txt
```

Or manually install:

```bash
pip install opencv-python numpy
```

**Library Links:**
- OpenCV: https://pypi.org/project/opencv-python/
- NumPy: https://pypi.org/project/numpy/

---

## 4) How to Run This Project

**Step 1:** Place a road driving video in:

```text
data/videos/test2.mp4
```

**Step 2:** Run the program:

```bash
python src/lane_detection.py
```

**Step 3:** Output:

A window will open showing the video with:
- **Dark blue** lane boundary highlights
- **Red** directional arrows

Press **Q** to exit.

---

## 📌 Notes

- The system performs best under normal lighting and clear lane markings.
- Performance may degrade under:
  - Low illumination
  - Shadows
  - Occluded or faded lane markings

---

## 🎓 Academic Declaration

This project uses only **classical image processing and machine vision techniques** and does not involve any deep learning or neural network models, making it suitable for introductory computer vision and machine vision coursework.

---

# classical-lane-detection
