### Face Cropping Tool (OpenCV & MediaPipe Tasks API)

A Python-based computer vision script that processes a folder of images, detects human faces using deep learning, and automatically extracts and saves the isolated face segments into a separate output directory. 

### 🚀 Features

* **Deep Learning Accuracy**: Uses MediaPipe's modern Blazeface Tasks API to catch faces at profile angles, slants, and uneven lighting.
* **Batch Processing**: Automatically loops through all images in an input directory.
* **Smart Framing**: Adds a 15% dimensional padding margin around crops so the extracted faces are perfectly framed.
* **Safety Handling**: Gracefully skips files without human faces or unreadable corrupted media formats.

### 📁 Required Folder Structure

text

your-project-folder/
├── face_cropper.py
├── blaze_face_short_range.task
├── .gitignore
├── Input_Images/          # Place your input images here
└── Detected_Faces/        # Cropped faces will be saved here

Use code with caution.

### 🛠️ Setup Instructions

1. **Clone the repository:** 

bash

git clone https://github.com/RahulDesai11/face-detection-opencv
cd YOUR_REPOSITORY_NAME

Use code with caution.
2. **Install core dependencies:** 

bash

pip install mediapipe opencv-python

Use code with caution.
3. **Download the AI Model Weights:**
Download the [blaze_face_short_range.task](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.task) file and save it directly in the root directory alongside your script.

### 💻 How to Run

1. Place your target images inside the Input_Images/ directory.
2. Run the script from your terminal: 

bash

python face_cropper.py

Use code with caution.
3. The script will open a preview window for each detected face. Press **any key** on your keyboard to advance to the next face.
4. Check the Detected_Faces/ folder to view your saved crops!