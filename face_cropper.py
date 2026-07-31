import cv2
import os
import mediapipe as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
Input_file = os.path.join(BASE_DIR, "Input_Images")
Output_file = os.path.join(BASE_DIR, "Detected_Faces")

os.makedirs(Output_file, exist_ok=True)

if not os.path.exists(Input_file):
    print(f"Input folder missing! Creating it at: {Input_file}")
    os.makedirs(Input_file, exist_ok=True)
    print("Please drop your photos inside the 'Input_Images' folder and run the script again.")
    exit()

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.4)

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for file_name in os.listdir(Input_file):
    if file_name.lower().endswith(valid_extensions):
        image_path = os.path.join(Input_file, file_name)
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"Skipping unreadable image: {file_name}")
            continue
            
        h_img, w_img, _ = img.shape

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_img)
        
        if not results.detections:
            print(f"No faces found in: {file_name}")
            continue

        name_without_ext = os.path.splitext(file_name)[0]
        face_count = 1
        
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box

            x = int(bboxC.xmin * w_img)
            y = int(bboxC.ymin * h_img)
            w = int(bboxC.width * w_img)
            h = int(bboxC.height * h_img)

            padding_w = int(w * 0.15)
            padding_h = int(h * 0.15)
            
            x_min = max(0, x - padding_w)
            y_min = max(0, y - padding_h)
            x_max = min(w_img, x + w + padding_w)
            y_max = min(h_img, y + h + padding_h)
            
            face_crop = img[y_min:y_max, x_min:x_max]
            
            output_filename = f"{name_without_ext}_face_{face_count}.jpg"
            output_path = os.path.join(Output_file, output_filename)
            cv2.imwrite(output_path, face_crop)
            print(f"Successfully cropped & saved face to: {output_path}")
            
            cv2.imshow("MediaPipe Cut Piece", face_crop)
            cv2.waitKey(0) 
            
            face_count += 1

cv2.destroyAllWindows()
face_detection.close()
print("All target files processed completely!")
