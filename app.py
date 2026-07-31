import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

Input_file = os.path.join(BASE_DIR, "Input_Images")
Output_file = os.path.join(BASE_DIR, "Detected_Faces")

os.makedirs(Output_file, exist_ok=True)

face_cascade = cv2.CascadeClassifier(xml_path)

if face_cascade.empty():
    raise FileNotFoundError("Could not load the file.")

if not os.path.exists(Input_file):
    print(f"Input folder not found! Please create a folder named 'input_images' at: {Input_file}")
    exit()

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for file_name in os.listdir(Input_file):
    if file_name.lower().endswith(valid_extensions):
        image_path = os.path.join(Input_file, file_name)
        
        
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"Skipping unreadable image : {file_name}")
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        
        if len(faces) == 0:
            print(f"No faces detected in: {file_name}")
            continue
        
        name_without_ext = os.path.splitext(file_name)[0]
        face_count = 1
    
        for (x,y,w,h) in faces:
            face_crop = img[y:y+h, x:x+w]
            # cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)
            
        
        output_filename = f"{name_without_ext}_face_{face_count}.jpg"
        output_path = os.path.join(Output_file, f"detected_{file_name}")
        
        cv2.imwrite(output_path, face_crop)
        print(f"Processed and saved: {output_path}")
        
        cv2.imshow("Cropped Face", face_crop)
        cv2.waitKey(0)
        
        face_count += 1 
        
cv2.destroyAllWindows()