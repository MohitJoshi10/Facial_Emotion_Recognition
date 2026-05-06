import cv2
import numpy as np
from keras.models import load_model
import json
import os 

def ultra_enhanced_face_preprocessing(face_img):
    """Ultra-advanced preprocessing for maximum accuracy"""
    # Step 1: Advanced noise reduction
    face_img = cv2.fastNlMeansDenoising(face_img, None, h=15, templateWindowSize=7, searchWindowSize=21)
    
    # Step 2: Multi-scale contrast enhancement
    # CLAHE with adaptive parameters
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    face_img = clahe.apply(face_img)
    
    # Step 3: Advanced sharpening with enhanced unsharp masking
    # Create multiple Gaussian blurs for multi-scale enhancement
    blur1 = cv2.GaussianBlur(face_img, (0, 0), 1.0)
    blur2 = cv2.GaussianBlur(face_img, (0, 0), 2.0)
    blur3 = cv2.GaussianBlur(face_img, (0, 0), 3.0)
    
    # Multi-scale unsharp masking
    enhanced1 = cv2.addWeighted(face_img, 1.5, blur1, -0.5, 0)
    enhanced2 = cv2.addWeighted(face_img, 1.3, blur2, -0.3, 0)
    enhanced3 = cv2.addWeighted(face_img, 1.2, blur3, -0.2, 0)
    
    # Combine multi-scale enhancements
    enhanced = cv2.addWeighted(enhanced1, 0.5, enhanced2, 0.3, 0)
    enhanced = cv2.addWeighted(enhanced, 0.8, enhanced3, 0.2, 0)
    
    # Step 4: Multi-filter edge enhancement
    edges_laplacian = cv2.Laplacian(enhanced, cv2.CV_64F)
    edges_laplacian = np.uint8(np.absolute(edges_laplacian))
    
    edges_sobel_x = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    edges_sobel_y = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    edges_sobel = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
    edges_sobel = np.uint8(edges_sobel / edges_sobel.max() * 255)
    
    # Combine edge information
    edges_combined = cv2.addWeighted(edges_laplacian, 0.6, edges_sobel, 0.4, 0)
    enhanced = cv2.addWeighted(enhanced, 0.85, edges_combined, 0.15, 0)
    
    # Step 5: Advanced bilateral filtering with multiple passes
    for i in range(2):
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # Step 6: Gamma correction for better contrast
    gamma = 1.2
    enhanced = np.power(enhanced / 255.0, gamma) * 255.0
    enhanced = np.uint8(enhanced)
    
    # Step 7: Morphological operations for feature enhancement
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
    
    return enhanced

# Temporal smoothing for video stability
class TemporalSmoother:
    def __init__(self, window_size=5, alpha=0.3):
        self.window_size = window_size
        self.alpha = alpha
        self.emotion_history = []
        
    def smooth_prediction(self, current_emotion, current_confidence):
        """Smooth predictions across frames"""
        prediction = {
            'emotion': current_emotion,
            'confidence': current_confidence,
            'timestamp': len(self.emotion_history)
        }
        
        self.emotion_history.append(prediction)
        
        # Keep only recent history
        if len(self.emotion_history) > self.window_size:
            self.emotion_history.pop(0)
        
        if len(self.emotion_history) < 3:
            return current_emotion, current_confidence
        
        # Weighted voting for emotion
        emotion_weights = {}
        total_weight = 0
        
        for i, pred in enumerate(self.emotion_history):
            weight = (i + 1) / len(self.emotion_history)  # More recent = higher weight
            emotion = pred['emotion']
            confidence = pred['confidence']
            
            if emotion not in emotion_weights:
                emotion_weights[emotion] = 0
            
            emotion_weights[emotion] += weight * confidence
            total_weight += weight * confidence
        
        # Find best emotion
        best_emotion = max(emotion_weights.keys(), key=lambda x: emotion_weights[x])
        best_confidence = emotion_weights[best_emotion] / total_weight if total_weight > 0 else current_confidence
        
        return best_emotion, best_confidence

# Check for ultra-best model first, then fallback to best and original
model_paths = ['ultra_best_model_file.h5', 'best_model_file.h5', 'model_file.h5']
model_path = None
for path in model_paths:
    if os.path.exists(path):
        model_path = path
        break

if model_path is None:
    print("Error: No model file found!")
    print("Please ensure either 'ultra_best_model_file.h5', 'best_model_file.h5', or 'model_file.h5' exists.")
    exit(1)

labels_path = 'class_labels.json'

model_name = "Ultra-Best" if "ultra" in model_path else "Best" if "best" in model_path else "Enhanced"
print(f"Loading {model_name} facial emotion recognition model from {model_path}...")

if not os.path.exists(labels_path):
    print(f"Error: Class labels file '{labels_path}' not found!")
    print("Please ensure the class labels file exists in the current directory.")
    exit(1)

try:
    model = load_model(model_path)
    if 'ultra' in model_path:
        print("Ultra-Best accuracy model loaded successfully!")
    elif 'best' in model_path:
        print("Best validation accuracy model loaded successfully!")
    else:
        print("Enhanced model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

try:
    with open(labels_path, 'r') as f:
        labels_dict = json.load(f)
    labels_dict = {int(k): v for k, v in labels_dict.items()}
    print(f"Loaded {len(labels_dict)} emotion labels: {list(labels_dict.values())}")
except Exception as e:
    print(f"Error loading class labels: {e}")
    exit(1)

try:
    faceDetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if faceDetect.empty():
        print("Error: Haar Cascade XML file not loaded!")
        exit(1)
    print("Face detection classifier loaded successfully!")
except Exception as e:
    print(f"Error loading face classifier: {e}")
    exit(1)

print("\nInitializing webcam...")
video = cv2.VideoCapture(0)
if not video.isOpened():
    print("Error: Webcam not found or cannot be accessed!")
    print("Please check if your webcam is connected and not being used by another application.")
    exit(1)

print("Webcam initialized successfully!")
print("\n" + "="*60)
print("ENHANCED FACIAL EMOTION RECOGNITION SYSTEM")
print("="*60)
print("Features:")
print("  • Enhanced preprocessing for better accuracy")
print("  • Batch normalization and deeper architecture")
print("  • Histogram equalization and denoising")
print("  • Confidence-based color coding")
print("\nControls:")
print("  'q' - Quit the application")
print("  's' - Save a snapshot")
print("  'h' - Show help")
print("  'r' - Toggle raw/enhanced preprocessing")
print("="*60 + "\n")

color_dict = {
    0: (0, 0, 255), 
    1: (0, 255, 0), 
    2: (255, 0, 0),  
    3: (0, 255, 255),
    4: (255, 255, 255),
    5: (128, 0, 128),  
    6: (255, 165, 0)  
}

frame_count = 0
use_ultra_preprocessing = True

# Initialize temporal smoother for each face
face_smoothers = {}

while True:
    ret, frame = video.read()
    if not ret:
        print("Error: Failed to grab frame!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
    faces = faceDetect.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # Add frame info
    frame_count += 1
    cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    for i, (x, y, w, h) in enumerate(faces):
        sub_face_img = gray[y:y+h, x:x+w]
        
        # Apply ultra-enhanced preprocessing if enabled
        if use_ultra_preprocessing:
            processed_face = ultra_enhanced_face_preprocessing(sub_face_img)
        else:
            processed_face = sub_face_img
        
        resized = cv2.resize(processed_face, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))

        result = model.predict(reshaped, verbose=0)
        label = np.argmax(result, axis=1)[0]
        confidence = np.max(result) * 100
        
        # Apply temporal smoothing
        face_id = f"face_{i}_{x}_{y}_{w}_{h}"
        if face_id not in face_smoothers:
            face_smoothers[face_id] = TemporalSmoother(window_size=7, alpha=0.4)
        
        smoothed_emotion, smoothed_confidence = face_smoothers[face_id].smooth_prediction(
            labels_dict[label], confidence
        )

        color = color_dict[label]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, y - 40), (x + w, y), color, -1)
        
        # Ultra-enhanced display with smoothed confidence
        label_text = f"{smoothed_emotion} ({smoothed_confidence:.1f}%)"
        cv2.putText(frame, label_text, (x + 10, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        # Ultra confidence color coding
        if smoothed_confidence > 90:
            conf_color = (0, 255, 0)  # Green for ultra-high confidence
            conf_symbol = "●"
        elif smoothed_confidence > 75:
            conf_color = (0, 255, 255)  # Yellow for high confidence
            conf_symbol = "◐"
        elif smoothed_confidence > 60:
            conf_color = (255, 165, 0)  # Orange for medium confidence
            conf_symbol = "◑"
        else:
            conf_color = (0, 0, 255)  # Red for low confidence
            conf_symbol = "○"
        
        # Draw confidence indicator
        cv2.circle(frame, (x + w - 10, y + 10), 5, conf_color, -1)
        
        # Add confidence indicator line
        cv2.line(frame, (x, y + h + 5), (x + w, y + h + 5), conf_color, 2)

    cv2.imshow("Facial Emotion Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\nShutting down...")
        break
    elif key == ord('s'):
        # Save snapshot
        snapshot_name = f"emotion_snapshot_{frame_count}.jpg"
        cv2.imwrite(snapshot_name, frame)
        print(f"Snapshot saved as {snapshot_name}")
    elif key == ord('h'):
        # Show help
        print("\n" + "="*40)
        print("CONTROLS:")
        print("  'q' - Quit")
        print("  's' - Save snapshot")
        print("  'h' - Show help")
        print("  'r' - Toggle raw/ultra-enhanced preprocessing")
        print("="*40)
    elif key == ord('r'):
        # Toggle preprocessing mode
        use_ultra_preprocessing = not use_ultra_preprocessing
        mode = "Ultra-Enhanced" if use_ultra_preprocessing else "Raw"
        print(f"Switched to {mode} preprocessing mode")
    
    # Check if window was closed by clicking X button
    if cv2.getWindowProperty("Facial Emotion Recognition", cv2.WND_PROP_VISIBLE) < 1:
        print("\nWindow closed by user. Shutting down...")
        break

print("Releasing resources...")
try:
    video.release()
    cv2.destroyAllWindows()
    # Additional cleanup to ensure all windows are closed
    for i in range(4):
        cv2.waitKey(1)
    print("Application closed successfully!")
except Exception as e:
    print(f"Error during cleanup: {e}")
