import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import cv2
import threading
import os
import time
import numpy as np

class VirtualTryOn:
    def __init__(self, root):
        self.root = root
        self.root.title("Virtual Dressing Room - Body Tracking")
        self.root.geometry("1200x800")
        
        # Variables
        self.current_dress = None
        self.dress_image = None
        self.running = False
        self.cap = None
        
        # Body detection
        self.net = None
        self.ln = None
        self.setup_body_detector()
        
        # Setup GUI
        self.setup_gui()
    
    def setup_body_detector(self):
        """Setup YOLO for body detection"""
        try:
            # Load YOLO
            weights_path = "data/yolov3.weights"
            config_path = "data/yolov3.cfg"
            
            if os.path.exists(weights_path) and os.path.exists(config_path):
                self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.ln = self.net.getLayerNames()
                self.ln = [self.ln[i - 1] for i in self.net.getUnconnectedOutLayers()]
                print("YOLO model loaded successfully")
            else:
                print("YOLO weights not found, using basic upper body detection")
                self.net = None
                
        except Exception as e:
            print(f"Error setting up body detector: {e}")
            self.net = None
    
    def detect_body_yolo(self, frame):
        """Detect body using YOLO"""
        if self.net is None:
            return self.detect_body_basic(frame)
            
        h, w = frame.shape[:2]
        
        # Create blob from frame
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.ln)
        
        boxes, confidences = [], []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Person class in COCO dataset is 0
                if class_id == 0 and confidence > 0.5:
                    box = detection[0:4] * np.array([w, h, w, h])
                    (centerX, centerY, width, height) = box.astype("int")
                    
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))
                    
                    boxes.append([x, y, int(width), int(height)])
                    confidences.append(float(confidence))
        
        # Apply non-maxima suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        if len(indices) > 0:
            i = indices[0]
            box = boxes[i]
            return box
            
        return None
    
    def detect_body_basic(self, frame):
        """Basic upper body detection using Haar cascade"""
        try:
            cascade_path = "data/haarcascade_upperbody.xml"
            if os.path.exists(cascade_path):
                cascade = cv2.CascadeClassifier(cascade_path)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bodies = cascade.detectMultiScale(gray, 1.1, 3, minSize=(100, 100))
                
                if len(bodies) > 0:
                    # Return the largest detected body
                    bodies = sorted(bodies, key=lambda x: x[2]*x[3], reverse=True)
                    return bodies[0]
        except Exception as e:
            print(f"Error in basic body detection: {e}")
            
        return None
    
    def detect_body_contours(self, frame):
        """Alternative body detection using background subtraction"""
        try:
            # Simple background subtraction
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # Use frame difference (basic motion detection)
            if not hasattr(self, 'previous_frame'):
                self.previous_frame = blurred
                return None
                
            frame_diff = cv2.absdiff(self.previous_frame, blurred)
            self.previous_frame = blurred
            
            _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            
            # Morphological operations to clean up
            kernel = np.ones((5, 5), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get the largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # Filter by size (should be reasonably large)
                if w > 100 and h > 200:
                    return (x, y, w, h)
                    
        except Exception as e:
            print(f"Error in contour detection: {e}")
            
        return None
    
    def detect_body(self, frame):
        """Main body detection function - tries multiple methods"""
        # Try YOLO first
        body = self.detect_body_yolo(frame)
        if body is not None:
            return body
            
        # Try basic detection
        body = self.detect_body_basic(frame)
        if body is not None:
            return body
            
        # Try contour detection as fallback
        return self.detect_body_contours(frame)
    
    def setup_gui(self):
        """Setup the user interface"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left frame for camera
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Camera label
        self.camera_label = ttk.Label(left_frame, text="Virtual Dressing Room - Move to try dresses!", 
                                     font=('Arial', 14, 'bold'))
        self.camera_label.pack(pady=5)
        
        # Camera display
        self.camera_display = ttk.Label(left_frame)
        self.camera_display.pack(fill=tk.BOTH, expand=True)
        
        # Right frame for controls
        right_frame = ttk.Frame(main_frame, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # Controls
        controls_frame = ttk.LabelFrame(right_frame, text="Dress Selection", padding=10)
        controls_frame.pack(fill=tk.X, pady=5)
        
        # Start/Stop camera
        self.camera_btn = ttk.Button(controls_frame, text="Start Camera", command=self.toggle_camera)
        self.camera_btn.pack(fill=tk.X, pady=2)
        
        # Dress selection
        ttk.Label(controls_frame, text="Select Dress Type:").pack(anchor=tk.W, pady=(10, 2))
        
        # Dress type selection
        self.dress_type = tk.StringVar(value="dress")
        ttk.Radiobutton(controls_frame, text="Dress", variable=self.dress_type, value="dress").pack(anchor=tk.W)
        ttk.Radiobutton(controls_frame, text="Top", variable=self.dress_type, value="top").pack(anchor=tk.W)
        ttk.Radiobutton(controls_frame, text="Accessory", variable=self.dress_type, value="accessory").pack(anchor=tk.W)
        
        # Load dresses from images folder
        ttk.Label(controls_frame, text="Select Dress:").pack(anchor=tk.W, pady=(10, 2))
        
        self.dress_combobox = ttk.Combobox(controls_frame, state="readonly")
        self.dress_combobox.pack(fill=tk.X, pady=2)
        self.load_dress_list()
        
        self.load_dress_btn = ttk.Button(controls_frame, text="Try This Dress", 
                                       command=self.load_selected_dress)
        self.load_dress_btn.pack(fill=tk.X, pady=2)
        
        # Dress position controls
        ttk.Label(controls_frame, text="Adjust Dress Position:").pack(anchor=tk.W, pady=(10, 2))
        
        pos_frame = ttk.Frame(controls_frame)
        pos_frame.pack(fill=tk.X, pady=2)
        
        ttk.Button(pos_frame, text="⬆️ Higher", command=lambda: self.adjust_vertical_position(-20)).pack(side=tk.LEFT, padx=2)
        ttk.Button(pos_frame, text="⬇️ Lower", command=lambda: self.adjust_vertical_position(20)).pack(side=tk.LEFT, padx=2)
        
        # Dress fit controls
        ttk.Label(controls_frame, text="Dress Fit:").pack(anchor=tk.W, pady=(10, 2))
        
        fit_frame = ttk.Frame(controls_frame)
        fit_frame.pack(fill=tk.X, pady=2)
        
        ttk.Button(fit_frame, text="Tighter", command=lambda: self.adjust_dress_fit(0.9)).pack(side=tk.LEFT, padx=2)
        ttk.Button(fit_frame, text="Looser", command=lambda: self.adjust_dress_fit(1.1)).pack(side=tk.LEFT, padx=2)
        
        # Custom dress upload
        ttk.Separator(controls_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        ttk.Button(controls_frame, text="Upload Custom Dress", 
                  command=self.upload_custom_dress).pack(fill=tk.X, pady=2)
        
        # Status
        self.status_label = ttk.Label(right_frame, text="Status: Ready - Stand in camera view")
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        
        # Tracking variables
        self.body_position = None
        self.dress_scale_factor = 1.0
        self.original_dress_image = None
        self.vertical_offset = 0  # New variable for vertical adjustment
    
    def load_dress_list(self):
        """Load available dresses from images folder"""
        dresses = []
        image_folders = ["Dress7", "Crown", "Earrings4", "Flower"]
        
        for folder in image_folders:
            folder_path = os.path.join("images", folder)
            if os.path.exists(folder_path):
                for file in os.listdir(folder_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        dresses.append(f"{folder}/{file}")
        
        self.dress_combobox['values'] = dresses
        if dresses:
            self.dress_combobox.set(dresses[0])
    
    def load_selected_dress(self):
        """Load the selected dress from combobox"""
        dress_path = self.dress_combobox.get()
        if dress_path:
            full_path = os.path.join("images", dress_path)
            self.load_dress_image(full_path)
    
    def upload_custom_dress(self):
        """Upload a custom dress image"""
        file_path = filedialog.askopenfilename(
            title="Select Dress Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if file_path:
            self.load_dress_image(file_path)
    
    def load_dress_image(self, path):
        """Load and process dress image"""
        try:
            # Load image with alpha channel
            self.original_dress_image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if self.original_dress_image is not None:
                self.dress_image = self.original_dress_image.copy()
                self.current_dress = path
                self.dress_scale_factor = 1.0
                self.vertical_offset = 0  # Reset vertical position
                self.status_label.config(text=f"Status: Loaded {os.path.basename(path)} - Move to try it!")
                print(f"Successfully loaded dress: {path}")
            else:
                self.status_label.config(text="Status: Failed to load image")
        except Exception as e:
            print(f"Error loading dress: {e}")
            self.status_label.config(text="Status: Error loading dress")
    
    def adjust_vertical_position(self, offset):
        """Adjust dress vertical position"""
        self.vertical_offset += offset
        self.status_label.config(text=f"Status: Dress position adjusted")
    
    def adjust_dress_fit(self, factor):
        """Adjust dress fit"""
        self.dress_scale_factor *= factor
        self.status_label.config(text=f"Status: Dress fit adjusted")
    
    def apply_dress_to_body(self, frame, body_rect):
        """Apply dress to detected body position - FIXED to not cover face"""
        if self.dress_image is None or body_rect is None:
            return frame
        
        try:
            x, y, w, h = body_rect
            frame_h, frame_w = frame.shape[:2]
            
            # Scale dress based on body size and fit factor
            dress_scale = (w / self.dress_image.shape[1]) * self.dress_scale_factor
            
            # Resize dress
            new_width = int(self.dress_image.shape[1] * dress_scale)
            new_height = int(self.dress_image.shape[0] * dress_scale)
            resized_dress = cv2.resize(self.dress_image, (new_width, new_height), 
                                     interpolation=cv2.INTER_AREA)
            
            # Calculate dress position - FIXED to position lower
            if self.dress_type.get() == "dress":
                # Position dress lower - starting from chest/waist level instead of shoulders
                dress_x = x - (new_width - w) // 2
                # Start dress from lower part of body (around chest level) + vertical offset
                dress_y = y + (h // 3) + self.vertical_offset  # Changed from h//2 to h//3
                
            elif self.dress_type.get() == "top":
                # For tops, position on upper body but below neck
                dress_x = x - (new_width - w) // 2
                dress_y = y + (h // 4) + self.vertical_offset  # Lower than before
                
            else:  # accessory
                dress_x = x + w // 4
                dress_y = y - new_height // 2 + self.vertical_offset
            
            # Ensure position is within frame
            dress_x = max(0, min(dress_x, frame_w - new_width))
            dress_y = max(0, min(dress_y, frame_h - new_height))
            
            # Apply dress with alpha blending
            if resized_dress.shape[2] == 4:  # RGBA
                alpha = resized_dress[:, :, 3] / 255.0
                for c in range(3):
                    frame[dress_y:dress_y+new_height, dress_x:dress_x+new_width, c] = (
                        alpha * resized_dress[:, :, c] + 
                        (1 - alpha) * frame[dress_y:dress_y+new_height, dress_x:dress_x+new_width, c]
                    )
            else:  # RGB
                frame[dress_y:dress_y+new_height, dress_x:dress_x+new_width] = resized_dress
            
            # Draw body bounding box for debugging (optional)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Draw a line showing where dress starts
            cv2.line(frame, (x, dress_y), (x + w, dress_y), (255, 0, 0), 2)
            
        except Exception as e:
            print(f"Error applying dress: {e}")
        
        return frame
    
    def toggle_camera(self):
        """Start or stop the camera"""
        if not self.running:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        """Start the camera feed"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.status_label.config(text="Status: Cannot access camera")
                return
            
            self.running = True
            self.camera_btn.config(text="Stop Camera")
            self.status_label.config(text="Status: Camera running - Move to detect body")
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.update_camera, daemon=True)
            self.camera_thread.start()
            
        except Exception as e:
            print(f"Error starting camera: {e}")
            self.status_label.config(text="Status: Camera error")
    
    def stop_camera(self):
        """Stop the camera feed"""
        self.running = False
        if self.cap:
            self.cap.release()
        self.camera_btn.config(text="Start Camera")
        self.status_label.config(text="Status: Camera stopped")
    
    def update_camera(self):
        """Update camera feed in separate thread"""
        while self.running and self.cap.isOpened():
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Flip frame for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect body
                self.body_position = self.detect_body(frame)
                
                # Apply dress if body detected and dress loaded
                if self.body_position is not None and self.dress_image is not None:
                    frame = self.apply_dress_to_body(frame, self.body_position)
                    self.status_label.config(text="Status: Dress applied - Move naturally!")
                elif self.dress_image is not None:
                    self.status_label.config(text="Status: Move to center to try dress")
                
                # Convert to RGB for display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                imgtk = ImageTk.PhotoImage(image=img)
                
                # Update GUI in main thread
                self.root.after(0, self.update_display, imgtk)
                
            except Exception as e:
                print(f"Camera error: {e}")
                break
            
            time.sleep(0.03)
    
    def update_display(self, image):
        """Update the camera display in main thread"""
        try:
            self.camera_display.configure(image=image)
            self.camera_display.image = image
        except Exception as e:
            print(f"Display error: {e}")
    
    def __del__(self):
        """Cleanup when closing"""
        self.stop_camera()

def main():
    # Create required folders
    if not os.path.exists("images"):
        os.makedirs("images")
        print("Created images folder - add your dress images here")
    
    if not os.path.exists("data"):
        os.makedirs("data")
        print("Created data folder")
    
    root = tk.Tk()
    app = VirtualTryOn(root)
    
    def on_closing():
        app.stop_camera()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()