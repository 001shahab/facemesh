#!/usr/bin/env python3
"""
Advanced Face Mesh Tracking with Real-time Analytics
Author: Shahab Anbarjafari
(c) 2025 - Shahab Anbarjafari

This script provides real-time face mesh tracking with detailed analytics including:
- 468-point face mesh visualization
- Head pose estimation (roll, pitch, yaw)
- Eye gaze tracking and openness detection
- Real-time performance metrics
- Confidence scoring
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from typing import List, Tuple, Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class FaceMeshTracker:
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Face mesh configuration
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices for MediaPipe Face Mesh
        self.LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Eye contour for openness calculation
        self.LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Head pose landmarks (nose tip, chin, left/right eye corners, etc.)
        self.POSE_LANDMARKS = [1, 33, 263, 61, 291, 199]  # nose tip, left eye corner, right eye corner, etc.
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        
    def calculate_eye_aspect_ratio(self, eye_landmarks: List[Tuple[float, float]]) -> float:
        """Calculate Eye Aspect Ratio (EAR) to determine eye openness."""
        if len(eye_landmarks) < 6:
            return 0.0
            
        # Convert to numpy array for easier calculation
        points = np.array(eye_landmarks)
        
        # Calculate vertical distances
        vertical_1 = np.linalg.norm(points[1] - points[5])
        vertical_2 = np.linalg.norm(points[2] - points[4])
        
        # Calculate horizontal distance
        horizontal = np.linalg.norm(points[0] - points[3])
        
        # Calculate EAR
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def get_head_pose(self, landmarks, img_shape) -> Tuple[float, float, float]:
        """Calculate head pose angles (pitch, yaw, roll) from facial landmarks."""
        h, w = img_shape[:2]
        
        # 3D model points of a generic face
        model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])
        
        # 2D image points from landmarks
        if len(landmarks) < 468:
            return 0.0, 0.0, 0.0
            
        image_points = np.array([
            (landmarks[1].x * w, landmarks[1].y * h),      # Nose tip
            (landmarks[152].x * w, landmarks[152].y * h),  # Chin
            (landmarks[33].x * w, landmarks[33].y * h),    # Left eye left corner
            (landmarks[263].x * w, landmarks[263].y * h),  # Right eye right corner
            (landmarks[61].x * w, landmarks[61].y * h),    # Left mouth corner
            (landmarks[291].x * w, landmarks[291].y * h)   # Right mouth corner
        ], dtype="double")
        
        # Camera matrix (assuming no lens distortion)
        focal_length = w
        center = (w/2, h/2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        
        # Assuming no lens distortion
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs)
        
        if not success:
            return 0.0, 0.0, 0.0
            
        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        
        # Calculate Euler angles
        sy = math.sqrt(rotation_matrix[0, 0] * rotation_matrix[0, 0] + rotation_matrix[1, 0] * rotation_matrix[1, 0])
        singular = sy < 1e-6
        
        if not singular:
            x = math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            y = math.atan2(-rotation_matrix[2, 0], sy)
            z = math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            x = math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            y = math.atan2(-rotation_matrix[2, 0], sy)
            z = 0
            
        # Convert to degrees
        pitch = math.degrees(x)
        yaw = math.degrees(y)
        roll = math.degrees(z)
        
        return pitch, yaw, roll
    
    def draw_axis(self, img, landmarks, img_shape):
        """Draw head pose axis on the image."""
        h, w = img_shape[:2]
        
        if len(landmarks) < 468:
            return img
            
        # Get nose tip position
        nose_tip = (int(landmarks[1].x * w), int(landmarks[1].y * h))
        
        # Calculate head pose
        pitch, yaw, roll = self.get_head_pose(landmarks, img_shape)
        
        # Draw axis lines
        axis_length = 100
        
        # Calculate axis endpoints
        x_axis = (
            int(nose_tip[0] + axis_length * math.cos(math.radians(yaw))),
            int(nose_tip[1] + axis_length * math.sin(math.radians(pitch)))
        )
        
        y_axis = (
            int(nose_tip[0] - axis_length * math.sin(math.radians(roll))),
            int(nose_tip[1] - axis_length * math.cos(math.radians(roll)))
        )
        
        z_axis = (
            int(nose_tip[0]),
            int(nose_tip[1] - axis_length)
        )
        
        # Draw axes
        cv2.arrowedLine(img, nose_tip, x_axis, (0, 0, 255), 3)  # Red - X axis (yaw)
        cv2.arrowedLine(img, nose_tip, y_axis, (0, 255, 0), 3)  # Green - Y axis (roll)
        cv2.arrowedLine(img, nose_tip, z_axis, (255, 0, 0), 3)  # Blue - Z axis (pitch)
        
        return img
    
    def draw_eye_gaze(self, img, landmarks, img_shape):
        """Draw eye gaze direction indicators."""
        h, w = img_shape[:2]
        
        if len(landmarks) < 468:
            return img
            
        # Get eye centers
        left_eye_center = np.mean([(landmarks[idx].x * w, landmarks[idx].y * h) 
                                  for idx in [33, 133, 157, 158, 159, 160, 161, 173]], axis=0)
        right_eye_center = np.mean([(landmarks[idx].x * w, landmarks[idx].y * h) 
                                   for idx in [362, 263, 387, 386, 385, 384, 398, 466]], axis=0)
        
        # Draw eye centers
        cv2.circle(img, tuple(left_eye_center.astype(int)), 5, (0, 255, 255), -1)
        cv2.circle(img, tuple(right_eye_center.astype(int)), 5, (0, 255, 255), -1)
        
        # Get iris positions (approximate)
        left_iris = (landmarks[468].x * w, landmarks[468].y * h) if len(landmarks) > 468 else left_eye_center
        right_iris = (landmarks[473].x * w, landmarks[473].y * h) if len(landmarks) > 473 else right_eye_center
        
        # Draw iris
        cv2.circle(img, (int(left_iris[0]), int(left_iris[1])), 3, (255, 0, 255), -1)
        cv2.circle(img, (int(right_iris[0]), int(right_iris[1])), 3, (255, 0, 255), -1)
        
        return img
    
    def process_frame(self, frame):
        """Process a single frame and return annotated result."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        # Performance tracking
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.start_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.start_time)
            self.frame_count = 0
            self.start_time = current_time
        
        annotated_frame = frame.copy()
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Draw face mesh
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_CONTOURS,
                    None,
                    self.mp_drawing_styles.get_default_face_mesh_contours_style()
                )
                
                # Draw tesselation (detailed mesh)
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_TESSELATION,
                    None,
                    self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                
                # Draw irises
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_IRISES,
                    None,
                    self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )
                
                # Calculate metrics
                landmarks = face_landmarks.landmark
                h, w = frame.shape[:2]
                
                # Head pose
                pitch, yaw, roll = self.get_head_pose(landmarks, frame.shape)
                
                # Eye openness
                left_eye_points = [(landmarks[idx].x * w, landmarks[idx].y * h) 
                                 for idx in [33, 7, 163, 144, 145, 153]]
                right_eye_points = [(landmarks[idx].x * w, landmarks[idx].y * h) 
                                  for idx in [362, 382, 381, 380, 374, 373]]
                
                left_ear = self.calculate_eye_aspect_ratio(left_eye_points)
                right_ear = self.calculate_eye_aspect_ratio(right_eye_points)
                
                # Draw head pose axis
                annotated_frame = self.draw_axis(annotated_frame, landmarks, frame.shape)
                
                # Draw eye gaze indicators
                annotated_frame = self.draw_eye_gaze(annotated_frame, landmarks, frame.shape)
                
                # Display information on the left side
                info_y = 30
                cv2.putText(annotated_frame, f"Process time: {int(1000/max(self.fps, 1))} ms", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                cv2.putText(annotated_frame, f"Head roll: {roll:.1f}", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                cv2.putText(annotated_frame, f"Head yaw: {yaw:.1f}", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                cv2.putText(annotated_frame, f"Left eye openness: {left_ear:.3f}", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                cv2.putText(annotated_frame, f"Right eye openness: {right_ear:.3f}", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                cv2.putText(annotated_frame, "TrackingID: 0", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                info_y += 25
                confidence = 0.8  # Placeholder - MediaPipe doesn't provide direct confidence
                cv2.putText(annotated_frame, f"confidence: {confidence:.3f}", 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Add copyright notice at bottom
        cv2.putText(annotated_frame, "(c) 2025 - Shahab Anbarjafari", 
                   (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_frame

def main():
    """Main function to run the face mesh tracker."""
    print("Starting Face Mesh Tracker...")
    print("Press 'q' to quit, 's' to save screenshot")
    
    # Initialize tracker
    tracker = FaceMeshTracker()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set webcam properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame
            annotated_frame = tracker.process_frame(frame)
            
            # Display result
            cv2.imshow('Face Mesh Tracker - (c) 2025 Shahab Anbarjafari', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                timestamp = int(time.time())
                filename = f"facemesh_screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Screenshot saved as {filename}")
                
    except KeyboardInterrupt:
        print("\nStopping Face Mesh Tracker...")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Face Mesh Tracker stopped.")

if __name__ == "__main__":
    main()
