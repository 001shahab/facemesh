# Face Mesh Tracker

An advanced real-time face mesh tracking application using OpenCV and MediaPipe that provides detailed facial analysis including head pose estimation, eye gaze tracking, and comprehensive facial landmark detection.

## Features

- **Real-time Face Mesh Tracking**: 468-point facial landmark detection with detailed mesh visualization
- **Head Pose Estimation**: Real-time calculation of head orientation (pitch, yaw, roll)
- **Eye Gaze Tracking**: Eye movement detection and openness measurement
- **Performance Metrics**: Live FPS monitoring and processing time display
- **Visual Indicators**: 3D axis visualization for head pose and eye gaze direction
- **Screenshot Capability**: Save screenshots of tracked faces
- **Professional UI**: Clean interface with real-time analytics display

## Technical Specifications

- **Face Detection**: MediaPipe Face Mesh with 468 facial landmarks
- **Head Pose**: 6DOF head pose estimation using PnP algorithm
- **Eye Tracking**: Eye Aspect Ratio (EAR) calculation for blink detection
- **Performance**: Optimized for real-time processing at 30 FPS
- **Resolution**: Supports up to 1280x720 webcam resolution

## Installation

### Prerequisites

- Python 3.7 or higher
- Webcam or camera device
- macOS, Windows, or Linux

### Setup Instructions

1. **Clone or navigate to the project directory:**
   ```bash
   cd /Users/shahab/Desktop/MySandBox/facemesh
   ```

2. **Activate the virtual environment:**
   ```bash
   source myenv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   python facemesh.py
   ```

## Usage

### Basic Controls

- **Start**: Run `python facemesh.py`
- **Quit**: Press `q` to exit the application
- **Screenshot**: Press `s` to save a screenshot with timestamp

### Display Information

The application displays real-time information including:

- **Process time**: Frame processing time in milliseconds
- **Head roll**: Head rotation around the Z-axis (-180° to 180°)
- **Head yaw**: Head rotation around the Y-axis (-90° to 90°)
- **Left/Right eye openness**: Eye Aspect Ratio (EAR) values
- **Tracking ID**: Face tracking identifier
- **Confidence**: Detection confidence score

### Visual Elements

- **Face Mesh**: Detailed 468-point facial landmark mesh
- **Eye Tracking**: Iris position and eye contour visualization
- **Head Pose Axis**: 3D coordinate system showing head orientation
  - Red arrow: X-axis (yaw)
  - Green arrow: Y-axis (roll)
  - Blue arrow: Z-axis (pitch)
- **Eye Centers**: Yellow circles marking eye centers
- **Iris Position**: Magenta dots showing iris locations

## Technical Details

### Face Mesh Configuration

```python
face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
```

### Head Pose Calculation

The head pose is calculated using a 6-point correspondence between 3D model points and 2D image points:

- Nose tip
- Chin
- Left eye corner
- Right eye corner
- Left mouth corner
- Right mouth corner

### Eye Openness Detection

Eye openness is measured using the Eye Aspect Ratio (EAR):

```
EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
```

Where p1-p6 are eye landmark points.

## Dependencies

- **opencv-python (4.8.1.78)**: Computer vision library for image processing
- **mediapipe (0.10.7)**: Google's framework for face mesh detection
- **numpy (1.24.3)**: Numerical computing library
- **python-dotenv (1.0.0)**: Environment variable management

## Performance Optimization

- Frame resolution optimized for real-time processing
- Efficient landmark processing using NumPy vectorization
- Minimal memory allocation in processing loop
- Hardware-accelerated operations where available

## Troubleshooting

### Common Issues

1. **Camera not detected:**
   - Ensure webcam is connected and not used by other applications
   - Try changing camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

2. **Low FPS performance:**
   - Reduce camera resolution
   - Close other applications using the camera
   - Ensure adequate lighting for better face detection

3. **MediaPipe import errors:**
   - Ensure virtual environment is activated
   - Reinstall MediaPipe: `pip uninstall mediapipe && pip install mediapipe==0.10.7`

### System Requirements

- **Minimum**: Intel i5 or equivalent, 4GB RAM
- **Recommended**: Intel i7 or equivalent, 8GB RAM
- **Camera**: USB 2.0 or higher webcam with 720p support

## File Structure

```
facemesh/
├── facemesh.py          # Main application script
├── requirements.txt     # Python dependencies
├── README.md           # This documentation
├── myenv/              # Virtual environment
└── .env                # Environment variables (optional)
```

## Development

### Code Structure

- `FaceMeshTracker`: Main class handling face detection and analysis
- `calculate_eye_aspect_ratio()`: Eye openness calculation
- `get_head_pose()`: Head pose estimation using PnP
- `draw_axis()`: 3D axis visualization
- `draw_eye_gaze()`: Eye tracking visualization
- `process_frame()`: Main frame processing pipeline

### Extending the Application

To add new features:

1. Extend the `FaceMeshTracker` class
2. Add new landmark processing in `process_frame()`
3. Update the display information section
4. Test with various lighting conditions and face angles

## License

(c) 2025 - Prof. Shahab Anbarjafari

## Author

**Shahab Anbarjafari**  
Senior Computer Vision/Machine Learning Scientist
