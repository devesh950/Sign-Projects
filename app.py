import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*GetPrototype.*')

import os
import sys

# Set graphics/display options BEFORE any imports that might use graphics
os.environ['DISPLAY'] = ''
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['LIBGL_ALWAYS_INDIRECT'] = '1'  # Use indirect rendering
os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.3'  # Override GL version

import streamlit as st
import numpy as np
import joblib
from collections import Counter
from datetime import datetime
from PIL import Image

# Check if running on Streamlit Cloud
IS_STREAMLIT_CLOUD = "STREAMLIT_SERVER_HEADLESS" in os.environ

# Lazy load MediaPipe only when needed
MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_ERROR = None
_MEDIAPIPE_MODULE = None

def load_mediapipe():
    """Load MediaPipe with proper error handling"""
    global MEDIAPIPE_AVAILABLE, MEDIAPIPE_ERROR, _MEDIAPIPE_MODULE
    
    # Return cached module if already loaded
    if _MEDIAPIPE_MODULE is not None:
        return _MEDIAPIPE_MODULE
    
    # Don't try again if we already know it failed
    if MEDIAPIPE_ERROR is not None and "libGL" in MEDIAPIPE_ERROR:
        return None
    
    try:
        # Suppress MediaPipe warnings during import
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import mediapipe as mp
        
        MEDIAPIPE_AVAILABLE = True
        mp_hands = mp.solutions.hands
        
        # Create and cache the hands detector
        _MEDIAPIPE_MODULE = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return _MEDIAPIPE_MODULE
        
    except Exception as e:
        MEDIAPIPE_AVAILABLE = False
        error_str = str(e)
        MEDIAPIPE_ERROR = error_str
        
        # Log the specific error for debugging
        if "libGL" in error_str:
            st.warning(f"""
            ⚠️ **Graphics Library Issue**: {error_str}
            
            MediaPipe requires graphics libraries. Try:
            1. **Linux**: `sudo apt-get install libgl1-mesa-glx`
            2. **Restart Streamlit**: Press Ctrl+C and run `streamlit run app.py` again
            3. **Run locally instead of cloud deployment**
            """)
        
        return None

# cv2 will be imported lazily when needed (to avoid libGL.so.1 error on Streamlit Cloud)
CV2_AVAILABLE = False
cv2 = None

def ensure_cv2():
    """Lazily import cv2 only when needed"""
    global CV2_AVAILABLE, cv2
    if cv2 is None:
        try:
            # Set headless mode environment variables
            os.environ['DISPLAY'] = ''
            os.environ['QT_QPA_PLATFORM'] = 'offscreen'
            import cv2 as cv2_module
            cv2 = cv2_module
            CV2_AVAILABLE = True
        except ImportError as e:
            CV2_AVAILABLE = False
            return False
        except Exception as e:
            CV2_AVAILABLE = False
            return False
    return True

def get_video_capture():
    """Get video capture from webcam - returns cv2.VideoCapture or None"""
    if not ensure_cv2():
        return None
    
    try:
        # Try camera 0 first (most common)
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            # Set resolution and FPS
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            return cap
        return None
    except:
        return None

# Check if running on Streamlit Cloud
IS_STREAMLIT_CLOUD = "STREAMLIT_SERVER_HEADLESS" in os.environ or "streamlit" in os.environ.get("USER", "")
import time

# Page Configuration
st.set_page_config(
    page_title="Sign Language Detector",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional CSS with Dark Theme
st.markdown("""
    <style>
    :root {
        --primary: #667eea;
        --accent: #f5576c;
        --bg: #0f1419;
        --surface: #1a1f2e;
        --surface-light: #252d3d;
        --text: #ffffff;
        --text-secondary: #b0b7c3;
        --border: #2d3547;
    }
    
    .stApp {
        background: var(--bg);
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .header-container {
        text-align: center;
        padding: 30px 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        margin-bottom: 30px;
        animation: fadeInDown 0.8s ease-out;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
    }
    
    .header-title {
        font-size: 48px;
        font-weight: 900;
        color: white;
        margin: 0;
        text-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    
    .header-subtitle {
        font-size: 14px;
        color: rgba(255, 255, 255, 0.85);
        margin: 8px 0 0 0;
        font-weight: 500;
    }
    
    .stat-card {
        background: linear-gradient(135deg, #252d3d 0%, #1a1f2e 100%);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #2d3547;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
        transition: all 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-8px);
        border-color: #667eea;
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.2);
    }
    
    .stat-label {
        font-size: 11px;
        color: #b0b7c3;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    
    .stat-value {
        font-size: 32px;
        font-weight: 900;
        background: linear-gradient(135deg, #667eea 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .card {
        background: linear-gradient(135deg, #252d3d 0%, #1a1f2e 100%);
        border: 1px solid #2d3547;
        border-radius: 14px;
        padding: 24px;
        animation: fadeInUp 0.6s ease-out;
    }
    
    .card:hover {
        border-color: #667eea;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.15);
    }
    
    .card-title {
        font-size: 18px;
        font-weight: 700;
        margin: 0 0 16px 0;
        color: white;
    }
    
    .camera-card {
        border: 2px solid #667eea;
        overflow: hidden;
    }
    
    .status-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        margin: 8px 0;
    }
    
    .status-success {
        background: rgba(76, 175, 80, 0.2);
        color: #4caf50;
        border: 1px solid #4caf50;
    }
    
    .status-warning {
        background: rgba(255, 152, 0, 0.2);
        color: #ff9800;
        border: 1px solid #ff9800;
    }
    
    .rank-item {
        background: linear-gradient(90deg, #252d3d 0%, #1a1f2e 100%);
        padding: 12px 16px;
        border-radius: 10px;
        border-left: 3px solid #667eea;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
        animation: fadeInUp 0.5s ease-out;
    }
    
    .rank-item:hover {
        transform: translateX(8px);
        border-left-color: #f5576c;
    }
    
    .rank-badge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 900;
        font-size: 14px;
    }
    
    .rank-sign {
        font-weight: 700;
        font-size: 16px;
        flex: 1;
        margin-left: 12px;
    }
    
    .rank-count {
        background: rgba(102, 126, 234, 0.2);
        color: #667eea;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 13px;
    }
    
    .prediction-large {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 30px;
        text-align: center;
        margin: 15px 0;
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.3);
        min-height: 120px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    .prediction-text {
        font-size: 56px;
        font-weight: 900;
        color: white;
        letter-spacing: 2px;
        text-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        width: 100%;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.5);
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'predictions_count' not in st.session_state:
    st.session_state.predictions_count = Counter()
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False

# Header
st.markdown("""
    <div class="header-container">
        <h1 class="header-title">🤟 Sign Language Detector</h1>
        <p class="header-subtitle">Real-time Hand Gesture Recognition • AI-Powered</p>
    </div>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_sign_model():
    try:
        return joblib.load("model.pkl")
    except FileNotFoundError:
        return None

model = load_sign_model()

# Check if model exists
if model is None:
    st.markdown("""
    <div class="card" style="border: 2px solid #ff9800; background: linear-gradient(135deg, rgba(255, 152, 0, 0.1) 0%, rgba(255, 152, 0, 0.05) 100%);">
        <h3 style="color: #ff9800; margin: 0 0 12px 0;">⚠️ Model Not Found</h3>
        <p style="color: #fff; margin: 0;">The model file <strong>model.pkl</strong> is missing.</p>
        <p style="color: #b0b7c3; font-size: 13px; margin: 8px 0 0 0;">Please train the model first by running: <code>python train_landmarks.py</code></p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [str(i) for i in range(10)]

# Statistics
if st.session_state.prediction_history:
    predictions_counter = Counter(st.session_state.prediction_history)
    most_common = predictions_counter.most_common(1)[0][0]
    accuracy = (len([p for p in st.session_state.prediction_history if p == most_common]) / len(st.session_state.prediction_history)) * 100
else:
    most_common = "N/A"
    accuracy = 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">📊 Total</div>
            <div class="stat-value">{len(st.session_state.prediction_history)}</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">🏆 Top Sign</div>
            <div class="stat-value">{most_common}</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    top_count = st.session_state.predictions_count.get(most_common, 0) if most_common != "N/A" else 0
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">📈 Count</div>
            <div class="stat-value">{top_count}</div>
        </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">✨ Accuracy</div>
            <div class="stat-value">{accuracy:.0f}%</div>
        </div>
    """, unsafe_allow_html=True)

# Main content
col_camera, col_sidebar = st.columns([2.3, 1], gap="large")

with col_camera:
    st.markdown("""<div class="card camera-card"><h3 class="card-title">🎥 Live Camera Feed</h3></div>""", unsafe_allow_html=True)
    
    # Start/Stop button for live camera
    col_btn1, col_btn2 = st.columns(2)
    
    with col_btn1:
        if st.button("▶️ Start Live Detection", use_container_width=True, key="start_camera"):
            st.session_state.camera_running = True
    
    with col_btn2:
        if st.button("⏹️ Stop", use_container_width=True, key="stop_camera"):
            st.session_state.camera_running = False
    
    # Live camera feed
    if st.session_state.camera_running:
        st.markdown('<div class="status-badge status-success">🔴 LIVE</div>', unsafe_allow_html=True)
        
        # Try to get webcam
        cap = get_video_capture()
        
        if cap is None:
            st.error("❌ Cannot access webcam")
            st.info("""
            Possible fixes:
            1. Check if camera is already in use
            2. Try unplugging and replugging USB camera
            3. Restart Streamlit: Ctrl+C then `streamlit run app.py`
            """)
        else:
            # Try to load MediaPipe (optional)
            hands = load_mediapipe()
            mediapipe_failed = hands is None
            
            if mediapipe_failed:
                st.warning("⚠️ Hand detection unavailable - showing raw camera only")
            
            # Placeholders for live stream
            frame_placeholder = st.empty()
            pred_placeholder = st.empty()
            stats_col1, stats_col2 = st.columns(2)
            pred_metric = stats_col1.empty()
            count_metric = stats_col2.empty()
            
            # CONTINUOUS LIVE LOOP
            frame_count = 0
            max_frames = 300  # Limit frames per session to avoid infinite loops
            
            while st.session_state.camera_running and frame_count < max_frames:
                ret, frame = cap.read()
                
                if not ret:
                    st.error("Failed to read from camera")
                    break
                
                frame_count += 1
                
                # Convert BGR to RGB for display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb_frame.shape[:2]
                label = "No Hand"
                color = (100, 100, 100)
                
                # Process with MediaPipe if available
                if not mediapipe_failed:
                    try:
                        results = hands.process(rgb_frame)
                        
                        if results.multi_hand_landmarks and results.multi_handedness:
                            landmarks = results.multi_hand_landmarks[0]
                            handedness = results.multi_handedness[0]
                            
                            # Extract ALL landmark coordinates with x, y
                            landmark_list = []
                            for lm in landmarks.landmark:
                                landmark_list.extend([lm.x, lm.y])
                            
                            # Predict
                            landmark_array = np.array([landmark_list])
                            
                            try:
                                if landmark_array.shape[1] == 42:
                                    pred = model.predict(landmark_array)
                                    label = str(pred[0])
                                    
                                    if handedness.classification[0].label == 'Right':
                                        color = (0, 255, 0)  # Green
                                    else:
                                        color = (255, 0, 0)  # Red
                                    
                                    # Draw landmarks
                                    for landmark in landmarks.landmark:
                                        x = int(landmark.x * w)
                                        y = int(landmark.y * h)
                                        cv2.circle(rgb_frame, (x, y), 5, color, -1)
                                    
                                    # Update session state
                                    st.session_state.prediction_history.append(label)
                                    st.session_state.predictions_count[label] += 1
                                    
                                    if len(st.session_state.prediction_history) > 100:
                                        st.session_state.prediction_history.pop(0)
                            except:
                                label = "Error"
                    except:
                        pass
                
                # Draw prediction box on frame
                if not mediapipe_failed:
                    cv2.rectangle(rgb_frame, (10, 10), (w-10, 80), color, -2)
                    cv2.putText(rgb_frame, f"SIGN: {label}", (20, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
                
                # Display live frame
                frame_placeholder.image(rgb_frame, use_column_width=True, channels="RGB")
                
                # Update stats
                if not mediapipe_failed:
                    with pred_metric:
                        st.metric("Prediction", label)
                    with count_metric:
                        st.metric("Detections", len(st.session_state.prediction_history))
            
            # Release camera
            cap.release()
            
            if frame_count >= max_frames:
                st.info("⏸️ Reached frame limit. Click Stop and Start again.")
    else:
        st.markdown('<div class="status-badge status-warning">⏸️ Stopped</div>', unsafe_allow_html=True)
        st.info("👆 Click **'Start Live Detection'** to begin LIVE continuous video")


with col_sidebar:
    st.markdown("""<div class="card"><h3 class="card-title">🎯 Latest Prediction</h3></div>""", unsafe_allow_html=True)
    
    if st.session_state.prediction_history:
        latest = st.session_state.prediction_history[-1]
        st.markdown(f"""
            <div class="prediction-large">
                <div class="prediction-text">{latest}</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class="prediction-large">
                <div class="prediction-text">--</div>
            </div>
        """, unsafe_allow_html=True)
    
    # Top predictions
    st.markdown("""<div class="card"><h3 class="card-title">🏅 Top 5</h3>""", unsafe_allow_html=True)
    
    if st.session_state.predictions_count:
        top_5 = st.session_state.predictions_count.most_common(5)
        for idx, (sign, count) in enumerate(top_5, 1):
            st.markdown(f"""
                <div class="rank-item">
                    <div class="rank-badge">{idx}</div>
                    <div class="rank-sign">{sign}</div>
                    <div class="rank-count">{count}</div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("<p style='color: #b0b7c3; text-align: center;'>No predictions yet</p>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
