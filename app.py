import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*GetPrototype.*')

import os
os.environ['DISPLAY'] = ''
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

import streamlit as st
import numpy as np
import joblib
from collections import Counter
from datetime import datetime
from PIL import Image

# Check if running on Streamlit Cloud (headless environment)
IS_STREAMLIT_CLOUD = "STREAMLIT_SERVER_HEADLESS" in os.environ

# Only import MediaPipe if NOT on Streamlit Cloud
MEDIAPIPE_AVAILABLE = False
MEDIAPIPE_ERROR = None

if not IS_STREAMLIT_CLOUD:
    try:
        import mediapipe as mp
        MEDIAPIPE_AVAILABLE = True
    except Exception as e:
        MEDIAPIPE_AVAILABLE = False
        MEDIAPIPE_ERROR = str(e)

def load_mediapipe():
    """Lazy load MediaPipe - only works locally"""
    if IS_STREAMLIT_CLOUD:
        return None
    
    global MEDIAPIPE_AVAILABLE, MEDIAPIPE_ERROR
    
    try:
        import mediapipe as mp
        mp_hands = mp.solutions.hands
        return mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    except Exception as e:
        MEDIAPIPE_ERROR = str(e)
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
    st.markdown("""<div class="card camera-card"><h3 class="card-title">🎥 Camera Feed</h3></div>""", unsafe_allow_html=True)
    
    if IS_STREAMLIT_CLOUD:
        st.warning("📱 **Camera detection is not available on Streamlit Cloud**")
        st.info("""
        This app is running on Streamlit Cloud (a headless environment without graphics support).
        
        **To use camera detection:**
        1. Clone from GitHub: `git clone https://github.com/devesh950/Sign-Projects`
        2. Install locally: `pip install -r requirements.txt`
        3. Run: `streamlit run app.py`
        
        You can view statistics and predictions below, but camera features require local setup.
        """)
    else:
        st.info("📷 Click below to allow camera access and start real-time detection")
        camera_input = st.camera_input("Allow camera to start detection", key="camera_input")
        
        if camera_input is not None:
            st.markdown('<div class="status-badge status-success">✅ Camera Active</div>', unsafe_allow_html=True)
            
            # Try to load MediaPipe
            hands = load_mediapipe()
            
            if hands is None:
                error_msg = MEDIAPIPE_ERROR or "MediaPipe not available"
                st.error(f"❌ {error_msg}")
                st.info("Install MediaPipe locally: `pip install mediapipe`")
            else:
                # Ensure cv2 is imported for landmark drawing
                if not ensure_cv2():
                    cv2_available = False
                else:
                    cv2_available = True
                
                # Convert camera image to numpy array
                image = Image.open(camera_input)
                frame = np.array(image)
                rgb_frame = frame
                
                # Process frame with MediaPipe
                results = hands.process(rgb_frame)
                
                h, w = rgb_frame.shape[:2]
                label = "No Hand Detected"
                color = (100, 100, 100)
                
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
                        if landmark_array.shape[1] != 42:
                            label = "Invalid Input"
                        else:
                            pred = model.predict(landmark_array)
                            label = str(pred[0])
                            
                            if handedness.classification[0].label == 'Right':
                                color = (0, 255, 0)
                            else:
                                color = (255, 0, 0)
                            
                            # Draw landmarks on frame if cv2 available
                            if cv2_available:
                                for landmark in landmarks.landmark:
                                    x = int(landmark.x * w)
                                    y = int(landmark.y * h)
                                    cv2.circle(rgb_frame, (x, y), 4, color, -1)
                            
                            # Update session state
                            st.session_state.prediction_history.append(label)
                            st.session_state.predictions_count[label] += 1
                            
                            if len(st.session_state.prediction_history) > 50:
                                st.session_state.prediction_history.pop(0)
                    
                    except Exception as e:
                        label = "Prediction Error"
                        st.error(f"Error: {str(e)}")
                
                # Draw title box with prediction if cv2 available
                if cv2_available:
                    cv2.rectangle(rgb_frame, (10, 10), (w-10, 70), color, -1)
                    cv2.putText(rgb_frame, f"SIGN: {label}", (20, 55),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                
                # Display processed frame
                st.image(rgb_frame, use_column_width=True, channels="RGB")
                
                # Show stats
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Prediction", label)
                with col2:
                    st.metric("Total Detections", len(st.session_state.prediction_history))
        else:
            st.markdown('<div class="status-badge status-warning">⏸️ Waiting for camera permission</div>', unsafe_allow_html=True)
            st.info("👆 Click the camera icon above and allow access to your camera to start sign detection")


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
