import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*GetPrototype.*')

import streamlit as st
import numpy as np
import joblib
from collections import Counter
from datetime import datetime
import os

# Try to import cv2 (may fail on Streamlit Cloud)
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    st.error("⚠️ OpenCV not available. Camera features disabled.")

# Try to import MediaPipe (may fail on Streamlit Cloud)
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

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

# Show warning if on Streamlit Cloud
if IS_STREAMLIT_CLOUD:
    st.warning("""
        📱 **This app is running on Streamlit Cloud** (cloud environment without camera access)
        
        To use the **camera detection feature**, please run this app locally:
        1. Clone the repository from GitHub
        2. Install dependencies: `pip install -r requirements.txt`
        3. Run: `streamlit run app.py`
        
        You can view predictions and statistics here, but camera detection requires a local setup.
    """)

# Load model
@st.cache_resource
def load_sign_model():
    try:
        return joblib.load("model.pkl")
    except FileNotFoundError:
        return None

@st.cache_resource
def load_mediapipe():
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
        import traceback
        # Store error for debugging
        st.session_state.mediapipe_error = traceback.format_exc()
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
    
    run = st.checkbox("▶️ Start Real-time Detection", key="camera_toggle")
    FRAME_WINDOW = st.image([])
    
    if run:
        # Check if camera is available
        if IS_STREAMLIT_CLOUD:
            st.error("📱 Camera detection not available on Streamlit Cloud. Please run locally!")
            st.info("🖥️ To run locally:\n```bash\npython -m venv venv\nvenv\\Scripts\\activate\npip install -r requirements.txt\nstreamlit run app.py\n```")
            st.stop()
        
        if not CV2_AVAILABLE or not MEDIAPIPE_AVAILABLE:
            st.error("❌ Required packages not available. Please check logs.")
            st.stop()
        
        # Try to load MediaPipe only when user starts camera
        hands = load_mediapipe()
        if hands is None:
            error_msg = st.session_state.get('mediapipe_error', 'Unknown error')
            st.error(f"❌ Failed to initialize MediaPipe:\n{error_msg}")
            st.stop()
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.markdown('<div class="status-badge status-warning">⚠️ Camera not available</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-badge status-success">✅ Camera Active</div>', unsafe_allow_html=True)
            
            frame_count = 0
            status_col1, status_col2 = st.columns(2)
            with status_col1:
                frames_text = st.empty()
            with status_col2:
                detections_text = st.empty()
            
            while run:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)
                
                h, w, _ = frame.shape
                label = "No Hand"
                color = (0, 100, 255)
                
                if results.multi_hand_landmarks and results.multi_handedness:
                    landmarks = results.multi_hand_landmarks[0]
                    handedness = results.multi_handedness[0]
                    
                    # Extract ALL landmark coordinates with x, y (matching original training)
                    landmark_list = []
                    for lm in landmarks.landmark:
                        landmark_list.extend([lm.x, lm.y])
                    
                    # Predict
                    landmark_array = np.array([landmark_list])
                    try:
                        # Ensure the landmark array has correct shape (1, 42) - 21 landmarks × 2
                        if landmark_array.shape[1] != 42:
                            label = f"Invalid Input"
                        else:
                            pred = model.predict(landmark_array)
                            # Model returns the label directly (as string like 'A', 'B', 'D', etc)
                            label = str(pred[0])
                            
                            if handedness.classification[0].label == 'Right':
                                color = (0, 255, 0)
                            else:
                                color = (255, 0, 0)
                            
                            # Draw landmarks
                            for landmark in landmarks.landmark:
                                x = int(landmark.x * w)
                                y = int(landmark.y * h)
                                cv2.circle(frame, (x, y), 3, color, -1)
                            
                            # Update session state
                            st.session_state.prediction_history.append(label)
                            st.session_state.predictions_count[label] += 1
                            
                            if len(st.session_state.prediction_history) > 50:
                                st.session_state.prediction_history.pop(0)
                    
                    except Exception as e:
                        label = f"Prediction Error"
                        import traceback
                        print(f"Prediction Error: {str(e)}")
                        print(traceback.format_exc())
                
                # Draw title box
                cv2.rectangle(frame, (10, 10), (w-10, 70), color, -1)
                cv2.putText(frame, f"SIGN: {label}", (20, 55),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                
                FRAME_WINDOW.image(frame, channels="BGR", use_column_width=True)
                
                frame_count += 1
                frames_text.metric("Frames", frame_count)
                detections_text.metric("Detections", len(st.session_state.prediction_history))
                
                if frame_count % 5 == 0:
                    run = st.session_state.camera_toggle

            cap.release()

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
