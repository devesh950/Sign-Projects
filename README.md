# 🤟 Sign Language Detection

A beautiful real-time sign language detection application built with Streamlit, MediaPipe, and scikit-learn.

## Features

✨ **Beautiful Dark-themed UI** - Professional Streamlit interface with animations and gradient effects
🎥 **Real-time Detection** - Live camera feed with hand landmark visualization
📊 **Statistics Dashboard** - Track predictions, accuracy, and top signs
🤖 **ML-powered** - scikit-learn MLPClassifier trained on hand landmarks
📱 **Responsive** - Works on desktop with webcam

## Installation

### Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/devesh950/Sign-Projects.git
   cd Sign-Projects
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```

   Open your browser to `http://localhost:8512`

### Streamlit Cloud Deployment

1. **Push to GitHub** (already done ✅)

2. **Deploy on Streamlit Cloud:**
   - Go to https://share.streamlit.io
   - Click "New app"
   - Connect your GitHub repo: `devesh950/Sign-Projects`
   - Select branch: `master`
   - Set main file path: `app.py`
   - Deploy!

## Usage

### 1. **View Dashboard**
   - See real-time statistics
   - Top-5 predictions
   - Total predictions count

### 2. **Start Detection**
   - Click "▶️ Start Real-time Detection"
   - Show your hand to camera
   - Predictions appear in real-time with green (right hand) or red (left hand) indicators

### 3. **Collect Training Data** (Optional)
   ```bash
   python collect_training_data.py
   ```
   - Enter `new` to create fresh dataset
   - Show each sign (A-Z, 0-9) to camera
   - System captures 10 frames per sign

### 4. **Retrain Model**
   ```bash
   python train_landmarks.py
   ```
   - Trains on landmarks.csv
   - Saves as model.pkl
   - Achieves ~95% accuracy

### 5. **Test Predictions Locally**
   ```bash
   python predict_landmarks.py
   ```
   - Standalone script for testing
   - Shows live predictions from webcam

## Project Structure

```
├── app.py                      # Main Streamlit application
├── predict_landmarks.py        # Standalone prediction script
├── train_landmarks.py          # Model training script
├── collect_landmarks.py        # Original data collection
├── collect_training_data.py    # Improved data collection UI
├── requirements.txt            # Python dependencies
├── model.pkl                   # Trained ML model
├── landmarks.csv               # Training dataset
└── hand_landmarker.task        # MediaPipe model file
```

## Technical Details

**Landmarks Extraction:**
- Uses MediaPipe Hands (21 landmarks per hand)
- Extracts all 21 landmarks with x,y coordinates (42 features)
- Normalized coordinates (0-1 range)

**Model:**
- Algorithm: scikit-learn MLPClassifier
- Hidden layers: (128, 64)
- Max iterations: 500
- Classes: 36 (A-Z + 0-9)

**Performance:**
- Detection: ~30 FPS on CPU
- Inference time: ~50ms per frame
- Training accuracy: ~95%

## Key Dependencies

- **Streamlit**: Web UI framework
- **OpenCV (cv2)**: Camera and image processing
- **MediaPipe**: Hand landmark detection
- **scikit-learn**: Machine learning model
- **NumPy**: Numerical computing

## Troubleshooting

### "ModuleNotFoundError: No module named 'cv2'"
- Ensure `requirements.txt` is in root directory
- Streamlit Cloud will auto-install on deploy

### "MediaPipe import error"
- TensorFlow 2.15.0 compatible with protobuf 3.20.3
- Already configured in requirements.txt

### "Camera not working"
- Grant browser camera permissions
- Ensure only one app is using camera
- Try refreshing the page

### "Always predicts same sign"
- Collect more training data for that sign
- Use `collect_training_data.py` to add samples
- Retrain with `train_landmarks.py`

## Future Improvements

- [ ] Support for multiple hand gestures
- [ ] Real-time sign-to-text conversion
- [ ] Gesture recognition history
- [ ] Export predictions to CSV
- [ ] Custom model training UI
- [ ] Mobile app support

## License

MIT License - feel free to use and modify!

## Author

**Devesh** - Sign Language Detection Project

---

**Need help?** Create an issue on GitHub!
