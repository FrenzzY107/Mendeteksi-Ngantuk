import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import joblib

# ======================================================
# 1. PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Drowsiness Detection (AI Powered)",
    page_icon="🤖",
    layout="wide"
)

# ======================================================
# 2. CSS STYLING
# ======================================================
st.markdown("""
<style>
.stApp {
    background-color: #F8F9FA;
    color: #212529;
}
.main-header {
    font-size: 3rem;
    text-align: center;
    font-weight: 700;
    color: #2C3E50;
    margin-bottom: 20px;
}
div.stButton > button {
    border-radius: 12px;
    height: 50px;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# 3. HELPER FUNCTIONS
# ======================================================
def euclidean_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def calculate_ear(eye_landmarks, w, h):
    coords = [np.array([p.x * w, p.y * h]) for p in eye_landmarks]
    A = euclidean_distance(coords[1], coords[5])
    B = euclidean_distance(coords[2], coords[4])
    C = euclidean_distance(coords[0], coords[3])
    return (A + B) / (2.0 * C)

# ======================================================
# 4. LOAD MEDIAPIPE (FIX FINAL)
# ======================================================
@st.cache_resource
def load_mediapipe():
    return mp.solutions.face_mesh

# ======================================================
# 5. LOAD MODEL
# ======================================================
@st.cache_resource
def load_model():
    try:
        return joblib.load("drowsiness_model.pkl")
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

# ======================================================
# 6. LANDMARK INDEX
# ======================================================
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ======================================================
# 7. HEADER
# ======================================================
st.markdown('<div class="main-header">🤖 Drowsiness Detection (AI)</div>', unsafe_allow_html=True)

# ======================================================
# 8. SESSION STATE
# ======================================================
if "run" not in st.session_state:
    st.session_state.run = False

def start():
    st.session_state.run = True

def stop():
    st.session_state.run = False

# ======================================================
# 9. SIDEBAR
# ======================================================
with st.sidebar:
    st.title("⚙️ Control Panel")

    col1, col2 = st.columns(2)
    col1.button("START", on_click=start, type="primary", use_container_width=True)
    col2.button("STOP", on_click=stop, use_container_width=True)

    st.divider()
    st.success("Model AI: Gaussian Naive Bayes")

    DROWSY_LIMIT = st.slider("Durasi Toleransi (Frame)", 10, 100, 40, 5)

    camera_src = st.selectbox("Sumber Kamera", ["Webcam Default", "Eksternal"])
    source_index = 0 if camera_src == "Webcam Default" else 1

# ======================================================
# 10. VIDEO AREA
# ======================================================
colA, colB, colC = st.columns([1, 4, 1])
with colB:
    video_placeholder = st.empty()
    prob_placeholder = st.empty()

    if not st.session_state.run:
        standby = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(standby, "AI SYSTEM STANDBY", (150, 240),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (120,120,120), 2)
        video_placeholder.image(standby, channels="RGB", use_container_width=True)

# ======================================================
# 11. MAIN LOOP
# ======================================================
if st.session_state.run:
    mp_face_mesh = load_mediapipe()
    model = load_model()

    if model is None:
        st.stop()

    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(source_index)
    COUNTER = 0

    while cap.isOpened() and st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        h, w, _ = frame.shape

        drowsy_prob = 0.0
        status = "Active"
        color = (0, 255, 0)

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]

            left_eye  = [face.landmark[i] for i in LEFT_EYE]
            right_eye = [face.landmark[i] for i in RIGHT_EYE]

            left_ear  = calculate_ear(left_eye, w, h)
            right_ear = calculate_ear(right_eye, w, h)
            avg_ear   = (left_ear + right_ear) / 2

            X = np.array([[left_ear, right_ear, avg_ear]])
            pred = model.predict(X)[0]
            proba = model.predict_proba(X)[0][1]
            drowsy_prob = proba

            if pred == 1:
                COUNTER += 1
                if COUNTER >= DROWSY_LIMIT:
                    status = "DROWSINESS DETECTED"
                    color = (0, 0, 255)
                else:
                    status = "Analyzing..."
                    color = (0, 255, 255)
            else:
                COUNTER = 0

            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"AI Conf: {proba*100:.1f}%", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, status, (20, 120),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

        video_placeholder.image(rgb, channels="RGB", use_container_width=True)
        prob_placeholder.progress(float(drowsy_prob),
            text=f"Tingkat Kantuk: {drowsy_prob*100:.1f}%")

    cap.release()
