
import streamlit as st
import cv2
import pandas as pd
import numpy as np
import os
import json
import csv
import re
import threading
from datetime import datetime
from io import BytesIO
from pathlib import Path
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# -------------------------------
# 1. PROJECT SETTINGS
# -------------------------------

st.set_page_config(
    page_title="AI Smart Attendance",
    page_icon="📸",
    layout="wide"
)

BASE = Path(__file__).parent
DATA = BASE / "data"
FACES = DATA / "faces"
STUDENTS_FILE = DATA / "students.csv"
ATTENDANCE_FILE = DATA / "attendance.csv"
MODEL_FILE = DATA / "model.yml"
LABELS_FILE = DATA / "labels.json"

DATA.mkdir(exist_ok=True)
FACES.mkdir(exist_ok=True)

LOCK = threading.Lock()

# Create CSV files automatically
if not STUDENTS_FILE.exists():
    pd.DataFrame(
        columns=["roll", "name"]
    ).to_csv(STUDENTS_FILE, index=False)

if not ATTENDANCE_FILE.exists():
    pd.DataFrame(
        columns=["date", "time", "roll", "name", "status"]
    ).to_csv(ATTENDANCE_FILE, index=False)


# -------------------------------
# 2. LOAD STUDENT DATA
# -------------------------------

def get_students():
    return pd.read_csv(STUDENTS_FILE).fillna("")


def get_attendance():
    return pd.read_csv(ATTENDANCE_FILE)


# -------------------------------
# 3. FACE DETECTION
# -------------------------------

CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)


def extract_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return None

    # Select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda f: f[2] * f[3]
    )

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(face, (200, 200))

    return face


# -------------------------------
# 4. REGISTER STUDENT
# -------------------------------

def register_student(roll, name, photos):

    roll = roll.strip()
    name = name.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", roll):
        return False, "Use only letters, numbers, - or _ in roll number."

    if not name:
        return False, "Enter a student name."

    students = get_students()

    if roll in students["roll"].astype(str).values:
        return False, "This roll number is already registered."

    if len(photos) < 3:
        return False, "Upload 1 face photographs."

    folder = FACES / roll
    folder.mkdir(exist_ok=True)

    saved = 0

    for photo in photos:

        data = np.frombuffer(
            photo.getvalue(),
            np.uint8
        )

        image = cv2.imdecode(
            data,
            cv2.IMREAD_COLOR
        )

        if image is None:
            continue

        face = extract_face(image)

        if face is not None:

            filename = folder / f"{saved}.jpg"

            cv2.imwrite(
                str(filename),
                face
            )

            saved += 1

    if saved < 3:
        for file in folder.glob("*.jpg"):
            file.unlink()

        return False, "Could not find faces in enough photos. Try clearer photos."

    new_student = pd.DataFrame([
        {"roll": roll, "name": name}
    ])

    new_student.to_csv(
        STUDENTS_FILE,
        mode="a",
        header=False,
        index=False
    )

    return True, f"Student registered with {saved} face images!"


# -------------------------------
# 5. TRAIN FACE RECOGNITION MODEL
# -------------------------------

def train_model():

    students = get_students()

    if len(students) < 2:
        return False, "Register at least 2 students first."

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    training_faces = []
    training_labels = []

    labels = {}
    label_number = 0

    for _, student in students.iterrows():

        roll = str(student["roll"])
        folder = FACES / roll

        if not folder.exists():
            continue

        student_images = list(folder.glob("*.jpg"))

        if len(student_images) < 3:
            continue

        labels[str(label_number)] = roll

        for image_path in student_images:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is not None:

                image = cv2.resize(image, (200, 200))

                training_faces.append(image)
                training_labels.append(label_number)

        label_number += 1

    if label_number < 2 or len(training_faces) < 6:
        return False, "At least 2 students with 1 usable images each are required."

    recognizer.train(
        training_faces,
        np.array(training_labels)
    )

    recognizer.write(str(MODEL_FILE))

    with open(LABELS_FILE, "w") as file:
        json.dump(labels, file)

    return True, "AI face recognition model trained successfully!"


# -------------------------------
# 6. MARK ATTENDANCE
# -------------------------------

def mark_attendance(roll, name, already_marked):

    now = datetime.now()

    today = now.strftime("%Y-%m-%d")

    if (today, roll) in already_marked:
        return

    with LOCK:

        # Check again in case another camera frame
        # has already marked the student
        if (today, roll) in already_marked:
            return

        with open(
            ATTENDANCE_FILE,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                today,
                now.strftime("%H:%M:%S"),
                roll,
                name,
                "Present"
            ])

        already_marked.add((today, roll))


# -------------------------------
# 7. LIVE CAMERA PROCESSOR
# -------------------------------

class AttendanceProcessor(VideoProcessorBase):

    def __init__(self):

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()

        self.recognizer.read(str(MODEL_FILE))

        with open(LABELS_FILE, "r") as file:
            self.labels = json.load(file)

        students = get_students()

        self.student_data = {
            str(row["roll"]): str(row["name"])
            for _, row in students.iterrows()
        }

        attendance = get_attendance()

        today = datetime.now().strftime("%Y-%m-%d")

        self.already_marked = set()

        if not attendance.empty:

            today_records = attendance[
                attendance["date"].astype(str) == today
            ]

            for _, row in today_records.iterrows():

                self.already_marked.add(
                    (today, str(row["roll"]))
                )

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (200, 200)
            )

            label, confidence = self.recognizer.predict(face)

            roll = self.labels.get(str(label))

            if (
                roll is not None
                and confidence < 65
                and roll in self.student_data
            ):

                name = self.student_data[roll]

                color = (0, 200, 0)

                text = f"{name} - PRESENT"

                mark_attendance(
                    roll,
                    name,
                    self.already_marked
                )

            else:

                color = (0, 0, 255)

                text = "UNKNOWN FACE"

            cv2.rectangle(
                image,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                image,
                text,
                (x, max(25, y-10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        return type(frame).from_ndarray(
            image,
            format="bgr24"
        )


# -------------------------------
# 8. DASHBOARD DESIGN
# -------------------------------

st.title("📸 AI SMART ATTENDANCE SYSTEM")

st.markdown(
    "### Intelligent Student Attendance Using Face Recognition"
)

st.caption(
    "Computer Vision | Artificial Intelligence | Live Camera"
)

students = get_students()
attendance = get_attendance()

today = datetime.now().strftime("%Y-%m-%d")

today_data = attendance[
    attendance["date"].astype(str) == today
]

present = (
    today_data["roll"].astype(str).nunique()
    if not today_data.empty else 0
)

total = len(students)
absent = max(total - present, 0)

# Metric cards

col1, col2, col3 = st.columns(3)

col1.metric("👨‍🎓 Total Students", total)

col2.metric("✅ Present Today", present)

col3.metric("❌ Absent Today", absent)

st.divider()

# -------------------------------
# 9. NAVIGATION TABS
# -------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Dashboard",
    "➕ Register Student",
    "📷 Live Camera",
    "📊 Attendance Reports"
])


# -------------------------------
# TAB 1: DASHBOARD
# -------------------------------

with tab1:

    st.subheader("Today's Attendance")

    if today_data.empty:

        st.info("No attendance has been recorded today.")

    else:

        st.dataframe(
            today_data,
            use_container_width=True
        )

    if total > 0:

        st.subheader("Attendance Overview")

        chart_data = pd.DataFrame({
            "Category": ["Present", "Absent"],
            "Students": [present, absent]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )


# -------------------------------
# TAB 2: REGISTER STUDENT
# -------------------------------

with tab2:

    st.subheader("Register a New Student")

    st.write(
        "Enter the student's details and upload at least 3 clear face photographs."
    )

    roll = st.text_input("Roll Number")

    name = st.text_input("Student Name")

    photos = st.file_uploader(
        "Upload Face Photographs",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if st.button("Register Student"):

        if not roll or not name or not photos:

            st.error("Please complete all fields.")

        else:

            success, message = register_student(
                roll,
                name,
                photos
            )

            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    st.divider()

    st.subheader("Train AI Recognition Model")

    st.write(
        "After registering students, train the system using their photographs."
    )

    if st.button("🧠 Train AI Model"):

        success, message = train_model()

        if success:
            st.success(message)
        else:
            st.error(message)


# -------------------------------
# TAB 3: LIVE CAMERA
# -------------------------------

with tab3:

    st.subheader("Live Face Recognition")

    st.write(
        "Allow your browser to access the USB webcam."
    )

    if not MODEL_FILE.exists() or not LABELS_FILE.exists():

        st.warning(
            "Please register students and train the AI model first."
        )

    else:

       

webrtc_streamer(
    key="attendance-camera",
    video_processor_factory=AttendanceProcessor,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    },
    media_stream_constraints={
        "video": {
            "width": {"ideal": 320},
            "height": {"ideal": 240},
            "frameRate": {"ideal": 10, "max": 15}
        },
        "audio": False
    },
    async_processing=True
)



    st.info(
        "Green box = Recognized student. Red box = Unknown face."
    )


# -------------------------------
# TAB 4: REPORTS
# -------------------------------

with tab4:

    st.subheader("Attendance History")

    if attendance.empty:

        st.info("No attendance records available.")

    else:

        st.dataframe(
            attendance,
            use_container_width=True
        )

        st.divider()

        st.subheader("Download Excel Report")

        output = BytesIO()

        with pd.ExcelWriter(
            output,
            engine="openpyxl"
        ) as writer:

            attendance.to_excel(
                writer,
                sheet_name="Attendance",
                index=False
            )

            students.to_excel(
                writer,
                sheet_name="Students",
                index=False
            )

        st.download_button(
            label="📥 Download Attendance Excel",
            data=output.getvalue(),
            file_name="AI_Attendance_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

st.divider()

st.caption(
    "AI Smart Attendance System"
)
