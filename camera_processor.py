# camera_processor.py
import cv2
import numpy as np
import os
from datetime import datetime

class BehaviorAnalyzer:
    def __init__(self):
        self.behavior_log = []
        self.student_zones = [(100, 50, 500, 400)]

        # Face Detection
        if os.path.exists('models/yunet.onnx'):
            self.face_detector = cv2.FaceDetectorYN.create(
                'models/yunet.onnx', '', (320, 320), score_threshold=0.8
            )
            print("AI: YuNet ONNX (mặt)")
        else:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            print("AI: Haar Cascade (mặt - built-in)")

        # Pose: HOG
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        print("AI: HOG (người - built-in)")

    def detect_faces(self, frame):
        h, w = frame.shape[:2]
        if hasattr(self, 'face_detector'):
            self.face_detector.setInputSize((w, h))
            _, faces = self.face_detector.detect(frame)
            return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces] if faces is not None else []
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            return [(x, y, w, h) for x, y, w, h in faces]

    def estimate_pose(self, frame, face_bbox):
        x, y, fw, fh = face_bbox
        boxes, _ = self.hog.detectMultiScale(frame, winStride=(8,8), padding=(8,8), scale=1.05)
        person_detected = any(abs(bx - x) < fw and abs(by - y) < fh * 2 for bx, by, bw, bh in boxes)

        head_y = y + fh // 2
        frame_h = frame.shape[0]
        ratio = head_y / frame_h
        angle = (ratio - 0.4) * 90
        return angle, person_detected, boxes

    def is_in_zone(self, bbox, zone):
        x, y, w, h = bbox
        cx, cy = x + w//2, y + h//2
        zx1, zy1, zx2, zy2 = zone
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def analyze_frame(self, frame):
        behaviors = []
        processed_frame = frame.copy()

        faces = self.detect_faces(frame)
        student_seen = False

        # HOG: vẽ người
        boxes, _ = self.hog.detectMultiScale(frame, winStride=(8,8), padding=(8,8), scale=1.05)
        for (bx, by, bw, bh) in boxes:
            cv2.rectangle(processed_frame, (bx, by), (bx+bw, by+bh), (255, 0, 0), 2)

        for face in faces:
            if not any(self.is_in_zone(face, z) for z in self.student_zones):
                continue
            student_seen = True

            angle, person_ok, _ = self.estimate_pose(frame, face)
            alert = None
            if person_ok:
                if angle > 30: alert = "NGỦ GẬT"
                elif abs(angle) > 45: alert = "NÓI CHUYỆN"
                elif 15 < abs(angle) < 40: alert = "QUAY CÓP"
            else:
                alert = "TƯ THẾ KÉM"

            if alert:
                behaviors.append(alert)
                self.behavior_log.append({"time": datetime.now().strftime("%H:%M:%S"), "behavior": alert})

            x, y, w, h = face
            color = (0, 0, 255) if alert else (0, 255, 0)
            cv2.rectangle(processed_frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(processed_frame, alert or "HỌC TỐT", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if not student_seen and len(boxes) == 0:
            behaviors.append("RỜI GHẾ")
            self.behavior_log.append({"time": datetime.now().strftime("%H:%M:%S"), "behavior": "RỜI GHẾ"})
            cv2.putText(processed_frame, "RỜI GHẾ", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        return behaviors, processed_frame

    def get_statistics(self):
        from collections import Counter
        behaviors = [log["behavior"] for log in self.behavior_log if "HỌC" not in log["behavior"]]
        return dict(Counter(behaviors))
