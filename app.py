# app.py
import cv2
import threading
import numpy as np
from flask import Flask, render_template, jsonify, Response
from datetime import datetime
from camera_processor import BehaviorAnalyzer
import time
import os

app = Flask(__name__)
analyzer = BehaviorAnalyzer()

class CameraStream:
    def __init__(self):
        self.camera = None
        self.current_frame = None
        self.running = True
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()

        self.WIDTH = 640
        self.HEIGHT = 480
        self.camera_index = self.find_camera()

        self.default_frame = np.ones((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8) * 255
        cv2.putText(self.default_frame, "CAMERA OFFLINE", (80, 240),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if self.camera_index is not None:
            self.camera = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.WIDTH)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.HEIGHT)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.camera.isOpened():
                print("Camera mở thất bại!")
                self.camera = None

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def find_camera(self):
        print("TÌM CAMERA TRONG KALI...")
        for i in range(10):
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    print(f" CAMERA TÌM THẤY: /dev/video{i}")
                    cap.release()
                    return i
                cap.release()
        print("KHÔNG TÌM THẤY CAMERA!")
        return None

    def update(self):
        while self.running:
            if not (self.camera and self.camera.isOpened()):
                self.current_frame = self.default_frame.copy()
                time.sleep(0.1)
                continue

            success, frame = self.camera.read()
            if not success:
                self.current_frame = self.default_frame.copy()
                continue

            frame = cv2.resize(frame, (self.WIDTH, self.HEIGHT))

            if self.frame_count % 2 == 0:
                behaviors, processed_frame = analyzer.analyze_frame(frame)
            else:
                processed_frame = frame.copy()
                behaviors = []

            self.frame_count += 1
            elapsed = time.time() - self.start_time
            if elapsed > 1:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.start_time = time.time()

            cv2.putText(processed_frame, f"FPS: {int(self.fps)}", (10, 460),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            self.current_frame = processed_frame
            time.sleep(0.001)

    def get_frame(self):
        return self.current_frame if self.current_frame is not None else self.default_frame

    def stop(self):
        self.running = False
        if self.camera:
            self.camera.release()

camera_stream = CameraStream()

@app.route('/')
def dashboard():
    return render_template('dashboard.html', current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

@app.route('/api/behavior-data')
def get_behavior_data():
    return jsonify({
        "recent_alerts": analyzer.behavior_log[-10:],
        "statistics": analyzer.get_statistics(),
        "total_alerts": len(analyzer.behavior_log),
        "fps": round(camera_stream.fps, 1),
        "status": "ONLINE" if camera_stream.camera else "OFFLINE"
    })

@app.route('/api/live-feed')
def get_live_feed():
    frame = camera_stream.get_frame()
    _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return Response(buffer.tobytes(), mimetype='image/jpeg')

if __name__ == "__main__":
    print("HỆ THỐNG GIÁM SÁT HỌC SINH - AI + REAL-TIME")
    print("Dashboard: http://127.0.0.1:5000")
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False, threaded=True)
    except KeyboardInterrupt:
        print("\nDừng...")
    finally:
        camera_stream.stop()
