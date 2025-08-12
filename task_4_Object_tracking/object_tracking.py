
import cv2
import numpy as np
import time
from ultralytics import YOLO
from collections import deque

class UltraFastTracker:
    def __init__(self, model_path="yolov8n.pt", confidence_threshold=0.3, target_fps=29):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        self.tracked_objects = {}
        self.next_id = 0
        self.colors = self.generate_colors()
        self.frame_skip = 4
        self.frame_count = 0
        self.last_detection_time = 0
        self.detection_interval = 0.2
        self.track_history = {}
        self.max_history = 3
        self.prediction_frames = 0

    def generate_colors(self, num_colors=20):
        np.random.seed(42)
        colors = []
        for i in range(num_colors):
            color = tuple(map(int, np.random.randint(0, 255, 3)))
            colors.append(color)
        return colors

    def calculate_centroid(self, bbox):
        x, y, w, h = bbox
        return (int(x + w // 2), int(y + h // 2))

    def predict_position(self, track_id):
        if track_id in self.track_history and len(self.track_history[track_id]) >= 2:
            history = self.track_history[track_id]
            if len(history) >= 2:
                dx = history[-1][0] - history[-2][0]
                dy = history[-1][1] - history[-2][1]
                predicted_x = history[-1][0] + dx
                predicted_y = history[-1][1] + dy
                return (predicted_x, predicted_y)
        return None

    def update_tracking(self, detections):
        current_centroids = []
        current_detections = []
        for det in detections:
            centroid = self.calculate_centroid(det['bbox'])
            current_centroids.append(centroid)
            current_detections.append(det)
        if len(self.tracked_objects) == 0:
            for i, det in enumerate(current_detections):
                self.tracked_objects[self.next_id] = {
                    'centroid': current_centroids[i],
                    'detection': det,
                    'frames_missing': 0,
                    'velocity': (0, 0)
                }
                self.track_history[self.next_id] = deque([current_centroids[i]], maxlen=self.max_history)
                self.next_id += 1
        else:
            matched_detections = set()
            for track_id, track_info in self.tracked_objects.items():
                predicted_pos = self.predict_position(track_id)
                min_distance = float('inf')
                best_match = None
                for i, centroid in enumerate(current_centroids):
                    if i in matched_detections:
                        continue
                    target_pos = predicted_pos if predicted_pos else track_info['centroid']
                    distance = np.sqrt((target_pos[0] - centroid[0])**2 + (target_pos[1] - centroid[1])**2)
                    if distance < min_distance and distance < 60:
                        min_distance = distance
                        best_match = i
                if best_match is not None:
                    old_centroid = track_info['centroid']
                    new_centroid = current_centroids[best_match]
                    velocity = (new_centroid[0] - old_centroid[0], new_centroid[1] - old_centroid[1])
                    self.tracked_objects[track_id]['centroid'] = new_centroid
                    self.tracked_objects[track_id]['detection'] = current_detections[best_match]
                    self.tracked_objects[track_id]['frames_missing'] = 0
                    self.tracked_objects[track_id]['velocity'] = velocity
                    if track_id in self.track_history:
                        self.track_history[track_id].append(new_centroid)
                    matched_detections.add(best_match)
                else:
                    predicted_pos = self.predict_position(track_id)
                    if predicted_pos:
                        self.tracked_objects[track_id]['centroid'] = predicted_pos
                        if track_id in self.track_history:
                            self.track_history[track_id].append(predicted_pos)
                        self.prediction_frames += 1
                    self.tracked_objects[track_id]['frames_missing'] += 1
            tracks_to_remove = []
            for track_id, track_info in self.tracked_objects.items():
                if track_info['frames_missing'] > 10:
                    tracks_to_remove.append(track_id)
            for track_id in tracks_to_remove:
                del self.tracked_objects[track_id]
                if track_id in self.track_history:
                    del self.track_history[track_id]
            for i, det in enumerate(current_detections):
                if i not in matched_detections:
                    self.tracked_objects[self.next_id] = {
                        'centroid': current_centroids[i],
                        'detection': det,
                        'frames_missing': 0,
                        'velocity': (0, 0)
                    }
                    self.track_history[self.next_id] = deque([current_centroids[i]], maxlen=self.max_history)
                    self.next_id += 1

    def process_frame(self, frame):
        current_time = time.time()
        should_detect = ((self.frame_count % self.frame_skip == 0) or 
                        (current_time - self.last_detection_time > self.detection_interval))
        if should_detect:
            results = self.model(frame, conf=self.confidence_threshold, verbose=False, imgsz=320)
            self.last_detection_time = current_time
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.model.names[class_id]
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name
                        })
            self.update_tracking(detections)
        else:
            self.update_tracking([])
        processed_frame = frame.copy()
        for track_id, track_info in self.tracked_objects.items():
            det = track_info['detection']
            centroid = track_info['centroid']
            x, y, w, h = det['bbox']
            color = self.colors[track_id % len(self.colors)]
            cv2.rectangle(processed_frame, (x, y), (x + w, y + h), color, 2)
            label = f"#{track_id}"
            cv2.putText(processed_frame, label, (x, y - 5),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            cv2.circle(processed_frame, centroid, 2, color, -1)
        self.frame_count += 1
        return processed_frame, len(self.tracked_objects)

    def run_webcam(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        frame_count = 0
        start_time = time.time()
        fps = 0
        while True:
            frame_start = time.time()
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            processed_frame, num_objects = self.process_frame(frame)
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = time.time() - start_time
                fps = 30 / elapsed_time
                start_time = time.time()
                print(f"FPS: {fps:.1f}, Objects: {num_objects}, Predictions: {self.prediction_frames}")
            cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(processed_frame, f"Objects: {num_objects}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(processed_frame, f"Target: {self.target_fps} FPS", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(processed_frame, f"Skip: {self.frame_skip}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow('Object Detection and Tracking', processed_frame)
            frame_time = time.time() - frame_start
            sleep_time = max(0, self.frame_time - frame_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved: {filename}")
        cap.release()
        cv2.destroyAllWindows()
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time
        print(f"Total frames: {frame_count}")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"Prediction frames: {self.prediction_frames}")
        print(f"Detection frames: {frame_count - self.prediction_frames}")

def main():
    print("Object Detection and Tracking System")
    print("=" * 70)
    print("Optimized for slower hardware with aggressive frame skipping")
    print("=" * 70)
    tracker = UltraFastTracker(target_fps=29)
    print("1. Webcam")
    print("2. Video file")
    choice = input("Enter your choice (1 or 2): ").strip()
    if choice == "1":
        camera_index = input("Enter camera index (default: 0): ").strip()
        camera_index = int(camera_index) if camera_index else 0
        tracker.run_webcam(camera_index)
    elif choice == "2":
        video_path = input("Enter video file path: ").strip()
        if video_path:
            print("Video file processing not implemented.")
        else:
            print("No video path provided")
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
