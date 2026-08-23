from ultralytics import YOLO
import numpy as np

class TargetDetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf_threshold: float = 0.35):
        """
        model_name: yolov8n (Nano) gömülü sistemlerde yüksek FPS için optimize edilmiştir.
        conf_threshold: Yanlış pozitifleri (false positive) engellemek için güven eşiği.
        """
        print(f"[INFO] Model yukleniyor: {model_name}...")
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray):
        """
        Kare üzerinde çıkarım (inference) yapar.
        Dönüş: [[x1, y1, x2, y2, score, class_id], ...] formatında numpy dizisi.
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            score = float(box.conf[0])
            class_id = int(box.cls[0])
            detections.append([x1, y1, x2, y2, score, class_id])

        return np.array(detections) if len(detections) > 0 else np.empty((0, 6))

if __name__ == "__main__":
    # Test amaçlı boş bir kare ile modeli ayağa kaldır
    detector = TargetDetector()
    sample_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(sample_frame)
    print(f"[BASARILI] Detector hazir. Test cikarim sonucu boyut: {res.shape}")
