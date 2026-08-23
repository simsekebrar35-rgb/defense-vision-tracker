import cv2
import time
import numpy as np
from preprocessor import ImagePreprocessor
from detector import TargetDetector
from tracker import DefenseTracker

def run_pipeline(video_source=0, simulate_harsh_weather=True):
    """
    Savunma Sanayii Hedef Tespit ve Takip Ana Boru Hattı.
    video_source: 0 (webcam) veya 'data/test_video.mp4' dosya yolu.
    """
    cap = cv2.VideoCapture(video_source)
    
    # Kamera/Video açılamazsa sentetik test akışı üret
    use_synthetic = False
    if not cap.isOpened():
        print("[UYARI] Kamera veya video kaynagi bulunamadi. Sentetik test moduna geciliyor...")
        use_synthetic = True

    preprocessor = ImagePreprocessor(clip_limit=3.0)
    detector = TargetDetector(model_name="yolov8n.pt", conf_threshold=0.30)
    tracker = DefenseTracker(max_age=10, min_hits=2, iou_threshold=0.3)

    print("[BILGI] Pipeline baslatildi. Cikmak icin video penceresindeyken 'q' tusuna basin.")
    
    prev_time = time.time()
    frame_count = 0

    while True:
        if use_synthetic:
            # Yapay hareket eden hedef içeren sentetik kare (640x480)
            frame = np.full((480, 640, 3), 50, dtype=np.uint8)
            x_pos = int((frame_count * 5) % 550) + 40
            cv2.rectangle(frame, (x_pos, 200), (x_pos + 60, 260), (200, 200, 200), -1)
            time.sleep(0.03)
        else:
            ret, frame = cap.read()
            if not ret:
                print("[BILGI] Video akisi tamamlandi.")
                break

        frame_count += 1
        start_process_time = time.time()

        # 1. Kötü Hava Simülasyonu (Opsiyonel)
        if simulate_harsh_weather:
            processed_input = preprocessor.simulate_fog(frame, fog_intensity=0.55)
        else:
            processed_input = frame.copy()

        # 2. Görüntü İyileştirme Katmanı (CLAHE / LAB uzayı)
        enhanced_frame = preprocessor.enhance_contrast(processed_input)

        # 3. YOLOv8 Hedef Tespiti
        detections = detector.detect(enhanced_frame)

        # 4. Kalman Filtresi ile Durum Tahmini ve Takip
        tracked_objects = tracker.update(detections)

        # 5. Performans ve Gecikme Metrikleri
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        latency_ms = (curr_time - start_process_time) * 1000.0
        prev_time = curr_time

        # 6. Görselleştirme
        display_frame = enhanced_frame.copy()
        for obj in tracked_objects:
            x1, y1, x2, y2, track_id, _ = map(int, obj)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"TARGET-ID: {track_id}"
            cv2.putText(display_frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Metrik Bilgilerini Ekrana Yazdır
        cv2.putText(display_frame, f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms", 
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(display_frame, f"Active Tracks: {len(tracked_objects)}", 
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Terminal Log Çıktısı (Headless / Arayüzsüz Ortamlar İçin)
        if frame_count % 15 == 0:
            print(f"[METRIK] Kare: {frame_count} | FPS: {fps:.1f} | Gecikme: {latency_ms:.1f}ms | Takip Edilen Hedef: {len(tracked_objects)}")

        # GUI Penceresi (X11 / Masaüstü ortamında açıksa)
        try:
            cv2.imshow("Defense Vision Target Tracking (CLAHE + YOLO + Kalman)", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        except Exception:
            # Sanal makinede GUI yoksa sadece terminalden devam etsin
            pass

    if not use_synthetic:
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_pipeline(video_source=0, simulate_harsh_weather=True)
