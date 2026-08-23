# Defense Vision Tracker

Zorlu hava koşullarında (sis, düşük kontrast) hedef tespiti ve takibi yapan bilgisayarlı görü ve durum tahmini boru hattı.

## Özellikler
- **Görüntü İyileştirme:** LAB renk uzayında CLAHE algoritması.
- **Hedef Tespiti:** YOLOv8 mimarisi.
- **Durum Tahmini:** Kalman Filtresi ile kesintisiz hedef takibi.

## Çalıştırma
python src/main.py
# Defense Vision Tracker: Zorlu Koşullarda Hedef Tespiti ve Durum Tahmini

Bu proje; sis, düşük kontrast ve gürültülü sensör ortamlarında hedef tespit ve takip sürekliliğini sağlamak amacıyla geliştirilmiş modüler bir Bilgisayarlı Görü (Computer Vision) ve Durum Tahmini (State Estimation) boru hattıdır.

## Sistem Mimarisi
1. **Ön İşleme (Preprocessing):** BGR -> LAB renk uzayı dönüşümü ve CLAHE ile dinamik kontrast iyileştirme.
2. **Hedef Tespiti (Detection):** Gömülü sistemler için optimize edilmiş YOLOv8 Nano mimarisi.
3. **Durum Tahmini ve Takip (Tracking):** 7 boyutlu durum vektörüne sahip Kalman Filtresi ve Hungarian (Macar) algoritması ile veri ilişkilendirme.
4. **Telemetri ve Metrik Analizi:** Canlı FPS ve milisaniye (ms) cinsinden gecikme raporlama.

## Proje Dosya Yapısı
- `src/preprocessor.py`: CLAHE ve görüntü iyileştirme katmanı.
- `src/detector.py`: YOLOv8 nesne tespiti modülü.
- `src/tracker.py`: Kalman Filtresi takip motoru.
- `src/main.py`: Boru hattı ve performans ölçümü.

## Kurulum ve Çalıştırma
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/main.py

