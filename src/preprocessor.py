import cv2
import numpy as np

class ImagePreprocessor:
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
        # CLAHE: Kontrastı yerel bölgelerde dengeleyerek aşırı parlamayı önler
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def enhance_contrast(self, frame: np.ndarray) -> np.ndarray:
        """
        Düşük ışık veya sisli karelerde renk bozulmasını önlemek için 
        BGR -> LAB renk uzayına geçer ve sadece L (parlaklık) kanalını dengeler.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Parlaklık kanalına CLAHE filtresi uygula
        l_enhanced = self.clahe.apply(l_channel)
        
        # Kanalları birleştirip tekrar BGR uzayına dönüştür
        lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    def simulate_fog(self, frame: np.ndarray, fog_intensity: float = 0.5) -> np.ndarray:
        """
        Zorlu hava koşullarını test etmek için yapay sis ekler.
        """
        fog = np.full_like(frame, 220, dtype=np.uint8)
        return cv2.addWeighted(frame, 1.0 - fog_intensity, fog, fog_intensity, 0)

if __name__ == "__main__":
    # Modülün bağımsız çalıştığını doğrulamak için test bloku
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    processor = ImagePreprocessor()
    foggy = processor.simulate_fog(test_img, 0.4)
    enhanced = processor.enhance_contrast(foggy)
    print("[BASARILI] ImagePreprocessor modulu calisiyor ve test edildi.")
