import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

class TargetTrack:
    track_count = 0

    def __init__(self, bbox):
        TargetTrack.track_count += 1
        self.track_id = TargetTrack.track_count
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1

        # Durum vektörü: [merkez_x, merkez_y, alan, en_boy_orani, vx, vy, va]
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # F: Durum Geçiş Matrisi (Sabit Hız Modeli)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])

        # H: Ölçüm Matrisi
        self.kf.H = np.zeros((4, 7))
        self.kf.H[0, 0] = 1
        self.kf.H[1, 1] = 1
        self.kf.H[2, 2] = 1
        self.kf.H[3, 3] = 1

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0  # Başlangıç hız belirsizliği
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._bbox_to_z(bbox)

    def _bbox_to_z(self, bbox):
        # [x1, y1, x2, y2] -> [merkez_x, merkez_y, alan, en_boy_orani]
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h
        r = w / float(h) if h > 0 else 1.0
        return np.array([x, y, s, r]).reshape((4, 1))

    def _z_to_bbox(self, x):
        # [merkez_x, merkez_y, alan, en_boy_orani] -> [x1, y1, x2, y2]
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w if w > 0 else 0
        return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]).reshape((1, 4))

    def predict(self):
        # Alan sıfırın altına düşerse düzelt
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.x)[0]

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))


class DefenseTracker:
    def __init__(self, max_age: int = 5, min_hits: int = 2, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        detections: [[x1, y1, x2, y2, score, class_id], ...]
        Dönüş: [[x1, y1, x2, y2, track_id, class_id], ...]
        """
        # 1. Mevcut izlerin durumlarını Kalman ile tahmin et (Predict)
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[t, :] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        self.trackers = [t for i, t in enumerate(self.trackers) if i not in to_del]
        trks = np.delete(trks, to_del, axis=0)

        # 2. Eşleştirme (Hungarian / Linear Assignment ile IoU bazlı)
        matched, unmatched_dets, unmatched_trks = self._associate(detections[:, :4] if len(detections) > 0 else np.empty((0, 4)), trks[:, :4])

        # 3. Eşleşen izleri güncelle (Update)
        for d, t in matched:
            self.trackers[t].update(detections[d, :4])

        # 4. Eşleşmeyen yeni tespitler için yeni takip başlat
        for d in unmatched_dets:
            trk = TargetTrack(detections[d, :4])
            self.trackers.append(trk)

        # 5. Aktif ve güvenilir izleri listele
        ret = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk._z_to_bbox(trk.kf.x)[0]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or trk.hits <= self.min_hits):
                ret.append(np.concatenate((d, [trk.track_id, 0])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return np.concatenate(ret) if len(ret) > 0 else np.empty((0, 6))

    def _associate(self, detections, trackers):
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

        iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = self._iou(det, trk)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched = []
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(trackers)))

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < self.iou_threshold:
                continue
            matched.append([r, c])
            if r in unmatched_detections: unmatched_detections.remove(r)
            if c in unmatched_trackers: unmatched_trackers.remove(c)

        return np.array(matched), np.array(unmatched_detections), np.array(unmatched_trackers)

    def _iou(self, bb_test, bb_gt):
        xx1 = np.maximum(bb_test[0], bb_gt[0])
        yy1 = np.maximum(bb_test[1], bb_gt[1])
        xx2 = np.minimum(bb_test[2], bb_gt[2])
        yy2 = np.minimum(bb_test[3], bb_gt[3])
        w = np.maximum(0., xx2 - xx1)
        h = np.maximum(0., yy2 - yy1)
        wh = w * h
        o = wh / ((bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1]) + (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1]) - wh)
        return o

if __name__ == "__main__":
    tracker = DefenseTracker()
    test_boxes = np.array([[10, 10, 50, 50, 0.9, 0], [100, 100, 150, 150, 0.85, 0]])
    tracks = tracker.update(test_boxes)
    print("[BASARILI] Kalman Tracker modulu hatasiz calisiyor.")
