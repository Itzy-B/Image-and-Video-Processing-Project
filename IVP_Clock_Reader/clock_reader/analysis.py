from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .preprocessing import ClockRegion, load_image, draw_detection
from .hand_detection import HandCandidate
from .time_reader import TimeReading, FALLBACK_TIME
from .competition import detect


@dataclass
class ImageResult:
    path: Path
    original: np.ndarray
    clock: ClockRegion
    candidates: list[HandCandidate]
    reading: TimeReading | None
    elapsed_ms: float

    @property
    def prediction(self):
        return self.reading.text() if self.reading else FALLBACK_TIME

    @property
    def status(self):
        if self.reading is None:
            return 'Fallback time'
        if not self.clock.found:
            return 'Face not confirmed'
        if self.reading.hour_hand is self.reading.minute_hand:
            return 'One direction / possible overlap'
        return 'Two hand directions'

    def original_overlay(self):
        return draw_detection(self.original, self.clock)

    def hand_overlay(self):
        image = self.clock.image_bgr.copy()
        if self.reading is None:
            return image
        for hand, color, label in ((self.reading.hour_hand, (40, 220, 255), 'H'),
                                   (self.reading.minute_hand, (255, 180, 40), 'M')):
            hub = hand.hub or self.clock.center_xy
            angle = np.deg2rad(hand.angle_deg)
            radius = hand.length * self.clock.radius_px
            start = tuple(round(v) for v in hub)
            tip = (round(hub[0] + radius*np.sin(angle)), round(hub[1] - radius*np.cos(angle)))
            cv2.line(image, start, tip, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(image, start, tip, color, 2, cv2.LINE_AA)
            cv2.putText(image, label, (tip[0]+5, tip[1]), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        cv2.circle(image, start, 5, (0, 220, 0), -1)
        return image


def analyze_image(path):
    start = perf_counter()
    original = load_image(path)
    clock, candidates, reading = detect(original)
    return ImageResult(Path(path), original, clock, candidates, reading, (perf_counter()-start)*1000)
