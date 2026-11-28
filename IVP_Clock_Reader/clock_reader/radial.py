from __future__ import annotations

import cv2
import numpy as np

from .hand_detection import HandCandidate, angle_diff_deg


ANGLES = np.arange(720, dtype=np.float32) * np.pi / 360
RADII = np.linspace(.10, .88, 80, dtype=np.float32)
SIN = np.sin(ANGLES)[:, None]
COS = np.cos(ANGLES)[:, None]


def radial_profile(lab, hub, radius):
    x = hub[0] + SIN * RADII * radius
    y = hub[1] - COS * RADII * radius
    polar = cv2.remap(lab, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    evidence = np.zeros(polar.shape[:2], np.float32)
    narrow = np.zeros_like(evidence)
    rows = np.arange(len(ANGLES))[:, None]
    cols = np.arange(len(RADII))[None, :]
    # Compare a ray with pixels on both sides of it.
    for width in (2.5, 5., 9., 15.):
        shift = np.maximum(1, np.rint(np.arctan(width / (RADII * radius)) * 360 / np.pi)).astype(int)
        left = polar[(rows - shift) % len(ANGLES), cols]
        right = polar[(rows + shift) % len(ANGLES), cols]
        dl = polar - left
        dr = polar - right
        # Reject a simple boundary between two flat areas.
        strength = np.sqrt(np.maximum(0, np.sum(dl * dr, axis=2)))
        strength = np.minimum(strength, np.minimum(np.linalg.norm(dl, axis=2), np.linalg.norm(dr, axis=2)))
        strength = np.clip((strength - 6) / 45, 0, 1)
        evidence = np.maximum(evidence, strength)
        if width <= 5:
            narrow = np.maximum(narrow, strength)
    return evidence, narrow, polar


def profile_scores(evidence):
    smooth = cv2.blur(evidence, (5, 3))
    # Hands have sustained evidence across the inner face, not just at the rim.
    cumulative = np.cumsum(smooth - .22, axis=1)
    cumulative[:, :22] = -100
    ends = np.argmax(cumulative, axis=1)
    scores = cumulative[np.arange(len(ends)), ends] / 45
    inner = np.mean(smooth[:, 5:27], axis=1)
    scores *= np.minimum(1, inner / .40)
    return scores, ends


def peaks(scores, limit=12, separation=8):
    remaining = scores.copy()
    for _ in range(limit):
        i = int(np.argmax(remaining))
        if remaining[i] < .065:
            break
        yield i
        remaining[(np.arange(i - separation, i + separation + 1)) % len(scores)] = -1


def find_radial_hands(clock):
    radius = clock.radius_px
    lab = cv2.cvtColor(clock.image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (3, 3), .65)
    lab[:, :, 1:] *= .85
    cx, cy = clock.center_xy
    best = None
    # Search around the face centre because the actual pivot may be displaced.
    def check(hub):
        nonlocal best
        ev, narrow, polar = radial_profile(lab, hub, radius)
        scores, ends = profile_scores(ev)
        top = list(peaks(scores, 5, 24))
        if not top:
            return
        first = scores[top[0]]
        second = max((scores[i] for i in top[1:] if 15 < angle_diff_deg(i/2, top[0]/2) < 165), default=first*.45)
        quality = first + .85*second - .5*np.hypot(hub[0]-cx, hub[1]-cy)/radius
        if best is None or quality > best[0]:
            best = quality, hub, ev, narrow, polar, scores, ends
    check((cx, cy))
    for dy in (-.075, -.0375, 0, .0375, .075):
        for dx in (-.075, -.0375, 0, .0375, .075):
            if dx or dy:
                check((cx+dx*radius, cy+dy*radius))
    if best is None:
        return (cx, cy), []
    bx, by = best[1]
    for dy in (-.018, 0, .018):
        for dx in (-.018, 0, .018):
            if dx or dy:
                check((bx+dx*radius, by+dy*radius))
    _, hub, evidence, narrow, polar, scores, ends = best
    candidates = []
    for i in peaks(scores, 10, 14):
        # Refine the angle with the centre of its local peak.
        idx = np.arange(i-5, i+6) % len(scores)
        weights = np.maximum(0, scores[idx] - .7*scores[i])
        angle = (i + np.average(np.arange(-5,6), weights=weights)) / 2 % 360
        end = ends[i]
        smoothed = np.convolve(evidence[i], np.ones(5)/5, mode='same')
        for k in range(23, end-6):
            if np.mean(smoothed[k:k+7]) < .14:
                end = k
                break
        length = float(RADII[end])
        if length < .30:
            continue
        # Estimate the width from the contrast at small and large offsets.
        large = np.mean(evidence[i, 8:end+1])
        small = np.mean(narrow[i, 8:end+1])
        thickness = 2 + 12*(1-min(1, small/max(.001, large)))
        colour = tuple(float(v) for v in np.median(polar[i, 8:end+1], axis=0))
        candidates.append(HandCandidate(float(angle), length, float(thickness), float(scores[i]), hub, colour))
    return hub, candidates
