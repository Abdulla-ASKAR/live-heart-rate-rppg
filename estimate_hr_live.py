"""Live Mac camera heart-rate estimator using the final_2 green-channel pipeline.

Run:  python3 estimate_hr_live.py        (default camera 0)
      python3 estimate_hr_live.py 1      (if camera 1 is preferred)
Press Q or Esc to quit, R to reset the rolling buffer.
"""
from collections import deque
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "face_landmarker.task"

REGIONS = {
    "forehead":    [54, 103, 109, 10, 338, 297, 332, 284, 300, 293, 296, 336, 107, 66, 63, 70],
    "left_cheek":  [116, 117, 118, 119, 100, 142, 203, 206, 207, 187, 123],
    "right_cheek": [345, 346, 347, 348, 329, 371, 423, 426, 427, 411, 352],
}
SHRINK = {"forehead": 0.65, "left_cheek": 0.85, "right_cheek": 0.85}
COLORS = {"forehead": (0, 255, 255), "left_cheek": (255, 255, 0), "right_cheek": (255, 0, 255)}

MIN_SECONDS = 10      # show first HR estimate after 10 s
MAX_SECONDS = 20      # rolling window length (matches final_2)
UPDATE_EVERY = 1.0    # refresh HR every 1 second
LOW, HIGH = 0.7, 3.0  # pulse band in Hz (42-180 BPM)
CLIP = 2              # cut motion spikes above 2 x robust std
SMOOTH = 3            # median of the last 3 estimates


def outline(face, name, w, h):
    """Region outline in pixels, shrunk towards its centre."""
    pts = np.array([[face[i].x * w, face[i].y * h] for i in REGIONS[name]])
    centre = pts.mean(axis=0)
    pts = centre + (pts - centre) * SHRINK[name]
    if name == "forehead":
        pts[:, 1] -= 0.015 * h
    return pts.astype(np.int32)


def skin_mask(frame, region):
    """Keep only skin-coloured pixels inside the region (no glare, no dark hair)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, (0, 15, 60), (25, 160, 250)) | cv2.inRange(hsv, (130, 15, 60), (179, 160, 250))
    skin[cv2.inRange(hsv, (0, 0, 235), (179, 35, 255)) > 0] = 0
    return cv2.bitwise_and(region, skin)


def clean_signal(green, fps):
    """Green -> frame-to-frame change -> remove spikes -> band-pass."""
    change = np.diff(green, prepend=green[0])
    spread = 1.48 * np.median(np.abs(change - np.median(change)))
    if spread > 0:
        change = np.clip(change, -CLIP * spread, CLIP * spread)
    band = butter(3, [LOW, HIGH], "bandpass", fs=fps, output="sos")
    return sosfiltfilt(band, change - change.mean())


def power_spectrum(piece, fps):
    """Zero-padded FFT power in the pulse band, scaled to sum to 1."""
    power = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), 8192)) ** 2
    freq = np.fft.rfftfreq(8192, 1 / fps)
    keep = (freq >= LOW) & (freq <= HIGH)
    total = power[keep].sum()
    return freq[keep] * 60, power[keep] / (total if total > 0 else 1.0)


def estimate_live_hr(times, buffers):
    """Compute HR (BPM) and latest cleaned rPPG wave from rolling 10-20 s buffers."""
    if len(times) < 60:
        return None, None
    span = times[-1] - times[0]
    if span < MIN_SECONDS:
        return None, None
    fps = (len(times) - 1) / span
    if fps <= 2 * HIGH + 0.5:
        return None, None

    even_t = np.linspace(times[0], times[-1], len(times))
    spectra = []
    waves = []
    for name in REGIONS:
        vals = np.array(buffers[name], dtype=float)
        ok = np.isfinite(vals)
        if ok.mean() < 0.7:
            return None, None
        uniform_green = np.interp(even_t, times[ok], vals[ok])
        filtered = clean_signal(uniform_green, fps)
        spectra.append(power_spectrum(filtered, fps))
        std = np.std(filtered)
        waves.append(filtered / (std if std > 0 else 1.0))

    bpm = spectra[0][0]
    combined = sum(share for _, share in spectra)
    mean_wave = np.mean(waves, axis=0)
    return float(bpm[np.argmax(combined)]), mean_wave[-150:]


def draw_banner(frame, face_found, span, fps_live, current_hr):
    """Draw status and HR readout at the top of the frame."""
    frame[:75] = (frame[:75] * 0.35).astype(np.uint8)
    if not face_found:
        headline, color = "No face detected - look at the camera", (0, 140, 255)
    elif current_hr is None:
        headline = f"Measuring HR... {min(int(span), MIN_SECONDS)}/{MIN_SECONDS} s (hold still)"
        color = (0, 220, 255)
    else:
        headline, color = f"Heart Rate: {current_hr:.1f} BPM", (80, 255, 80)

    cv2.putText(frame, headline, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    sub = f"Window: {span:.0f}s/{MAX_SECONDS}s | FPS: {fps_live:.1f} | Q: quit  R: reset"
    cv2.putText(frame, sub, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)


def draw_rppg_plot(frame, wave):
    """Draw the latest cleaned rPPG pulse waveform at the bottom of the frame."""
    if wave is None or len(wave) < 2:
        return
    h, w = frame.shape[:2]
    box_h, pad = 90, 14
    y0 = h - box_h - pad
    frame[y0:h - pad, pad:w - pad] = (frame[y0:h - pad, pad:w - pad] * 0.35).astype(np.uint8)
    cv2.putText(frame, "Live rPPG Pulse Signal (filtered)", (pad + 8, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 80), 1, cv2.LINE_AA)
    peak = max(float(np.max(np.abs(wave))), 1e-6)
    xs = np.linspace(pad + 8, w - pad - 8, len(wave)).astype(np.int32)
    mid_y = y0 + 54
    ys = (mid_y - (wave / peak) * 26).astype(np.int32)
    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], False, (80, 255, 80), 2, cv2.LINE_AA)


def main():
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if not MODEL.is_file():
        print(f"Model not found: {MODEL}")
        sys.exit(1)

    video = cv2.VideoCapture(cam_index)
    if not video.isOpened():
        print(f"Could not open camera {cam_index}.")
        print("On macOS: check System Settings -> Privacy & Security -> Camera,")
        print(f"or try another camera index: python3 {Path(__file__).name} 1")
        sys.exit(1)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )

    times = deque()
    buffers = {name: deque() for name in REGIONS}
    history = deque(maxlen=SMOOTH)
    current_hr = None
    current_wave = None
    t0 = time.monotonic()
    last_ms = 0
    last_face_time = 0.0
    last_update = 0.0

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as model:
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = time.monotonic() - t0
                t_ms = max(last_ms + 1, round(now * 1000))
                last_ms = t_ms

                result = model.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                    t_ms,
                )
                face_found = bool(result.face_landmarks)

                if face_found:
                    last_face_time = now
                    face = result.face_landmarks[0]
                    for p in face:
                        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 1, (0, 255, 0), -1)
                    times.append(now)
                    for name in REGIONS:
                        poly = outline(face, name, w, h)
                        region = np.zeros((h, w), np.uint8)
                        cv2.fillPoly(region, [poly], 255)
                        mask = skin_mask(frame, region)
                        green_mean = cv2.mean(frame, mask=mask)[1] if cv2.countNonZero(mask) else np.nan
                        buffers[name].append(green_mean)
                        cv2.polylines(frame, [poly], True, COLORS[name], 2)
                elif times:
                    if now - last_face_time > 2.0:
                        times.clear()
                        for q in buffers.values():
                            q.clear()
                        history.clear()
                        current_hr = None
                    else:
                        times.append(now)
                        for name in REGIONS:
                            buffers[name].append(np.nan)

                while times and now - times[0] > MAX_SECONDS:
                    times.popleft()
                    for q in buffers.values():
                        q.popleft()

                span = (times[-1] - times[0]) if len(times) > 1 else 0.0
                fps_live = (len(times) - 1) / span if span > 0 else 0.0

                if span >= MIN_SECONDS and now - last_update >= UPDATE_EVERY:
                    hr, wave = estimate_live_hr(np.array(times), buffers)
                    if hr is not None:
                        history.append(hr)
                        current_hr = float(np.median(history))
                        current_wave = wave
                        last_update = now

                draw_banner(frame, face_found, span, fps_live, current_hr)
                draw_rppg_plot(frame, current_wave)
                cv2.imshow("Live Heart Rate - final_2", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    times.clear()
                    for q in buffers.values():
                        q.clear()
                    history.clear()
                    current_hr = None
                    current_wave = None
                    last_update = now
        finally:
            video.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
