# live_final2 - Live Camera Heart-Rate Estimator

Standalone live webcam version of the `final_2` green-channel heart-rate pipeline
(MediaPipe forehead + both cheeks -> HSV skin mask -> frame-to-frame difference ->
MAD spike clipping -> 0.7–3.0 Hz Butterworth bandpass -> zero-padded FFT fusion ->
median smoothing).

## How to run
From the `project` folder:
```bash
python3 live_final2/live_final2.py
```
If you have multiple cameras (or Continuity Camera / external webcam), pass the camera index:
```bash
python3 live_final2/live_final2.py 1
```

## Controls
- **Q** or **Esc**: quit
- **R**: reset the rolling buffer and start a fresh measurement

## macOS Camera Permission
The first time you run this, macOS will ask for Camera permission for Terminal / VS Code.
If the camera fails to open, check:
`System Settings -> Privacy & Security -> Camera` and allow your terminal or editor.

## Tips for accurate live readings
- Wait **10 seconds** for the first HR estimate (the window expands smoothly up to **20 seconds**).
- Keep your head still while measuring; sudden motion causes noise.
- Use steady, even lighting on your face and avoid strong backlight or flickering lamps.
