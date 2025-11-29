import importlib

packages = [
    ("ultralytics", "YOLO from ultralytics"),
    ("cv2", "OpenCV"),
    ("cvzone", "cvzone"),
    ("cvzone.HandTrackingModule", "cvzone HandTrackingModule"),
    ("mediapipe", "MediaPipe"),
    ("torch", "PyTorch"),
    ("numpy", "NumPy"),
]

failed = []
for pkg, desc in packages:
    try:
        importlib.import_module(pkg)
        print(f"OK: {desc} ({pkg})")
    except Exception as e:
        print(f"FAIL: {desc} ({pkg}) -> {e.__class__.__name__}: {e}")
        failed.append((pkg, str(e)))

if failed:
    print('\nSome imports failed. See messages above.')
    raise SystemExit(1)
else:
    print('\nAll imports OK.')
