#!/usr/bin/env python3
"""
Isolated audio-only test: confirm simpleaudio works in the venv without MediaPipe or camera.
"""
import numpy as np
import simpleaudio as sa

print("Starting audio-only test...")

# Create a simple sine wave at A4 (440 Hz)
sample_rate = 44100
duration = 1.0
freq = 440.0

t = np.linspace(0, duration, int(sample_rate * duration), False)
wave = 0.3 * np.sin(2 * np.pi * freq * t)

# Exponential decay envelope
env = np.exp(-2.0 * t)
audio = wave * env

# Normalize to int16
audio *= 32767 / np.max(np.abs(audio))
audio = audio.astype(np.int16)

print(f"Audio array created: {audio.shape}, dtype={audio.dtype}")
print("Playing tone via simpleaudio...")

try:
    play_obj = sa.play_buffer(audio.tobytes(), 1, 2, sample_rate)
    print("Playback started. Waiting for completion...")
    play_obj.wait_done()
    print("Playback completed successfully!")
except Exception as e:
    print(f"Error during playback: {e}")
    import traceback
    traceback.print_exc()

print("Audio-only test finished.")
