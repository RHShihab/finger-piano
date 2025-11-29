#!/usr/bin/env python3
"""
Test pygame audio playback in isolation.
"""
import numpy as np
import pygame

print("Starting pygame audio test...")

# Initialize pygame mixer (mono instead of stereo)
pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
print("Pygame mixer initialized (mono).")

# Create a simple sine wave
sample_rate = 44100
duration = 1.0
freq = 440.0

t = np.linspace(0, duration, int(sample_rate * duration), False)
wave = 0.3 * np.sin(2 * np.pi * freq * t)

# Exponential decay envelope
env = np.exp(-2.0 * t)
audio = wave * env

# Normalize to int16 and reshape to stereo (pygame stereo requirement)
audio *= 32767 / np.max(np.abs(audio))
audio = audio.astype(np.int16)
# Duplicate mono channel to stereo (left and right) with C-contiguous layout
audio_stereo = np.array([audio, audio], dtype=np.int16).T
audio_stereo = np.ascontiguousarray(audio_stereo)

print(f"Audio array created: stereo shape {audio_stereo.shape}, dtype={audio_stereo.dtype}, C-contiguous={audio_stereo.flags['C_CONTIGUOUS']}")

try:
    sound = pygame.sndarray.make_sound(audio_stereo)
    print("Sound object created. Playing...")
    sound.play()
    pygame.time.wait(int(duration * 1000) + 500)
    print("Playback completed successfully!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

pygame.mixer.quit()
print("Test finished.")
