import numpy as np
from scipy.io.wavfile import write
import os

# Create folder for test samples
os.makedirs("test_samples", exist_ok=True)

# Audio parameters
sample_rate = 16000  # 16 kHz
speech_duration = 2  # seconds
pause_short = 0.5    # short pause (0.5s)
pause_long = 3       # long pause (3s)
freq = 440           # frequency to simulate "speech" tone

def generate_tone(duration_s, sample_rate, freq=440):
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), False)
    tone = 0.5 * np.sin(2 * np.pi * freq * t)
    return tone.astype(np.float32)

def generate_silence(duration_s, sample_rate):
    return np.zeros(int(sample_rate * duration_s), dtype=np.float32)

# Example 1: short pause in the middle of speech
speech1 = generate_tone(1, sample_rate)       # first part of speech
pause1 = generate_silence(pause_short, sample_rate)
speech2 = generate_tone(1, sample_rate)       # second part of speech
sample1 = np.concatenate([speech1, pause1, speech2])
write("test_samples/sample1_short_pause.wav", sample_rate, sample1)

# Example 2: long silence at the end
speech = generate_tone(2, sample_rate)
pause_long_silence = generate_silence(pause_long, sample_rate)
sample2 = np.concatenate([speech, pause_long_silence])
write("test_samples/sample2_long_silence.wav", sample_rate, sample2)

# Example 3: multiple short pauses
speech1 = generate_tone(0.8, sample_rate)
pause1 = generate_silence(0.3, sample_rate)
speech2 = generate_tone(0.8, sample_rate)
pause2 = generate_silence(0.4, sample_rate)
speech3 = generate_tone(0.8, sample_rate)
sample3 = np.concatenate([speech1, pause1, speech2, pause2, speech3])
write("test_samples/sample3_multiple_pauses.wav", sample_rate, sample3)

print("Test samples generated in folder 'test_samples'")
