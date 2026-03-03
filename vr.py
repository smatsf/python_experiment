import sounddevice as sd
from scipy.io.wavfile import write

fs =44100
seconds = int(input("Enter recording time in seconds: "))
print("Recording...")
recording = sd.rec(int(seconds *fs),
samplerate=fs,
channels=1,
device=1
)
sd.wait()
write("MyRecording.wav",fs,recording)
print("Saved as MyRecording.wav")