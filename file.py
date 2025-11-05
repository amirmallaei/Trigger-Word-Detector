import os
import numpy as np
import sounddevice as sd
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models

class TriggerWordDetector:
    def __init__(self, sr=16000, duration=1.5):
        self.sr = sr  
        self.duration = duration
        self.model = None
        self.trigger_word = None

    def record_audio(self, filename):
        """Record short audio and save as .wav"""
        print(f"Recording '{filename}'...")
        audio = sd.rec(int(self.sr * self.duration), samplerate=self.sr, channels=1)
        sd.wait()
        librosa.output.write_wav(filename, audio.flatten(), self.sr)
        print(f"Saved {filename}")

    def extract_features(self, filename):
        """Extract MFCC features from an audio file"""
        y, sr = librosa.load(filename, sr=self.sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        return np.mean(mfcc.T, axis=0)

    def collect_samples(self):
        """Ask user for trigger word and record samples"""
        self.trigger_word = input("Enter your trigger word: ").strip().lower()
        os.makedirs("samples", exist_ok=True)

        print(f"\nPlease say '{self.trigger_word}' 5 times:")
        trigger_features = []
        for i in range(5):
            input(f"Press Enter and say '{self.trigger_word}' ({i+1}/5)...")
            filename = f"samples/{self.trigger_word}_{i+1}.wav"
            self.record_audio(filename)
            feat = self.extract_features(filename)
            trigger_features.append(feat)

        print("\nNow recording 5 background words...")
        background_features = []
        for i in range(5):
            input(f"Press Enter and say something else ({i+1}/5)...")
            filename = f"samples/background_{i+1}.wav"
            self.record_audio(filename)
            feat = self.extract_features(filename)
            background_features.append(feat)

        X = np.array(trigger_features + background_features)
        y = np.array([1]*5 + [0]*5)
        return X, y

    def build_model(self, input_dim):
        """Build simple RNN model"""
        model = models.Sequential([
            layers.Input(shape=(input_dim, 1)),
            layers.SimpleRNN(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def train_model(self, X, y):
        """Train the RNN"""
        X = np.expand_dims(X, axis=2)
        self.model = self.build_model(X.shape[1])
        print("\nTraining model...")
        self.model.fit(X, y, epochs=20, verbose=0)
        print(">> Model trained successfully! <<")

    def listen_for_trigger(self):
        """Continuously listen for the trigger word"""
        print(f"\n🎧 Listening for the word '{self.trigger_word}' (Ctrl+C to stop)...")
        while True:
            filename = "temp.wav"
            self.record_audio(filename)
            feat = self.extract_features(filename)
            feat = np.expand_dims(np.expand_dims(feat, axis=0), axis=2)
            prediction = self.model.predict(feat, verbose=0)[0][0]
            if prediction > 0.6:
                print(f"Trigger word '{self.trigger_word}' detected!")
            else:
                print("No match...")

if __name__ == "__main__":
    detector = TriggerWordDetector()
    X, y = detector.collect_samples()
    detector.train_model(X, y)
    detector.listen_for_trigger()