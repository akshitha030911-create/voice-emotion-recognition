import io
import numpy as np
import streamlit as st
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from streamlit_mic_recorder import mic_recorder
from transformers import pipeline

st.set_page_config(page_title="Voice Emotion Recognition", page_icon="🎙️", layout="centered")
st.title("🎙️ AI-Powered Voice Emotion Recognition")
st.write("Record a short voice sample and let the AI model estimate the emotion in the speech.")

MODEL_NAME = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

@st.cache_resource(show_spinner="Loading the speech emotion AI model (first run may take a few minutes)...")
def load_model():
    return pipeline(
        task="audio-classification",
        model=MODEL_NAME,
        top_k=None
    )

def analyse_signal(audio, sr):
    # Keep a mono, 16 kHz signal for consistent analysis.
    y = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
    sr = 16000
    if len(y) < int(0.5 * sr):
        raise ValueError("Please record at least half a second of speech.")
    y = y / (np.max(np.abs(y)) + 1e-9)

    # Basic signal features
    rms = float(np.sqrt(np.mean(y ** 2)))
    gradient = np.gradient(y)  # discrete approximation of dy/dt
    gradient_norm = float(np.linalg.norm(gradient))
    spectrum = np.abs(np.fft.rfft(y))
    frequencies = np.fft.rfftfreq(len(y), d=1/sr)
    dominant_frequency = float(frequencies[np.argmax(spectrum)]) if len(spectrum) else 0.0

    try:
        f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
        pitch_hz = float(np.median(f0))
    except Exception:
        pitch_hz = float("nan")

    return y, sr, {
        "RMS energy": rms,
        "Gradient vector norm": gradient_norm,
        "Dominant frequency (Hz)": dominant_frequency,
        "Estimated pitch (Hz)": pitch_hz
    }

recording = mic_recorder(
    start_prompt="Start recording",
    stop_prompt="Stop recording",
    just_once=True,
    use_container_width=True,
    format="wav",
    key="voice_recorder"
)

if recording:
    audio_bytes = recording["bytes"]
    try:
        audio, sr = sf.read(io.BytesIO(audio_bytes))
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        st.audio(audio_bytes, format="audio/wav")
        y, sr, features = analyse_signal(audio, sr)

        st.subheader("1. Signal analysis")
        c1, c2 = st.columns(2)
        c1.metric("Sampling rate", f"{sr} Hz")
        c2.metric("Duration", f"{len(y)/sr:.2f} seconds")
        st.write("**Extracted mathematical features**")
        st.table({k: [round(v, 4) if np.isfinite(v) else "Not available"] for k, v in features.items()})

        fig, ax = plt.subplots()
        time = np.arange(len(y)) / sr
        ax.plot(time, y, linewidth=0.7)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Preprocessed voice waveform")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("2. AI emotion prediction")
        with st.spinner("Analysing the voice..."):
            classifier = load_model()
            predictions = classifier({"raw": y, "sampling_rate": sr})

        # Model output labels are shown as returned by the model.
        predictions = sorted(predictions, key=lambda item: item["score"], reverse=True)
        top = predictions[0]
        st.success(f"Most likely emotion: **{top['label']}**")
        st.caption(f"Model confidence score: {top['score']:.1%} (not a clinical or psychological measurement)")

        st.write("**Prediction scores**")
        labels = [p["label"] for p in predictions]
        scores = [float(p["score"]) for p in predictions]
        fig2, ax2 = plt.subplots()
        ax2.barh(labels[::-1], scores[::-1])
        ax2.set_xlim(0, 1)
        ax2.set_xlabel("Model score")
        ax2.set_title("Emotion classification scores")
        st.pyplot(fig2)
        plt.close(fig2)

        st.info(
            "This is an educational demonstration. Voice emotion models can be wrong, "
            "and a person's voice does not reliably reveal their actual feelings or mental health."
        )
    except Exception as e:
        st.error(f"Could not process this recording: {e}")
        st.write("Try recording again in a quiet place and speak for 3–8 seconds.")

st.divider()
st.caption("Applied Mathematics project demonstration | Vector-based signal features + pretrained AI speech classifier")
