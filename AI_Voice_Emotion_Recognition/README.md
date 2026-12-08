# AI-Powered Voice Emotion Recognition System Using Vector Calculus

## What this project does
This beginner-friendly demonstration records speech from the browser microphone, analyses the waveform, calculates basic mathematical features, and sends the processed audio to a pretrained speech-emotion AI model.

## Important
- This is an educational prototype, not a medical or mental-health assessment.
- The selected pretrained model's emotion labels depend on its training data. It may not produce all five categories in the PPT (Happy, Sad, Angry, Fear, Surprise).
- Model scores are estimates, not proof of a speaker's actual feelings.
- The first run needs an internet connection to download the pretrained model.

## Requirements
- Python 3.10 or 3.11 recommended
- A laptop with a microphone
- Internet for installing packages and downloading the model

## Installation (Windows)
1. Extract this ZIP file.
2. Open the extracted folder.
3. Open Command Prompt in this folder.
4. Create a virtual environment:

   `py -m venv .venv`

5. Activate it:

   `.venv\Scripts\activate`

6. Install packages:

   `python -m pip install --upgrade pip`

   `pip install -r requirements.txt`

7. Run the app:

   `streamlit run app.py`

8. A browser tab opens. Allow microphone access, click **Start recording**, speak for 3–8 seconds, then click **Stop recording**.

## Mathematics used
Let the sampled voice signal be represented by a vector:
`x = [x1, x2, ..., xN]`.

- **Signal vector:** each sample is one component of the signal vector.
- **Discrete gradient:** `g[i] = x[i+1] - x[i]` approximates the change in amplitude between neighbouring samples (a discrete derivative).
- **Gradient norm:** `||g|| = sqrt(sum(g[i]^2))` summarises the size of those changes.
- **RMS energy:** `sqrt((1/N) * sum(x[i]^2))` measures average signal amplitude/energy.
- **Frequency analysis:** the Fast Fourier Transform (FFT) converts the signal from time representation to frequency components.
- **Pitch estimate:** YIN estimates the fundamental frequency of voiced sections.

These are vector/signal-processing calculations related to the mathematical analysis described in the PPT. The AI classifier itself is a pretrained deep-learning model; do not claim that the model was trained by this project unless you separately train it on a labelled dataset.

## Module mapping
### Module 1 — Voice Data Collection and Preprocessing
- Record voice through the microphone.
- Convert stereo audio to mono when required.
- Resample to 16 kHz.
- Normalize amplitude.
- Display the cleaned waveform.

### Module 2 — Feature Extraction and AI Emotion Classification
- Calculate RMS energy, discrete gradient norm, dominant frequency and estimated pitch.
- Represent the measurements as a feature set/vector.
- Pass the processed waveform to the pretrained AI classifier.
- Display the predicted label and model scores.

## Troubleshooting
- **Microphone not appearing:** allow microphone access in the browser and check Windows microphone permissions.
- **Package installation error:** use Python 3.10/3.11 and run `python -m pip install -r requirements.txt`.
- **Model download error:** check internet access and try again.
- **Noisy recording:** move to a quieter place and speak clearly for a few seconds.
- **App command not found:** activate `.venv` first, then run `python -m streamlit run app.py`.

## Viva explanation (short)
"Our project records a voice sample and treats the digital audio as a vector of amplitude values. We preprocess it, calculate signal features such as RMS energy and the discrete gradient norm, and examine its frequency content using FFT. A pretrained AI speech model then estimates the emotion category. The mathematical part helps us represent and analyse the voice signal, while AI performs the final classification."
