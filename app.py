import streamlit as st
import numpy as np
import librosa
import onnxruntime as ort
import io

from huggingface_hub import hf_hub_download

# --------------------------------
# PAGE SETTINGS
# --------------------------------

st.set_page_config(
    page_title="VoiceGuard",
    page_icon="🎙️",
    layout="wide"
)

MODEL_ID = "Hashim-Bhagad/voiceguard-xlsr-aasist-indic"

SAMPLE_RATE = 16000
WINDOW_SIZE = 64600
HOP_SIZE = 32300

LOW_THRESHOLD = 0.05393
HIGH_THRESHOLD = 0.50

st.title("🎙️ VoiceGuard")
st.subheader("AI Voice Cloning Risk Detection")

st.write(
    "Analyze an audio recording for patterns associated "
    "with AI-generated or spoofed speech."
)

st.info(
    "VoiceGuard provides a model-based risk signal. "
    "It cannot verify a speaker's identity."
)

# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="model.onnx"
    )

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    return session


# --------------------------------
# AUDIO ANALYSIS
# --------------------------------

def analyze_voice(audio_bytes):

    waveform, _ = librosa.load(
        io.BytesIO(audio_bytes),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(waveform) == 0:
        raise ValueError("Audio recording is empty.")

    duration = len(waveform) / SAMPLE_RATE

    energy = float(
        np.sqrt(np.mean(waveform ** 2))
    )

    # Prepare audio windows
    if len(waveform) < WINDOW_SIZE:

        repeated = np.tile(
            waveform,
            int(np.ceil(WINDOW_SIZE / len(waveform)))
        )

        windows = [repeated[:WINDOW_SIZE]]

    else:

        starts = list(
            range(
                0,
                len(waveform) - WINDOW_SIZE + 1,
                HOP_SIZE
            )
        )

        last_start = len(waveform) - WINDOW_SIZE

        if starts[-1] != last_start:
            starts.append(last_start)

        starts = starts[:8]

        windows = [
            waveform[start:start + WINDOW_SIZE]
            for start in starts
        ]

    # Run trained model
    session = load_model()

    input_name = session.get_inputs()[0].name

    logits = []

    for window in windows:

        model_input = np.asarray(
            window,
            dtype=np.float32
        ).reshape(1, WINDOW_SIZE)

        output = session.run(
            None,
            {input_name: model_input}
        )[0]

        logits.append(
            float(output.reshape(-1)[0])
        )

    average_logit = float(np.mean(logits))

    spoof_probability = float(
        1.0 / (
            1.0 + np.exp(
                -np.clip(average_logit, -80, 80)
            )
        )
    )

    return {
        "duration": duration,
        "energy": energy,
        "logit": average_logit,
        "score": spoof_probability,
        "windows": len(windows)
    }


# --------------------------------
# RESULT CLASSIFICATION
# --------------------------------

def classify_result(score):

    if score < LOW_THRESHOLD:

        return (
            "LOWER RISK",
            "The model detected a lower spoof-risk signal.",
            "success"
        )

    elif score < HIGH_THRESHOLD:

        return (
            "INCONCLUSIVE",
            "The model detected a spoof-risk signal, "
            "but this result is not sufficient to classify "
            "the voice as AI-generated.",
            "warning"
        )

    else:

        return (
            "ELEVATED RISK",
            "The model detected a stronger spoof-like signal. "
            "Additional identity verification is recommended.",
            "error"
        )


# --------------------------------
# RECORDING
# --------------------------------

if "recorder_key" not in st.session_state:
    st.session_state.recorder_key = 0

audio = st.audio_input(
    "🎤 Record your voice",
    key=f"voice_{st.session_state.recorder_key}"
)

if audio is not None:

    st.success("Recording received!")

    st.audio(audio)

    if st.button("🔍 Analyze Voice", type="primary"):

        try:

            with st.spinner(
                "Loading model and analyzing audio..."
            ):

                result = analyze_voice(
                    audio.getvalue()
                )

            # REPORT
            st.divider()
            st.header("📊 Audio Analysis Report")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Audio Duration",
                f"{result['duration']:.2f} sec"
            )

            col2.metric(
                "Voice Energy (RMS)",
                f"{result['energy']:.4f}"
            )

            col3.metric(
                "Spoof Risk Score",
                f"{result['score'] * 100:.2f}%"
            )

            st.metric(
                "Raw Model Logit",
                f"{result['logit']:.4f}"
            )

            st.caption(
                f"Audio windows analyzed: {result['windows']}"
            )

            # CLASSIFICATION
            st.divider()
            st.header("🤖 Voice Detection Result")

            label, explanation, status = classify_result(
                result["score"]
            )

            if status == "success":
                st.success(f"🟢 {label}")
            elif status == "warning":
                st.warning(f"🟡 {label}")
            else:
                st.error(f"🔴 {label}")

            st.write(explanation)

            st.info(
                "Recommended next step: Use an independent "
                "identity verification method when the result "
                "is inconclusive or elevated."
            )

            # SCORE INTERPRETATION
            st.subheader("Score Interpretation")

            st.progress(
                min(max(result["score"], 0.0), 1.0)
            )

            st.write(
                f"Model spoof probability: "
                f"{result['score'] * 100:.2f}%"
            )

            # MODEL DETAILS
            with st.expander("Model Information"):

                st.write("Model: XLS-R + AASIST")
                st.write("Format: ONNX")
                st.write("Audio: 16 kHz, mono")
                st.write("Window: 64,600 samples")
                st.write(
                    f"Lower threshold: {LOW_THRESHOLD}"
                )
                st.write(
                    f"Elevated threshold: {HIGH_THRESHOLD}"
                )

                st.write(
                    "The elevated threshold is a presentation "
                    "choice for this demo, not a validated "
                    "operating threshold."
                )

            st.caption(
                "VoiceGuard is a prototype. Results are not "
                "proof that a voice is genuine or cloned."
            )

        except Exception as error:

            st.error(f"Analysis failed: {error}")

    if st.button("🎤 Record Again"):

        st.session_state.recorder_key += 1
        st.rerun()

else:

    st.info("Record a voice sample to begin analysis.")