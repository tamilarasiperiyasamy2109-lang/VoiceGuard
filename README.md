🎙️ VoiceGuard – AI Voice Cloning Risk Detection

📌 About the Project

VoiceGuard is an AI-based prototype designed to analyze audio recordings and identify potential signs of AI-generated or cloned voices.

The project uses deep learning and audio processing techniques to estimate voice authenticity risk.

🎯 Objectives

- Analyze uploaded or recorded audio.
- Identify potential AI-generated voice patterns.
- Display a risk score based on model output.
- Provide a simple and user-friendly interface.

🛠️ Technologies Used

- Python
- Streamlit
- NumPy
- Librosa
- ONNX Runtime
- Hugging Face

🧠 AI Model

Model: XLS-R + AASIST Indic

📂 Project Structure

- "app.py" – Main application
- "app_backup.py" – Backup application
- "requirements.txt" – Python dependencies
- "README.md" – Project documentation

▶️ Run Locally

1. Clone the repository.
2. Install dependencies:

pip install -r requirements.txt

3. Run the application:

streamlit run app.py

⚠️ Disclaimer

VoiceGuard is an experimental prototype. Its predictions are not verified proof of voice identity or authenticity. Accuracy and reliability require further evaluation.

🚧 Project Status

Ongoing – Development and evaluation in progress.
🤖 Model Information

- Model: XLS-R + AASIST Indic
- Model Source: "Hugging Face" (https://huggingface.co/Hashim-Bhagad/voiceguard-xlsr-aasist-indic)
- Input: 16 kHz mono audio
- Input Window: 64,600 samples
- Output: Spoof logit converted into a probability score.

⚖️ Model License & Attribution

The pretrained model is distributed under the CC-BY-NC-4.0 license.

Model credit: Hashim-Bhagad.

This project is an educational prototype and is not intended for commercial use.

⚠️ Limitations

- A prediction is not proof of voice identity.
- Audio compression and background noise may affect results.
- Further testing is required to evaluate reliability across languages and recording conditions.
- ## ✨ Features

- Audio recording through Streamlit.
- AI-based voice spoof risk analysis.
- Audio preprocessing using Librosa.
- ONNX model inference.
- Risk score visualization.
- Clear analysis report.
- User-friendly interface.

## 🚧 Future Improvements

- Improve detection reliability.
- Test with different audio samples.
- Evaluate model performance.
- Improve audio processing.
- Develop a web deployment version.
- ## 📸 Application Screenshots

### Home Page
![VoiceGuard Home Page](https://github.com/tamilarasiperiyasamy2109-lang/VoiceGuard/blob/main/Screenshot%202026-12-20%20235514.png)

### Analysis Result
![VoiceGuard Analysis Result](https://github.com/tamilarasiperiyasamy2109-lang/VoiceGuard/blob/main/Screenshot%202026-12-20%20235527.png)

👩‍💻 Developer

Tamil Arasi

BE Computer Science and Engineering
