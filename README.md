# 🛡️ Sound Guard - Audio Anomaly Detection System

![Sound Guard Logo](https://img.shields.io/badge/Sound-Guard-0056b3?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?style=for-the-badge&logo=streamlit)

## 📋 Overview

Sound Guard is an AI-powered platform that analyzes machine sounds to detect mechanical issues early. Using deep learning (ResNet50), it identifies anomalies in industrial equipment such as pumps and fans, helping prevent costly breakdowns and maintain operational efficiency.

## ✨ Features

- 🎵 **Audio Analysis**: Upload audio files from industrial equipment (WAV, MP3, OGG, FLAC)
- 🤖 **AI Classification**: Automatic detection of normal operation vs. pump/fan anomalies
- 📊 **Grad-CAM Visualization**: Visual explanation of model predictions
- 📜 **History Tracking**: Complete history of all analyses with filtering capabilities
- 🔍 **Search & Filter**: Quick access to specific analyses by classification type
- 💬 **AI Assistant**: Interactive chatbot for guidance and support
- 📈 **Statistics Dashboard**: Real-time statistics on analyzed files

## 🎯 Supported Classifications

- ✅ **Normal**: Equipment operating correctly
- ⚠️ **Abnormal Pump**: Pump malfunction detected
- 🌀 **Abnormal Fan**: Fan malfunction detected

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Trained ResNet50 model file (`resnet_best.keras`)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Rayen-Chemlali/Sound-Guard-Streamlit.git
cd sound-guard
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure upload size** (optional)

Create `.streamlit/config.toml`:
```toml
[server]
maxUploadSize = 500
```

4. **Place your model file**

Ensure `resnet_best.keras` is in the project root directory.

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 📁 Project Structure

```
sound-guard/
│
├── app.py                 # Main Streamlit application
├── config.py              # Configuration settings and constants
├── utils.py               # Utility functions (preprocessing, model, Grad-CAM)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── resnet_best.keras      # Trained model (not included in repo)
├── resnet_best.keras      # Trained model (not included in repo)
├── .env                    # Environment variables (API keys, etc.)
└── .env.example          # Example environment file
└── .gitignore              # Git ignore file

```

## 🔧 Configuration

Edit `config.py` to customize:

- **MODEL_PATH**: Path to your trained model
- **MAX_UPLOAD_SIZE**: Maximum file upload size (MB)
- **GROQ_API_KEY**: API key for chatbot functionality
- **Audio processing parameters**: Sample rate, segment length, etc.

## 📊 How It Works

### 1. Audio Preprocessing
- Audio is loaded at 22,050 Hz sample rate
- Silence is trimmed and audio is normalized
- Split into 10-second segments

### 2. Feature Extraction
- Mel-spectrograms are computed
- Delta and Delta-Delta features are calculated
- Features are normalized and resized to 224x224

### 3. Classification
- ResNet50 model processes each segment
- Predictions are made for each 10-second window
- Overall classification based on majority vote

### 4. Visualization
- Grad-CAM highlights important frequency-time regions
- Results are saved to history for future reference

## 💡 Usage Guide

### Analyzing Audio Files

1. **Upload**: Click "Choose an audio file" and select your audio
2. **Analyze**: Click "🔍 Analyze Audio" button
3. **Review**: View predictions for each segment with confidence scores
4. **Visualize**: Generate Grad-CAM heatmaps to understand model decisions

### Managing History

- **Filter**: Use dropdown to show only specific classifications
- **Search**: Find files by name using the search box
- **View Details**: Select any past analysis to review full results
- **Clear**: Remove all history with "Clear History" button

### Using the AI Assistant

- Ask questions about the platform
- Get help interpreting results
- Learn about technical details
- Receive guidance on machine health monitoring

## 🛠️ Technical Details

### Model Architecture
- **Base**: ResNet50 pre-trained on ImageNet
- **Input**: 224x224x3 (Mel + Delta + Delta²)
- **Output**: 3 classes (normal, abnormal-pump, abnormal-fan)
- **Training**: Transfer learning with fine-tuning

### Audio Features
- **Sample Rate**: 22,050 Hz
- **Segment Duration**: 10 seconds
- **Mel Bands**: 128
- **FFT Size**: 2048
- **Hop Length**: 512

## 👥 Team

This project was developed by:

- **Lina Mahfoudhi**
- **Ghaith Hammami**
- **Rayen Chemlali**
- **Rayen Besbes**
- **Ahmed Toufahi**
- **Raed Saidi**

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Support

For questions or issues, please open an issue on GitHub or contact the development team.

## 🙏 Acknowledgments

- ResNet50 architecture from Microsoft Research
- Streamlit for the amazing web framework
- TensorFlow and Keras teams
- Librosa for audio processing capabilities
- Groq for AI chatbot integration

---

**Sound Guard** - Protecting your machines through intelligent audio analysis 🛡️🔊