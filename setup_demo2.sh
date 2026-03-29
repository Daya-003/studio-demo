#!/bin/bash

# VDAM AI Studio - Demo 2 Setup Script for Google Colab
# Installs Piper TTS, Coqui TTS (for Voice Cloning), and MuseTalk

echo "Installing system dependencies..."
sudo apt-get update -y
sudo apt-get install -y ffmpeg espeak-ng git wget

echo "Installing Python dependencies (Piper TTS and Coqui TTS)..."
pip install --upgrade pip
pip install piper-tts
pip install TTS # Coqui for Voice Cloning
pip install gradio==4.0.0 # Use a stable gradio 4 version

echo "Setting up MuseTalk..."
if [ ! -d "MuseTalk" ]; then
    git clone https://github.com/Tencent/MuseTalk.git
fi

cd MuseTalk
pip install -r requirements.txt
pip install --no-deps mmlab-mmpose mmlab-mmcv
pip install diffusers omegaconf

# Download MuseTalk weights
echo "Downloading MuseTalk weights..."
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='TencentArc/MuseTalk', local_dir='./models/MuseTalk')
"
cd ..

echo "Downloading Piper models..."
mkdir -p piper_models
# Download a female voice (Siri/Alexa approximation)
wget -O piper_models/en_US-amy-medium.onnx "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx?download=true"
wget -O piper_models/en_US-amy-medium.onnx.json "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/amy/medium/en_US-amy-medium.onnx.json?download=true"

# Download a male voice
wget -O piper_models/en_US-ryan-medium.onnx "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/ryan/medium/en_US-ryan-medium.onnx?download=true"
wget -O piper_models/en_US-ryan-medium.onnx.json "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/ryan/medium/en_US-ryan-medium.onnx.json?download=true"

echo "Setup Demo 2 Complete! You can now run: python app_demo2.py"
