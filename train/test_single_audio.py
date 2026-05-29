#!/usr/bin/env python3
"""
Simple Wake Word Testing Script

Test a single audio file with your trained model
"""

import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
import json
import sys


class WakeWordCNN(nn.Module):
    """CNN model for wake word detection"""
    
    def __init__(self, config):
        super(WakeWordCNN, self).__init__()
        
        n_mfcc = config['model']['n_mfcc']
        max_len = config['model']['max_len']
        filters = config['model']['conv_filters']
        fc_sizes = config['model']['fc_sizes']
        dropout_rates = config['model']['dropout_rates']
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, filters[0], kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(filters[0])
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2))
        
        self.conv2 = nn.Conv2d(filters[0], filters[1], kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(filters[1])
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2))
        
        self.conv3 = nn.Conv2d(filters[1], filters[2], kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(filters[2])
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 2))
        
        # Calculate size after convolutions
        fc_input_size = filters[2] * (max_len // 8) * (n_mfcc // 8)
        
        # Fully connected layers
        self.fc1 = nn.Linear(fc_input_size, fc_sizes[0])
        self.dropout1 = nn.Dropout(dropout_rates[0])
        self.fc2 = nn.Linear(fc_sizes[0], fc_sizes[1])
        self.dropout2 = nn.Dropout(dropout_rates[1])
        self.fc3 = nn.Linear(fc_sizes[1], 2)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Conv blocks
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.dropout1(self.relu(self.fc1(x)))
        x = self.dropout2(self.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


def extract_mfcc(audio_path, n_mfcc=40, max_len=100, sample_rate=16000):
    """Extract MFCC features from audio file"""
    
    # Load audio
    audio, sr = sf.read(audio_path)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    
    # Resample if needed
    if sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    
    # Transpose to (time, features)
    mfcc = mfcc.T
    
    # Pad or truncate to fixed length
    if mfcc.shape[0] < max_len:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode='constant')
    else:
        mfcc = mfcc[:max_len, :]
    
    # Normalize
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
    
    # Convert to tensor (add batch and channel dimensions)
    mfcc = torch.FloatTensor(mfcc).unsqueeze(0).unsqueeze(0)
    
    return mfcc


def test_audio_file(model_path, audio_path, threshold=0.5):
    """
    Test a single audio file with the trained model
    
    Args:
        model_path: Path to trained model (.pth file)
        audio_path: Path to audio file to test
        threshold: Detection threshold (0-1), default 0.5
    """
    
    # Check if files exist
    if not Path(model_path).exists():
        print(f"❌ Error: Model not found: {model_path}")
        return
    
    if not Path(audio_path).exists():
        print(f"❌ Error: Audio file not found: {audio_path}")
        return
    
    print(f"\n{'='*70}")
    print(f"WAKE WORD DETECTION TEST")
    print(f"{'='*70}")
    print(f"Model:     {model_path}")
    print(f"Audio:     {audio_path}")
    print(f"Threshold: {threshold}")
    print(f"{'='*70}\n")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Create model
    model = WakeWordCNN(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  MFCC: {config['model']['n_mfcc']}")
    print(f"  Max length: {config['model']['max_len']} frames")
    print(f"  Audio duration: ~{config['model']['max_len'] * 512 / 16000:.1f} seconds")
    
    # Get audio info
    audio, sr = sf.read(audio_path)
    duration = len(audio) / sr
    print(f"\n✓ Audio loaded")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Sample rate: {sr} Hz")
    
    # Extract features
    print(f"\nExtracting features...")
    mfcc = extract_mfcc(
        audio_path,
        n_mfcc=config['model']['n_mfcc'],
        max_len=config['model']['max_len'],
        sample_rate=config['model']['sample_rate']
    )
    print(f"✓ Features extracted")
    print(f"  Shape: {mfcc.shape}")
    
    # Predict
    print(f"\nRunning inference...")
    with torch.no_grad():
        outputs = model(mfcc)
        probabilities = torch.softmax(outputs, dim=1)[0]
        
        negative_prob = probabilities[0].item()
        positive_prob = probabilities[1].item()
        
        detected = positive_prob >= threshold
    
    # Display results
    print(f"\n{'='*70}")
    print(f"RESULT")
    print(f"{'='*70}\n")
    
    if detected:
        print(f"🎯 WAKE WORD DETECTED!")
        print(f"\n   ██╗  ██╗███████╗██╗   ██╗    ██╗  ██╗██╗   ██╗██╗  ██╗██╗   ██╗")
        print(f"   ██║  ██║██╔════╝╚██╗ ██╔╝    ██║ ██╔╝██║   ██║██║ ██╔╝██║   ██║")
        print(f"   ███████║█████╗   ╚████╔╝     █████╔╝ ██║   ██║█████╔╝ ██║   ██║")
        print(f"   ██╔══██║██╔══╝    ╚██╔╝      ██╔═██╗ ██║   ██║██╔═██╗ ██║   ██║")
        print(f"   ██║  ██║███████╗   ██║       ██║  ██╗╚██████╔╝██║  ██╗╚██████╔╝")
        print(f"   ╚═╝  ╚═╝╚══════╝   ╚═╝       ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ")
    else:
        print(f"❌ NOT A WAKE WORD")
    
    print(f"\n{'─'*70}")
    print(f"Confidence Scores:")
    print(f"{'─'*70}")
    print(f"  Positive (Wake Word): {positive_prob:6.2%}  {'█' * int(positive_prob * 40)}")
    print(f"  Negative (Not Wake):  {negative_prob:6.2%}  {'█' * int(negative_prob * 40)}")
    print(f"\nThreshold: {threshold:.2%}")
    
    if detected:
        if positive_prob > 0.9:
            confidence_level = "Very High"
        elif positive_prob > 0.75:
            confidence_level = "High"
        elif positive_prob > 0.6:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"
        
        print(f"Confidence Level: {confidence_level}")
    
    print(f"\n{'='*70}\n")


def test_audio_file(model_path, audio_path, threshold=0.5):
    """
    Test a single audio file with the trained model
    
    Args:
        model_path: Path to trained model (.pth file)
        audio_path: Path to audio file to test
        threshold: Detection threshold (0-1), default 0.5
    """
    
    # Check if files exist
    if not Path(model_path).exists():
        print(f"❌ Error: Model not found: {model_path}")
        return
    
    if not Path(audio_path).exists():
        print(f"❌ Error: Audio file not found: {audio_path}")
        return
    
    print(f"\n{'='*70}")
    print(f"WAKE WORD DETECTION TEST")
    print(f"{'='*70}")
    print(f"Model:     {model_path}")
    print(f"Audio:     {audio_path}")
    print(f"Threshold: {threshold}")
    print(f"{'='*70}\n")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Create model
    model = WakeWordCNN(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  MFCC: {config['model']['n_mfcc']}")
    print(f"  Max length: {config['model']['max_len']} frames")
    print(f"  Audio duration: ~{config['model']['max_len'] * 512 / 16000:.1f} seconds")
    
    # Get audio info
    audio, sr = sf.read(audio_path)
    duration = len(audio) / sr
    print(f"\n✓ Audio loaded")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Sample rate: {sr} Hz")
    
    # Extract features
    print(f"\nExtracting features...")
    mfcc = extract_mfcc(
        audio_path,
        n_mfcc=config['model']['n_mfcc'],
        max_len=config['model']['max_len'],
        sample_rate=config['model']['sample_rate']
    )
    print(f"✓ Features extracted")
    print(f"  Shape: {mfcc.shape}")
    
    # Predict
    print(f"\nRunning inference...")
    with torch.no_grad():
        outputs = model(mfcc)
        probabilities = torch.softmax(outputs, dim=1)[0]
        
        negative_prob = probabilities[0].item()
        positive_prob = probabilities[1].item()
        
        detected = positive_prob >= threshold
    
    # Display results
    print(f"\n{'='*70}")
    print(f"RESULT")
    print(f"{'='*70}\n")
    
    if detected:
        print(f"🎯 WAKE WORD DETECTED!")
        print(f"\n   ██╗  ██╗███████╗██╗   ██╗    ██╗  ██╗██╗   ██╗██╗  ██╗██╗   ██╗")
        print(f"   ██║  ██║██╔════╝╚██╗ ██╔╝    ██║ ██╔╝██║   ██║██║ ██╔╝██║   ██║")
        print(f"   ███████║█████╗   ╚████╔╝     █████╔╝ ██║   ██║█████╔╝ ██║   ██║")
        print(f"   ██╔══██║██╔══╝    ╚██╔╝      ██╔═██╗ ██║   ██║██╔═██╗ ██║   ██║")
        print(f"   ██║  ██║███████╗   ██║       ██║  ██╗╚██████╔╝██║  ██╗╚██████╔╝")
        print(f"   ╚═╝  ╚═╝╚══════╝   ╚═╝       ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ")
    else:
        print(f"❌ NOT A WAKE WORD")
    
    print(f"\n{'─'*70}")
    print(f"Confidence Scores:")
    print(f"{'─'*70}")
    print(f"  Positive (Wake Word): {positive_prob:6.2%}  {'█' * int(positive_prob * 40)}")
    print(f"  Negative (Not Wake):  {negative_prob:6.2%}  {'█' * int(negative_prob * 40)}")
    print(f"\nThreshold: {threshold:.2%}")
    
    if detected:
        if positive_prob > 0.9:
            confidence_level = "Very High"
        elif positive_prob > 0.75:
            confidence_level = "High"
        elif positive_prob > 0.6:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"
        
        print(f"Confidence Level: {confidence_level}")
    
    print(f"\n{'='*70}\n")


def test_microphone(model_path, threshold=0.5, duration=3.0):
    """
    Test wake word detection using microphone input
    
    Args:
        model_path: Path to trained model (.pth file)
        threshold: Detection threshold (0-1), default 0.5
        duration: Recording duration in seconds
    """
    
    try:
        import sounddevice as sd
    except ImportError:
        print("❌ Error: sounddevice not installed")
        print("Install with: pip install sounddevice")
        return
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"❌ Error: Model not found: {model_path}")
        return
    
    print(f"\n{'='*70}")
    print(f"MICROPHONE WAKE WORD DETECTION TEST")
    print(f"{'='*70}")
    print(f"Model:     {model_path}")
    print(f"Threshold: {threshold}")
    print(f"Duration:  {duration} seconds")
    print(f"{'='*70}\n")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Create model
    model = WakeWordCNN(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    sample_rate = config['model']['sample_rate']
    
    print(f"✓ Model loaded successfully")
    print(f"  MFCC: {config['model']['n_mfcc']}")
    print(f"  Max length: {config['model']['max_len']} frames")
    print(f"  Sample rate: {sample_rate} Hz")
    
    # Record from microphone
    print(f"\n🎤 Recording from microphone...")
    print(f"   Speak now! Recording for {duration} seconds...")
    print(f"   (Say 'hey kuku')\n")
    
    try:
        # Record audio
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()  # Wait until recording is finished
        
        print(f"✓ Recording complete")
        
        # Convert to 1D array
        audio = audio[:, 0]
        
        # Save temporary file (optional)
        temp_file = Path('temp_recording.wav')
        sf.write(temp_file, audio, sample_rate)
        print(f"  Saved to: {temp_file}")
        
        # Extract features
        print(f"\nExtracting features...")
        mfcc = extract_mfcc(
            temp_file,
            n_mfcc=config['model']['n_mfcc'],
            max_len=config['model']['max_len'],
            sample_rate=sample_rate
        )
        print(f"✓ Features extracted")
        
        # Predict
        print(f"\nRunning inference...")
        with torch.no_grad():
            outputs = model(mfcc)
            probabilities = torch.softmax(outputs, dim=1)[0]
            
            negative_prob = probabilities[0].item()
            positive_prob = probabilities[1].item()
            
            detected = positive_prob >= threshold
        
        # Display results
        print(f"\n{'='*70}")
        print(f"RESULT")
        print(f"{'='*70}\n")
        
        if detected:
            print(f"🎯 WAKE WORD DETECTED!")
            print(f"\n   ██╗  ██╗███████╗██╗   ██╗    ██╗  ██╗██╗   ██╗██╗  ██╗██╗   ██╗")
            print(f"   ██║  ██║██╔════╝╚██╗ ██╔╝    ██║ ██╔╝██║   ██║██║ ██╔╝██║   ██║")
            print(f"   ███████║█████╗   ╚████╔╝     █████╔╝ ██║   ██║█████╔╝ ██║   ██║")
            print(f"   ██╔══██║██╔══╝    ╚██╔╝      ██╔═██╗ ██║   ██║██╔═██╗ ██║   ██║")
            print(f"   ██║  ██║███████╗   ██║       ██║  ██╗╚██████╔╝██║  ██╗╚██████╔╝")
            print(f"   ╚═╝  ╚═╝╚══════╝   ╚═╝       ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ")
        else:
            print(f"❌ NOT A WAKE WORD")
        
        print(f"\n{'─'*70}")
        print(f"Confidence Scores:")
        print(f"{'─'*70}")
        print(f"  Positive (Wake Word): {positive_prob:6.2%}  {'█' * int(positive_prob * 40)}")
        print(f"  Negative (Not Wake):  {negative_prob:6.2%}  {'█' * int(negative_prob * 40)}")
        print(f"\nThreshold: {threshold:.2%}")
        
        if detected:
            if positive_prob > 0.9:
                confidence_level = "Very High"
            elif positive_prob > 0.75:
                confidence_level = "High"
            elif positive_prob > 0.6:
                confidence_level = "Medium"
            else:
                confidence_level = "Low"
            
            print(f"Confidence Level: {confidence_level}")
        
        print(f"\n{'='*70}\n")
        
    except Exception as e:
        print(f"\n❌ Error during recording: {e}")
        print("\nTroubleshooting:")
        print("  1. Check if microphone is connected")
        print("  2. Check microphone permissions")
        print("  3. Try: pip install sounddevice --upgrade")


if __name__ == '__main__':
    # Hardcoded config file path
    config_file = 'test_config.json'
    
    print("\n" + "="*70)
    print("WAKE WORD AUDIO TESTING")
    print("="*70)
    print(f"Loading configuration from: {config_file}\n")
    
    # Load test configuration
    try:
        with open(config_file, 'r') as f:
            test_config = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Config file not found: {config_file}")
        print("\nPlease create test_config.json with the following format:")
        print("""
{
  "mode": "file",
  "model_path": "models/wake_word_v1/best_model.pth",
  "audio_path": "test_audio.wav",
  "threshold": 0.5,
  "microphone": {
    "duration": 3.0
  }
}

Modes:
  "file" - Test with audio file (uses audio_path)
  "mic"  - Test with microphone (uses microphone.duration)
        """)
        sys.exit(1)
    
    # Extract parameters
    mode = test_config.get('mode', 'file')
    model_path = test_config.get('model_path')
    threshold = test_config.get('threshold', 0.5)
    
    # Validate required parameters
    if not model_path:
        print("❌ Error: 'model_path' not specified in config file")
        sys.exit(1)
    
    # Test based on mode
    if mode == 'file':
        audio_path = test_config.get('audio_path')
        
        if not audio_path:
            print("❌ Error: 'audio_path' not specified in config file for file mode")
            sys.exit(1)
        
        # Test audio file
        test_audio_file(model_path, audio_path, threshold)
        
    elif mode == 'mic':
        mic_config = test_config.get('microphone', {})
        duration = mic_config.get('duration', 3.0)
        
        # Test with microphone
        test_microphone(model_path, threshold, duration)
        
    else:
        print(f"❌ Error: Invalid mode '{mode}'. Must be 'file' or 'mic'")
        sys.exit(1)
