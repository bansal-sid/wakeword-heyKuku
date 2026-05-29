#!/usr/bin/env python3
"""
Wake Word Detection Training Script - Config-based

All parameters are read from config.json
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import librosa


class WakeWordDataset(Dataset):
    """Dataset for wake word detection"""
    
    def __init__(self, csv_file, root_dir, n_mfcc=40, max_len=100, sample_rate=16000):
        self.df = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.n_mfcc = n_mfcc
        self.max_len = max_len
        self.sample_rate = sample_rate
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load audio
        audio_path = self.root_dir / row['relative_path']
        audio, sr = sf.read(audio_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(
            y=audio, 
            sr=self.sample_rate, 
            n_mfcc=self.n_mfcc
        )
        
        # Transpose to (time, features)
        mfcc = mfcc.T
        
        # Pad or truncate to fixed length
        if mfcc.shape[0] < self.max_len:
            pad_width = self.max_len - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode='constant')
        else:
            mfcc = mfcc[:self.max_len, :]
        
        # Normalize
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        
        # Convert to tensor
        mfcc = torch.FloatTensor(mfcc).unsqueeze(0)
        label = torch.LongTensor([row['class_id']])[0]
        
        return mfcc, label


class WakeWordCNN(nn.Module):
    """Lightweight CNN for wake word detection"""
    
    def __init__(self, config):
        super(WakeWordCNN, self).__init__()
        
        # Get architecture parameters from config
        n_mfcc = config['model']['n_mfcc']
        max_len = config['model']['max_len']
        filters = config['model']['conv_filters']  # [32, 64, 128]
        fc_sizes = config['model']['fc_sizes']  # [256, 128]
        dropout_rates = config['model']['dropout_rates']  # [0.5, 0.3]
        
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


def calculate_metrics(predictions, labels):
    """Calculate accuracy, precision, recall, F1"""
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    
    tp = np.sum((predictions == 1) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_predictions = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, (data, labels) in enumerate(pbar):
        data, labels = data.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        _, predicted = torch.max(outputs.data, 1)
        all_predictions.append(predicted)
        all_labels.append(labels)
        
        pbar.set_postfix({'loss': running_loss / (batch_idx + 1)})
    
    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)
    metrics = calculate_metrics(all_predictions, all_labels)
    metrics['loss'] = running_loss / len(train_loader)
    
    return metrics


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in tqdm(val_loader, desc='Validation'):
            data, labels = data.to(device), labels.to(device)
            
            outputs = model(data)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.append(predicted)
            all_labels.append(labels)
    
    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)
    metrics = calculate_metrics(all_predictions, all_labels)
    metrics['loss'] = running_loss / len(val_loader)
    
    return metrics


def train_model(config_path):
    """Main training function"""
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Extract parameters
    data_dir = Path(config['data']['data_dir'])
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Device
    if config['training']['device'] == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = config['training']['device']
    
    # Training parameters
    batch_size = config['training']['batch_size']
    epochs = config['training']['epochs']
    lr = config['training']['learning_rate']
    num_workers = config['training']['num_workers']
    
    # Model parameters
    n_mfcc = config['model']['n_mfcc']
    max_len = config['model']['max_len']
    sample_rate = config['model']['sample_rate']
    
    # Scheduler parameters
    scheduler_params = config['training']['scheduler']
    
    # Early stopping parameters
    early_stopping_params = config['training'].get('early_stopping', {
        'enabled': True,
        'patience': 10,
        'min_delta': 0.001
    })
    
    print(f"\n{'='*70}")
    print(f"WAKE WORD DETECTION TRAINING")
    print(f"{'='*70}")
    print(f"Config file:       {config_path}")
    print(f"Data directory:    {data_dir}")
    print(f"Output directory:  {output_dir}")
    print(f"Device:            {device}")
    print(f"Batch size:        {batch_size}")
    print(f"Epochs:            {epochs}")
    print(f"Learning rate:     {lr}")
    print(f"MFCC:              {n_mfcc}")
    print(f"Max length:        {max_len} frames")
    
    # Calculate audio duration
    # MFCC params: hop_length=512 (default), so frames = duration * sr / hop_length
    audio_duration = max_len * 512 / sample_rate
    print(f"Audio duration:    ~{audio_duration:.2f} seconds")
    
    if early_stopping_params.get('enabled', False):
        print(f"Early stopping:    Enabled (patience={early_stopping_params['patience']}, min_delta={early_stopping_params['min_delta']})")
    else:
        print(f"Early stopping:    Disabled")
    
    print(f"{'='*70}\n")
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = WakeWordDataset(
        csv_file=data_dir / 'train.csv',
        root_dir=data_dir,
        n_mfcc=n_mfcc,
        max_len=max_len,
        sample_rate=sample_rate
    )
    
    val_dataset = WakeWordDataset(
        csv_file=data_dir / 'val.csv',
        root_dir=data_dir,
        n_mfcc=n_mfcc,
        max_len=max_len,
        sample_rate=sample_rate
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if device == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if device == 'cuda' else False
    )
    
    # Create model
    print("\nCreating model...")
    model = WakeWordCNN(config)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_params['mode'],
        factor=scheduler_params['factor'],
        patience=scheduler_params['patience']
    )
    
    # Early stopping variables
    best_val_f1 = 0.0
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    early_stop = False
    
    # Training loop
    print(f"\n{'='*70}")
    print("TRAINING")
    print(f"{'='*70}\n")
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': []
    }
    
    for epoch in range(epochs):
        if early_stop:
            print(f"\n⚠ Early stopping triggered at epoch {epoch}")
            break
            
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 70)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_metrics['loss'])
        new_lr = optimizer.param_groups[0]['lr']
        
        if new_lr != current_lr:
            print(f"\n⚡ Learning rate reduced: {current_lr:.6f} → {new_lr:.6f}")
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}")
        print(f"Val   - Precision: {val_metrics['precision']:.4f}, "
              f"Recall: {val_metrics['recall']:.4f}")
        print(f"Val   - TP: {val_metrics['tp']}, TN: {val_metrics['tn']}, "
              f"FP: {val_metrics['fp']}, FN: {val_metrics['fn']}")
        
        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        
        # Check for improvement
        improved = False
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            improved = True
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_metrics['f1'],
                'val_acc': val_metrics['accuracy'],
                'config': config
            }, output_dir / 'best_model.pth')
            print(f"✓ Saved best model (F1: {best_val_f1:.4f})")
        
        # Early stopping check
        if early_stopping_params.get('enabled', False):
            min_delta = early_stopping_params.get('min_delta', 0.001)
            
            if val_metrics['loss'] < (best_val_loss - min_delta):
                best_val_loss = val_metrics['loss']
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            print(f"Epochs without improvement: {epochs_without_improvement}/{early_stopping_params['patience']}")
            
            if epochs_without_improvement >= early_stopping_params['patience']:
                early_stop = True
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config
            }, output_dir / f'checkpoint_epoch_{epoch+1}.pth')
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, output_dir / 'final_model.pth')
    
    # Save training history
    with open(output_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save config copy
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Best validation F1: {best_val_f1:.4f}")
    if early_stop:
        print(f"Training stopped early at epoch {epoch+1} (no improvement for {early_stopping_params['patience']} epochs)")
    print(f"Models saved to: {output_dir}")
    print(f"  - best_model.pth (best F1 score)")
    print(f"  - final_model.pth (last epoch)")
    print(f"  - history.json (training history)")
    print(f"  - config.json (configuration used)")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    # Hardcoded config file path
    config_path = 'train_config.json'
    
    try:
        print(f"Loading configuration from: {config_path}")
        train_model(config_path)
        
    except FileNotFoundError:
        print(f"\n✗ Error: Config file not found: {config_path}")
        print("Please create train_config.json in the same directory as this script")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
