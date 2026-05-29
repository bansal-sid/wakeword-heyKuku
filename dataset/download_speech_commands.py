#!/usr/bin/env python3
"""
Download Google Speech Commands Dataset
This dataset contains 35 common words spoken by thousands of different people.
Perfect for negative samples in wake word detection.
"""

import os
import urllib.request
import tarfile
from pathlib import Path
import shutil

def download_speech_commands(version='v2', output_dir='speech_commands_dataset'):
    """
    Download Google Speech Commands Dataset
    
    Args:
        version: 'v1' (64K samples) or 'v2' (105K samples, recommended)
        output_dir: Directory to save the dataset
    """
    
    # Dataset URLs
    urls = {
        'v1': 'http://download.tensorflow.org/data/speech_commands_v0.01.tar.gz',
        'v2': 'http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz'
    }
    
    if version not in urls:
        raise ValueError(f"Version must be 'v1' or 'v2', got {version}")
    
    url = urls[version]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tar_file = output_path / f'speech_commands_{version}.tar.gz'
    
    print(f"Downloading Speech Commands Dataset {version}...")
    print(f"URL: {url}")
    print(f"This may take several minutes (1.5-2 GB download)...\n")
    
    # Download with progress
    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rProgress: {percent}% ({count * block_size / 1024 / 1024:.1f} MB / {total_size / 1024 / 1024:.1f} MB)", end='')
    
    try:
        urllib.request.urlretrieve(url, tar_file, reporthook=reporthook)
        print("\n\nDownload complete!")
        
        # Extract
        print("Extracting files...")
        with tarfile.open(tar_file, 'r:gz') as tar:
            tar.extractall(output_path)
        
        print(f"Extraction complete!")
        
        # Remove tar file to save space
        tar_file.unlink()
        print(f"Cleaned up archive file.")
        
        # Show dataset info
        print("\n" + "="*60)
        print("DATASET INFORMATION")
        print("="*60)
        
        # Count files per category
        categories = [d for d in output_path.iterdir() if d.is_dir() and not d.name.startswith('_')]
        
        print(f"\nTotal categories: {len(categories)}")
        print(f"Dataset location: {output_path.absolute()}\n")
        
        print("Sample counts per category:")
        total_files = 0
        for category in sorted(categories):
            wav_files = list(category.glob('*.wav'))
            total_files += len(wav_files)
            print(f"  {category.name:20s}: {len(wav_files):6d} samples")
        
        print(f"\n{'TOTAL':20s}: {total_files:6d} samples")
        
        # Special folders
        special_folders = [d.name for d in output_path.iterdir() if d.is_dir() and d.name.startswith('_')]
        if special_folders:
            print(f"\nSpecial folders: {', '.join(special_folders)}")
            print("  _background_noise_: Contains various background noise samples")
        
        print("\n" + "="*60)
        print("RECOMMENDED USAGE")
        print("="*60)
        print("- Use all categories as negative samples (non-wake-word)")
        print("- Exclude words that sound similar to 'hey kuku' if needed")
        print("- Mix with _background_noise_ samples for robustness")
        print("- Sample rate: 16kHz, mono, 1 second duration")
        
        return output_path
        
    except Exception as e:
        print(f"\n\nError occurred: {e}")
        if tar_file.exists():
            tar_file.unlink()
        raise


def get_dataset_stats(dataset_path):
    """Get detailed statistics about the downloaded dataset"""
    dataset_path = Path(dataset_path)
    
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}")
        return
    
    categories = [d for d in dataset_path.iterdir() if d.is_dir() and not d.name.startswith('_')]
    
    print("\nDETAILED STATISTICS")
    print("="*60)
    
    total_size = 0
    total_files = 0
    
    for category in sorted(categories):
        wav_files = list(category.glob('*.wav'))
        category_size = sum(f.stat().st_size for f in wav_files)
        total_size += category_size
        total_files += len(wav_files)
    
    print(f"Total audio files: {total_files:,}")
    print(f"Total size: {total_size / 1024 / 1024:.1f} MB")
    print(f"Average file size: {total_size / total_files / 1024:.1f} KB")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download Google Speech Commands Dataset')
    parser.add_argument('--version', type=str, default='v2', choices=['v1', 'v2'],
                        help='Dataset version (v1: 64K samples, v2: 105K samples)')
    parser.add_argument('--output-dir', type=str, default='speech_commands_dataset',
                        help='Output directory for the dataset')
    parser.add_argument('--stats', action='store_true',
                        help='Show detailed statistics after download')
    
    args = parser.parse_args()
    
    try:
        dataset_path = download_speech_commands(args.version, args.output_dir)
        
        if args.stats:
            get_dataset_stats(dataset_path)
            
        print("\n✓ Dataset ready to use!")
        
    except KeyboardInterrupt:
        print("\n\nDownload cancelled by user.")
    except Exception as e:
        print(f"\n✗ Failed to download dataset: {e}")
