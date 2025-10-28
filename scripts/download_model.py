#!/usr/bin/env python3
"""
Script to download the Uzbek TTS model from Google Drive

Usage:
    python scripts/download_model.py
"""

import os
import sys
import argparse
from pathlib import Path

try:
    import gdown
except ImportError:
    print("Error: gdown is not installed")
    print("Please install it with: pip install gdown")
    sys.exit(1)


# Google Drive file ID from: https://drive.google.com/file/d/1RIqMhxux-RDT9RxbiMDKpYkJlE70Mq4A/view?usp=sharing
GOOGLE_DRIVE_FILE_ID = "1RIqMhxux-RDT9RxbiMDKpYkJlE70Mq4A"
MODEL_FILENAME = "UZ.safetensors"


def download_model(output_dir: str = "./models", force: bool = False):
    """
    Download the Uzbek TTS model from Google Drive

    Args:
        output_dir: Directory to save the model
        force: Force download even if file exists
    """

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Full path to model file
    model_path = output_path / MODEL_FILENAME

    # Check if already exists
    if model_path.exists() and not force:
        print(f"✓ Model already exists at: {model_path}")
        print(f"  Size: {model_path.stat().st_size / (1024**3):.2f} GB")
        print()
        print("To re-download, use --force flag")
        return

    print("=" * 60)
    print("Downloading Uzbek TTS Model")
    print("=" * 60)
    print(f"Source: Google Drive (ID: {GOOGLE_DRIVE_FILE_ID})")
    print(f"Destination: {model_path}")
    print()
    print("This may take several minutes (~1.5GB download)...")
    print()

    # Construct Google Drive URL
    url = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"

    try:
        # Download with gdown
        gdown.download(url, str(model_path), quiet=False)

        # Verify download
        if model_path.exists():
            file_size = model_path.stat().st_size
            print()
            print("=" * 60)
            print("✓ Download completed successfully!")
            print("=" * 60)
            print(f"Model saved to: {model_path}")
            print(f"File size: {file_size / (1024**3):.2f} GB")
            print()
            print("You can now run the TTS API server!")
        else:
            print()
            print("✗ Download failed: File not found after download")
            sys.exit(1)

    except Exception as e:
        print()
        print(f"✗ Download failed: {e}")
        print()
        print("Alternative: Download manually from:")
        print(f"https://drive.google.com/file/d/{GOOGLE_DRIVE_FILE_ID}/view?usp=sharing")
        print()
        print(f"Then place the file at: {model_path}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Download Uzbek TTS model from Google Drive"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models",
        help="Directory to save the model (default: ./models)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force download even if file exists"
    )

    args = parser.parse_args()

    download_model(output_dir=args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
