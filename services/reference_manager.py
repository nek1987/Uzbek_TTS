"""
Reference Audio Manager
Manages uploaded reference audio files and their metadata
"""

import os
import json
import hashlib
from typing import Dict, Optional, List
from datetime import datetime
import threading


class ReferenceAudioManager:
    """
    Manager for reference audio files

    Handles:
    - Storing reference audio files
    - Managing metadata
    - Thread-safe access
    """

    def __init__(self, storage_dir: str = "./uploads/references"):
        """
        Initialize reference manager

        Args:
            storage_dir: Directory to store reference audio files
        """
        self.storage_dir = storage_dir
        self.metadata_file = os.path.join(storage_dir, "metadata.json")
        self._lock = threading.Lock()
        self._metadata: Dict[str, dict] = {}

        # Create storage directory
        os.makedirs(storage_dir, exist_ok=True)

        # Load existing metadata
        self._load_metadata()

    def _load_metadata(self):
        """Load metadata from file"""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    self._metadata = json.load(f)
                print(f"[RefManager] Loaded {len(self._metadata)} references")
            except Exception as e:
                print(f"[RefManager] Error loading metadata: {e}")
                self._metadata = {}
        else:
            self._metadata = {}

    def _save_metadata(self):
        """Save metadata to file"""
        try:
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self._metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[RefManager] Error saving metadata: {e}")

    def add_reference(
        self,
        ref_id: str,
        audio_path: str,
        ref_text: str,
        description: str = "",
        duration: Optional[float] = None,
        sample_rate: Optional[int] = None
    ) -> bool:
        """
        Add a new reference audio

        Args:
            ref_id: Unique reference ID
            audio_path: Path to audio file
            ref_text: Reference text transcription
            description: Optional description
            duration: Audio duration in seconds
            sample_rate: Sample rate

        Returns:
            True if added successfully
        """
        with self._lock:
            if ref_id in self._metadata:
                print(f"[RefManager] Reference '{ref_id}' already exists")
                return False

            # Store metadata
            self._metadata[ref_id] = {
                "ref_id": ref_id,
                "audio_path": audio_path,
                "ref_text": ref_text,
                "description": description,
                "duration": duration,
                "sample_rate": sample_rate,
                "created_at": datetime.now().isoformat()
            }

            self._save_metadata()
            print(f"[RefManager] Added reference '{ref_id}'")
            return True

    def get_reference(self, ref_id: str) -> Optional[dict]:
        """
        Get reference metadata

        Args:
            ref_id: Reference ID

        Returns:
            Reference metadata or None
        """
        with self._lock:
            return self._metadata.get(ref_id)

    def get_audio_path(self, ref_id: str) -> Optional[str]:
        """
        Get audio file path for a reference

        Args:
            ref_id: Reference ID

        Returns:
            Audio file path or None
        """
        ref = self.get_reference(ref_id)
        if ref:
            return ref.get("audio_path")
        return None

    def get_ref_text(self, ref_id: str) -> Optional[str]:
        """
        Get reference text

        Args:
            ref_id: Reference ID

        Returns:
            Reference text or None
        """
        ref = self.get_reference(ref_id)
        if ref:
            return ref.get("ref_text")
        return None

    def list_references(self) -> List[dict]:
        """
        List all references

        Returns:
            List of reference metadata
        """
        with self._lock:
            return list(self._metadata.values())

    def delete_reference(self, ref_id: str) -> bool:
        """
        Delete a reference

        Args:
            ref_id: Reference ID

        Returns:
            True if deleted successfully
        """
        with self._lock:
            if ref_id not in self._metadata:
                return False

            # Get audio path
            audio_path = self._metadata[ref_id].get("audio_path")

            # Delete audio file
            if audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except Exception as e:
                    print(f"[RefManager] Error deleting audio file: {e}")

            # Remove metadata
            del self._metadata[ref_id]
            self._save_metadata()

            print(f"[RefManager] Deleted reference '{ref_id}'")
            return True

    def exists(self, ref_id: str) -> bool:
        """
        Check if reference exists

        Args:
            ref_id: Reference ID

        Returns:
            True if exists
        """
        return ref_id in self._metadata

    def count(self) -> int:
        """Get number of references"""
        return len(self._metadata)
