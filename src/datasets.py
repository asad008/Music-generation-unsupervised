import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.midi_parser import load_midi, extract_piano_roll
from src.preprocessing.piano_roll import normalize_piano_roll, segment_piano_roll


class PianoRollDataset(Dataset):
    """Dataset of fixed-length piano-roll segments from MIDI files."""

    def __init__(self, midi_dir, seq_length=256, fs=16, max_files=None):
        self.midi_dir = Path(midi_dir)
        self.seq_length = seq_length
        self.fs = fs
        self.files = list(self.midi_dir.glob("**/*.mid")) + list(self.midi_dir.glob("**/*.midi"))
        if max_files:
            self.files = self.files[:max_files]
        self.segments = []
        self._load_segments()

    def _load_segments(self):
        for midi_path in self.files:
            try:
                pm = load_midi(str(midi_path))
                piano_roll = extract_piano_roll(pm, fs=self.fs)
                piano_roll = normalize_piano_roll(piano_roll)
                segments = segment_piano_roll(piano_roll, segment_length=self.seq_length)
                self.segments.extend(segments)
            except Exception as exc:
                print(f"Warning: failed to parse {midi_path.name}: {exc}")

        if not self.segments:
            raise ValueError(f"No piano-roll segments found in {self.midi_dir}")

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        segment = self.segments[idx].astype(np.float32)
        vector = torch.from_numpy(segment).view(-1)
        return vector

    @property
    def input_dim(self):
        return 128 * self.seq_length


class TokenDataset(Dataset):
    """Dataset of token sequences from MIDI files for Transformer training."""

    def __init__(self, midi_dir, seq_length=256, fs=16, max_files=None):
        """
        Args:
            midi_dir: Directory containing MIDI files
            seq_length: Length of token sequences
            fs: Sampling rate for piano-roll
            max_files: Maximum number of files to load
        """
        from src.preprocessing.tokenizer import MusicTokenizer
        
        self.midi_dir = Path(midi_dir)
        self.seq_length = seq_length
        self.fs = fs
        self.tokenizer = MusicTokenizer
        self.files = list(self.midi_dir.glob("**/*.mid")) + list(self.midi_dir.glob("**/*.midi"))
        if max_files:
            self.files = self.files[:max_files]
        self.sequences = []
        self._load_sequences()

    def _load_sequences(self):
        """Load and tokenize MIDI files."""
        for midi_path in self.files:
            try:
                pm = load_midi(str(midi_path))
                piano_roll = extract_piano_roll(pm, fs=self.fs)
                piano_roll = normalize_piano_roll(piano_roll)
                
                # Convert to tokens
                tokens = self.tokenizer.piano_roll_to_tokens(piano_roll, fs=self.fs)
                
                # Split long sequences into chunks
                for i in range(0, len(tokens) - 1, self.seq_length):
                    chunk = tokens[i : i + self.seq_length + 1]
                    if len(chunk) >= 2:
                        self.sequences.append(chunk)
            except Exception as exc:
                print(f"Warning: failed to tokenize {midi_path.name}: {exc}")

        if not self.sequences:
            raise ValueError(f"No token sequences found in {self.midi_dir}")
        
        print(f"Loaded {len(self.sequences)} token sequences from {len(self.files)} MIDI files")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        """Return input and target sequences."""
        sequence = self.sequences[idx]
        
        # Pad or truncate to seq_length
        if len(sequence) < self.seq_length + 1:
            sequence = sequence + [self.tokenizer.PAD_TOKEN] * (self.seq_length + 1 - len(sequence))
        else:
            sequence = sequence[: self.seq_length + 1]
        
        inp = torch.tensor(sequence[:-1], dtype=torch.long)
        target = torch.tensor(sequence[1:], dtype=torch.long)
        
        return inp, target

    @property
    def vocab_size(self):
        """Return vocabulary size for model."""
        return self.tokenizer.get_vocab_size()
