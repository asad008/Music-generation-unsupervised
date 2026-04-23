import numpy as np
import pretty_midi


class MusicTokenizer:
    """Convert between MIDI/piano-roll and token sequences.
    
    Token scheme:
    - 0-127: Pitch tokens (MIDI notes)
    - 128: START token
    - 129: END token
    - 130: PAD token
    - 131-150: Time offset tokens (0-20 steps)
    - Rest: Reserved
    """
    
    # Token definitions
    NUM_PITCHES = 128
    START_TOKEN = 128
    END_TOKEN = 129
    PAD_TOKEN = 130
    TIME_OFFSET_START = 131
    MAX_TIME_OFFSET = 20
    
    @classmethod
    def get_vocab_size(cls):
        """Return total vocabulary size."""
        return cls.TIME_OFFSET_START + cls.MAX_TIME_OFFSET + 1
    
    @classmethod
    def piano_roll_to_tokens(cls, piano_roll, fs=16):
        """Convert piano-roll matrix to token sequence.
        
        Args:
            piano_roll: 2D array of shape (128, n_steps), values in [0, 1]
            fs: Sampling rate (steps per second)
            
        Returns:
            List of token integers
        """
        # Binarize piano-roll
        binary_roll = (piano_roll > 0.5).astype(np.uint8)
        n_pitches, n_steps = binary_roll.shape
        
        tokens = [cls.START_TOKEN]
        
        # Extract note sequence (pitch, time)
        notes = []
        for pitch in range(n_pitches):
            active = binary_roll[pitch]
            start_idx = None
            for step, is_on in enumerate(active):
                if is_on and start_idx is None:
                    start_idx = step
                if not is_on and start_idx is not None:
                    notes.append((pitch, start_idx))
                    start_idx = None
            if start_idx is not None:
                notes.append((pitch, start_idx))
        
        # Sort by time then pitch
        notes.sort(key=lambda x: (x[1], x[0]))
        
        if not notes:
            tokens.append(cls.END_TOKEN)
            return tokens
        
        current_time = 0
        for pitch, start_time in notes:
            # Add time offset
            time_delta = min(start_time - current_time, cls.MAX_TIME_OFFSET)
            if time_delta > 0:
                tokens.append(cls.TIME_OFFSET_START + time_delta - 1)
            
            # Add pitch token
            tokens.append(pitch)
            current_time = start_time
        
        tokens.append(cls.END_TOKEN)
        return tokens
    
    @classmethod
    def tokens_to_piano_roll(cls, tokens, n_steps=256, fs=16, min_velocity=40):
        """Convert token sequence back to piano-roll.
        
        Args:
            tokens: List of token integers
            n_steps: Number of time steps
            fs: Sampling rate (steps per second)
            min_velocity: Minimum velocity threshold
            
        Returns:
            Piano-roll array of shape (128, n_steps)
        """
        piano_roll = np.zeros((128, n_steps), dtype=np.float32)
        
        current_time = 0
        note_duration = 1  # 1 time step
        
        for token in tokens:
            if token == cls.START_TOKEN or token == cls.END_TOKEN:
                continue
            elif token == cls.PAD_TOKEN:
                continue
            elif cls.TIME_OFFSET_START <= token < cls.TIME_OFFSET_START + cls.MAX_TIME_OFFSET:
                # Time offset token
                time_delta = token - cls.TIME_OFFSET_START + 1
                current_time = min(current_time + time_delta, n_steps - 1)
            elif 0 <= token < cls.NUM_PITCHES:
                # Pitch token - add note
                start = current_time
                end = min(current_time + note_duration, n_steps)
                if start < n_steps:
                    piano_roll[token, start:end] = 1.0
        
        return piano_roll
    
    @classmethod
    def midi_to_tokens(cls, pm, fs=16, resolution=16):
        """Convert PrettyMIDI object to token sequence.
        
        Args:
            pm: PrettyMIDI object
            fs: Sampling rate for piano-roll
            resolution: Temporal resolution (steps per second)
            
        Returns:
            List of token integers
        """
        from src.preprocessing.midi_parser import extract_piano_roll
        piano_roll = extract_piano_roll(pm, fs=fs, min_pitch=0, max_pitch=128)
        return cls.piano_roll_to_tokens(piano_roll, fs=fs)
    
    @classmethod
    def tokens_to_midi(cls, tokens, fs=16, program=0, velocity=90):
        """Convert token sequence to PrettyMIDI object.
        
        Args:
            tokens: List of token integers
            fs: Sampling rate
            program: MIDI program number
            velocity: Note velocity
            
        Returns:
            PrettyMIDI object
        """
        # Generate piano roll from tokens
        n_steps = 256  # Default sequence length
        piano_roll = cls.tokens_to_piano_roll(tokens, n_steps=n_steps, fs=fs, min_velocity=velocity)
        
        # Convert piano-roll back to MIDI
        from src.preprocessing.midi_parser import piano_roll_to_midi
        pm = piano_roll_to_midi(piano_roll, fs=fs, program=program, velocity=velocity)
        return pm


# Legacy functions for compatibility
def midi_to_tokens(pm, resolution=16):
    """Convert MIDI to tokens."""
    return MusicTokenizer.midi_to_tokens(pm, resolution=resolution)


def tokens_to_midi(tokens):
    """Convert tokens to MIDI."""
    return MusicTokenizer.tokens_to_midi(tokens)
