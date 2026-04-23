import numpy as np


def normalize_piano_roll(piano_roll):
    """Normalize piano-roll values to [0, 1]."""
    piano_roll = piano_roll.astype(np.float32)
    return piano_roll / np.max(piano_roll + 1e-9)


def segment_piano_roll(piano_roll, segment_length=256):
    """Split piano-roll into fixed-length windows.

    If the piano-roll is shorter than the requested segment length, pad it with
    zeros so one segment is still returned.
    """
    num_steps = piano_roll.shape[1]
    segments = []

    if num_steps < segment_length:
        pad_width = segment_length - num_steps
        padded = np.pad(piano_roll, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
        segments.append(padded)
        return np.stack(segments, axis=0)

    for start in range(0, num_steps - segment_length + 1, segment_length):
        segments.append(piano_roll[:, start : start + segment_length])
    return np.stack(segments, axis=0)
