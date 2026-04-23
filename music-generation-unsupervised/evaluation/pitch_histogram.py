"""Pitch-based evaluation metrics."""

import numpy as np
import pretty_midi


def compute_pitch_histogram(midi_sequence, n_bins=128):
    """Compute normalized pitch histogram from note sequence.
    
    Args:
        midi_sequence: List of MIDI note numbers or PrettyMIDI object
        n_bins: Number of pitch bins (128 for full MIDI range)
        
    Returns:
        Normalized histogram array
    """
    histogram = np.zeros(n_bins, dtype=np.float32)
    
    if isinstance(midi_sequence, pretty_midi.PrettyMIDI):
        # Extract pitches from PrettyMIDI object
        for instrument in midi_sequence.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    if 0 <= note.pitch < n_bins:
                        histogram[note.pitch] += 1
    else:
        # Direct sequence of pitch values
        for note in midi_sequence:
            if 0 <= note < n_bins:
                histogram[note] += 1
    
    return histogram / (np.sum(histogram) + 1e-9)


def pitch_histogram_distance(hist1, hist2, metric="js"):
    """Compute distance between two pitch histograms.
    
    Args:
        hist1: First histogram
        hist2: Second histogram
        metric: "js" (Jensen-Shannon), "kl" (Kullback-Leibler), "l2" (Euclidean)
        
    Returns:
        Distance value
    """
    if metric == "js":
        # Jensen-Shannon divergence
        m = 0.5 * (hist1 + hist2)
        kl1 = np.sum(hist1 * np.log(hist1 / (m + 1e-9) + 1e-9))
        kl2 = np.sum(hist2 * np.log(hist2 / (m + 1e-9) + 1e-9))
        return 0.5 * (kl1 + kl2)
    elif metric == "kl":
        # Kullback-Leibler divergence
        return np.sum(hist1 * np.log(hist1 / (hist2 + 1e-9) + 1e-9))
    elif metric == "l2":
        # Euclidean distance
        return np.linalg.norm(hist1 - hist2)
    else:
        return np.sum(np.abs(hist1 - hist2))


def pitch_class_histogram(midi_sequence, normalize=True):
    """Compute histogram of pitch classes (C, C#, D, ...) ignoring octave.
    
    Args:
        midi_sequence: List of MIDI note numbers or PrettyMIDI object
        normalize: Whether to normalize to [0, 1]
        
    Returns:
        Histogram of 12 pitch classes
    """
    histogram = np.zeros(12, dtype=np.float32)
    
    if isinstance(midi_sequence, pretty_midi.PrettyMIDI):
        for instrument in midi_sequence.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    pitch_class = note.pitch % 12
                    histogram[pitch_class] += 1
    else:
        for note in midi_sequence:
            pitch_class = int(note) % 12
            histogram[pitch_class] += 1
    
    if normalize:
        histogram = histogram / (np.sum(histogram) + 1e-9)
    
    return histogram


def tonal_centroid(midi_sequence):
    """Compute tonal centroid (angular mean in pitch space).
    
    Args:
        midi_sequence: List of MIDI note numbers or PrettyMIDI object
        
    Returns:
        Tonal centroid in [0, 12) representing pitch class
    """
    pitch_classes = []
    
    if isinstance(midi_sequence, pretty_midi.PrettyMIDI):
        for instrument in midi_sequence.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    pitch_classes.append(note.pitch % 12)
    else:
        for note in midi_sequence:
            pitch_classes.append(int(note) % 12)
    
    if not pitch_classes:
        return 0.0
    
    # Convert to angles and compute circular mean
    angles = np.array(pitch_classes) * 2 * np.pi / 12
    sin_mean = np.mean(np.sin(angles))
    cos_mean = np.mean(np.cos(angles))
    centroid_angle = np.arctan2(sin_mean, cos_mean)
    centroid = (centroid_angle * 12 / (2 * np.pi)) % 12
    
    return float(centroid)
