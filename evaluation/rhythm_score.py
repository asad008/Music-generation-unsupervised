"""Rhythm-based evaluation metrics."""

import numpy as np
import pretty_midi


def compute_rhythm_diversity(events):
    """Calculate rhythm diversity from note durations.
    
    Args:
        events: List of note events with duration attribute or PrettyMIDI object
        
    Returns:
        Ratio of unique durations to total notes
    """
    if not events:
        return 0.0
    
    if isinstance(events, pretty_midi.PrettyMIDI):
        # Extract durations from PrettyMIDI
        durations = []
        for instrument in events.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    duration = round(note.end - note.start, 2)
                    durations.append(duration)
    else:
        # Direct list of durations
        durations = [round(event.duration, 2) if hasattr(event, 'duration') else event 
                    for event in events]
    
    if not durations:
        return 0.0
    
    unique = len(set(durations))
    return unique / len(durations)


def inter_onset_interval_histogram(pm, bin_size=0.1):
    """Compute histogram of inter-onset intervals (time between consecutive notes).
    
    Args:
        pm: PrettyMIDI object
        bin_size: Size of time bins in seconds
        
    Returns:
        Histogram of inter-onset intervals
    """
    onsets = []
    for instrument in pm.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                onsets.append(note.start)
    
    if len(onsets) < 2:
        return np.array([])
    
    onsets.sort()
    intervals = np.diff(onsets)
    
    # Bin intervals
    max_interval = np.max(intervals) if len(intervals) > 0 else 1.0
    num_bins = max(1, int(max_interval / bin_size) + 1)
    histogram, _ = np.histogram(intervals, bins=num_bins, range=(0, max_interval))
    
    return histogram / (np.sum(histogram) + 1e-9)


def rhythmic_regularity(pm):
    """Estimate rhythmic regularity (0-1, higher is more regular).
    
    Args:
        pm: PrettyMIDI object
        
    Returns:
        Regularity score
    """
    onsets = []
    for instrument in pm.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                onsets.append(note.start)
    
    if len(onsets) < 3:
        return 0.5
    
    onsets.sort()
    intervals = np.diff(onsets)
    
    if len(intervals) == 0:
        return 0.5
    
    # Regularity = inverse of coefficient of variation
    mean_interval = np.mean(intervals)
    std_interval = np.std(intervals)
    cv = std_interval / (mean_interval + 1e-9)
    regularity = 1.0 / (1.0 + cv)
    
    return float(np.clip(regularity, 0, 1))


def note_offset_histogram(pm, bin_size=0.1):
    """Compute histogram of note offsets relative to beat grid.
    
    Args:
        pm: PrettyMIDI object
        bin_size: Size of time bins in seconds
        
    Returns:
        Histogram of offsets
    """
    beat_start = bin_size  # Assume beat grid every bin_size seconds
    onsets = []
    
    for instrument in pm.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                onsets.append(note.start)
    
    if not onsets:
        return np.array([])
    
    # Calculate offset from nearest beat
    offsets = []
    for onset in onsets:
        beat_pos = (onset % beat_start)
        offset = min(beat_pos, beat_start - beat_pos)
        offsets.append(offset)
    
    num_bins = 10
    histogram, _ = np.histogram(offsets, bins=num_bins, range=(0, beat_start / 2))
    
    return histogram / (np.sum(histogram) + 1e-9)


def syncopation_score(pm):
    """Estimate syncopation (complexity of rhythm relative to beat).
    
    Args:
        pm: PrettyMIDI object
        
    Returns:
        Syncopation score (0-1)
    """
    # Get inter-onset intervals
    ioi_hist = inter_onset_interval_histogram(pm, bin_size=0.1)
    
    if len(ioi_hist) == 0:
        return 0.5
    
    # Lower entropy (more repetitive intervals) = less syncopation
    probs = ioi_hist[ioi_hist > 0]
    entropy = -np.sum(probs * np.log2(probs + 1e-9)) if len(probs) > 0 else 0
    max_entropy = np.log2(len(ioi_hist))
    
    syncopation = entropy / (max_entropy + 1e-9)
    
    return float(np.clip(syncopation, 0, 1))
