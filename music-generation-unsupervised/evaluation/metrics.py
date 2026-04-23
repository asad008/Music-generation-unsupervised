"""Music evaluation metrics for generated MIDI."""

import numpy as np
from pathlib import Path
import pretty_midi


def pitch_histogram_similarity(p, q):
    """Compute histogram difference (L1 distance)."""
    return np.sum(np.abs(p - q))


def rhythm_diversity_score(durations):
    """Calculate ratio of unique durations."""
    if len(durations) == 0:
        return 0.0
    return len(set(durations)) / len(durations)


def repetition_ratio(patterns):
    """Calculate ratio of repeated patterns."""
    if len(patterns) == 0:
        return 0.0
    repeated = sum(1 for p in patterns if patterns.count(p) > 1)
    return repeated / len(patterns)


def pitch_diversity(notes):
    """Calculate diversity of pitches used (0-1, higher is more diverse)."""
    if not notes:
        return 0.0
    unique_pitches = len(set(notes))
    max_pitches = 128
    return unique_pitches / max_pitches


def pitch_range(notes):
    """Calculate octave range of pitches."""
    if not notes:
        return 0
    return max(notes) - min(notes)


def note_duration_consistency(pm, min_duration=0.1):
    """Calculate consistency of note durations (0-1, higher is more consistent)."""
    durations = []
    for instrument in pm.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            duration = note.end - note.start
            if duration >= min_duration:
                durations.append(duration)
    
    if len(durations) < 2:
        return 0.5
    
    mean_dur = np.mean(durations)
    std_dur = np.std(durations)
    
    # Lower coefficient of variation means higher consistency
    cv = std_dur / (mean_dur + 1e-9)
    consistency = 1.0 / (1.0 + cv)
    return float(np.clip(consistency, 0, 1))


def onset_diversity(pm, bin_size=0.25):
    """Calculate diversity of note onset times (0-1)."""
    onsets = []
    for instrument in pm.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            onsets.append(note.start)
    
    if not onsets:
        return 0.0
    
    # Bin onsets and count distribution
    num_bins = max(1, int(max(onsets) / bin_size) + 1)
    binned = np.histogram(onsets, bins=num_bins)[0]
    
    # Entropy of bins (higher entropy = more uniform/diverse)
    probs = binned / np.sum(binned)
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs + 1e-9))
    max_entropy = np.log2(num_bins)
    
    diversity = entropy / (max_entropy + 1e-9)
    return float(np.clip(diversity, 0, 1))


def polyphony_level(pm):
    """Calculate average polyphony (notes sounding simultaneously)."""
    if not pm.instruments:
        return 0.0
    
    max_polyphony = []
    for instrument in pm.instruments:
        if instrument.is_drum:
            continue
        
        if not instrument.notes:
            continue
        
        # Find maximum simultaneous notes
        times = []
        for note in instrument.notes:
            times.append((note.start, 1))  # Note starts
            times.append((note.end, -1))   # Note ends
        
        times.sort()
        current_poly = 0
        max_poly = 0
        
        for _, delta in times:
            current_poly += delta
            max_poly = max(max_poly, current_poly)
        
        max_polyphony.append(max_poly)
    
    if not max_polyphony:
        return 0.0
    
    return float(np.mean(max_polyphony))


def note_density(pm):
    """Calculate note density (notes per second)."""
    total_duration = sum([note.end for instrument in pm.instruments 
                         for note in instrument.notes if not instrument.is_drum])
    total_duration = max(total_duration, 1e-6)
    
    total_notes = sum([len(instrument.notes) for instrument in pm.instruments 
                      if not instrument.is_drum])
    
    return float(total_notes / total_duration)


def evaluate_midi(midi_path):
    """Generate comprehensive evaluation metrics for a MIDI file.
    
    Args:
        midi_path: Path to MIDI file
        
    Returns:
        Dictionary of metrics
    """
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    
    # Extract notes
    notes = []
    for instrument in pm.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                notes.append(note.pitch)
    
    metrics = {
        "pitch_diversity": pitch_diversity(notes),
        "pitch_range": pitch_range(notes),
        "duration_consistency": note_duration_consistency(pm),
        "onset_diversity": onset_diversity(pm),
        "polyphony": polyphony_level(pm),
        "note_density": note_density(pm),
        "total_notes": len(notes),
        "total_duration": pm.get_end_time(),
    }
    
    return metrics


def compare_distributions(original_midis, generated_midis, metric_name):
    """Compare distributions of a metric between original and generated.
    
    Args:
        original_midis: List of PrettyMIDI objects (original)
        generated_midis: List of PrettyMIDI objects (generated)
        metric_name: Name of metric to compare
        
    Returns:
        Dictionary with comparison statistics
    """
    original_values = []
    generated_values = []
    
    for pm in original_midis:
        notes = []
        for instrument in pm.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    notes.append(note.pitch)
        
        if metric_name == "pitch_diversity":
            original_values.append(pitch_diversity(notes))
        elif metric_name == "pitch_range":
            original_values.append(pitch_range(notes))
        elif metric_name == "duration_consistency":
            original_values.append(note_duration_consistency(pm))
        elif metric_name == "onset_diversity":
            original_values.append(onset_diversity(pm))
        elif metric_name == "polyphony":
            original_values.append(polyphony_level(pm))
        elif metric_name == "note_density":
            original_values.append(note_density(pm))
    
    for pm in generated_midis:
        notes = []
        for instrument in pm.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    notes.append(note.pitch)
        
        if metric_name == "pitch_diversity":
            generated_values.append(pitch_diversity(notes))
        elif metric_name == "pitch_range":
            generated_values.append(pitch_range(notes))
        elif metric_name == "duration_consistency":
            generated_values.append(note_duration_consistency(pm))
        elif metric_name == "onset_diversity":
            generated_values.append(onset_diversity(pm))
        elif metric_name == "polyphony":
            generated_values.append(polyphony_level(pm))
        elif metric_name == "note_density":
            generated_values.append(note_density(pm))
    
    original_values = np.array(original_values)
    generated_values = np.array(generated_values)
    
    return {
        "metric": metric_name,
        "original_mean": float(np.mean(original_values)),
        "original_std": float(np.std(original_values)),
        "generated_mean": float(np.mean(generated_values)),
        "generated_std": float(np.std(generated_values)),
        "difference": float(np.mean(generated_values) - np.mean(original_values)),
        "similarity": float(1.0 - np.abs(np.mean(generated_values) - np.mean(original_values))),
    }
