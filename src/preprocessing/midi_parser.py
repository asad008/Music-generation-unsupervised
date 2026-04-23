import pretty_midi
import numpy as np


def load_midi(path):
    """Load a MIDI file and return a PrettyMIDI object."""
    return pretty_midi.PrettyMIDI(path)


def extract_piano_roll(pm, fs=16, min_pitch=0, max_pitch=128):
    """Convert PrettyMIDI to a piano-roll matrix with a fixed pitch range."""
    piano_roll = pm.get_piano_roll(fs=fs)
    piano_roll = piano_roll[min_pitch:max_pitch]
    return piano_roll.astype(np.float32)


def piano_roll_to_midi(piano_roll, fs=16, program=0, velocity=100):
    """Convert a binary or continuous piano-roll back into a PrettyMIDI object."""
    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program)
    piano_roll = (piano_roll > 0.5).astype(np.uint8)
    n_pitches, n_steps = piano_roll.shape
    step_duration = 1.0 / fs

    for pitch in range(n_pitches):
        active = piano_roll[pitch]
        start_idx = None
        for step, is_on in enumerate(active):
            if is_on and start_idx is None:
                start_idx = step
            if not is_on and start_idx is not None:
                start_time = start_idx * step_duration
                end_time = step * step_duration
                note = pretty_midi.Note(velocity=velocity, pitch=pitch, start=start_time, end=end_time)
                instrument.notes.append(note)
                start_idx = None
        if start_idx is not None:
            start_time = start_idx * step_duration
            end_time = n_steps * step_duration
            note = pretty_midi.Note(velocity=velocity, pitch=pitch, start=start_time, end=end_time)
            instrument.notes.append(note)

    pm.instruments.append(instrument)
    return pm


def save_midi(pm, path):
    pm.write(path)
