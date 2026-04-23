import pretty_midi


def save_sequence_as_midi(sequence, output_path, fs=160):
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    time = 0.0
    step_duration = 60.0 / 120.0 / 4.0
    for token in sequence:
        note = pretty_midi.Note(velocity=100, pitch=int(token), start=time, end=time + step_duration)
        piano.notes.append(note)
        time += step_duration
    pm.instruments.append(piano)
    pm.write(output_path)
