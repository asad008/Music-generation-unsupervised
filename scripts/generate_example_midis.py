import pretty_midi
from pathlib import Path

out_dir = Path(__file__).resolve().parents[1] / 'data' / 'raw_midi'
out_dir.mkdir(parents=True, exist_ok=True)

melodies = {
    'simple_melody_1.mid': [60, 62, 64, 65, 67, 69, 71, 72],
    'simple_melody_2.mid': [72, 71, 69, 67, 65, 64, 62, 60],
    'simple_melody_3.mid': [60, 64, 67, 72, 71, 69, 67, 64],
}

for name, pitches in melodies.items():
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    time = 0.0
    duration = 0.5
    for pitch in pitches:
        note = pretty_midi.Note(velocity=100, pitch=pitch, start=time, end=time + duration)
        piano.notes.append(note)
        time += duration
    pm.instruments.append(piano)
    pm.write(str(out_dir / name))
    print('Created', name)
