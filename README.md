# Music Generation Unsupervised

This repository implements an unsupervised music generation pipeline for symbolic MIDI data. The project is structured to support:
- Task 1: LSTM Autoencoder
- Task 2: Variational Autoencoder (VAE)
- Task 3: Transformer-based music generation
- Task 4: RLHF-style reward tuning

## Structure
- `data/`: raw and processed MIDI data
- `notebooks/`: exploratory analysis and baseline implementations
- `src/`: preprocessing, model definitions, and training scripts
- `evaluation/`: metrics and evaluation utilities
- `generation/`: sampling and MIDI export
- `outputs/`: generated MIDI files, plots, and reports

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset
Place downloaded MIDI files in `data/raw_midi/`.

## Training
Use the project CLI to train Task 1 or Task 2 models:
```bash
python -m src.run --task ae
python -m src.run --task vae --beta 1.0
```

## Notes
- Use public MIDI datasets such as MAESTRO, Lakh MIDI, or Groove MIDI.
- The current implementation trains on piano-roll segments and saves models to `outputs/models/`.
- Task 3 and Task 4 are scaffolded for future extension.
"# Music-generation-unsupervised" 
