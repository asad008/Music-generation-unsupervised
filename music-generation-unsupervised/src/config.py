import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_MIDI_DIR = os.path.join(DATA_DIR, "raw_midi")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
TRAIN_TEST_DIR = os.path.join(DATA_DIR, "train_test_split")

MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
GENERATED_DIR = os.path.join(BASE_DIR, "outputs", "generated_midis")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")

SEQ_LENGTH = 256
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 50
LATENT_DIM = 128
