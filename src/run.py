import argparse

from src.config import RAW_MIDI_DIR
from src.training.train_ae import train_autoencoder
from src.training.train_vae import train_vae
from src.training.train_transformer import train_transformer


def main():
    parser = argparse.ArgumentParser(description="Run unsupervised music generation training.")
    parser.add_argument("--task", choices=["ae", "vae", "transformer"], default="ae", help="Task to train")
    parser.add_argument("--midi-dir", default=RAW_MIDI_DIR, help="Directory containing raw MIDI files")
    parser.add_argument("--seq-length", type=int, default=256, help="Sequence length for piano-roll/token segments")
    parser.add_argument("--latent-dim", type=int, default=128, help="Latent dimension size (for ae/vae)")
    parser.add_argument("--beta", type=float, default=1.0, help="VAE KL weight")
    args = parser.parse_args()

    if args.task == "ae":
        train_autoencoder(args.midi_dir, seq_length=args.seq_length, latent_dim=args.latent_dim)
    elif args.task == "vae":
        train_vae(args.midi_dir, seq_length=args.seq_length, latent_dim=args.latent_dim, beta=args.beta)
    elif args.task == "transformer":
        train_transformer(args.midi_dir, seq_length=args.seq_length)


if __name__ == "__main__":
    main()
