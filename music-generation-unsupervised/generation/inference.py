"""Inference and sampling utilities for trained models."""

import os
from pathlib import Path

import numpy as np
import torch

from src.config import MODEL_DIR, GENERATED_DIR
from src.preprocessing.tokenizer import MusicTokenizer
from src.preprocessing.midi_parser import piano_roll_to_midi, save_midi


class AutoencoderGenerator:
    """Generate MIDI from trained Autoencoder."""

    def __init__(self, model_path=None):
        """Load autoencoder model.
        
        Args:
            model_path: Path to saved model checkpoint
        """
        from src.models.autoencoder import MusicAutoencoder
        
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, "autoencoder.pth")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = MusicAutoencoder(input_dim=128*256, latent_dim=128).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded autoencoder from {model_path}")
        else:
            print(f"Model not found at {model_path}, using random initialization")
        
        self.model.eval()

    def generate(self, num_samples=1, output_path=None):
        """Generate MIDI by sampling from latent space.
        
        Args:
            num_samples: Number of sequences to generate
            output_path: Where to save MIDI file (optional)
            
        Returns:
            List of PrettyMIDI objects
        """
        with torch.no_grad():
            # Sample random latent vectors
            z = torch.randn(num_samples, 128, device=self.device)
            
            # Decode to reconstructions
            reconstructions = self.model.decoder(z)
            reconstructions = reconstructions.cpu().numpy()
        
        piano_rolls = []
        for recon in reconstructions:
            # Reshape to piano-roll
            piano_roll = recon.reshape(128, 256)
            piano_roll = np.clip(piano_roll, 0, 1)
            piano_rolls.append(piano_roll)
        
        # Convert to MIDI
        midis = []
        for i, pr in enumerate(piano_rolls):
            pm = piano_roll_to_midi(pr)
            midis.append(pm)
            
            if output_path:
                os.makedirs(output_path, exist_ok=True)
                save_path = os.path.join(output_path, f"ae_sample_{i}.mid")
                save_midi(pm, save_path)
                print(f"Saved to {save_path}")
        
        return midis


class VAEGenerator:
    """Generate MIDI from trained VAE."""

    def __init__(self, model_path=None):
        """Load VAE model.
        
        Args:
            model_path: Path to saved model checkpoint
        """
        from src.models.vae import MusicVAE
        
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, "vae.pth")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = MusicVAE(input_dim=128*256, latent_dim=128).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded VAE from {model_path}")
        else:
            print(f"Model not found at {model_path}, using random initialization")
        
        self.model.eval()

    def generate(self, num_samples=1, output_path=None):
        """Generate MIDI by sampling from standard normal prior.
        
        Args:
            num_samples: Number of sequences to generate
            output_path: Where to save MIDI file (optional)
            
        Returns:
            List of PrettyMIDI objects
        """
        with torch.no_grad():
            # Sample from N(0, I)
            z = torch.randn(num_samples, 128, device=self.device)
            
            # Decode
            reconstructions = self.model.decoder(z)
            reconstructions = reconstructions.cpu().numpy()
        
        piano_rolls = []
        for recon in reconstructions:
            piano_roll = recon.reshape(128, 256)
            piano_roll = np.clip(piano_roll, 0, 1)
            piano_rolls.append(piano_roll)
        
        # Convert to MIDI
        midis = []
        for i, pr in enumerate(piano_rolls):
            pm = piano_roll_to_midi(pr)
            midis.append(pm)
            
            if output_path:
                os.makedirs(output_path, exist_ok=True)
                save_path = os.path.join(output_path, f"vae_sample_{i}.mid")
                save_midi(pm, save_path)
                print(f"Saved to {save_path}")
        
        return midis

    def interpolate(self, num_steps=10, output_path=None):
        """Generate smooth interpolation in latent space.
        
        Args:
            num_steps: Number of interpolation steps
            output_path: Where to save MIDI file (optional)
            
        Returns:
            List of PrettyMIDI objects
        """
        with torch.no_grad():
            # Two random points in latent space
            z1 = torch.randn(1, 128, device=self.device)
            z2 = torch.randn(1, 128, device=self.device)
            
            midis = []
            for t in np.linspace(0, 1, num_steps):
                z_interp = (1 - t) * z1 + t * z2
                recon = self.model.decoder(z_interp).cpu().numpy()[0]
                piano_roll = recon.reshape(128, 256)
                piano_roll = np.clip(piano_roll, 0, 1)
                pm = piano_roll_to_midi(piano_roll)
                midis.append(pm)
                
                if output_path:
                    os.makedirs(output_path, exist_ok=True)
                    save_path = os.path.join(output_path, f"vae_interp_{int(t*100):03d}.mid")
                    save_midi(pm, save_path)
            
            return midis


class TransformerGenerator:
    """Generate MIDI from trained Transformer."""

    def __init__(self, model_path=None):
        """Load Transformer model.
        
        Args:
            model_path: Path to saved model checkpoint
        """
        from src.models.transformer import MusicTransformer
        
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, "transformer.pth")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = MusicTokenizer
        vocab_size = self.tokenizer.get_vocab_size()
        self.model = MusicTransformer(vocab_size=vocab_size).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded Transformer from {model_path}")
        else:
            print(f"Model not found at {model_path}, using random initialization")
        
        self.model.eval()

    def generate(self, num_samples=1, length=256, temperature=1.0, top_k=None, output_path=None):
        """Generate token sequences using autoregressive sampling.
        
        Args:
            num_samples: Number of sequences to generate
            length: Length of each sequence
            temperature: Sampling temperature (higher = more random)
            top_k: If specified, only sample from top-k most likely tokens
            output_path: Where to save MIDI file (optional)
            
        Returns:
            List of PrettyMIDI objects
        """
        midis = []
        
        with torch.no_grad():
            for sample_idx in range(num_samples):
                # Start with START token
                tokens = [self.tokenizer.START_TOKEN]
                
                # Autoregressive generation
                for _ in range(length):
                    inp = torch.tensor([tokens], dtype=torch.long).to(self.device)
                    logits = self.model(inp)
                    
                    # Get logits for next position
                    next_logits = logits[0, -1, :] / temperature
                    
                    # Prevent invalid tokens from being sampled
                    next_logits[self.tokenizer.PAD_TOKEN] = -float('inf')
                    next_logits[self.tokenizer.START_TOKEN] = -float('inf')
                    
                    # The first token after START should not be a TIME or END token
                    if len(tokens) == 1:
                        next_logits[self.tokenizer.END_TOKEN] = -float('inf')
                        next_logits[self.tokenizer.TIME_OFFSET_START : self.tokenizer.TIME_OFFSET_START + self.tokenizer.MAX_TIME_OFFSET] = -float('inf')
                    
                    # Apply top-k filtering if specified
                    if top_k is not None:
                        top_k_vals, top_k_indices = torch.topk(next_logits, top_k)
                        next_logits[next_logits < top_k_vals[-1]] = -float('inf')
                    
                    # Sample from distribution
                    probs = torch.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, 1).item()
                    
                    tokens.append(next_token)
                    
                    if next_token == self.tokenizer.END_TOKEN:
                        break
        
                # Convert tokens to piano-roll to MIDI
                piano_roll = self.tokenizer.tokens_to_piano_roll(
                    tokens, n_steps=256*2, fs=16, min_velocity=60
                )
                pm = piano_roll_to_midi(piano_roll)
                midis.append(pm)
                
                if output_path:
                    os.makedirs(output_path, exist_ok=True)
                    save_path = os.path.join(output_path, f"transformer_sample_{sample_idx}.mid")
                    save_midi(pm, save_path)
                    print(f"Saved to {save_path}")
        
        return midis


def generate_and_save(task="ae", num_samples=5):
    """Generate samples from specified model and save.
    
    Args:
        task: "ae", "vae", or "transformer"
        num_samples: Number of samples to generate
    """
    output_dir = Path(GENERATED_DIR) / task
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if task == "ae":
        gen = AutoencoderGenerator()
        gen.generate(num_samples=num_samples, output_path=str(output_dir))
    elif task == "vae":
        gen = VAEGenerator()
        gen.generate(num_samples=num_samples, output_path=str(output_dir))
        # Also generate interpolations
        print("\nGenerating interpolations...")
        gen.interpolate(num_steps=10, output_path=str(output_dir / "interpolations"))
    elif task == "transformer":
        gen = TransformerGenerator()
        gen.generate(num_samples=num_samples, length=256, output_path=str(output_dir))
    
    print(f"\nGenerated {num_samples} samples for {task} task")
