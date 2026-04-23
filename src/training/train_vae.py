import os

import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_DIR
from src.datasets import PianoRollDataset
from src.models.vae import MusicVAE


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon_loss = torch.nn.functional.mse_loss(recon_x, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kld, recon_loss, kld


def train_vae(midi_dir, seq_length=256, latent_dim=128, beta=1.0, save_name="vae.pth", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PianoRollDataset(midi_dir, seq_length=seq_length)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = MusicVAE(input_dim=dataset.input_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kld = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, recon_loss, kld = vae_loss(recon, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kld += kld.item()

        avg_loss = total_loss / len(dataset)
        avg_recon = total_recon / len(dataset)
        avg_kld = total_kld / len(dataset)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}, Recon: {avg_recon:.6f}, KL: {avg_kld:.6f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, save_name)
    torch.save(model.state_dict(), save_path)
    print(f"Saved VAE model to {save_path}")
    return model
