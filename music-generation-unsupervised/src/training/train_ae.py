import os

import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_DIR
from src.datasets import PianoRollDataset
from src.models.autoencoder import MusicAutoencoder


def train_autoencoder(midi_dir, seq_length=256, latent_dim=128, save_name="autoencoder.pth", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PianoRollDataset(midi_dir, seq_length=seq_length)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = MusicAutoencoder(input_dim=dataset.input_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, save_name)
    torch.save(model.state_dict(), save_path)
    print(f"Saved autoencoder model to {save_path}")
    return model
