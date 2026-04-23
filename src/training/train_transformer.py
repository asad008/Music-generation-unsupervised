import os

import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_DIR
from src.datasets import TokenDataset
from src.models.transformer import MusicTransformer
from src.preprocessing.tokenizer import MusicTokenizer


def train_transformer(midi_dir, seq_length=256, save_name="transformer.pth", device=None):
    """Train Transformer on tokenized MIDI sequences.
    
    Args:
        midi_dir: Directory containing MIDI files
        seq_length: Length of token sequences
        save_name: Filename for saved model
        device: CPU or CUDA device
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenized dataset
    dataset = TokenDataset(midi_dir, seq_length=seq_length)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize model
    vocab_size = dataset.vocab_size
    model = MusicTransformer(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=MusicTokenizer.PAD_TOKEN)

    print(f"Training Transformer with vocab_size={vocab_size}, device={device}")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Reshape for loss computation
            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, save_name)
    torch.save(model.state_dict(), save_path)
    print(f"Saved Transformer model to {save_path}")
    return model
