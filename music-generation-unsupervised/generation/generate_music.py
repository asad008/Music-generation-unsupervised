import torch


def generate_sequence(model, start_tokens, length=256):
    sequence = list(start_tokens)
    model.eval()
    with torch.no_grad():
        for _ in range(length - len(start_tokens)):
            input_tensor = torch.tensor([sequence], dtype=torch.long)
            logits = model(input_tensor)
            next_token = torch.argmax(logits[0, -1], dim=-1).item()
            sequence.append(next_token)
    return sequence
