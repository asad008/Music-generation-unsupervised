import torch


def sample_latent(model, num_samples=5, latent_dim=128):
    z = torch.randn(num_samples, latent_dim)
    return model.decoder(z)
