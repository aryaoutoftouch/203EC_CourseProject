"""Training loop for the learnable filters."""
import time

import torch
import torch.nn as nn
import torch.optim as optim

from .metrics import synchronize


def train(system, loader, device, sigma, epochs=1, lr=5e-3, seed=0, log_every=5):
    """Fit a filter to map noisy images to clean ones with MSE loss and AdamW.

    Fresh Gaussian noise is drawn for every mini-batch. Returns the logged
    loss history and the wall-clock training time in seconds.
    """
    torch.manual_seed(seed)
    optimiser = optim.AdamW(system.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history = []

    system.train()
    synchronize(device)
    start = time.time()
    for _ in range(epochs):
        for i, (clean, _) in enumerate(loader):
            clean = clean.to(device)
            noisy = clean + sigma * torch.randn_like(clean)
            optimiser.zero_grad()
            loss = criterion(system(noisy), clean)
            loss.backward()
            optimiser.step()
            if i % log_every == 0:
                history.append(loss.item())
    synchronize(device)
    system.eval()
    return history, time.time() - start
