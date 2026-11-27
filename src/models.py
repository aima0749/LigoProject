import torch.nn as nn


class CAE(nn.Module):
    """CNN autoencoder for 128 x 128 pictures: squeezes each picture to a short code and rebuilds it."""
    def __init__(self, ch=(16, 32, 64, 128), code=64):
        super().__init__()
        c1, c2, c3, c4 = ch
        self.c4 = c4
        self.enc = nn.Sequential(
            nn.Conv2d(1, c1, 3, 2, 1), nn.ReLU(),      # 128 -> 64
            nn.Conv2d(c1, c2, 3, 2, 1), nn.ReLU(),     # 64 -> 32
            nn.Conv2d(c2, c3, 3, 2, 1), nn.ReLU(),     # 32 -> 16
            nn.Conv2d(c3, c4, 3, 2, 1), nn.ReLU())     # 16 -> 8
        self.fc1 = nn.Linear(c4 * 8 * 8, code)         # the short summary (the "code")
        self.fc2 = nn.Linear(code, c4 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c4, c3, 4, 2, 1), nn.ReLU(),   # 8 -> 16
            nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.ReLU(),   # 16 -> 32
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(),   # 32 -> 64
            nn.ConvTranspose2d(c1, 1, 4, 2, 1))               # 64 -> 128

    def forward(self, x):
        z = self.fc1(self.enc(x).flatten(1))
        return self.dec(self.fc2(z).view(-1, self.c4, 8, 8))