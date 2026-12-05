import torch
import torch.nn as nn
from protenix.model.modules.primitives import Linear

class DistogramHead(nn.Module):

    def __init__(self, c_z: int=128, no_bins: int=64) -> None:
        super(DistogramHead, self).__init__()
        self.c_z = c_z
        self.no_bins = no_bins
        self.linear = Linear(in_features=self.c_z, out_features=self.no_bins, initializer='zeros')

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.linear(z)
        logits = logits + logits.transpose(-2, -3)
        return logits
