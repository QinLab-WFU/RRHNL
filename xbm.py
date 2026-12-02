from argparse import Namespace

import torch
from torch import nn


class XBM(nn.Module):
    def __init__(self, args: Namespace):
        super().__init__()
        self.max_size = min(args.xbm_size, args.n_samples)

        self.register_buffer("embs", torch.zeros(self.max_size, args.n_bits))
        self.register_buffer("labs", torch.zeros(self.max_size, args.n_classes))
        self.ptr = 0

    def get(self):
        if self.ptr == self.max_size:
            return self.embs.clone(), self.labs.clone()
        return self.embs[: self.ptr].clone(), self.labs[: self.ptr].clone()

    def set(self, embs, labs):
        add_size = labs.size(0)

        if self.ptr + add_size > self.max_size:
            self.embs.copy_(torch.roll(self.embs, shifts=-add_size, dims=0))
            self.labs.copy_(torch.roll(self.labs, shifts=-add_size, dims=0))
            self.embs[-add_size:].copy_(embs)
            self.labs[-add_size:].copy_(labs)
            self.ptr = self.max_size
        else:
            self.embs[self.ptr : self.ptr + add_size].copy_(embs)
            self.labs[self.ptr : self.ptr + add_size].copy_(labs)
            self.ptr += add_size





