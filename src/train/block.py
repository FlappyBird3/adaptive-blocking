import torch

from src.direction.extract import residual_hook


class Blocker:
    """One-sided penalty on moving along the blocked directions, relative to the base model."""

    def __init__(self, model, layer, lam):
        self.model, self.lam = model, lam
        self.store = {}
        self.handle = residual_hook(model, layer, self.store)
        self.dirs = None   # one blocked unit direction per row

    def add(self, diff):
        """Block a new direction. Only the part not already blocked is added."""
        d = diff.float().to(self.model.device)
        if self.dirs is not None:
            d = d - (d @ self.dirs.T) @ self.dirs
        d = d / d.norm()
        self.dirs = d[None] if self.dirs is None else torch.cat([self.dirs, d[None]])

    def cosines(self, diff):
        """Cosine between a freshly estimated direction and each blocked one."""
        d = diff.float().to(self.model.device)
        return (self.dirs @ (d / d.norm())).tolist()

    @torch.no_grad()
    def base_residual(self, batch):
        """What the frozen base model computes: same weights with the LoRA switched off."""
        with self.model.disable_adapter():
            self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return self.store["h"].detach()

    def penalty_sum(self, base, labels):
        """Call after the normal forward pass. Returns (penalty, projections), added up over answer tokens."""
        move = (self.store["h"].float() - base.float()) @ self.dirs.T
        move = move[labels != -100]
        return self.lam * torch.relu(move).pow(2).sum(), move.detach().sum(0)
