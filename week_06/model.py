"""
CNN-GRU Policy Network for BabyAI-GoTo.

Architecture:
  - ImageEncoder: 3-layer CNN over 7x7x3 partial obs → 64-dim
  - MissionEncoder: word embedding + GRU over mission tokens → 64-dim
  - DirectionEmbed: direction (0-3) → 16-dim
  - PolicyNetwork: concat(img, mission, dir) → GRU(256) → actor + critic heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    def __init__(self, out_dim: int = 64):
        super().__init__()
        # Input: (B, 3, 7, 7) - channels first
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # → (32, 7, 7)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # → (64, 7, 7)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # → (64, 4, 4)
            nn.ReLU(),
        )
        self.fc = nn.Linear(64 * 4 * 4, out_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (B, 7, 7, 3) → (B, 3, 7, 7)
        x = obs.permute(0, 3, 1, 2).float() / 10.0
        x = self.conv(x)
        x = x.flatten(1)
        return F.relu(self.fc(x))


class MissionEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, out_dim: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, out_dim, batch_first=True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, T) int
        x = self.embed(tokens)
        _, h = self.gru(x)
        return h.squeeze(0)  # (B, out_dim)


class PolicyNetwork(nn.Module):
    """
    Recurrent (GRU) actor-critic for BabyAI-GoTo.

    Input at each step: image obs, mission tokens, direction.
    Maintains a hidden state across steps (reset at episode start).
    """

    def __init__(
        self,
        vocab_size: int,
        num_actions: int = 7,
        img_dim: int = 64,
        mission_dim: int = 64,
        dir_dim: int = 16,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.img_enc = ImageEncoder(img_dim)
        self.mission_enc = MissionEncoder(vocab_size, out_dim=mission_dim)
        self.dir_embed = nn.Embedding(4, dir_dim)

        input_dim = img_dim + mission_dim + dir_dim
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

        self.hidden_dim = hidden_dim
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01 if m is self.actor else 1.0)
                nn.init.zeros_(m.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def forward(
        self,
        obs_img: torch.Tensor,      # (B, 7, 7, 3)
        obs_dir: torch.Tensor,      # (B,) int in [0,3]
        mission: torch.Tensor,      # (B, T) int tokens
        hidden: torch.Tensor,       # (1, B, H)
    ):
        """Single-step forward pass. Returns (logits, value, new_hidden)."""
        img_feat = self.img_enc(obs_img)           # (B, img_dim)
        mis_feat = self.mission_enc(mission)        # (B, mission_dim)
        dir_feat = self.dir_embed(obs_dir)          # (B, dir_dim)

        x = torch.cat([img_feat, mis_feat, dir_feat], dim=-1)  # (B, input_dim)
        x = x.unsqueeze(1)                          # (B, 1, input_dim)
        out, new_hidden = self.gru(x, hidden)       # out: (B, 1, H)
        out = out.squeeze(1)                        # (B, H)

        logits = self.actor(out)                    # (B, num_actions)
        value = self.critic(out).squeeze(-1)        # (B,)
        return logits, value, new_hidden

    def forward_sequence(
        self,
        obs_imgs: torch.Tensor,     # (B, T, 7, 7, 3)
        obs_dirs: torch.Tensor,     # (B, T) int
        missions: torch.Tensor,     # (B, T) int  (same mission repeated)
        hidden: torch.Tensor,       # (1, B, H)
    ):
        """Multi-step forward for training. Returns (logits, values, new_hidden)."""
        B, T = obs_imgs.shape[:2]

        # Encode images: reshape to (B*T, 7, 7, 3)
        imgs_flat = obs_imgs.reshape(B * T, *obs_imgs.shape[2:])
        img_feats = self.img_enc(imgs_flat).reshape(B, T, -1)

        # Encode directions: (B*T,) → (B, T, dir_dim)
        dirs_flat = obs_dirs.reshape(B * T)
        dir_feats = self.dir_embed(dirs_flat).reshape(B, T, -1)

        # Mission is same at every step; encode once per batch item
        # missions: (B, T) — take first step's tokens (all same)
        mis_feats = self.mission_enc(missions[:, 0, :])  # (B, mission_dim)
        mis_feats = mis_feats.unsqueeze(1).expand(-1, T, -1)  # (B, T, mission_dim)

        x = torch.cat([img_feats, mis_feats, dir_feats], dim=-1)  # (B, T, input_dim)
        out, new_hidden = self.gru(x, hidden)   # (B, T, H)

        logits = self.actor(out)                # (B, T, num_actions)
        values = self.critic(out).squeeze(-1)   # (B, T)
        return logits, values, new_hidden


# ─── Vocabulary helper ────────────────────────────────────────────────────────

class Vocabulary:
    """Simple word-level vocabulary for BabyAI mission strings."""

    PAD = 0
    UNK = 1

    def __init__(self):
        self._word2idx = {"<pad>": self.PAD, "<unk>": self.UNK}
        self._idx2word = {self.PAD: "<pad>", self.UNK: "<unk>"}

    def add(self, word: str) -> int:
        if word not in self._word2idx:
            idx = len(self._word2idx)
            self._word2idx[word] = idx
            self._idx2word[idx] = word
        return self._word2idx[word]

    def __len__(self) -> int:
        return len(self._word2idx)

    def encode(self, sentence: str, max_len: int = 16) -> list[int]:
        tokens = sentence.lower().split()
        ids = [self._word2idx.get(w, self.UNK) for w in tokens]
        # Pad or truncate
        ids = ids[:max_len]
        ids += [self.PAD] * (max_len - len(ids))
        return ids

    def state_dict(self) -> dict:
        return {"word2idx": self._word2idx, "idx2word": self._idx2word}

    @classmethod
    def from_state_dict(cls, sd: dict) -> "Vocabulary":
        v = cls()
        v._word2idx = sd["word2idx"]
        v._idx2word = sd["idx2word"]
        return v
