"""
Phase 1: Pretrain CNN-GRU policy on BabyAI-GoTo expert demonstrations.

Data source: minari dataset 'minigrid/BabyAI-GoTo/optimal-v0'
  - 80% train / 20% val split (by episode)
  - Loss: cross-entropy on action predictions + entropy regularizer
  - Entropy coef: 0.01 (penalises overconfident predictions)
  - LR: 1e-3, batch 64, max 20 epochs with early stopping (patience=3)
"""

import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from model import PolicyNetwork, Vocabulary

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

MAX_MISSION_LEN = 16
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
ENTROPY_COEF = 0.01
VAL_SPLIT = 0.2
PATIENCE = 3


# ─── Dataset ─────────────────────────────────────────────────────────────────

class DemoDataset(Dataset):
    """
    Each sample is one timestep from an expert trajectory:
      (image, direction, mission_tokens, action)
    """

    def __init__(self, samples: list):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, direction, tokens, action = self.samples[idx]
        return (
            torch.tensor(img, dtype=torch.uint8),          # (7, 7, 3)
            torch.tensor(direction, dtype=torch.long),      # scalar
            torch.tensor(tokens, dtype=torch.long),         # (max_len,)
            torch.tensor(action, dtype=torch.long),         # scalar
        )


def collate_fn(batch):
    imgs, dirs, tokens, actions = zip(*batch)
    return (
        torch.stack(imgs),
        torch.stack(dirs),
        torch.stack(tokens),
        torch.stack(actions),
    )


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_minari_dataset(dataset_id: str = "minigrid/BabyAI-GoTo/optimal-v0"):
    """Download (if needed) and return episodes from minari."""
    import minari

    try:
        dataset = minari.load_dataset(dataset_id)
    except Exception:
        print(f"Downloading dataset {dataset_id} ...")
        minari.download_dataset(dataset_id)
        dataset = minari.load_dataset(dataset_id)

    return dataset


def build_samples(dataset, vocab: Vocabulary):
    """
    Iterate through all episodes and collect (obs, action) pairs.
    Returns list of (image, direction, tokens, action).
    """
    samples = []
    for episode in dataset.iterate_episodes():
        obs = episode.observations
        actions = episode.actions

        # obs is a dict with keys: 'image', 'direction', 'mission'
        images = obs["image"]       # (T+1, 7, 7, 3)
        directions = obs["direction"]  # (T+1,)
        missions = obs["mission"]   # list of T+1 strings (or array)

        n_steps = len(actions)
        for t in range(n_steps):
            img = images[t]          # (7, 7, 3)
            direction = int(directions[t])
            mission_str = missions[t] if isinstance(missions[t], str) else missions[t].decode()
            tokens = vocab.encode(mission_str, max_len=MAX_MISSION_LEN)
            action = int(actions[t])
            samples.append((img, direction, tokens, action))

    return samples


def build_vocab_from_dataset(dataset) -> Vocabulary:
    """Scan all mission strings in dataset to build vocabulary."""
    vocab = Vocabulary()
    for episode in dataset.iterate_episodes():
        missions = episode.observations["mission"]
        for m in missions:
            s = m if isinstance(m, str) else m.decode()
            for word in s.lower().split():
                vocab.add(word)
    return vocab


# ─── Training ─────────────────────────────────────────────────────────────────

def evaluate(model: PolicyNetwork, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Returns (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0

    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for imgs, dirs, tokens, actions in loader:
            imgs = imgs.to(device)
            dirs = dirs.to(device)
            tokens = tokens.to(device)
            actions = actions.to(device)

            B = imgs.shape[0]
            hidden = model.init_hidden(B, device)
            logits, _, _ = model(imgs, dirs, tokens, hidden)

            loss = criterion(logits, actions)
            total_loss += loss.item() * B
            preds = logits.argmax(dim=-1)
            total_correct += (preds == actions).sum().item()
            total_n += B

    return total_loss / total_n, total_correct / total_n


def pretrain(
    dataset_id: str = "minigrid/BabyAI-GoTo/optimal-v0",
    seed: int = 0,
    device_str: str = "cpu",
):
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load data
    cache_path = CHECKPOINT_DIR / "pretrain_samples.pkl"
    vocab_path = CHECKPOINT_DIR / "vocab.pkl"

    if cache_path.exists() and vocab_path.exists():
        print("Loading cached samples and vocab ...")
        with open(cache_path, "rb") as f:
            samples = pickle.load(f)
        with open(vocab_path, "rb") as f:
            vocab = Vocabulary.from_state_dict(pickle.load(f))
    else:
        print("Loading Minari dataset ...")
        dataset = load_minari_dataset(dataset_id)
        print("Building vocabulary ...")
        vocab = build_vocab_from_dataset(dataset)
        print(f"  Vocab size: {len(vocab)}")
        print("Extracting samples ...")
        samples = build_samples(dataset, vocab)
        print(f"  Total steps: {len(samples)}")

        with open(vocab_path, "wb") as f:
            pickle.dump(vocab.state_dict(), f)
        with open(cache_path, "wb") as f:
            pickle.dump(samples, f)

    # Train/val split by shuffling
    random.shuffle(samples)
    n_val = int(len(samples) * VAL_SPLIT)
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]
    print(f"Train steps: {len(train_samples)}, Val steps: {len(val_samples)}")

    train_loader = DataLoader(
        DemoDataset(train_samples), batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        DemoDataset(val_samples), batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # Build model
    model = PolicyNetwork(vocab_size=len(vocab)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    patience_count = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_n = 0

        for imgs, dirs, tokens, actions in train_loader:
            imgs = imgs.to(device)
            dirs = dirs.to(device)
            tokens = tokens.to(device)
            actions = actions.to(device)

            B = imgs.shape[0]
            hidden = model.init_hidden(B, device)
            logits, _, _ = model(imgs, dirs, tokens, hidden)

            # Cross-entropy + entropy regularizer
            ce_loss = criterion(logits, actions)
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
            loss = ce_loss - ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            total_loss += ce_loss.item() * B
            preds = logits.argmax(dim=-1)
            total_correct += (preds == actions).sum().item()
            total_n += B

        train_loss = total_loss / total_n
        train_acc = total_correct / total_n
        val_loss, val_acc = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:3d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {"model": best_state, "vocab": vocab.state_dict()},
                CHECKPOINT_DIR / "pretrain_best.pt",
            )
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    # Save final checkpoint
    model.load_state_dict(best_state)
    torch.save(
        {"model": best_state, "vocab": vocab.state_dict()},
        CHECKPOINT_DIR / "pretrain_final.pt",
    )
    print(f"Pretraining done. Best val loss: {best_val_loss:.4f}")
    return model, vocab


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="minigrid/BabyAI-GoTo/optimal-v0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    pretrain(dataset_id=args.dataset, seed=args.seed, device_str=args.device)
