"""
Phase 2 & 3: RL training — REINFORCE, PPO, and Poly-PPO.

Hyperparameters (from paper):
  - γ = 1.0 (no discounting; BabyAI already shapes reward)
  - actor LR = 1e-5, critic LR = 1e-4
  - GAE λ = 0.95, PPO clip ε = 0.2, K = 2 epochs, minibatch = 64
  - Vine sampling: N = 8 rollouts/state, p = 2 rollout states/traj, B = 136 budget
  - Polychromic: n = 4 trajectories/set, M = 4 sets, W = 5 window
  - KL coef β_KL ∈ {0.005, 0.01, 0.05, 0.1}
  - Total steps: 1M per algorithm
"""

import copy
import random
import collections
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import minigrid  # noqa: F401 — registers BabyAI envs

from model import PolicyNetwork, Vocabulary

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

# ─── Shared hyperparameters ────────────────────────────────────────────────────
GAMMA = 1.0
ACTOR_LR = 3e-5
CRITIC_LR = 1e-4
MAX_EPISODE_STEPS = 100
TOTAL_STEPS = 1_000_000
MAX_MISSION_LEN = 16

# PPO
GAE_LAMBDA = 0.95
PPO_CLIP = 0.2
PPO_EPOCHS = 2
MINIBATCH_SIZE = 64
VALUE_COEF = 0.5
ENTROPY_COEF = 0.02

# Poly-PPO
N_ROLLOUTS = 8       # N: rollouts per vine state
N_TRAJ_PER_SET = 4  # n
N_SETS = 4           # M
P_VINE_STATES = 2    # p: vine states per seed trajectory
POLY_WINDOW = 5      # W: forward window for polychromic advantage
KL_COEF = 0.01       # β_KL (tunable)


# ─── Environment utilities ─────────────────────────────────────────────────────

class RewardShapingWrapper(gym.Wrapper):
    """Override MiniGrid's default reward with r = 1 - 0.5*(t/H) on success, else 0.

    MiniGrid's built-in reward is also `1 - 0.9*(t/max_steps)` on success which
    is close but uses 0.9 not 0.5. We override to exactly match the paper.
    """
    def __init__(self, env, horizon: int = MAX_EPISODE_STEPS):
        super().__init__(env)
        self.horizon = horizon
        self._step_count = 0

    def reset(self, **kwargs):
        self._step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        # Replace reward entirely with paper formula
        if terminated and reward > 0:
            shaped_reward = 1.0 - 0.5 * (self._step_count / self.horizon)
        else:
            shaped_reward = 0.0
        return obs, shaped_reward, terminated, truncated, info


def make_env(seed: Optional[int] = None):
    env = gym.make("BabyAI-GoTo-v0", max_steps=MAX_EPISODE_STEPS)
    env = RewardShapingWrapper(env, horizon=MAX_EPISODE_STEPS)
    if seed is not None:
        env.reset(seed=seed)
    return env


def obs_to_tensors(obs: dict, vocab: Vocabulary, device: torch.device):
    """Convert a single-step obs dict to tensors for model forward pass."""
    img = torch.tensor(obs["image"], dtype=torch.uint8).unsqueeze(0).to(device)  # (1, 7, 7, 3)
    direction = torch.tensor([obs["direction"]], dtype=torch.long).to(device)     # (1,)
    mission = obs["mission"] if isinstance(obs["mission"], str) else obs["mission"].decode()
    tokens = torch.tensor(
        vocab.encode(mission, max_len=MAX_MISSION_LEN), dtype=torch.long
    ).unsqueeze(0).to(device)  # (1, max_len)
    return img, direction, tokens


# ─── Room-based diversity metric ──────────────────────────────────────────────

def get_room_id(pos, grid_size: int = 22, room_size: int = 6) -> tuple:
    """
    Approximate room detection using grid cell position.
    MiniGrid rooms are typically room_size x room_size cells.
    Returns (row_room, col_room) room indices.
    """
    r = pos[1] // room_size
    c = pos[0] // room_size
    return (r, c)


def trajectory_room_signature(positions: list) -> frozenset:
    """Return frozenset of room ids visited during a trajectory."""
    return frozenset(get_room_id(p) for p in positions)


def diversity(signatures: list) -> float:
    """
    Fraction of semantically distinct trajectories.
    Two trajectories are distinct if they visit different room sets.
    """
    n = len(signatures)
    if n <= 1:
        return 0.0
    distinct = len(set(signatures))
    return distinct / n


# ─── Rollout collection ────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores one episode's worth of data."""

    def __init__(self):
        self.obs_imgs = []
        self.obs_dirs = []
        self.missions = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []
        self.positions = []  # for diversity

    def add(self, img, direction, mission, action, log_prob, value, reward, done, pos):
        self.obs_imgs.append(img)
        self.obs_dirs.append(direction)
        self.missions.append(mission)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)
        self.positions.append(pos)

    def __len__(self):
        return len(self.rewards)


def collect_episode(
    env,
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    deterministic: bool = False,
) -> RolloutBuffer:
    """Run one episode and collect trajectory data."""
    buf = RolloutBuffer()
    obs, _ = env.reset()
    hidden = model.init_hidden(1, device)
    done = False

    while not done:
        img, direction, tokens = obs_to_tensors(obs, vocab, device)
        with torch.no_grad():
            logits, value, new_hidden = model(img, direction, tokens, hidden)

        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)

        next_obs, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated

        # Agent position from unwrapped env
        try:
            pos = tuple(env.unwrapped.agent_pos)
        except Exception:
            pos = (0, 0)

        buf.add(
            img.cpu().squeeze(0).numpy(),
            int(direction.item()),
            tokens.cpu().squeeze(0).numpy(),
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
            float(reward),
            float(done),
            pos,
        )

        obs = next_obs
        hidden = new_hidden

    return buf


# ─── GAE computation ──────────────────────────────────────────────────────────

def compute_gae(rewards, values, dones, gamma=GAMMA, lam=GAE_LAMBDA) -> tuple:
    """Compute generalized advantage estimates and returns."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(n)):
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < n else 0.0)
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]

    return advantages, returns


# ─── REINFORCE with baseline ───────────────────────────────────────────────────

def train_reinforce(
    vocab: Vocabulary,
    pretrain_checkpoint: str,
    seed: int = 0,
    device_str: str = "cpu",
    total_steps: int = TOTAL_STEPS,
    log_every: int = 1000,
):
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = PolicyNetwork(vocab_size=len(vocab)).to(device)
    ckpt = torch.load(pretrain_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"[REINFORCE] Loaded pretrained model from {pretrain_checkpoint}")

    actor_params = list(model.img_enc.parameters()) + list(model.mission_enc.parameters()) + \
                   list(model.dir_embed.parameters()) + list(model.gru.parameters()) + \
                   list(model.actor.parameters())
    critic_params = list(model.critic.parameters())

    actor_opt = optim.Adam(actor_params, lr=ACTOR_LR)
    critic_opt = optim.Adam(critic_params, lr=CRITIC_LR)
    # Linear decay: LR → LR/3 over training
    actor_sched = optim.lr_scheduler.LinearLR(actor_opt, start_factor=1.0, end_factor=1/3, total_iters=total_steps // 10)
    critic_sched = optim.lr_scheduler.LinearLR(critic_opt, start_factor=1.0, end_factor=1/3, total_iters=total_steps // 10)

    env = make_env()
    steps_done = 0
    episode = 0
    recent_returns = collections.deque(maxlen=50)
    recent_success = collections.deque(maxlen=50)

    log_data = []

    BATCH_EPISODES = 10  # collect this many episodes before one gradient update

    while steps_done < total_steps:
        # Collect a batch of episodes for lower-variance gradient estimates
        batch_bufs = []
        for _ in range(BATCH_EPISODES):
            buf = collect_episode(env, model, vocab, device)
            batch_bufs.append(buf)
            steps_done += len(buf)
            episode += 1
            total_reward = sum(buf.rewards)
            recent_returns.append(total_reward)
            recent_success.append(float(total_reward > 0))

        # Accumulate loss over all episodes in batch
        actor_opt.zero_grad()
        critic_opt.zero_grad()

        for buf in batch_bufs:
            n = len(buf)
            rewards = np.array(buf.rewards, dtype=np.float32)
            values = np.array(buf.values, dtype=np.float32)
            dones = np.array(buf.dones, dtype=np.float32)
            actions = torch.tensor(buf.actions, dtype=torch.long, device=device)

            # Compute returns
            G = 0.0
            returns = np.zeros(n, dtype=np.float32)
            for t in reversed(range(n)):
                G = rewards[t] + GAMMA * G * (1 - dones[t])
                returns[t] = G

            returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
            values_t = torch.tensor(values, dtype=torch.float32, device=device)
            advantages = returns_t - values_t.detach()
            if advantages.std() > 1e-8:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            imgs = torch.tensor(np.stack(buf.obs_imgs), dtype=torch.uint8, device=device)
            dirs = torch.tensor(buf.obs_dirs, dtype=torch.long, device=device)
            tokens = torch.tensor(np.stack(buf.missions), dtype=torch.long, device=device)

            hidden = model.init_hidden(1, device)
            all_logits, all_vals = [], []
            h = hidden
            for t in range(n):
                logits, val, h = model(imgs[t:t+1], dirs[t:t+1], tokens[t:t+1], h)
                all_logits.append(logits)
                all_vals.append(val)

            logits_all = torch.cat(all_logits, dim=0)
            values_all = torch.cat(all_vals, dim=0)

            dist = torch.distributions.Categorical(logits=logits_all)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            actor_loss = -(log_probs * advantages).mean() - ENTROPY_COEF * entropy
            critic_loss = nn.functional.mse_loss(values_all, returns_t)
            total_loss = (actor_loss + VALUE_COEF * critic_loss) / BATCH_EPISODES
            total_loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        actor_opt.step()
        critic_opt.step()
        actor_sched.step()
        critic_sched.step()

        if steps_done % log_every < BATCH_EPISODES * MAX_EPISODE_STEPS or episode % 100 == 0:
            avg_ret = np.mean(recent_returns) if recent_returns else 0.0
            avg_suc = np.mean(recent_success) if recent_success else 0.0
            print(
                f"[REINFORCE] steps={steps_done:7d} ep={episode:5d} "
                f"ret={avg_ret:.3f} success={avg_suc:.3f}"
            )
            log_data.append({
                "steps": steps_done, "episode": episode,
                "avg_return": avg_ret, "success_rate": avg_suc,
                "algorithm": "reinforce",
            })

    env.close()
    save_path = CHECKPOINT_DIR / f"reinforce_seed{seed}.pt"
    torch.save({"model": model.state_dict(), "vocab": vocab.state_dict(), "log": log_data}, save_path)
    print(f"[REINFORCE] Saved to {save_path}")
    return model, log_data


# ─── PPO ──────────────────────────────────────────────────────────────────────

def collect_batch(
    env,
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    batch_steps: int = 512,
):
    """Collect multiple complete episodes until batch_steps timesteps.

    Returns episodes as a list of RolloutBuffers for proper recurrent PPO,
    plus flattened arrays for compatibility.
    """
    episodes = []
    all_imgs, all_dirs, all_tokens, all_actions = [], [], [], []
    all_log_probs, all_values, all_rewards, all_dones = [], [], [], []
    all_positions = []
    steps = 0

    while steps < batch_steps:
        buf = collect_episode(env, model, vocab, device)
        episodes.append(buf)
        all_imgs.extend(buf.obs_imgs)
        all_dirs.extend(buf.obs_dirs)
        all_tokens.extend(buf.missions)
        all_actions.extend(buf.actions)
        all_log_probs.extend(buf.log_probs)
        all_values.extend(buf.values)
        all_rewards.extend(buf.rewards)
        all_dones.extend(buf.dones)
        all_positions.extend(buf.positions)
        steps += len(buf)

    return (
        np.stack(all_imgs), np.array(all_dirs), np.stack(all_tokens),
        np.array(all_actions), np.array(all_log_probs), np.array(all_values),
        np.array(all_rewards), np.array(all_dones), all_positions, steps,
        episodes,
    )


def ppo_update(
    model: PolicyNetwork,
    actor_opt: optim.Optimizer,
    critic_opt: optim.Optimizer,
    episodes: list,
    advantages_flat: np.ndarray,
    returns_flat: np.ndarray,
    device: torch.device,
    clip_eps: float = PPO_CLIP,
    ppo_epochs: int = PPO_EPOCHS,
):
    """Recurrent PPO update — processes each episode as a complete sequence
    to maintain correct GRU hidden states throughout.
    """
    # Build per-episode advantage/return slices
    ep_lengths = [len(ep) for ep in episodes]
    ep_adv, ep_ret = [], []
    offset = 0
    for L in ep_lengths:
        ep_adv.append(advantages_flat[offset:offset + L])
        ep_ret.append(returns_flat[offset:offset + L])
        offset += L

    for _ in range(ppo_epochs):
        # Shuffle episode order
        order = np.random.permutation(len(episodes))
        total_loss_accum = 0.0
        actor_opt.zero_grad()
        critic_opt.zero_grad()

        for ep_idx in order:
            ep = episodes[ep_idx]
            T = len(ep)
            if T == 0:
                continue

            imgs = torch.tensor(np.stack(ep.obs_imgs), dtype=torch.uint8, device=device)
            dirs = torch.tensor(ep.obs_dirs, dtype=torch.long, device=device)
            tokens = torch.tensor(np.stack(ep.missions), dtype=torch.long, device=device)
            actions = torch.tensor(ep.actions, dtype=torch.long, device=device)
            old_lp = torch.tensor(ep.log_probs, dtype=torch.float32, device=device)
            adv = torch.tensor(ep_adv[ep_idx], dtype=torch.float32, device=device)
            ret = torch.tensor(ep_ret[ep_idx], dtype=torch.float32, device=device)

            # Sequential forward pass — correct hidden states at each step
            hidden = model.init_hidden(1, device)
            all_logits, all_vals = [], []
            h = hidden
            for t in range(T):
                lg, val, h = model(imgs[t:t+1], dirs[t:t+1], tokens[t:t+1], h)
                all_logits.append(lg)
                all_vals.append(val)

            logits_all = torch.cat(all_logits, dim=0)
            vals_all = torch.cat(all_vals, dim=0)

            dist = torch.distributions.Categorical(logits=logits_all)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(log_probs - old_lp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy
            critic_loss = nn.functional.mse_loss(vals_all, ret)
            loss = (actor_loss + VALUE_COEF * critic_loss) / len(episodes)

            loss.backward()
            total_loss_accum += loss.item()

        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        actor_opt.step()
        critic_opt.step()


def train_ppo(
    vocab: Vocabulary,
    pretrain_checkpoint: str,
    seed: int = 0,
    device_str: str = "cpu",
    total_steps: int = TOTAL_STEPS,
    batch_steps: int = 512,
    log_every: int = 2000,
):
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = PolicyNetwork(vocab_size=len(vocab)).to(device)
    ckpt = torch.load(pretrain_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"[PPO] Loaded pretrained model from {pretrain_checkpoint}")

    actor_opt = optim.Adam(
        [p for n, p in model.named_parameters() if "critic" not in n], lr=ACTOR_LR
    )
    critic_opt = optim.Adam(model.critic.parameters(), lr=CRITIC_LR)
    n_updates = total_steps // batch_steps
    actor_sched = optim.lr_scheduler.LinearLR(actor_opt, start_factor=1.0, end_factor=1/3, total_iters=n_updates)
    critic_sched = optim.lr_scheduler.LinearLR(critic_opt, start_factor=1.0, end_factor=1/3, total_iters=n_updates)

    env = make_env()
    steps_done = 0
    update_count = 0
    recent_returns = collections.deque(maxlen=50)
    recent_success = collections.deque(maxlen=50)
    log_data = []

    while steps_done < total_steps:
        # Collect batch
        (imgs, dirs, tokens, actions, log_probs, values, rewards, dones,
         positions, n_steps, episodes) = collect_batch(env, model, vocab, device, batch_steps)

        steps_done += n_steps
        update_count += 1

        # Track episode stats
        ep_reward = 0.0
        for t in range(n_steps):
            ep_reward += rewards[t]
            if dones[t]:
                recent_returns.append(ep_reward)
                recent_success.append(float(ep_reward > 0))
                ep_reward = 0.0

        # Compute GAE (flat, for per-episode slicing inside ppo_update)
        advantages, returns = compute_gae(rewards, values, dones)
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ppo_update(
            model, actor_opt, critic_opt,
            episodes, advantages, returns,
            device,
        )
        actor_sched.step()
        critic_sched.step()

        if steps_done % log_every < batch_steps or update_count % 10 == 0:
            avg_ret = np.mean(recent_returns) if recent_returns else 0.0
            avg_suc = np.mean(recent_success) if recent_success else 0.0
            print(
                f"[PPO] steps={steps_done:7d} update={update_count:4d} "
                f"ret={avg_ret:.3f} success={avg_suc:.3f}"
            )
            log_data.append({
                "steps": steps_done, "update": update_count,
                "avg_return": avg_ret, "success_rate": avg_suc,
                "algorithm": "ppo",
            })

    env.close()
    save_path = CHECKPOINT_DIR / f"ppo_seed{seed}.pt"
    torch.save({"model": model.state_dict(), "vocab": vocab.state_dict(), "log": log_data}, save_path)
    print(f"[PPO] Saved to {save_path}")
    return model, log_data


# ─── Vine sampling for Poly-PPO ───────────────────────────────────────────────

def vine_rollout(env_state, model: PolicyNetwork, vocab: Vocabulary, device: torch.device):
    """
    From a given env state (deep copied), run one rollout.
    Returns (total_reward, success, positions_visited, trajectory_buffer).
    """
    env = env_state  # already a copy
    obs = env.unwrapped.gen_obs()
    hidden = model.init_hidden(1, device)
    done = False
    total_reward = 0.0
    positions = []
    buf = []

    step = 0
    while not done and step < MAX_EPISODE_STEPS:
        img, direction, tokens = obs_to_tensors(obs, vocab, device)
        with torch.no_grad():
            logits, value, new_hidden = model(img, direction, tokens, hidden)

        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        next_obs_raw, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        total_reward += reward

        try:
            pos = tuple(env.unwrapped.agent_pos)
        except Exception:
            pos = (0, 0)
        positions.append(pos)

        buf.append({
            "img": img.cpu().squeeze(0).numpy(),
            "dir": int(direction.item()),
            "tokens": tokens.cpu().squeeze(0).numpy(),
            "action": int(action.item()),
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "reward": float(reward),
            "done": float(done),
        })

        obs = next_obs_raw if isinstance(next_obs_raw, dict) else obs
        if isinstance(next_obs_raw, dict):
            obs = next_obs_raw
        else:
            obs = env.unwrapped.gen_obs()
        hidden = new_hidden
        step += 1

    success = float(total_reward > 0)
    return total_reward, success, positions, buf


def collect_vine_batch(
    env,
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    n_seed_trajs: int = 4,
    p: int = P_VINE_STATES,
    n_rollouts: int = N_ROLLOUTS,
    n_per_set: int = N_TRAJ_PER_SET,
):
    """
    Vine sampling: collect sets of n trajectories from branching rollout states.

    Returns list of trajectory sets. Each set:
      {
        "state_obs": obs at branch point,
        "trajectories": [list of n trajectory buffers],
        "rewards": [total reward per trajectory],
        "signatures": [room signature per trajectory],
      }
    """
    sets = []

    for _ in range(n_seed_trajs):
        # Run a seed trajectory to collect branch states
        obs, _ = env.reset()
        hidden = model.init_hidden(1, device)
        seed_steps = []
        done = False

        while not done:
            img, direction, tokens = obs_to_tensors(obs, vocab, device)
            with torch.no_grad():
                logits, value, new_hidden = model(img, direction, tokens, hidden)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

            # Save env state (deep copy the unwrapped env)
            env_copy = copy.deepcopy(env.unwrapped)
            seed_steps.append((env_copy, obs.copy() if isinstance(obs, dict) else obs))

            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            obs = next_obs
            hidden = new_hidden

        if len(seed_steps) < p:
            continue

        # Pick p equally-spaced branch points
        indices = np.linspace(0, len(seed_steps) - 1, p, dtype=int)

        for idx in indices:
            env_copy_base, branch_obs = seed_steps[idx]

            # Collect n_rollouts from this branch state; keep best n_per_set
            rollout_results = []
            for _ in range(n_rollouts):
                env_branch = copy.deepcopy(env_copy_base)
                # We need a proper gym env wrapper around the unwrapped env
                # Use a minimal wrapper approach
                try:
                    traj_env = _wrap_unwrapped(env_branch, env)
                    total_r, success, positions, buf = vine_rollout(traj_env, model, vocab, device)
                    sig = trajectory_room_signature(positions)
                    rollout_results.append((total_r, success, sig, buf))
                except Exception as e:
                    continue

            if len(rollout_results) < n_per_set:
                continue

            # Select n_per_set trajectories: maximize diversity
            selected = _select_diverse(rollout_results, n_per_set)
            trajs = [r[3] for r in selected]
            rewards = [r[0] for r in selected]
            sigs = [r[2] for r in selected]

            sets.append({
                "state_obs": branch_obs,
                "trajectories": trajs,
                "rewards": rewards,
                "signatures": sigs,
            })

    return sets


class _wrap_unwrapped:
    """Minimal env-like wrapper to make vine_rollout work on unwrapped env."""
    def __init__(self, unwrapped_env, original_env):
        self.unwrapped = unwrapped_env
        self._orig = original_env
        self.step_count = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.unwrapped.step(action)
        self.step_count += 1
        if self.step_count >= MAX_EPISODE_STEPS:
            truncated = True
        return obs, reward, terminated, truncated, info

    def gen_obs(self):
        return self.unwrapped.gen_obs()


def _select_diverse(rollout_results: list, n: int) -> list:
    """Greedy selection of n trajectories maximizing room-set coverage."""
    selected_indices = []
    covered_rooms = set()

    # Sort by reward descending as initial ranking
    sorted_indices = sorted(range(len(rollout_results)), key=lambda i: -rollout_results[i][0])

    for i in sorted_indices:
        sig = rollout_results[i][2]  # frozenset of room ids
        if len(selected_indices) == 0:
            selected_indices.append(i)
            covered_rooms.update(sig)
        else:
            new_rooms = sig - covered_rooms
            if new_rooms:  # adds diversity
                selected_indices.append(i)
                covered_rooms.update(sig)
        if len(selected_indices) >= n:
            break

    # Fill remaining with highest reward if not enough diverse ones
    for i in sorted_indices:
        if len(selected_indices) >= n:
            break
        if i not in selected_indices:
            selected_indices.append(i)

    return [rollout_results[i] for i in selected_indices[:n]]


# ─── Polychromic objective ─────────────────────────────────────────────────────

def polychromic_objective(rewards: list, signatures: list) -> float:
    """
    f_poly(s, τ_{1:n}) = mean(R(τ_i)) * d(s, τ_{1:n})
    where d is diversity = fraction of distinct trajectories.
    """
    mean_r = np.mean(rewards)
    d = diversity(signatures)
    return float(mean_r * d)


def polychromic_advantage(
    traj_set: dict,
    all_sets: list,
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    window: int = POLY_WINDOW,
):
    """
    Compute polychromic advantage for each timestep in the set's trajectories.

    A♯(s_t) = f_poly(s, g_i) - (1/M) Σ_j f_poly(s, g_j)

    Returns list of advantage arrays (one per trajectory).
    """
    # f_poly for current set
    f_curr = polychromic_objective(traj_set["rewards"], traj_set["signatures"])

    # f_poly for all M sets (including current)
    f_all = [polychromic_objective(s["rewards"], s["signatures"]) for s in all_sets]
    f_baseline = np.mean(f_all)

    advantage_scalar = f_curr - f_baseline

    # Apply to each step in each trajectory within the window W
    adv_per_traj = []
    for traj_buf in traj_set["trajectories"]:
        T = len(traj_buf)
        adv = np.zeros(T, dtype=np.float32)
        # Apply polychromic advantage to first W steps
        adv[:window] = advantage_scalar
        adv_per_traj.append(adv)

    return adv_per_traj, advantage_scalar


# ─── Poly-PPO ─────────────────────────────────────────────────────────────────

def train_poly_ppo(
    vocab: Vocabulary,
    pretrain_checkpoint: str,
    seed: int = 0,
    device_str: str = "cpu",
    total_steps: int = TOTAL_STEPS,
    kl_coef: float = KL_COEF,
    log_every: int = 2000,
):
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = PolicyNetwork(vocab_size=len(vocab)).to(device)
    ckpt = torch.load(pretrain_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"[Poly-PPO] Loaded pretrained model from {pretrain_checkpoint}")

    # Reference policy for KL penalty (frozen copy)
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    actor_opt = optim.Adam(
        [p for n, p in model.named_parameters() if "critic" not in n], lr=ACTOR_LR
    )
    critic_opt = optim.Adam(model.critic.parameters(), lr=CRITIC_LR)
    poly_updates = total_steps // 256
    actor_sched = optim.lr_scheduler.LinearLR(actor_opt, start_factor=1.0, end_factor=1/3, total_iters=poly_updates)
    critic_sched = optim.lr_scheduler.LinearLR(critic_opt, start_factor=1.0, end_factor=1/3, total_iters=poly_updates)

    env = make_env()
    steps_done = 0
    update_count = 0
    recent_returns = collections.deque(maxlen=50)
    recent_success = collections.deque(maxlen=50)
    log_data = []

    while steps_done < total_steps:
        # ── Phase A: Standard PPO batch (warm up / baseline updates) ──────────
        (imgs, dirs, tokens, actions, log_probs, values, rewards, dones,
         positions, n_steps, episodes) = collect_batch(env, model, vocab, device, batch_steps=256)

        steps_done += n_steps

        # Track returns per episode
        ep_reward = 0.0
        for t in range(n_steps):
            ep_reward += rewards[t]
            if dones[t]:
                recent_returns.append(ep_reward)
                recent_success.append(float(ep_reward > 0))
                ep_reward = 0.0

        advantages, returns = compute_gae(rewards, values, dones)
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ppo_update(model, actor_opt, critic_opt, episodes, advantages, returns, device)
        actor_sched.step()
        critic_sched.step()

        # ── Phase B: Vine sampling + polychromic update ────────────────────────
        traj_sets = collect_vine_batch(
            env, model, vocab, device,
            n_seed_trajs=N_SETS,
            p=P_VINE_STATES,
            n_rollouts=N_ROLLOUTS,
            n_per_set=N_TRAJ_PER_SET,
        )

        if len(traj_sets) >= 2:
            # Compute polychromic advantages for each set
            all_adv_scalars = []
            all_poly_data = []

            for i, tset in enumerate(traj_sets):
                adv_per_traj, scalar = polychromic_advantage(
                    tset, traj_sets, model, vocab, device, window=POLY_WINDOW
                )
                all_adv_scalars.append(scalar)
                all_poly_data.append((tset, adv_per_traj))

            # Update on polychromic objective
            for tset, adv_per_traj in all_poly_data:
                for traj_buf, traj_adv in zip(tset["trajectories"], adv_per_traj):
                    if len(traj_buf) == 0:
                        continue

                    p_imgs = torch.tensor(
                        np.stack([s["img"] for s in traj_buf]),
                        dtype=torch.uint8, device=device
                    )
                    p_dirs = torch.tensor(
                        [s["dir"] for s in traj_buf],
                        dtype=torch.long, device=device
                    )
                    p_tokens = torch.tensor(
                        np.stack([s["tokens"] for s in traj_buf]),
                        dtype=torch.long, device=device
                    )
                    p_actions = torch.tensor(
                        [s["action"] for s in traj_buf],
                        dtype=torch.long, device=device
                    )
                    p_old_lp = torch.tensor(
                        [s["log_prob"] for s in traj_buf],
                        dtype=torch.float32, device=device
                    )
                    p_adv = torch.tensor(traj_adv, dtype=torch.float32, device=device)

                    # Forward pass
                    hidden = model.init_hidden(1, device)
                    ref_hidden = ref_model.init_hidden(1, device)
                    T = len(traj_buf)

                    all_logits, all_vals, all_ref_logits = [], [], []
                    h, rh = hidden, ref_hidden
                    for t in range(T):
                        lg, val, h = model(p_imgs[t:t+1], p_dirs[t:t+1], p_tokens[t:t+1], h)
                        with torch.no_grad():
                            ref_lg, _, rh = ref_model(p_imgs[t:t+1], p_dirs[t:t+1], p_tokens[t:t+1], rh)
                        all_logits.append(lg)
                        all_vals.append(val)
                        all_ref_logits.append(ref_lg)

                    logits_all = torch.cat(all_logits, dim=0)
                    vals_all = torch.cat(all_vals, dim=0)
                    ref_logits_all = torch.cat(all_ref_logits, dim=0)

                    dist = torch.distributions.Categorical(logits=logits_all)
                    ref_dist = torch.distributions.Categorical(logits=ref_logits_all)

                    log_probs_new = dist.log_prob(p_actions)
                    kl = torch.distributions.kl_divergence(dist, ref_dist).mean()
                    entropy = dist.entropy().mean()

                    # Polychromic policy gradient with KL penalty + critic
                    policy_loss = -(log_probs_new * p_adv).mean()
                    kl_penalty = kl_coef * kl
                    actor_loss = policy_loss + kl_penalty - ENTROPY_COEF * entropy

                    traj_rewards = np.array([s["reward"] for s in traj_buf])
                    traj_dones = np.array([s["done"] for s in traj_buf])
                    traj_values = np.array([s["value"] for s in traj_buf])
                    _, traj_returns = compute_gae(traj_rewards, traj_values, traj_dones)
                    ret_t_poly = torch.tensor(traj_returns, dtype=torch.float32, device=device)
                    critic_loss = nn.functional.mse_loss(vals_all, ret_t_poly)

                    total_loss = actor_loss + VALUE_COEF * critic_loss
                    actor_opt.zero_grad()
                    critic_opt.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    actor_opt.step()
                    critic_opt.step()

                    steps_done += T

        update_count += 1

        if steps_done % log_every < 256 or update_count % 5 == 0:
            avg_ret = np.mean(recent_returns) if recent_returns else 0.0
            avg_suc = np.mean(recent_success) if recent_success else 0.0
            avg_poly = np.mean(all_adv_scalars) if 'all_adv_scalars' in dir() and all_adv_scalars else 0.0
            print(
                f"[Poly-PPO] steps={steps_done:7d} update={update_count:4d} "
                f"ret={avg_ret:.3f} success={avg_suc:.3f} poly_adv={avg_poly:.4f}"
            )
            log_data.append({
                "steps": steps_done, "update": update_count,
                "avg_return": avg_ret, "success_rate": avg_suc,
                "algorithm": "poly_ppo",
            })

    env.close()
    save_path = CHECKPOINT_DIR / f"poly_ppo_seed{seed}.pt"
    torch.save({"model": model.state_dict(), "vocab": vocab.state_dict(), "log": log_data}, save_path)
    print(f"[Poly-PPO] Saved to {save_path}")
    return model, log_data


if __name__ == "__main__":
    import argparse
    import pickle

    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["reinforce", "ppo", "poly_ppo"], required=True)
    parser.add_argument("--pretrain", default="checkpoints/pretrain_final.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--kl_coef", type=float, default=KL_COEF)
    args = parser.parse_args()

    # Load vocab from pretrain checkpoint
    ckpt = torch.load(args.pretrain, map_location="cpu", weights_only=False)
    vocab = Vocabulary.from_state_dict(ckpt["vocab"])

    if args.algo == "reinforce":
        train_reinforce(vocab, args.pretrain, seed=args.seed, device_str=args.device, total_steps=args.steps)
    elif args.algo == "ppo":
        train_ppo(vocab, args.pretrain, seed=args.seed, device_str=args.device, total_steps=args.steps)
    elif args.algo == "poly_ppo":
        train_poly_ppo(vocab, args.pretrain, seed=args.seed, device_str=args.device,
                       total_steps=args.steps, kl_coef=args.kl_coef)
