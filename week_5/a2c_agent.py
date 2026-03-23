"""
a2c_agent.py — A2C (Advantage Actor-Critic) for continuous action spaces.

This module implements the synchronous A2C algorithm:

    Repeat:
        1. Collect n_steps of experience from num_envs parallel environments
        2. Compute advantage estimates (TD / MC / GAE)
        3. Update actor (policy gradient) and critic (value regression)

Key extension from discrete → continuous:
    - Actor outputs μ(s), σ(s) for a Gaussian distribution N(μ, σ²I)
    - Actions sampled via reparameterization: a = μ + σ * ε, ε ~ N(0,I)
    - log π(a|s) = Σ_i log N(a_i; μ_i, σ_i²)  (sum over action dims)
    - Entropy bonus = 0.5 * log(2πeσ²) summed over dims
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from typing import Optional

from networks import Actor, Critic
from advantage import compute_td_advantage, compute_mc_advantage, compute_gae_advantage


class A2CAgent:
    """
    A2C agent for continuous action spaces.
    
    Args:
        env_id:            Gymnasium environment ID (e.g., "HalfCheetah-v5")
        num_envs:          Number of parallel vectorized environments
        n_steps:           Number of steps to collect before each update
        gamma:             Discount factor
        gae_lambda:        GAE λ (only used if advantage_type='gae')
        actor_lr:          Learning rate for the policy network
        critic_lr:         Learning rate for the value network
        entropy_coef:      Entropy bonus coefficient (encourages exploration)
        max_grad_norm:     Gradient clipping threshold
        advantage_type:    One of 'td' (1-step), 'mc' (Monte Carlo), 'gae'
        device:            'cpu' or 'cuda'
        seed:              Random seed for reproducibility
    """

    def __init__(
        self,
        env_id: str,
        num_envs: int = 8,
        n_steps: int = 5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        advantage_type: str = "gae",
        device: str = "cpu",
        seed: int = 42,
    ):
        self.env_id = env_id
        self.num_envs = num_envs
        self.n_steps = n_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.advantage_type = advantage_type
        self.device = torch.device(device)
        self.seed = seed

        # ── Create vectorized environments ──
        self.envs = gym.make_vec(env_id, num_envs=num_envs, wrappers=[gym.wrappers.RecordEpisodeStatistics])

        # Get observation and action dimensions
        obs_dim = self.envs.single_observation_space.shape[0]
        act_dim = self.envs.single_action_space.shape[0]

        # ── Initialize networks ──
        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.critic = Critic(obs_dim).to(self.device)

        # ── Separate optimizers (allows different LRs for actor and critic) ──
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        # ── Logging ──
        self.episode_returns = []  # Track completed episode returns

    def collect_rollout(self, obs: np.ndarray):
        """
        Collect n_steps of experience from all parallel environments.
        
        This is the data collection phase of A2C. At each step:
            1. Actor outputs μ(s), σ(s) → sample a ~ N(μ, σ²)
            2. Step all environments with a
            3. Store (s, a, r, done, log_prob, value)
        
        Returns:
            obs:       next observation to continue from
            rollout:   dict with all collected tensors
        """
        # Storage buffers
        mb_obs = []
        mb_actions = []
        mb_rewards = []
        mb_dones = []
        mb_log_probs = []
        mb_values = []

        for step in range(self.n_steps):
            obs_tensor = torch.FloatTensor(obs).to(self.device)

            with torch.no_grad():
                # Get action from policy
                action, log_prob = self.actor.get_action_and_log_prob(obs_tensor)
                # Get value estimate
                value = self.critic(obs_tensor)

            # Clip actions to environment bounds
            action_np = action.cpu().numpy()
            action_np = np.clip(
                action_np,
                self.envs.single_action_space.low,
                self.envs.single_action_space.high,
            )

            # Step all environments
            next_obs, rewards, terminated, truncated, infos = self.envs.step(action_np)
            dones = np.logical_or(terminated, truncated)

            # Track episode returns from auto-reset info (gymnasium 1.x)
            if "episode" in infos:
                for i, finished in enumerate(infos.get("_episode", [])):
                    if finished:
                        self.episode_returns.append(infos["episode"]["r"][i])

            # Store transition
            mb_obs.append(obs_tensor)
            mb_actions.append(action)
            mb_rewards.append(torch.FloatTensor(rewards).to(self.device))
            mb_dones.append(torch.FloatTensor(dones.astype(float)).to(self.device))
            mb_log_probs.append(log_prob)
            mb_values.append(value)

            obs = next_obs

        # Compute V(s_{T+1}) for bootstrapping (needed by TD and GAE)
        with torch.no_grad():
            last_values = self.critic(torch.FloatTensor(obs).to(self.device))

        # Stack into (n_steps, num_envs) tensors
        rollout = {
            "obs": torch.stack(mb_obs),              # (T, num_envs, obs_dim)
            "actions": torch.stack(mb_actions),       # (T, num_envs, act_dim)
            "rewards": torch.stack(mb_rewards),       # (T, num_envs)
            "dones": torch.stack(mb_dones),           # (T, num_envs)
            "log_probs": torch.stack(mb_log_probs),   # (T, num_envs)
            "values": torch.stack(mb_values),         # (T, num_envs)
            "last_values": last_values,               # (num_envs,)
        }

        return obs, rollout

    def compute_advantages(self, rollout: dict):
        """
        Compute advantages using the selected estimator.
        
        This is where the three methods diverge — same rollout data,
        different advantage computation.
        """
        rewards = rollout["rewards"]
        values = rollout["values"]
        dones = rollout["dones"]

        if self.advantage_type == "td":
            # Build next_values: shift values by 1, last step uses bootstrap
            next_values = torch.zeros_like(values)
            next_values[:-1] = values[1:]
            next_values[-1] = rollout["last_values"]
            advantages, returns = compute_td_advantage(
                rewards, values, next_values, dones, self.gamma
            )

        elif self.advantage_type == "mc":
            advantages, returns = compute_mc_advantage(
                rewards, values, dones, self.gamma
            )

        elif self.advantage_type == "gae":
            next_values = torch.zeros_like(values)
            next_values[:-1] = values[1:]
            next_values[-1] = rollout["last_values"]
            advantages, returns = compute_gae_advantage(
                rewards, values, next_values, dones, self.gamma, self.gae_lambda
            )
        else:
            raise ValueError(f"Unknown advantage type: {self.advantage_type}")

        return advantages, returns

    def update(self, rollout: dict):
        """
        Perform one A2C update step.
        
        Actor loss (policy gradient with entropy bonus):
            L_actor = -E[ log π(a|s) * A(s,a) ] - c_ent * H[π(·|s)]
        
        Critic loss (value function regression):
            L_critic = E[ (V(s) - V_target)² ]
        
        The negative sign on actor loss converts gradient ascent → descent
        (since PyTorch optimizers minimize).
        """
        # ── Compute advantages ──
        advantages, returns = self.compute_advantages(rollout)

        # Normalize advantages (reduces variance, standard practice)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Flatten from (T, num_envs, ...) to (T*num_envs, ...)
        flat_obs = rollout["obs"].reshape(-1, rollout["obs"].shape[-1])
        flat_actions = rollout["actions"].reshape(-1, rollout["actions"].shape[-1])
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)

        # ── Recompute log_probs and entropy (with gradient tracking) ──
        log_probs, entropy = self.actor.evaluate_actions(flat_obs, flat_actions)
        values = self.critic(flat_obs)

        # ── Actor loss ──
        # L = -E[log π(a|s) * A(s,a)] - entropy_coef * E[H]
        policy_loss = -(log_probs * flat_advantages.detach()).mean()
        entropy_loss = -entropy.mean()  # Negative because we want to maximize entropy
        actor_loss = policy_loss + self.entropy_coef * entropy_loss

        # ── Critic loss ──
        # L = 0.5 * E[(V(s) - G_t)²]
        critic_loss = 0.5 * nn.functional.mse_loss(values, flat_returns.detach())

        # ── Update actor ──
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # ── Update critic ──
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": -entropy_loss.item(),
        }

    def train(self, total_timesteps: int, log_interval: int = 10):
        """
        Main training loop.
        
        Args:
            total_timesteps: Total environment steps across all parallel envs
            log_interval:    Print progress every N updates
        
        Returns:
            training_log: list of (timestep, mean_return) tuples
        """
        obs, _ = self.envs.reset(seed=self.seed)
        num_updates = total_timesteps // (self.n_steps * self.num_envs)
        training_log = []

        for update in range(1, num_updates + 1):
            # Collect rollout
            obs, rollout = self.collect_rollout(obs)

            # Update networks
            losses = self.update(rollout)

            # Log progress
            timestep = update * self.n_steps * self.num_envs

            if len(self.episode_returns) > 0:
                # Average over recently completed episodes
                recent_returns = self.episode_returns[-100:]
                mean_return = np.mean(recent_returns)
                training_log.append((timestep, mean_return))

                if update % log_interval == 0:
                    print(
                        f"Update {update}/{num_updates} | "
                        f"Timestep {timestep} | "
                        f"Mean Return (last 100): {mean_return:.1f} | "
                        f"Actor Loss: {losses['actor_loss']:.4f} | "
                        f"Critic Loss: {losses['critic_loss']:.4f} | "
                        f"Entropy: {losses['entropy']:.4f}"
                    )

        return training_log

    def close(self):
        """Clean up environments."""
        self.envs.close()