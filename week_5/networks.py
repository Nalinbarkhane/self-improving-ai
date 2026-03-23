"""
networks.py — Actor and Critic networks for continuous action spaces.

The Actor outputs the mean (μ) and log-std (log σ) of a diagonal Gaussian
distribution over actions:  π(a|s) = N(μ(s), diag(σ(s)²))

The Critic outputs a scalar state-value estimate V(s).
"""

import torch
import torch.nn as nn
import numpy as np


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """Orthogonal initialization (standard practice for policy gradient methods)."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Actor(nn.Module):
    """
    Gaussian policy network for continuous action spaces.
    
    Architecture: s → Linear(64) → Tanh → Linear(64) → Tanh → μ(s)
    log σ is a learnable parameter (state-independent), following the approach
    used in standard A2C/PPO implementations.
    
    This outputs a Normal distribution from which actions are sampled:
        a ~ N(μ(s), σ²I)
    """

    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),  # Small init for mean
        )
        # State-independent log standard deviation (learnable)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor):
        """
        Returns:
            mean: μ(s), shape (batch, act_dim)
            std:  σ = exp(log_std), shape (act_dim,) broadcast to batch
        """
        mean = self.network(obs)
        std = self.log_std.exp().expand_as(mean)
        return mean, std

    def get_distribution(self, obs: torch.Tensor):
        """Return a Normal distribution for sampling and log_prob computation."""
        mean, std = self.forward(obs)
        return torch.distributions.Normal(mean, std)

    def get_action_and_log_prob(self, obs: torch.Tensor):
        """
        Sample action and compute log π(a|s).
        
        For multi-dimensional actions, log_prob is summed across dimensions
        (independent Gaussian assumption → joint log-prob = sum of marginals).
        """
        dist = self.get_distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)  # Sum over action dims
        return action, log_prob

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """
        Compute log π(a|s) and entropy for given (obs, action) pairs.
        Used during the policy gradient update step.
        """
        dist = self.get_distribution(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class Critic(nn.Module):
    """
    State-value function V(s).
    
    Architecture: s → Linear(64) → Tanh → Linear(64) → Tanh → V(s)
    """

    def __init__(self, obs_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1)),  # Default init for value head
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns V(s), shape (batch, 1) squeezed to (batch,)."""
        return self.network(obs).squeeze(-1)