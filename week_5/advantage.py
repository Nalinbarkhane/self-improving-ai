"""
advantage.py — Three advantage estimation methods for A2C.

All three methods estimate the advantage function A(s,a) which measures
how much better action a is compared to the average action under π:
    A(s,a) = Q(s,a) - V(s)

The three estimators differ in their bias-variance tradeoff:

1. **1-Step TD** (high bias, low variance):
    A_t = r_t + γ V(s_{t+1}) - V(s_t)
    
    Uses a single reward + bootstrap. Very low variance because it only
    depends on one stochastic reward, but biased because V(s) is approximate.

2. **Monte Carlo** (zero bias, high variance):
    A_t = G_t - V(s_t)  where G_t = Σ_{k=0}^{T-t} γ^k r_{t+k}
    
    Uses the full discounted return. Unbiased but high variance because
    it sums many stochastic rewards.

3. **GAE (Generalized Advantage Estimation)** (tunable bias-variance via λ):
    A_t^GAE(γ,λ) = Σ_{k=0}^{T-t} (γλ)^k δ_{t+k}
    where δ_t = r_t + γ V(s_{t+1}) - V(s_t)   (TD residual)
    
    λ=0 → 1-step TD,  λ=1 → Monte Carlo.
    Typical λ ∈ [0.9, 0.99] gives a good balance.

All functions operate on batched tensors from parallel environments.
"""

import torch
import numpy as np


def compute_td_advantage(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1-Step Temporal Difference advantage estimation.
    
    A_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
    
    The target for the value function is:
        V_target_t = r_t + γ * V(s_{t+1}) * (1 - done_t)
    
    Args:
        rewards:     (T, num_envs) rewards collected at each timestep
        values:      (T, num_envs) V(s_t) estimates
        next_values: (T, num_envs) V(s_{t+1}) estimates
        dones:       (T, num_envs) episode termination flags
        gamma:       discount factor
    
    Returns:
        advantages:  (T, num_envs)
        returns:     (T, num_envs) value targets for critic loss
    """
    # δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)
    td_target = rewards + gamma * next_values * (1.0 - dones)
    advantages = td_target - values
    returns = td_target
    return advantages, returns


def compute_mc_advantage(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Monte Carlo advantage estimation.
    
    G_t = r_t + γ * r_{t+1} + γ² * r_{t+2} + ... + γ^(T-t) * r_T
    A_t = G_t - V(s_t)
    
    Computed via backward recursion:
        G_T = 0  (or V(s_{T+1}) for bootstrapping on truncation)
        G_t = r_t + γ * G_{t+1} * (1 - done_t)
    
    Args:
        rewards: (T, num_envs)
        values:  (T, num_envs)
        dones:   (T, num_envs)
        gamma:   discount factor
    
    Returns:
        advantages: (T, num_envs)
        returns:    (T, num_envs) = G_t (the MC return targets)
    """
    T, num_envs = rewards.shape
    returns = torch.zeros_like(rewards)

    # Backward pass to compute discounted returns
    # G_T = 0 at the terminal boundary
    G = torch.zeros(num_envs, device=rewards.device)
    for t in reversed(range(T)):
        G = rewards[t] + gamma * G * (1.0 - dones[t])
        returns[t] = G

    advantages = returns - values
    return advantages, returns


def compute_gae_advantage(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generalized Advantage Estimation (GAE).
    
    δ_t = r_t + γ * V(s_{t+1}) * (1 - done) - V(s_t)     (TD residual)
    A_t^GAE = Σ_{k=0}^{T-t} (γλ)^k * δ_{t+k}
    
    Computed via backward recursion:
        A_T^GAE = δ_T
        A_t^GAE = δ_t + (γλ) * A_{t+1}^GAE * (1 - done_t)
    
    Special cases:
        λ = 0  →  A_t = δ_t = r_t + γV(s_{t+1}) - V(s_t)     (= 1-step TD)
        λ = 1  →  A_t = G_t - V(s_t)                           (≈ Monte Carlo)
    
    Args:
        rewards:     (T, num_envs)
        values:      (T, num_envs)
        next_values: (T, num_envs)
        dones:       (T, num_envs)
        gamma:       discount factor
        gae_lambda:  GAE λ parameter (bias-variance tradeoff)
    
    Returns:
        advantages: (T, num_envs)
        returns:    (T, num_envs) = A_t^GAE + V(s_t)
    """
    T, num_envs = rewards.shape
    advantages = torch.zeros_like(rewards)

    # Compute TD residuals: δ_t = r_t + γ * V(s_{t+1}) * (1-done) - V(s_t)
    deltas = rewards + gamma * next_values * (1.0 - dones) - values

    # Backward recursion for GAE
    gae = torch.zeros(num_envs, device=rewards.device)
    for t in reversed(range(T)):
        gae = deltas[t] + gamma * gae_lambda * gae * (1.0 - dones[t])
        advantages[t] = gae

    # Value targets: returns = advantages + baselines
    returns = advantages + values
    return advantages, returns