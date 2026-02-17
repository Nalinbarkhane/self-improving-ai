"""
Game environment wrapper around Jericho.
Provides a clean interface for the agents to interact with text-based games.
"""

import jericho


class GameEnv:
    """Wrapper around Jericho FrotzEnv for text-based games."""

    def __init__(self, rom_path, seed=None):
        self.rom_path = rom_path
        self.seed = seed
        self.env = jericho.FrotzEnv(rom_path, seed=seed)
        self.steps = 0
        self.total_reward = 0
        self.done = False

    def reset(self):
        """Reset the game and return initial observation."""
        obs, info = self.env.reset()
        self.steps = 0
        self.total_reward = 0
        self.done = False
        return obs

    def get_observation(self):
        """Get the full observation: look + inventory."""
        look = self.env.step("look")[0]
        inv = self.env.step("inventory")[0]
        return look, inv

    def get_valid_actions(self):
        """Get list of valid actions at current state."""
        return self.env.get_valid_actions()

    def step(self, action):
        """
        Take an action in the game.
        
        Returns:
            obs: text observation after taking the action
            reward: reward received
            done: whether the game is over
            info: additional info dict
        """
        obs, reward, done, info = self.env.step(action)
        self.steps += 1
        self.total_reward += reward
        self.done = done
        return obs, reward, done, info

    def get_score(self):
        """Get current game score."""
        return self.env.get_score()

    def get_max_score(self):
        """Get maximum possible score for this game."""
        return self.env.get_max_score()

    def get_state(self):
        """Save current game state (for MCTS later)."""
        return self.env.get_state()

    def set_state(self, state):
        """Restore a saved game state."""
        self.env.set_state(state)

    def close(self):
        """Clean up."""
        self.env.close()