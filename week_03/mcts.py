"""
Monte Carlo Tree Search implementation for MC-DML.

Implements Algorithm 1 from the paper:
- Selection using PUCT with LLM prior (Equation 3)
- Expansion with LLM action probability estimation
- Simulation (rollout) with uniform random policy
- Backpropagation of discounted rewards
- Cross-trial memory via reflections on failed trajectories
"""

import math
import random
from llm_client import get_action_probabilities, generate_reflection


class MCTSNode:
    """
    A node in the MCTS search tree.
    
    Each node corresponds to a game state reached by taking a specific
    action from the parent node.
    """

    def __init__(self, state, observation, look, inventory, parent=None, action=None):
        """
        Args:
            state: Jericho game state (from env.get_state())
            observation: Text observation at this state
            look: Look description at this state
            inventory: Inventory text at this state
            parent: Parent MCTSNode
            action: Action taken from parent to reach this node
        """
        self.state = state
        self.observation = observation
        self.look = look
        self.inventory = inventory
        self.parent = parent
        self.action = action

        # Tree statistics
        self.visit_count = 0          # N(s)
        self.children = {}            # action_str -> MCTSNode
        self.action_visit_counts = {} # N(s, a)
        self.action_q_values = {}     # Q(s, a)

        # LLM prior probabilities: LLM(a|Mi, Mc, p)
        self.action_priors = {}       # action_str -> probability

        # Valid actions at this state
        self.valid_actions = []

        # Whether this is a terminal node
        self.is_terminal = False
        self.is_game_fail = False

    def is_expanded(self):
        """Check if this node has been expanded (valid actions computed)."""
        return len(self.valid_actions) > 0 or self.is_terminal

    def is_fully_expanded(self):
        """Check if all children have been visited at least once."""
        return all(
            self.action_visit_counts.get(a, 0) > 0
            for a in self.valid_actions
        )


class MCTS:
    """
    Monte Carlo Tree Search with Dynamic Memory-guided LLM (MC-DML).
    
    Implements the full MC-DML algorithm from Section 3.1-3.2 and Algorithm 1.
    """

    def __init__(self, env, cpuct=50, gamma=0.95, max_reflections=3):
        """
        Args:
            env: GameEnv instance
            cpuct: Exploration constant (paper: 50, 20 for deephome/library, 200 for detective)
            gamma: Discount factor (paper: 0.95)
            max_reflections: Max cross-trial memory size k (paper: 3)
        """
        self.env = env
        self.cpuct = cpuct
        self.gamma = gamma
        self.max_reflections = max_reflections

        # Cross-trial memory: list of reflection strings
        self.cross_trial_memory = []

    def search(self, root_state, root_obs, root_look, root_inv,
               valid_actions, num_simulations, planning_horizon,
               dmin=10, dmax=30, delta_d=20, verbose=False):
        """
        Run MC-DML search from the current game state (Algorithm 1: SEARCH).
        
        Uses dynamic pruning: starts at dmin depth, increases by delta_d
        if best Q-value is 0, up to dmax.
        
        Args:
            root_state: Current Jericho game state
            root_obs: Current observation
            root_look: Current look text
            root_inv: Current inventory text
            valid_actions: Valid actions at current state
            num_simulations: Number of simulations to run (paper: 50 * len(A))
            planning_horizon: Max depth for search
            dmin, dmax, delta_d: Dynamic pruning parameters
            verbose: Print search progress
        
        Returns:
            best_action: The action with highest Q-value
        """
        # Create root node
        root = MCTSNode(
            state=root_state,
            observation=root_obs,
            look=root_look,
            inventory=root_inv,
        )
        root.valid_actions = valid_actions

        # Get LLM prior for root node
        root.action_priors = get_action_probabilities(
            observation=root_obs,
            look=root_look,
            inventory=root_inv,
            valid_actions=valid_actions,
            cross_trial_memory=self.cross_trial_memory if self.cross_trial_memory else None,
        )

        # Initialize action stats
        for a in valid_actions:
            root.action_visit_counts[a] = 0
            root.action_q_values[a] = 0.0

        # Dynamic pruning (Section 4.1)
        current_depth = dmin

        while current_depth <= dmax:
            if verbose:
                print(f"    [MCTS] Searching with depth={current_depth}, "
                      f"sims={num_simulations}, reflections={len(self.cross_trial_memory)}")

            # Run simulations
            for sim in range(num_simulations):
                self._simulate(root, depth=0, horizon=current_depth)

            # Check if we found any reward
            best_q = max(root.action_q_values.values()) if root.action_q_values else 0

            if best_q > 0 or current_depth >= dmax:
                break

            # Increase depth if no reward found
            current_depth += delta_d
            if verbose:
                print(f"    [MCTS] Best Q=0, increasing depth to {current_depth}")

        # Select action with highest Q-value (Algorithm 1, line 7)
        best_action = max(root.action_q_values, key=root.action_q_values.get)

        if verbose:
            print(f"    [MCTS] Search complete. Best action: '{best_action}' "
                  f"Q={root.action_q_values[best_action]:.2f}")
            # Print top actions
            sorted_actions = sorted(root.action_q_values.items(),
                                     key=lambda x: x[1], reverse=True)[:5]
            for a, q in sorted_actions:
                n = root.action_visit_counts.get(a, 0)
                p = root.action_priors.get(a, 0)
                print(f"      '{a}': Q={q:.2f}, N={n}, prior={p:.3f}")

        return best_action

    def _simulate(self, node, depth, horizon):
        """
        Run one simulation from the given node (Algorithm 1: SIMULATE).
        
        Recursively selects actions, expands the tree, and backpropagates rewards.
        
        Returns:
            Discounted cumulative reward from this point forward
        """
        # Terminal: game failure (Algorithm 1, lines 10-13)
        if node.is_game_fail or node.is_terminal:
            if node.is_game_fail:
                trajectory_text = self._build_trajectory_text(node)
                if trajectory_text and len(self.cross_trial_memory) < self.max_reflections:
                    reflection = generate_reflection(trajectory_text)
                    self.cross_trial_memory.append(reflection)
            return 0

        # Terminal: reached planning horizon (Algorithm 1, lines 15-16)
        if depth >= horizon:
            return 0

        # No valid actions means terminal
        if not node.valid_actions:
            return 0

        # Select action using PUCT (Algorithm 1, lines 32-40)
        action, is_rollout = self._select_action(node)

        # Safety check: if no action could be selected
        if action is None:
            return 0

        # Execute action in environment
        self.env.set_state(node.state)
        obs, reward, done, info = self.env.step(action)
        look_text = self.env.env.step("look")[0]
        inv_text = self.env.env.step("inventory")[0]
        new_state = self.env.get_state()

        # Check if child exists
        if action in node.children:
            child = node.children[action]
        else:
            # Create new child node
            child = MCTSNode(
                state=new_state,
                observation=obs,
                look=look_text,
                inventory=inv_text,
                parent=node,
                action=action,
            )

            if done:
                child.is_terminal = True
                child.is_game_fail = True

            node.children[action] = child

        # Rollout or continue simulation (Algorithm 1, lines 21-25)
        if is_rollout:
            future_reward = self._rollout(new_state, obs, depth + 1, horizon, done)
        else:
            # Expand child if needed
            if not child.is_expanded() and not child.is_terminal:
                self._expand_node(child)
            # Check again if child is terminal after expansion
            if child.is_terminal or not child.valid_actions:
                future_reward = 0
            else:
                future_reward = self._simulate(child, depth + 1, horizon)

        # Calculate return (Algorithm 1, line 26)
        total_return = reward + self.gamma * future_reward

        # Backpropagate (Algorithm 1, lines 27-29)
        node.visit_count += 1
        node.action_visit_counts[action] = node.action_visit_counts.get(action, 0) + 1
        n_a = node.action_visit_counts[action]

        # Incremental mean update: Q(h,a) <- Q(h,a) + (R - Q(h,a)) / N(h,a)
        old_q = node.action_q_values.get(action, 0.0)
        node.action_q_values[action] = old_q + (total_return - old_q) / n_a

        return total_return

    def _select_action(self, node):
        """
        Select action using PUCT formula (Algorithm 1: SELECTACTION, Equation 3).
        
        a* = argmax_a [ Q(s,a) + Cpuct * LLM(a|Mi,Mc,p) * sqrt(N(s)) / (1 + N(s,a)) ]
        
        Returns:
            (action, is_rollout): The selected action and whether to do a rollout
        """
        best_score = -float('inf')
        best_action = None

        sqrt_total = math.sqrt(node.visit_count) if node.visit_count > 0 else 1.0

        for action in node.valid_actions:
            q_value = node.action_q_values.get(action, 0.0)
            n_action = node.action_visit_counts.get(action, 0)
            prior = node.action_priors.get(action, 1.0 / len(node.valid_actions))

            # PUCT formula (Equation 3)
            exploration = self.cpuct * prior * sqrt_total / (1 + n_action)
            score = q_value + exploration

            if score > best_score:
                best_score = score
                best_action = action

        # Rollout if action hasn't been visited (Algorithm 1, lines 35-39)
        is_rollout = node.action_visit_counts.get(best_action, 0) == 0

        return best_action, is_rollout

    def _expand_node(self, node):
        """Expand a node by getting valid actions and LLM priors."""
        self.env.set_state(node.state)
        valid_actions = self.env.get_valid_actions()

        if not valid_actions:
            node.is_terminal = True
            return

        node.valid_actions = valid_actions

        # Build in-trial memory: (prev_obs, prev_action, curr_obs)
        in_trial_mem = None
        if node.parent and node.action:
            in_trial_mem = (
                node.parent.observation[:200],
                node.action,
                node.observation[:200],
            )

        # Get LLM action probabilities with both memory types
        node.action_priors = get_action_probabilities(
            observation=node.observation,
            look=node.look,
            inventory=node.inventory,
            valid_actions=valid_actions,
            in_trial_memory=in_trial_mem,
            cross_trial_memory=self.cross_trial_memory if self.cross_trial_memory else None,
        )

        # Initialize action stats
        for a in valid_actions:
            node.action_visit_counts[a] = 0
            node.action_q_values[a] = 0.0

    def _rollout(self, state, obs, depth, horizon, done):
        """
        Random rollout from a state (Algorithm 1: ROLLOUT, lines 42-55).
        
        Uses uniform random policy to estimate future reward.
        """
        if done:
            # Game failed during rollout - generate reflection
            trajectory_text = f"Game ended with observation: {obs[:300]}"
            if len(self.cross_trial_memory) < self.max_reflections:
                reflection = generate_reflection(trajectory_text)
                self.cross_trial_memory.append(reflection)
            return 0

        if depth >= horizon:
            return 0

        self.env.set_state(state)
        valid_actions = self.env.get_valid_actions()

        if not valid_actions:
            return 0

        # Uniform random action (Algorithm 1, line 52)
        action = random.choice(valid_actions)

        obs, reward, done, info = self.env.step(action)
        new_state = self.env.get_state()

        # Recursive rollout (Algorithm 1, line 54)
        future = self._rollout(new_state, obs, depth + 1, horizon, done)

        return reward + self.gamma * future

    def _build_trajectory_text(self, node):
        """Build trajectory text from root to this node for reflection."""
        path = []
        current = node
        while current.parent is not None:
            path.append((current.parent.observation[:150], current.action))
            current = current.parent
        path.reverse()

        if not path:
            return None

        lines = []
        for obs, action in path:
            lines.append(f"Obs: {obs}")
            lines.append(f"Action: {action}")
        return "\n".join(lines)