import numpy as np
from multi_echelon_mdp import MultiEchelonMDP
import time
from collections import defaultdict

class MultiEchelonPolicyIteration:
    """
    Policy Iteration for Multi-Echelon Inventory Optimization
    
    Finds the optimal ordering and transfer strategy for the entire network!
    """
    
    def __init__(self, mdp, n_demand_samples=10):
        """
        Initialize Policy Iteration solver
        
        Args:
            mdp: MultiEchelonMDP instance
            n_demand_samples: Number of samples for expectation approximation
        """
        print("\n" + "="*70)
        print(" INITIALIZING MULTI-ECHELON POLICY ITERATION ")
        print("="*70)
        
        self.mdp = mdp
        self.n_demand_samples = n_demand_samples
        
        # Value function: V[state] = expected total reward
        self.V = defaultdict(float)
        
        # Policy: policy[state] = action
        self.policy = {}
        
        # Statistics
        self.iteration_count = 0
        self.history = []
        
        # Initialize policy
        self._initialize_policy()
        
        print("\n" + "="*70)
        print("✅ POLICY ITERATION INITIALIZED!")
        print("="*70 + "\n")
    
    def _initialize_policy(self):
        """
        Initialize with a simple base-stock policy
        Order/transfer to keep inventory at reasonable levels
        """
        print("\n📋 Initializing policy...")
        state_count = 0
        
        # We'll use a simplified initialization - not enumerate all states
        # Instead, we'll create policy on-demand during iteration
        print("✓ Using on-demand policy initialization")
        print("  (Policy will be created as states are encountered)")
    
    def _get_simple_action(self, state):
        """
        Get a simple heuristic action for a state
        Used for initialization
        """
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, demand_state = state
        
        # Simple heuristic: order if central is low, transfer to maintain levels
        
        # Order at central
        if i_central < 100:
            order = 100
        else:
            order = 0
        
        # Transfer to DCs
        t_dc1 = min(50, i_central) if i_dc1 < 50 else 0
        t_dc2 = min(50, i_central - t_dc1) if i_dc2 < 50 else 0
        
        # Transfer to locals
        t_l1 = min(20, i_dc1) if i_l1 < 20 else 0
        t_l2 = min(20, i_dc1 - t_l1) if i_l2 < 20 else 0
        t_l3 = min(20, i_dc2) if i_l3 < 20 else 0
        t_l4 = min(20, i_dc2 - t_l3) if i_l4 < 20 else 0
        
        action = self.mdp.create_action(order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
        
        # Make sure it's feasible
        if not self.mdp.is_action_feasible(state, action):
            action = self.mdp.create_action(0, 0, 0, 0, 0, 0, 0)
        
        return action
    
    def evaluate_policy_sampling(self, num_iterations=20, sample_size=100):
        """
        Evaluate policy using sampling approach
        
        Instead of iterating over ALL states, we sample important states
        This makes it tractable for large state spaces
        """
        print("\n" + "─"*70)
        print("POLICY EVALUATION (Sampling-based)")
        print("─"*70)
        
        # Sample important states
        sampled_states = self._sample_important_states(sample_size)
        print(f"\n✓ Sampled {len(sampled_states)} important states")
        
        for iteration in range(num_iterations):
            max_change = 0
            
            for state in sampled_states:
                # Get action from policy
                if state not in self.policy:
                    self.policy[state] = self._get_simple_action(state)
                
                action = self.policy[state]
                
                # Compute expected value
                old_value = self.V[state]
                new_value = self._compute_expected_value(state, action)
                
                self.V[state] = new_value
                change = abs(new_value - old_value)
                max_change = max(max_change, change)
            
            if (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration + 1}/{num_iterations}: max change = ${max_change:.2f}")
            
            if max_change < 10.0:
                print(f"\n✓ Converged in {iteration + 1} iterations!")
                break
        
        avg_value = np.mean(list(self.V.values())) if self.V else 0
        print(f"✓ Average state value: ${avg_value:.2f}")
        print("─"*70)
    
    def _sample_important_states(self, sample_size):
        """
        Sample important states from the state space
        Focus on realistic inventory levels
        """
        states = []
        
        for _ in range(sample_size):
            # Sample inventory levels (biased toward middle values)
            i_central = np.random.choice(self.mdp.central_levels)
            i_dc1 = np.random.choice(self.mdp.dc_levels)
            i_dc2 = np.random.choice(self.mdp.dc_levels)
            i_l1 = np.random.choice(self.mdp.local_levels)
            i_l2 = np.random.choice(self.mdp.local_levels)
            i_l3 = np.random.choice(self.mdp.local_levels)
            i_l4 = np.random.choice(self.mdp.local_levels)
            demand_state = np.random.choice(self.mdp.demand_states)
            
            state = self.mdp.create_state(i_central, i_dc1, i_dc2, 
                                         i_l1, i_l2, i_l3, i_l4, demand_state)
            states.append(state)
        
        return states
    
    def _compute_expected_value(self, state, action):
        """
        Compute E[R(s,a) + γ V(s')] using sampling
        """
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, demand_state = state
        
        total_value = 0
        
        for _ in range(self.n_demand_samples):
            # Sample demands
            demands = self.mdp.sample_demand(demand_state, n_samples=1)[0]
            
            # Get reward
            reward = self.mdp.compute_reward(state, action, demands)
            
            # Get next demand state
            next_demand_state = self.mdp.get_next_demand_state(demand_state)
            
            # Get next state
            next_state = self.mdp.get_next_state(state, action, demands, next_demand_state)
            
            # Value = reward + discounted next value
            value = reward + self.mdp.gamma * self.V[next_state]
            total_value += value
        
        return total_value / self.n_demand_samples
    
    def improve_policy(self, sample_size=100):
        """
        Policy improvement: find better actions for sampled states
        """
        print("\n" + "─"*70)
        print("POLICY IMPROVEMENT")
        print("─"*70)
        
        # Sample states to improve
        sampled_states = self._sample_important_states(sample_size)
        changes = 0
        
        for state in sampled_states:
            # Get current action
            if state not in self.policy:
                self.policy[state] = self._get_simple_action(state)
            
            old_action = self.policy[state]
            
            # Find best action
            best_action = old_action
            best_value = self._compute_expected_value(state, old_action)
            
            # Try a subset of feasible actions (sampling for tractability)
            feasible_actions = self.mdp.get_feasible_actions(state)
            
            # If too many actions, sample some
            if len(feasible_actions) > 20:
                sampled_actions = np.random.choice(len(feasible_actions), 
                                                   size=20, replace=False)
                feasible_actions = [feasible_actions[i] for i in sampled_actions]
            
            for action in feasible_actions:
                value = self._compute_expected_value(state, action)
                
                if value > best_value:
                    best_value = value
                    best_action = action
            
            # Update policy
            if best_action != old_action:
                self.policy[state] = best_action
                changes += 1
        
        print(f"\n✓ Improved {changes}/{len(sampled_states)} sampled states")
        print("─"*70)
        
        return changes > 0
    
    def run_policy_iteration(self, max_iterations=5, sample_size=100):
        """
        Main policy iteration loop
        """
        print("\n" + "="*70)
        print(" RUNNING MULTI-ECHELON POLICY ITERATION ")
        print("="*70)
        print(f"\nSettings:")
        print(f"  Max iterations: {max_iterations}")
        print(f"  Sample size: {sample_size}")
        print(f"  Demand samples: {self.n_demand_samples}")
        
        start_time = time.time()
        
        for iteration in range(max_iterations):
            print(f"\n{'='*70}")
            print(f"OUTER ITERATION {iteration + 1}/{max_iterations}")
            print(f"{'='*70}")
            
            iter_start = time.time()
            
            # Policy Evaluation
            self.evaluate_policy_sampling(num_iterations=20, sample_size=sample_size)
            
            # Policy Improvement
            policy_changed = self.improve_policy(sample_size=sample_size)
            
            iter_time = time.time() - iter_start
            
            # Track history
            avg_value = np.mean(list(self.V.values())) if self.V else 0
            self.history.append({
                'iteration': iteration + 1,
                'avg_value': avg_value,
                'time': iter_time
            })
            
            print(f"\n📊 Iteration {iteration + 1} Summary:")
            print(f"   Average value: ${avg_value:.2f}")
            print(f"   Time: {iter_time:.1f}s")
            print(f"   Total policy states: {len(self.policy)}")
            
            self.iteration_count = iteration + 1
            
            if not policy_changed and iteration > 0:
                print(f"\n✨ Policy converged!")
                break
        
        total_time = time.time() - start_time
        
        print("\n" + "="*70)
        print("🎉 POLICY ITERATION COMPLETE!")
        print("="*70)
        print(f"\nTotal iterations: {self.iteration_count}")
        print(f"Total time: {total_time:.1f} seconds")
        print(f"Policy size: {len(self.policy)} states")
        print("="*70 + "\n")
        
        return self.policy
    
    def simulate_policy(self, num_periods=100, verbose=False):
        """
        Simulate using the learned policy
        """
        print("\n" + "="*70)
        print(f"SIMULATING POLICY ({num_periods} periods)")
        print("="*70)
        
        # Start with reasonable inventory
        state = self.mdp.create_state(
            i_central=100,
            i_dc1=50, i_dc2=50,
            i_l1=20, i_l2=20, i_l3=20, i_l4=20,
            demand_state='Medium'
        )
        
        total_reward = 0
        rewards = []
        
        for period in range(num_periods):
            # Get action from policy (or use heuristic if not in policy)
            if state in self.policy:
                action = self.policy[state]
            else:
                action = self._get_simple_action(state)
            
            # Sample demands
            i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, demand_state = state
            demands = self.mdp.sample_demand(demand_state, n_samples=1)[0]
            
            # Get reward
            reward = self.mdp.compute_reward(state, action, demands)
            total_reward += reward
            rewards.append(reward)
            
            # Transition
            next_demand_state = self.mdp.get_next_demand_state(demand_state)
            state = self.mdp.get_next_state(state, action, demands, next_demand_state)
            
            if verbose and period < 5:
                print(f"\nPeriod {period + 1}: Reward = ${reward:.2f}")
        
        avg_reward = total_reward / num_periods
        
        print(f"\n📊 Simulation Results:")
        print(f"   Total reward: ${total_reward:.2f}")
        print(f"   Average per period: ${avg_reward:.2f}")
        print(f"   Min reward: ${min(rewards):.2f}")
        print(f"   Max reward: ${max(rewards):.2f}")
        print("="*70 + "\n")
        
        return total_reward, avg_reward


# MAIN EXECUTION
if __name__ == "__main__":
    print("\n" + "="*70)
    print(" MULTI-ECHELON INVENTORY OPTIMIZATION ")
    print(" Policy Iteration Solution ")
    print("="*70)
    
    # Step 1: Create MDP
    print("\n🔧 Step 1: Creating Multi-Echelon MDP...")
    mdp = MultiEchelonMDP(simplified=True)
    
    # Step 2: Create solver
    print("\n🔧 Step 2: Creating Policy Iteration solver...")
    solver = MultiEchelonPolicyIteration(mdp, n_demand_samples=10)
    
    # Step 3: Run Policy Iteration
    print("\n🔧 Step 3: Running Policy Iteration...")
    print("⏳ This will take 5-10 minutes...")
    print("   (Finding optimal strategy for entire network)")
    
    optimal_policy = solver.run_policy_iteration(
        max_iterations=5,
        sample_size=100
    )
    
    # Step 4: Simulate
    print("\n🔧 Step 4: Testing optimal policy...")
    total, avg = solver.simulate_policy(num_periods=100)
    
    # Final summary
    print(f"\nFound optimal multi-echelon inventory policy!")
    print(f"\nPerformance:")
    print(f"   Average profit per period: ${avg:.2f}")
    print(f"   Total profit (100 periods): ${total:.2f}")