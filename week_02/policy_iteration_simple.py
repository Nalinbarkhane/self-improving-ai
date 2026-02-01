import numpy as np
from simple_inventory_mdp import SimpleInventoryMDP

class SimplePolicyIteration:
    """
    Policy Iteration algorithm for Simple Inventory MDP
    
    This finds the OPTIMAL ordering strategy!
    """
    
    def __init__(self, mdp):
        """
        Initialize with an MDP
        
        Args:
            mdp: The SimpleInventoryMDP object
        """
        self.mdp = mdp
        
        # Value function: V(state) = expected total reward starting from that state
        # We'll store this as a dictionary: {(inventory, demand_state): value}
        self.V = {}
        
        # Policy: What action to take in each state
        # Dictionary: {(inventory, demand_state): order_quantity}
        self.policy = {}
        
        # Initialize everything
        self._initialize()
        
    def _initialize(self):
        """
        Initialize value function and policy
        Start with a simple strategy: always order 20 units
        """
        print("\n" + "="*60)
        print("INITIALIZING POLICY ITERATION")
        print("="*60)
        
        state_count = 0
        
        # For every possible state
        for inventory in self.mdp.inventory_levels:
            for demand_state in self.mdp.demand_states:
                state = (inventory, demand_state)
                
                # Initialize value to 0
                self.V[state] = 0.0
                
                # Initialize with simple policy: always order 20
                self.policy[state] = 20
                
                state_count += 1
        
        print(f"\n✓ Created {state_count} states")
        print(f"✓ Initial policy: Always order 20 units")
        print("="*60 + "\n")
    
    def evaluate_policy(self, num_iterations=50):
        """
        STEP 1: Policy Evaluation
        
        Calculate how good the current policy is
        For each state, compute: "If I follow my policy from here, 
        what's my expected total reward?"
        """
        print("\n" + "─"*60)
        print("POLICY EVALUATION")
        print("─"*60)
        
        for iteration in range(num_iterations):
            max_change = 0
            
            # Update value for each state
            for state in self.V.keys():
                inventory, demand_state = state
                action = self.policy[state]  # What does our policy say to do?
                
                # Calculate expected value of this state-action pair
                expected_value = self._compute_expected_value(state, action)
                
                # How much did the value change?
                change = abs(expected_value - self.V[state])
                max_change = max(max_change, change)
                
                # Update value
                self.V[state] = expected_value
            
            # Print progress every 10 iterations
            if (iteration + 1) % 10 == 0:
                print(f"  Iteration {iteration + 1}: max change = {max_change:.2f}")
            
            # If values barely changed, we've converged!
            if max_change < 1.0:
                print(f"\n✓ Converged in {iteration + 1} iterations!")
                break
        
        # Show average value
        avg_value = np.mean(list(self.V.values()))
        print(f"✓ Average state value: ${avg_value:.2f}")
        print("─"*60)
    
    def _compute_expected_value(self, state, action, num_samples=20):
        """
        Compute expected value of taking an action in a state
        
        We sample random demands and average the results
        """
        inventory, demand_state = state
        
        total_value = 0
        
        # Sample multiple possible futures
        for _ in range(num_samples):
            # Sample demand
            demand = self.mdp.sample_demand(demand_state)
            
            # Compute immediate reward
            reward, _ = self.mdp.compute_reward(inventory, action, demand)
            
            # Compute next state
            next_inventory = self.mdp.get_next_inventory(inventory, action, demand)
            
            # Next demand state (for simplicity, assume it stays the same 70% of time)
            rand = np.random.random()
            if rand < 0.7:
                next_demand_state = demand_state
            elif rand < 0.85:
                # Move to adjacent state
                idx = self.mdp.demand_states.index(demand_state)
                if idx > 0:
                    next_demand_state = self.mdp.demand_states[idx - 1]
                else:
                    next_demand_state = demand_state
            else:
                # Move to other adjacent state
                idx = self.mdp.demand_states.index(demand_state)
                if idx < len(self.mdp.demand_states) - 1:
                    next_demand_state = self.mdp.demand_states[idx + 1]
                else:
                    next_demand_state = demand_state
            
            next_state = (next_inventory, next_demand_state)
            
            # Value = immediate reward + discounted future value
            value = reward + self.mdp.gamma * self.V[next_state]
            total_value += value
        
        # Return average
        return total_value / num_samples
    
    def improve_policy(self):
        """
        STEP 2: Policy Improvement
        
        For each state, check if there's a better action than what 
        our current policy says
        """
        print("\n" + "─"*60)
        print("POLICY IMPROVEMENT")
        print("─"*60)
        
        policy_changed = False
        changes = 0
        
        # For each state
        for state in self.policy.keys():
            inventory, demand_state = state
            old_action = self.policy[state]
            
            # Try all possible actions and find the best one
            best_action = old_action
            best_value = self._compute_expected_value(state, old_action)
            
            for action in self.mdp.order_quantities:
                # Feasibility check: don't order if inventory is already high
                if inventory + action > max(self.mdp.inventory_levels):
                    continue
                
                # Calculate value of this action
                value = self._compute_expected_value(state, action)
                
                if value > best_value:
                    best_value = value
                    best_action = action
            
            # Update policy if we found a better action
            if best_action != old_action:
                self.policy[state] = best_action
                policy_changed = True
                changes += 1
        
        print(f"✓ Changed {changes} states")
        print("─"*60)
        
        return policy_changed
    
    def run_policy_iteration(self, max_iterations=10):
        """
        Main Policy Iteration loop
        
        Repeat: Evaluate → Improve → Evaluate → Improve ...
        Until policy stops changing
        """
        print("\n" + "="*60)
        print("RUNNING POLICY ITERATION")
        print("="*60)
        
        for iteration in range(max_iterations):
            print(f"\n{'='*60}")
            print(f"ITERATION {iteration + 1}")
            print(f"{'='*60}")
            
            # Step 1: Evaluate current policy
            self.evaluate_policy()
            
            # Step 2: Improve policy
            policy_changed = self.improve_policy()
            
            # If policy didn't change, we're done!
            if not policy_changed:
                print("\n" + "="*60)
                print("🎉 OPTIMAL POLICY FOUND!")
                print("="*60)
                break
        
        return self.policy
    
    def print_policy(self):
        """
        Print the optimal policy in a readable format
        """
        print("\n" + "="*60)
        print("OPTIMAL ORDERING POLICY")
        print("="*60)
        
        for demand_state in self.mdp.demand_states:
            print(f"\n{demand_state} Demand:")
            print("  Inventory Level → Order Quantity")
            print("  " + "─"*35)
            
            for inventory in self.mdp.inventory_levels:
                state = (inventory, demand_state)
                action = self.policy[state]
                print(f"  {inventory:2d} units        → Order {action:2d} units")
        
        print("\n" + "="*60)
    
    def simulate_policy(self, num_periods=50):
        """
        Simulate using the optimal policy
        """
        print("\n" + "="*60)
        print(f"SIMULATING OPTIMAL POLICY ({num_periods} periods)")
        print("="*60)
        
        # Start with medium inventory and medium demand
        inventory = 20
        demand_state = 'Medium'
        total_reward = 0
        
        for period in range(num_periods):
            state = (inventory, demand_state)
            action = self.policy[state]
            
            # Sample demand
            demand = self.mdp.sample_demand(demand_state)
            
            # Get reward
            reward, _ = self.mdp.compute_reward(inventory, action, demand)
            total_reward += reward
            
            # Update inventory
            inventory = self.mdp.get_next_inventory(inventory, action, demand)
            
            # Update demand state (simple transition)
            rand = np.random.random()
            if rand < 0.7:
                demand_state = demand_state
            elif demand_state == 'Low' and rand < 0.85:
                demand_state = 'Medium'
            elif demand_state == 'High' and rand < 0.85:
                demand_state = 'Medium'
            elif demand_state == 'Medium' and rand < 0.85:
                demand_state = 'Low'
            else:
                if demand_state == 'Medium':
                    demand_state = 'High'
        
        avg_reward = total_reward / num_periods
        
        print(f"\nTotal reward: ${total_reward:.2f}")
        print(f"Average reward per period: ${avg_reward:.2f}")
        print("="*60 + "\n")
        
        return total_reward, avg_reward


# RUN THE ALGORITHM
if __name__ == "__main__":
    print("\n" + "="*70)
    print(" POLICY ITERATION FOR SIMPLE INVENTORY MDP ")
    print("="*70)
    
    # Create the MDP
    print("\nStep 1: Creating MDP...")
    mdp = SimpleInventoryMDP()
    
    # Create Policy Iteration solver
    print("\nStep 2: Creating Policy Iteration solver...")
    solver = SimplePolicyIteration(mdp)
    
    # Run Policy Iteration
    print("\nStep 3: Finding optimal policy...")
    optimal_policy = solver.run_policy_iteration()
    
    # Show the optimal policy
    solver.print_policy()
    
    # Simulate using optimal policy
    print("\nStep 4: Testing optimal policy...")
    total, avg = solver.simulate_policy(num_periods=50)
    
    print("\n" + "="*70)
    print("✅ POLICY ITERATION COMPLETE!")
    print("="*70)
    print(f"\nYou now have the OPTIMAL ordering strategy!")
    print(f"Average profit per period: ${avg:.2f}")
    print("\nThis strategy maximizes long-term profit!")
    print("="*70 + "\n")