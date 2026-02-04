import numpy as np

class MultiEchelonMDP:
    def __init__(self, simplified=True):
        print("\nCreating Multi-Echelon MDP...")
        
        self.gamma = 0.95
        self.n_central = 1
        self.n_dc = 2
        self.n_local = 4
        
        if simplified:
            self.central_levels = [0, 50, 100, 150, 200]
            self.dc_levels = [0, 25, 50, 75, 100]
            self.local_levels = [0, 15, 30, 45, 60]
        else:
            self.central_levels = [0, 50, 100, 150, 200]
            self.dc_levels = [0, 25, 50, 75, 100]
            self.local_levels = [0, 10, 20, 30, 40, 50]
        
        self.demand_states = ['Low', 'Medium', 'High']
        
        self.costs = {
            'revenue_per_unit': 100,
            'order_fixed': 100,           # Much lower fixed cost
            'order_variable': 15,          # Lower variable cost
            'holding_central': 0.3,        # Very low holding
            'holding_dc': 0.5,             # Very low holding
            'holding_local': 1,            # Low holding
            'transfer_central_to_dc': 2,   # Cheap transfers
            'transfer_dc_to_local': 3,     # Cheap transfers
            'stockout_penalty': 50
        }
        
        self.demand_params = {'Low': 8, 'Medium': 15, 'High': 25}
        
        self.demand_transition_probs = {
            'Low': {'Low': 0.7, 'Medium': 0.25, 'High': 0.05},
            'Medium': {'Low': 0.2, 'Medium': 0.6, 'High': 0.2},
            'High': {'Low': 0.05, 'Medium': 0.25, 'High': 0.7}
        }
        
        if simplified:
            self.order_quantities = [0, 100, 200]
            self.transfer_dc_quantities = [0, 25, 50]
            self.transfer_local_quantities = [0, 15, 30, 45]
        else:
            self.order_quantities = [0, 50, 100, 150, 200]
            self.transfer_dc_quantities = [0, 20, 40, 60, 80]
            self.transfer_local_quantities = [0, 10, 20, 30]
        
        print("MDP Created Successfully!\n")
    
    def create_state(self, i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, demand_state):
        return (i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, demand_state)
    
    def create_action(self, order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4):
        return (order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
    
    def is_action_feasible(self, state, action):
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, _ = state
        order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4 = action
        
        if t_dc1 + t_dc2 > i_central:
            return False
        if t_l1 + t_l2 > i_dc1:
            return False
        if t_l3 + t_l4 > i_dc2:
            return False
        return True
    
    def get_feasible_actions(self, state):
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, _ = state
        feasible = []
        
        for order in self.order_quantities:
            for t_dc1 in self.transfer_dc_quantities:
                for t_dc2 in self.transfer_dc_quantities:
                    if t_dc1 + t_dc2 > i_central:
                        continue
                    for t_l1 in self.transfer_local_quantities:
                        for t_l2 in self.transfer_local_quantities:
                            if t_l1 + t_l2 > i_dc1:
                                continue
                            for t_l3 in self.transfer_local_quantities:
                                for t_l4 in self.transfer_local_quantities:
                                    if t_l3 + t_l4 > i_dc2:
                                        continue
                                    action = self.create_action(order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
                                    feasible.append(action)
        
        if not feasible:
            feasible = [self.create_action(0, 0, 0, 0, 0, 0, 0)]
        return feasible
    
    def sample_demand(self, demand_state, n_samples=1):
        lambda_param = self.demand_params[demand_state]
        demands = np.random.poisson(lambda_param, size=(n_samples, self.n_local))
        return demands
    
    def get_next_demand_state(self, current_demand_state):
        probs = self.demand_transition_probs[current_demand_state]
        next_states = list(probs.keys())
        probabilities = list(probs.values())
        return np.random.choice(next_states, p=probabilities)
    
    def compute_reward(self, state, action, demands):
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, _ = state
        order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4 = action
        
        local_inventories = [i_l1, i_l2, i_l3, i_l4]
        
        revenue = 0
        stockout_cost = 0
        
        for i in range(self.n_local):
            demand = demands[i]
            inventory = local_inventories[i]
            sales = min(demand, inventory)
            revenue += self.costs['revenue_per_unit'] * sales
            unmet_demand = max(0, demand - inventory)
            stockout_cost += self.costs['stockout_penalty'] * unmet_demand
        
        ordering_cost = 0
        if order > 0:
            ordering_cost = self.costs['order_fixed'] + self.costs['order_variable'] * order
        
        holding_cost = (self.costs['holding_central'] * i_central +
                       self.costs['holding_dc'] * (i_dc1 + i_dc2) +
                       self.costs['holding_local'] * sum(local_inventories))
        
        transfer_cost = (self.costs['transfer_central_to_dc'] * (t_dc1 + t_dc2) +
                        self.costs['transfer_dc_to_local'] * (t_l1 + t_l2 + t_l3 + t_l4))
        
        total_reward = revenue - ordering_cost - holding_cost - transfer_cost - stockout_cost
        return total_reward
    
    def get_next_state(self, state, action, demands, next_demand_state):
        """
        FIXED VERSION: Correct state transition logic
        """
        i_central, i_dc1, i_dc2, i_l1, i_l2, i_l3, i_l4, _ = state
        order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4 = action
        
        # Update central warehouse
        # RECEIVES: order, SENDS: transfers to DCs
        next_i_central = i_central + order - (t_dc1 + t_dc2)
        next_i_central = max(0, next_i_central)  # Can't be negative
        
        # Update DCs
        # DC1 RECEIVES: transfer from central, SENDS: transfers to locals
        next_i_dc1 = i_dc1 + t_dc1 - (t_l1 + t_l2)
        next_i_dc1 = max(0, next_i_dc1)
        
        # DC2 RECEIVES: transfer from central, SENDS: transfers to locals  
        next_i_dc2 = i_dc2 + t_dc2 - (t_l3 + t_l4)
        next_i_dc2 = max(0, next_i_dc2)
        
        # Update local warehouses
        # RECEIVES: transfer from DC, LOSES: customer demand
        local_transfers = [t_l1, t_l2, t_l3, t_l4]
        local_inventories = [i_l1, i_l2, i_l3, i_l4]
        next_local_inventories = []
        
        for i in range(self.n_local):
            next_inv = local_inventories[i] + local_transfers[i] - demands[i]
            next_inv = max(0, next_inv)  # Can't be negative (lost sales)
            next_local_inventories.append(next_inv)
        
        # NOW discretize to nearest levels
        # FIXED: Round to nearest, not just pick closest
        next_i_central = min(self.central_levels, key=lambda x: abs(x - next_i_central))
        next_i_dc1 = min(self.dc_levels, key=lambda x: abs(x - next_i_dc1))
        next_i_dc2 = min(self.dc_levels, key=lambda x: abs(x - next_i_dc2))
        
        # CRITICAL FIX: Proper discretization for local warehouses
        discretized_locals = []
        for inv in next_local_inventories:
            # Find closest level
            closest = min(self.local_levels, key=lambda x: abs(x - inv))
            discretized_locals.append(closest)
        
        next_state = self.create_state(
            next_i_central, next_i_dc1, next_i_dc2,
            discretized_locals[0], discretized_locals[1],
            discretized_locals[2], discretized_locals[3],
            next_demand_state
        )
        
        return next_state


if __name__ == "__main__":
    print("\nTesting MDP with FIXED get_next_state...")
    mdp = MultiEchelonMDP(simplified=True)
    
    state = mdp.create_state(100, 50, 50, 20, 20, 20, 20, 'Medium')
    action = mdp.create_action(0, 0, 0, 0, 0, 0, 0)
    demands = [15, 15, 15, 15]
    
    print(f"State: {state}")
    print(f"Action: DO NOTHING")
    print(f"Demands: {demands}")
    
    reward = mdp.compute_reward(state, action, demands)
    print(f"Reward: ${reward:.2f}")
    
    next_state = mdp.get_next_state(state, action, demands, 'Medium')
    print(f"Next state: {next_state}")
    
    # The local inventories should be 5, 5, 5, 5 (20 - 15 each)
    # After discretization to [0, 20, 40], they should become 0
    expected = "Locals should discretize to 0 (nearest to 5)"
    print(f"\n{expected}")
    
    print("\nMDP Test Complete!")
 