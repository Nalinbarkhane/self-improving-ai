import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

@dataclass
class InventoryConfig:
    """Configuration for the Supply Chain Network."""
    # Network dimensions
    n_local: int = 4
    
    # Inventory discretizations
    central_levels: List[int] = field(default_factory=lambda: [0, 100, 200])
    dc_levels: List[int] = field(default_factory=lambda: [0, 50, 100])
    local_levels: List[int] = field(default_factory=lambda: [0, 20, 40])
    
    # Action space
    order_qtys: List[int] = field(default_factory=lambda: [0, 100, 200])
    dc_transfers: List[int] = field(default_factory=lambda: [0, 50])
    local_transfers: List[int] = field(default_factory=lambda: [0, 20])
    
    # Costs
    price: float = 100.0
    cost_order_fixed: float = 500.0
    cost_order_var: float = 30.0
    holding_costs: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0]) # Central, DC, Local
    trans_costs: List[float] = field(default_factory=lambda: [5.0, 8.0]) # Central->DC, DC->Local
    stockout_penalty: float = 50.0

class MultiEchelonEnv:
    def __init__(self, config: InventoryConfig = None):
        self.cfg = config if config else InventoryConfig()
        
        # Demand profile (Poisson lambdas)
        self.demand_states = ['Low', 'Medium', 'High']
        self.demand_lambdas = {'Low': 8, 'Medium': 15, 'High': 25}
        
        # Transition matrix for demand market states
        self.trans_mat = {
            'Low': [0.7, 0.25, 0.05],
            'Medium': [0.2, 0.6, 0.2],
            'High': [0.05, 0.25, 0.7]
        }
        
        self.state = None

    def reset(self):
        """Initializes the environment to a default starting state."""
        # State: (inv_central, inv_dc1, inv_dc2, inv_l1...inv_l4, demand_state_idx)
        # Starting with roughly 50% capacity
        self.state = (
            self.cfg.central_levels[1],
            self.cfg.dc_levels[1], self.cfg.dc_levels[1],
            self.cfg.local_levels[1], self.cfg.local_levels[1], 
            self.cfg.local_levels[1], self.cfg.local_levels[1],
            1 # Start in 'Medium' demand
        )
        return self.state

    def _snap_to_grid(self, value, levels):
        """Helper to find nearest discrete inventory level."""
        return min(levels, key=lambda x: abs(x - value))

    def step(self, action):
        """
        Executes one time step.
        Action vector: (order_qty, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
        """
        # Unpack state
        *inventory, d_idx = self.state
        i_c, i_d1, i_d2 = inventory[0], inventory[1], inventory[2]
        i_locals = np.array(inventory[3:])
        
        # Unpack action
        order, t_d1, t_d2, *t_locals = action
        t_locals = np.array(t_locals)

        # 1. Feasibility Checks (clip transfers to available stock)
        # If upstream can't fulfill, we cap the transfer. 
        # (Real-world logic: you can't ship what you don't have)
        if t_d1 + t_d2 > i_c:
            ratio = i_c / (t_d1 + t_d2) if (t_d1 + t_d2) > 0 else 0
            t_d1, t_d2 = int(t_d1 * ratio), int(t_d2 * ratio)
            
        if t_locals[0] + t_locals[1] > i_d1:
            ratio = i_d1 / (t_locals[0] + t_locals[1])
            t_locals[0], t_locals[1] = int(t_locals[0] * ratio), int(t_locals[1] * ratio)
            
        if t_locals[2] + t_locals[3] > i_d2:
            ratio = i_d2 / (t_locals[2] + t_locals[3])
            t_locals[2], t_locals[3] = int(t_locals[2] * ratio), int(t_locals[3] * ratio)

        # 2. Sample Demand
        current_demand_level = self.demand_states[d_idx]
        lam = self.demand_lambdas[current_demand_level]
        demands = np.random.poisson(lam, self.cfg.n_local)

        # 3. Calculate Costs & Revenue
        # Sales are limited by on-hand inventory
        sales = np.minimum(demands, i_locals)
        unmet = np.maximum(0, demands - i_locals)
        
        revenue = np.sum(sales) * self.cfg.price
        stockout_cost = np.sum(unmet) * self.cfg.stockout_penalty
        
        # Holding costs
        h_cost = (i_c * self.cfg.holding_costs[0] + 
                  (i_d1 + i_d2) * self.cfg.holding_costs[1] + 
                  np.sum(i_locals) * self.cfg.holding_costs[2])
        
        # Ordering & Transfer costs
        o_cost = self.cfg.cost_order_fixed + (order * self.cfg.cost_order_var) if order > 0 else 0
        t_cost = ((t_d1 + t_d2) * self.cfg.trans_costs[0] + 
                  np.sum(t_locals) * self.cfg.trans_costs[1])

        reward = revenue - (o_cost + h_cost + t_cost + stockout_cost)

        # 4. State Transition
        # Central update
        next_c = self._snap_to_grid(i_c + order - (t_d1 + t_d2), self.cfg.central_levels)
        
        # DC updates
        next_d1 = self._snap_to_grid(i_d1 + t_d1 - (t_locals[0] + t_locals[1]), self.cfg.dc_levels)
        next_d2 = self._snap_to_grid(i_d2 + t_d2 - (t_locals[2] + t_locals[3]), self.cfg.dc_levels)
        
        # Local updates
        next_locals = []
        for inv, xfer, dem in zip(i_locals, t_locals, demands):
            val = max(0, inv + xfer - dem)
            next_locals.append(self._snap_to_grid(val, self.cfg.local_levels))

        # Demand state transition
        next_d_idx = np.random.choice([0, 1, 2], p=self.trans_mat[current_demand_level])
        
        self.state = (next_c, next_d1, next_d2, *next_locals, next_d_idx)
        
        info = {
            "demands": demands,
            "sales": sales,
            "stockouts": unmet,
            "costs": {"holding": h_cost, "order": o_cost, "stockout": stockout_cost}
        }
        
        return self.state, reward, False, info

if __name__ == "__main__":
    # Quick sanity check
    env = MultiEchelonEnv()
    obs = env.reset()
    
    print(f"Initial State: {obs}")
    
    # Aggressive action: Order max, push max downstream
    action = (200, 50, 50, 20, 20, 20, 20)
    
    print("\n--- Running 3 Steps ---")
    for i in range(3):
        obs, reward, done, info = env.step(action)
        print(f"Step {i+1}:")
        print(f"  Demands: {info['demands']}")
        print(f"  State:   {obs}")
        print(f"  Reward:  {reward:.2f}")