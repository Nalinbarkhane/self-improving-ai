import numpy as np

class SimpleInventoryMDP:
    """
    A simple single-warehouse inventory MDP
    
    This helps you understand:
    - States (how much inventory you have)
    - Actions (how much to order)
    - Rewards (profit/loss)
    - Transitions (what happens next)
    """
    
    def __init__(self):
        """Initialize the MDP with all parameters"""
        
        print("\n" + "="*60)
        print("CREATING SIMPLE INVENTORY MDP")
        print("="*60)
        
        # STATES: Possible inventory levels
        self.inventory_levels = [0, 10, 20, 30, 40, 50]
        print(f"\n✓ States (inventory levels): {self.inventory_levels}")
        
        # ACTIONS: How much to order
        self.order_quantities = [0, 10, 20, 30]
        print(f"✓ Actions (order quantities): {self.order_quantities}")
        
        # DEMAND STATES: Customer demand patterns
        self.demand_states = ['Low', 'Medium', 'High']
        print(f"✓ Demand states: {self.demand_states}")
        
        # COSTS AND REVENUES
        self.revenue_per_unit = 100    # Sell for $100
        self.cost_per_unit = 30        # Buy for $30
        self.holding_cost = 3          # Storage costs $3/unit/day
        self.stockout_penalty = 50     # Lose $50 per lost sale
        
        print(f"\n✓ Revenue per unit: ${self.revenue_per_unit}")
        print(f"✓ Ordering cost per unit: ${self.cost_per_unit}")
        print(f"✓ Holding cost per unit: ${self.holding_cost}")
        print(f"✓ Stockout penalty: ${self.stockout_penalty}")
        
        # DISCOUNT FACTOR
        self.gamma = 0.95
        print(f"\n✓ Discount factor (gamma): {self.gamma}")
        
        print("\n" + "="*60)
        print("✓ MDP CREATED SUCCESSFULLY!")
        print("="*60 + "\n")
    
    def sample_demand(self, demand_state):
        """
        Generate random customer demand
        
        Low demand: average 5 customers
        Medium demand: average 15 customers  
        High demand: average 25 customers
        """
        if demand_state == 'Low':
            return np.random.poisson(5)
        elif demand_state == 'Medium':
            return np.random.poisson(15)
        else:  # High
            return np.random.poisson(25)
    
    def compute_reward(self, inventory, order, demand):
        """
        Calculate profit for this period
        
        Reward = Revenue - Ordering Cost - Holding Cost - Stockout Penalty
        """
        # How many units can we sell?
        sales = min(demand, inventory)
        
        # Calculate each component
        revenue = self.revenue_per_unit * sales
        ordering_cost = self.cost_per_unit * order
        holding_cost = self.holding_cost * inventory
        
        # Penalty for customers we couldn't serve
        unmet_demand = max(0, demand - inventory)
        stockout_penalty = self.stockout_penalty * unmet_demand
        
        # Total reward
        total = revenue - ordering_cost - holding_cost - stockout_penalty
        
        return total, {
            'revenue': revenue,
            'ordering_cost': ordering_cost,
            'holding_cost': holding_cost,
            'stockout_penalty': stockout_penalty,
            'sales': sales,
            'unmet_demand': unmet_demand
        }
    
    def get_next_inventory(self, current_inventory, order, demand):
        """
        Calculate inventory for next period
        
        Next inventory = Current + Order - Sales
        """
        sales = min(demand, current_inventory)
        next_inv = current_inventory + order - sales
        
        # Can't exceed maximum
        next_inv = min(next_inv, max(self.inventory_levels))
        
        # Round to nearest discrete level
        next_inv = min(self.inventory_levels, key=lambda x: abs(x - next_inv))
        
        return next_inv
    
    def simulate_one_period(self, inventory, order, demand_state):
        """
        Simulate what happens in one time period
        """
        print("\n" + "="*60)
        print("SIMULATING ONE PERIOD")
        print("="*60)
        
        print(f"\n📦 Starting inventory: {inventory} units")
        print(f"📥 Order placed: {order} units")
        print(f"📊 Demand state: {demand_state}")
        
        # Generate random demand
        demand = self.sample_demand(demand_state)
        print(f"👥 Customer demand: {demand} customers")
        
        # Calculate reward
        reward, details = self.compute_reward(inventory, order, demand)
        
        print(f"\n💰 Financial Breakdown:")
        print(f"   Revenue: ${details['revenue']:>8.2f} (sold {details['sales']} units)")
        print(f"   Ordering: ${-details['ordering_cost']:>7.2f}")
        print(f"   Holding: ${-details['holding_cost']:>8.2f}")
        print(f"   Stockout: ${-details['stockout_penalty']:>7.2f} ({details['unmet_demand']} lost sales)")
        print(f"   {'─'*40}")
        print(f"   TOTAL REWARD: ${reward:>6.2f}")
        
        # Calculate next inventory
        next_inv = self.get_next_inventory(inventory, order, demand)
        print(f"\n📦 Next period inventory: {next_inv} units")
        
        return reward, next_inv
    
    def run_example(self):
        """Run a complete example"""
        print("\n" + "="*70)
        print(" EXAMPLE: HOW THE INVENTORY MDP WORKS ")
        print("="*70)
        
        # Period 1: Medium demand, good inventory
        print("\n" + "─"*70)
        print("PERIOD 1: Medium Demand")
        print("─"*70)
        reward1, next_inv1 = self.simulate_one_period(
            inventory=20,
            order=20,
            demand_state='Medium'
        )
        
        # Period 2: High demand, using inventory from period 1
        print("\n" + "─"*70)
        print("PERIOD 2: High Demand")
        print("─"*70)
        reward2, next_inv2 = self.simulate_one_period(
            inventory=next_inv1,
            order=30,
            demand_state='High'
        )
        
        # Period 3: Low demand
        print("\n" + "─"*70)
        print("PERIOD 3: Low Demand")
        print("─"*70)
        reward3, next_inv3 = self.simulate_one_period(
            inventory=next_inv2,
            order=0,
            demand_state='Low'
        )
        
        # Summary
        total_reward = reward1 + reward2 + reward3
        print("\n" + "="*70)
        print(" SUMMARY ")
        print("="*70)
        print(f"Period 1 reward: ${reward1:>8.2f}")
        print(f"Period 2 reward: ${reward2:>8.2f}")
        print(f"Period 3 reward: ${reward3:>8.2f}")
        print("─"*70)
        print(f"Total 3-period reward: ${total_reward:>8.2f}")
        print("="*70 + "\n")


# RUN THE EXAMPLE
if __name__ == "__main__":
    # Create the MDP
    mdp = SimpleInventoryMDP()
    
    # Run the example
    mdp.run_example()
    
    print("\n✅ Example complete!")
    print("\nKey Takeaways:")
    print("1. States = How much inventory you have")
    print("2. Actions = How much to order")
    print("3. Rewards = Your profit (revenue - costs)")
    print("4. Transitions = Inventory changes based on orders and random demand")
    print("\nNext: We'll use Policy Iteration to find the BEST ordering strategy!")