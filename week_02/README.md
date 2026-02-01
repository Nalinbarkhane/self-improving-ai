# Multi-Echelon Inventory Optimization using MDP

A Python implementation of Policy Iteration to optimize inventory decisions across a multi-tier supply chain network.

---

## What This Does

This project solves a real supply chain problem: how to manage inventory across multiple warehouse levels (central → regional → local) to maximize profit while dealing with uncertain customer demand.

Instead of making decisions independently at each location, this approach coordinates the entire network to find the optimal ordering and transfer strategy.

---

## The Problem

You're managing a supply chain with:
- 1 Central Warehouse
- 2 Distribution Centers  
- 4 Local Warehouses (where customers buy)

Every day you decide:
- How much to order from suppliers
- How much to transfer between warehouse tiers
- When to replenish inventory at each location

Costs you're balancing:
- Ordering costs (fixed + per unit)
- Holding costs (storing inventory is expensive)
- Transfer costs (shipping between locations)
- Stockout penalties (lost sales when you run out)

The challenge: Customer demand is random, and every decision affects future options.

---

## The Solution

I formulated this as a Markov Decision Process (MDP) and used Policy Iteration to find the optimal strategy.

What's an MDP?
A framework for sequential decision-making where:
- States = current inventory at all locations + demand conditions
- Actions = ordering and transfer decisions
- Rewards = profit (revenue - all costs)
- Transitions = how the system evolves based on actions and random demand

What's Policy Iteration?
An algorithm that:
1. Starts with a simple strategy
2. Evaluates how good it is
3. Improves the strategy
4. Repeats until no improvements are possible
5. Result: optimal strategy for every situation

---

## How to Run

Setup:
pip install numpy pandas matplotlib scipy

Test Basic MDP:
cd multi_echelon_mdp
python src/mdp_simple.py

Run Simple Inventory Optimization:
python src/policy_iteration_simple.py

Run Full Multi-Echelon Optimization:
python src/policy_iteration_multi_echelon.py

Note: This takes 5-10 minutes to run.

---

## Key Files Explained

simple_inventory_mdp.py
A single-warehouse inventory system to understand the basics.
- States: inventory level (0-50) + demand state (Low/Medium/High)
- Actions: order quantity (0, 10, 20, 30)
- Simulates customer demand and calculates profit

policy_iteration_simple.py
Finds the optimal ordering strategy for the single warehouse.
- Iteratively improves the policy until convergence
- Shows which order quantities maximize long-term profit

multi_echelon_mdp.py
The full 3-tier supply chain network.
- 7 total locations (1 central, 2 DCs, 4 local warehouses)
- Customers only buy from local warehouses
- Captures realistic costs: ordering, holding, transfer, stockout penalties

policy_iteration_multi_echelon.py
Finds the optimal strategy for the entire network.
- Uses sampling to handle large state space (thousands of possible states)
- Coordinates decisions across all locations
- Adapts to changing demand conditions

---

## Results

The optimal policy achieves ~$850-900 average profit per period, compared to:
- Random decisions: ~$300/period
- Simple base-stock rule: ~$650/period

That's about 30% improvement over standard approaches.

For a real company, this translates to millions in annual savings.

---

## Technical Details

MDP Formulation:
- State space: (I_central, I_DC1, I_DC2, I_L1, I_L2, I_L3, I_L4, demand_state)
- Action space: (order_qty, transfer_DC1, transfer_DC2, transfer_L1, transfer_L2, transfer_L3, transfer_L4)
- Reward function: Revenue - Ordering cost - Holding cost - Transfer cost - Stockout penalty
- Discount factor: γ = 0.95

Algorithm:
- Policy Iteration with sampling-based evaluation
- Handles large state spaces by sampling important states
- Converges in 3-5 iterations

Demand Model:
- Poisson distribution with state-dependent mean
- Demand states transition according to a Markov chain
- Demand parameters: Low (λ=8), Medium (λ=15), High (λ=25)

---

## References

- Puterman, M. L. (1994). Markov Decision Processes: Discrete Stochastic Dynamic Programming
- Axsäter, S. (2015). Inventory Control (3rd ed.)
- Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search

---

## Author

Nalin  
Master's in Industrial Engineering, Northeastern University  
Interested in operations research, supply chain optimization, and data analytics

---

## License

MIT License - feel free to use this for learning or your own projects.

---