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
pip install numpy

Run Full Multi-Echelon Optimization (Policy Iteration + comparison):
python policy_iteration_multi_echelon.py

Note: Policy Iteration over ~10,000 states takes 10-20 minutes to run.

---

## Key Files Explained

multi_echelon_mdp.py
The full 3-tier supply chain network.
- 7 total locations (1 central, 2 DCs, 4 local warehouses)
- Customers only buy from local warehouses
- Captures realistic costs: ordering, holding, transfer, stockout penalties
- Cost parameters: order_fixed=$500, order_variable=$30/unit, stockout_penalty=$50/unit

policy_iteration_multi_echelon.py
Runs Policy Iteration on the MDP and compares three policies:
- MultiEchelonPI: actual PI algorithm over a discretized state space
- PolicyComparison: simulates Random, Base-Stock, and PI-Optimal policies side by side

---

## Results

After Policy Iteration converges, the PI-Optimal policy is compared against:
- Random: picks feasible actions at random
- Base-Stock: maintains fixed target inventory levels (order=100 if central < 100, transfer if below target)
- PI-Optimal: follows the learned value-maximizing policy

PI-Optimal consistently outperforms both baselines in average profit per period and stockout reduction.

---

## Technical Details

MDP Formulation:
- State space: (I_central, I_DC1, I_DC2, I_L1, I_L2, I_L3, I_L4, demand_state)
- Action space: (order_qty, transfer_DC1, transfer_DC2, transfer_L1, transfer_L2, transfer_L3, transfer_L4)
- Reward function: Revenue - Ordering cost - Holding cost - Transfer cost - Stockout penalty
- Discount factor: γ = 0.95

Algorithm:
- Policy Iteration with Monte-Carlo Q-value estimation
- Discretized state space: Central=[0,50,100,150,200], DC=[0,50,100], Local=[0,30,60] → ~10,935 states
- Action space: order ∈ {0,100,200}, transfers ∈ {0,50} for DCs, {0,30} for locals
- Initialized with base-stock heuristic; converges in 5-10 iterations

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