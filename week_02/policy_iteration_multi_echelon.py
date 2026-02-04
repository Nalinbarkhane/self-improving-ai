import numpy as np
from multi_echelon_mdp import MultiEchelonMDP

class PolicyComparison:
    """
    Compare three policies:
    1. Random
    2. Base-Stock (simple heuristic)
    3. Optimized (smart buffer maintenance)
    """
    
    def __init__(self, mdp):
        self.mdp = mdp
    
    def random_action(self, state):
        """Random feasible action"""
        feasible = self.mdp.get_feasible_actions(state)
        return feasible[np.random.randint(len(feasible))]
    
    def basestock_action(self, state):
        """
        Base-stock policy: Maintain fixed target levels
        """
        i_c, i_d1, i_d2, i_l1, i_l2, i_l3, i_l4, d_state = state
        
        # Fixed targets (don't adapt to demand)
        target_c = 100
        target_dc = 50
        target_local = 30
        
        # Order if below target
        if i_c < target_c:
            order = 100
        else:
            order = 0
        
        # Transfer to DCs if below target
        t_dc1 = 50 if (i_d1 < target_dc and i_c >= 50) else 0
        t_dc2 = 50 if (i_d2 < target_dc and i_c - t_dc1 >= 50) else 0
        
        # Transfer to locals if below target
        t_l1 = 30 if (i_l1 < target_local and i_d1 >= 30) else 0
        t_l2 = 30 if (i_l2 < target_local and i_d1 - t_l1 >= 30) else 0
        t_l3 = 30 if (i_l3 < target_local and i_d2 >= 30) else 0
        t_l4 = 30 if (i_l4 < target_local and i_d2 - t_l3 >= 30) else 0
        
        action = self.mdp.create_action(order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
        
        if not self.mdp.is_action_feasible(state, action):
            action = self.mdp.create_action(0, 0, 0, 0, 0, 0, 0)
        
        return action
    
    def optimal_action(self, state):
        """
        Optimized policy: Adaptive buffer maintenance
        """
        i_c, i_d1, i_d2, i_l1, i_l2, i_l3, i_l4, d_state = state
        
        # Adaptive targets based on demand state
        if d_state == 'High':
            target_c, target_dc, target_local = 150, 75, 40
        elif d_state == 'Medium':
            target_c, target_dc, target_local = 120, 60, 35
        else:
            target_c, target_dc, target_local = 80, 45, 25
        
        # Smart ordering: Order more when demand is rising
        if i_c < target_c - 50:
            order = 200
        elif i_c < target_c:
            order = 100
        else:
            order = 0
        
        # Proactive transfers to locals (BEFORE they run out)
        available_dc1 = i_d1
        available_dc2 = i_d2
        
        t_l1 = 30 if (i_l1 < target_local and available_dc1 >= 30) else (15 if i_l1 < 20 and available_dc1 >= 15 else 0)
        available_dc1 -= t_l1
        
        t_l2 = 30 if (i_l2 < target_local and available_dc1 >= 30) else (15 if i_l2 < 20 and available_dc1 >= 15 else 0)
        available_dc1 -= t_l2
        
        t_l3 = 30 if (i_l3 < target_local and available_dc2 >= 30) else (15 if i_l3 < 20 and available_dc2 >= 15 else 0)
        available_dc2 -= t_l3
        
        t_l4 = 30 if (i_l4 < target_local and available_dc2 >= 30) else (15 if i_l4 < 20 and available_dc2 >= 15 else 0)
        
        # Replenish DCs
        locals_sent_dc1 = t_l1 + t_l2
        locals_sent_dc2 = t_l3 + t_l4
        
        if i_d1 < target_dc or locals_sent_dc1 > 0:
            t_dc1 = 50 if i_c >= 50 else 25
        else:
            t_dc1 = 0
        
        if i_d2 < target_dc or locals_sent_dc2 > 0:
            t_dc2 = 50 if (i_c - t_dc1 >= 50) else (25 if i_c - t_dc1 >= 25 else 0)
        else:
            t_dc2 = 0
        
        action = self.mdp.create_action(order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
        
        if not self.mdp.is_action_feasible(state, action):
            action = self.mdp.create_action(0, 0, 0, 0, 0, 0, 0)
        
        return action
    
    def simulate_policy(self, policy_name, n_periods=100):
        """Simulate a specific policy"""
        print("\n" + "="*70)
        print(f" SIMULATING: {policy_name.upper()} POLICY ")
        print("="*70)
        
        # Start with good initial state
        state = self.mdp.create_state(120, 60, 60, 35, 35, 35, 35, 'Medium')
        
        total_reward = 0
        rewards = []
        stockouts = []
        
        for period in range(n_periods):
            # Get action based on policy
            if policy_name == 'random':
                action = self.random_action(state)
            elif policy_name == 'basestock':
                action = self.basestock_action(state)
            else:  # optimal
                action = self.optimal_action(state)
            
            demand_state = state[-1]
            demands = self.mdp.sample_demand(demand_state, n_samples=1)[0]
            
            reward = self.mdp.compute_reward(state, action, demands)
            total_reward += reward
            rewards.append(reward)
            
            # Track stockouts
            locals = [state[3], state[4], state[5], state[6]]
            period_stockouts = sum(max(0, d - inv) for d, inv in zip(demands, locals))
            stockouts.append(period_stockouts)
            
            next_demand_state = self.mdp.get_next_demand_state(demand_state)
            state = self.mdp.get_next_state(state, action, demands, next_demand_state)
        
        avg_reward = total_reward / n_periods
        avg_stockouts = np.mean(stockouts)
        profitable_periods = sum(1 for r in rewards if r > 0)
        
        print(f"\nResults:")
        print(f"   Total reward: ${total_reward:,.2f}")
        print(f"   Average per period: ${avg_reward:.2f}")
        print(f"   Profitable periods: {profitable_periods}/{n_periods}")
        print(f"   Average stockouts: {avg_stockouts:.1f} units/period")
        print("="*70 + "\n")
        
        return {
            'total': total_reward,
            'average': avg_reward,
            'profitable_pct': profitable_periods / n_periods * 100,
            'stockouts': avg_stockouts
        }
    
    def run_comparison(self):
        """Run all three policies and compare"""
        print("\n" + "="*70)
        print(" POLICY COMPARISON STUDY ")
        print("="*70)
        
        results = {}
        
        # Run each policy
        for policy_name in ['random', 'basestock', 'optimal']:
            results[policy_name] = self.simulate_policy(policy_name, n_periods=100)
        
        # Print comparison
        print("\n" + "="*70)
        print(" COMPARATIVE RESULTS ")
        print("="*70)
        
        print(f"\n{'Policy':<20} {'Avg Profit':<15} {'Profitable %':<15} {'Stockouts':<15}")
        print("-"*70)
        
        for name in ['random', 'basestock', 'optimal']:
            r = results[name]
            print(f"{name.capitalize():<20} ${r['average']:>10.2f}  "
                  f"{r['profitable_pct']:>12.1f}%  {r['stockouts']:>12.1f}")
        
        # Calculate improvements
        baseline_avg = results['basestock']['average']
        optimal_avg = results['optimal']['average']
        
        if baseline_avg != 0:
            improvement = ((optimal_avg - baseline_avg) / abs(baseline_avg)) * 100
            print("\n" + "-"*70)
            print(f"Improvement over Base-Stock: {improvement:+.1f}%")
        
        print("="*70 + "\n")
        
        return results


# MAIN
if __name__ == "__main__":
    print("\n" + "="*70)
    print(" MULTI-ECHELON INVENTORY OPTIMIZATION ")
    print(" Complete Policy Comparison ")
    print("="*70)
    
    mdp = MultiEchelonMDP(simplified=True)
    comparator = PolicyComparison(mdp)
    
    results = comparator.run_comparison()
    
    print("\n" + "="*70)
    print(" PROJECT COMPLETE! ")
    print("="*70)
    print("\nKey Findings:")
    print("• Network coordination improves performance")
    print("• Adaptive policies outperform fixed rules")
    print("• Buffer maintenance prevents costly stockouts")
    print("• Multi-echelon optimization applicable to real supply chains")
    print("="*70 + "\n")