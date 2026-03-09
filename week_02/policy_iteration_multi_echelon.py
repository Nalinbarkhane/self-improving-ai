import numpy as np
import time
from multi_echelon_mdp import MultiEchelonMDP


class MultiEchelonPI:
    """
    Policy Iteration for the Multi-Echelon Inventory MDP.

    Uses a coarser discretization for tractability:
      Central  : [0, 50, 100, 150, 200]
      DC       : [0, 50, 100]
      Local    : [0, 30, 60]
      Demand   : [Low, Medium, High]
      => 5 x 3 x 3 x 3^4 x 3 = 10,935 states

    Action space for PI:
      Order : {0, 100, 200}
      t_DC  : {0, 50}
      t_Local: {0, 30}
    """

    C_LEVELS  = [0, 50, 100, 150, 200]
    DC_LEVELS = [0, 50, 100]
    L_LEVELS  = [0, 30, 60]
    D_STATES  = ['Low', 'Medium', 'High']

    ORDER_QTY      = [0, 100, 200]
    TRANSFER_DC    = [0, 50]
    TRANSFER_LOCAL = [0, 30]

    def __init__(self, mdp):
        self.mdp = mdp
        self.V = {}
        self.policy = {}
        self.all_states = []
        self._build_states()
        self._init_policy()

    # ------------------------------------------------------------------
    def _build_states(self):
        for ic in self.C_LEVELS:
            for id1 in self.DC_LEVELS:
                for id2 in self.DC_LEVELS:
                    for il1 in self.L_LEVELS:
                        for il2 in self.L_LEVELS:
                            for il3 in self.L_LEVELS:
                                for il4 in self.L_LEVELS:
                                    for d in self.D_STATES:
                                        s = (ic, id1, id2, il1, il2, il3, il4, d)
                                        self.all_states.append(s)
                                        self.V[s] = 0.0
        print(f"  State space: {len(self.all_states):,} states")

    def _init_policy(self):
        """Initialize with a base-stock heuristic."""
        for s in self.all_states:
            self.policy[s] = self._basestock_action(s)

    def _basestock_action(self, state):
        ic, id1, id2, il1, il2, il3, il4, _ = state
        order = 100 if ic < 100 else 0
        t_dc1 = 50 if (id1 < 50 and ic >= 50) else 0
        t_dc2 = 50 if (id2 < 50 and ic - t_dc1 >= 50) else 0
        t_l1  = 30 if (il1 < 30 and id1 >= 30) else 0
        t_l2  = 30 if (il2 < 30 and id1 - t_l1 >= 30) else 0
        t_l3  = 30 if (il3 < 30 and id2 >= 30) else 0
        t_l4  = 30 if (il4 < 30 and id2 - t_l3 >= 30) else 0
        return (order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)

    # ------------------------------------------------------------------
    def _feasible_actions(self, state):
        ic, id1, id2, *_ = state
        actions = []
        for order in self.ORDER_QTY:
            for t_dc1 in self.TRANSFER_DC:
                for t_dc2 in self.TRANSFER_DC:
                    if t_dc1 + t_dc2 > ic:
                        continue
                    for t_l1 in self.TRANSFER_LOCAL:
                        for t_l2 in self.TRANSFER_LOCAL:
                            if t_l1 + t_l2 > id1:
                                continue
                            for t_l3 in self.TRANSFER_LOCAL:
                                for t_l4 in self.TRANSFER_LOCAL:
                                    if t_l3 + t_l4 > id2:
                                        continue
                                    actions.append(
                                        (order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
                                    )
        return actions or [(0, 0, 0, 0, 0, 0, 0)]

    @staticmethod
    def _snap(value, levels):
        return min(levels, key=lambda x: abs(x - value))

    def _next_state(self, state, action, demands, next_d):
        ic, id1, id2, il1, il2, il3, il4, _ = state
        order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4 = action
        n_ic  = self._snap(max(0, ic  + order - t_dc1 - t_dc2), self.C_LEVELS)
        n_id1 = self._snap(max(0, id1 + t_dc1  - t_l1  - t_l2), self.DC_LEVELS)
        n_id2 = self._snap(max(0, id2 + t_dc2  - t_l3  - t_l4), self.DC_LEVELS)
        n_il1 = self._snap(max(0, il1 + t_l1 - demands[0]), self.L_LEVELS)
        n_il2 = self._snap(max(0, il2 + t_l2 - demands[1]), self.L_LEVELS)
        n_il3 = self._snap(max(0, il3 + t_l3 - demands[2]), self.L_LEVELS)
        n_il4 = self._snap(max(0, il4 + t_l4 - demands[3]), self.L_LEVELS)
        return (n_ic, n_id1, n_id2, n_il1, n_il2, n_il3, n_il4, next_d)

    def _q_value(self, state, action, n_samples=10):
        """Monte-Carlo estimate of Q(s, a) = E[r + γ V(s')]."""
        d_state = state[-1]
        lam = self.mdp.demand_params[d_state]
        total = 0.0
        for _ in range(n_samples):
            demands  = np.random.poisson(lam, size=4)
            reward   = self.mdp.compute_reward(state, action, demands)
            next_d   = self.mdp.get_next_demand_state(d_state)
            ns       = self._next_state(state, action, demands, next_d)
            total   += reward + self.mdp.gamma * self.V.get(ns, 0.0)
        return total / n_samples

    # ------------------------------------------------------------------
    def _evaluate(self, n_iter=20, tol=5.0):
        """Bellman evaluation sweeps until convergence."""
        for it in range(n_iter):
            delta = 0.0
            for state in self.all_states:
                new_v = self._q_value(state, self.policy[state])
                delta = max(delta, abs(new_v - self.V[state]))
                self.V[state] = new_v
            if (it + 1) % 5 == 0:
                print(f"    eval iter {it+1}: Δ={delta:.2f}")
            if delta < tol:
                print(f"    eval converged at iter {it+1}, Δ={delta:.2f}")
                return
        print(f"    eval done ({n_iter} iters), Δ={delta:.2f}")

    def _improve(self):
        """Greedy policy improvement; returns number of changed states."""
        changes = 0
        for state in self.all_states:
            best_val = -np.inf
            best_act = self.policy[state]
            for action in self._feasible_actions(state):
                val = self._q_value(state, action, n_samples=5)
                if val > best_val:
                    best_val = val
                    best_act = action
            if best_act != self.policy[state]:
                changes += 1
            self.policy[state] = best_act
        return changes

    # ------------------------------------------------------------------
    def run(self, max_iter=10):
        print("\n" + "=" * 70)
        print(" POLICY ITERATION  —  MULTI-ECHELON INVENTORY MDP")
        print("=" * 70)
        t0 = time.time()

        for i in range(max_iter):
            t_iter = time.time()
            print(f"\n--- PI Iteration {i + 1}/{max_iter} ---")

            print("  [Policy Evaluation]")
            self._evaluate()
            avg_v = np.mean(list(self.V.values()))
            print(f"  Avg state value: ${avg_v:.2f}")

            print("  [Policy Improvement]")
            changes = self._improve()
            elapsed = time.time() - t_iter
            print(f"  States changed: {changes} | Iter time: {elapsed:.1f}s")

            if changes == 0:
                print(f"\n  ✓ CONVERGED in {i + 1} iterations!")
                break

        total_time = time.time() - t0
        final_avg = np.mean(list(self.V.values()))
        print(f"\nTotal PI time: {total_time / 60:.1f} min")
        print(f"Final average state value: ${final_avg:.2f}")
        print("=" * 70)
        return self.policy, self.V


# ======================================================================

class PolicyComparison:
    """Simulate and compare Random, Base-Stock, and PI-Optimal policies."""

    def __init__(self, mdp, pi_policy=None):
        self.mdp = mdp
        self.pi_policy = pi_policy

    # --- action helpers -----------------------------------------------
    def _snap(self, value, levels):
        return min(levels, key=lambda x: abs(x - value))

    def _snap_to_pi_state(self, state):
        ic, id1, id2, il1, il2, il3, il4, d = state
        return (
            self._snap(ic,  MultiEchelonPI.C_LEVELS),
            self._snap(id1, MultiEchelonPI.DC_LEVELS),
            self._snap(id2, MultiEchelonPI.DC_LEVELS),
            self._snap(il1, MultiEchelonPI.L_LEVELS),
            self._snap(il2, MultiEchelonPI.L_LEVELS),
            self._snap(il3, MultiEchelonPI.L_LEVELS),
            self._snap(il4, MultiEchelonPI.L_LEVELS),
            d,
        )

    def random_action(self, state):
        feasible = self.mdp.get_feasible_actions(state)
        return feasible[np.random.randint(len(feasible))]

    def basestock_action(self, state):
        ic, id1, id2, il1, il2, il3, il4, d = state
        order = 100 if ic < 100 else 0
        t_dc1 = 50 if (id1 < 50 and ic >= 50) else 0
        t_dc2 = 50 if (id2 < 50 and ic - t_dc1 >= 50) else 0
        t_l1  = 30 if (il1 < 30 and id1 >= 30) else 0
        t_l2  = 30 if (il2 < 30 and id1 - t_l1 >= 30) else 0
        t_l3  = 30 if (il3 < 30 and id2 >= 30) else 0
        t_l4  = 30 if (il4 < 30 and id2 - t_l3 >= 30) else 0
        action = self.mdp.create_action(order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4)
        if not self.mdp.is_action_feasible(state, action):
            return self.mdp.create_action(0, 0, 0, 0, 0, 0, 0)
        return action

    def pi_action(self, state):
        if self.pi_policy is None:
            return self.basestock_action(state)
        pi_state = self._snap_to_pi_state(state)
        action = self.pi_policy.get(pi_state, (0, 0, 0, 0, 0, 0, 0))
        if not self.mdp.is_action_feasible(state, action):
            return self.mdp.create_action(0, 0, 0, 0, 0, 0, 0)
        return action

    # --- simulation ---------------------------------------------------
    def simulate(self, policy_name, n_periods=200):
        state = self.mdp.create_state(100, 50, 50, 30, 30, 30, 30, 'Medium')
        rewards = []
        total_stockouts = 0

        for _ in range(n_periods):
            if policy_name == 'random':
                action = self.random_action(state)
            elif policy_name == 'basestock':
                action = self.basestock_action(state)
            else:
                action = self.pi_action(state)

            d_state = state[-1]
            demands = self.mdp.sample_demand(d_state, n_samples=1)[0]
            reward  = self.mdp.compute_reward(state, action, demands)
            rewards.append(reward)

            # Track stockouts (effective inventory = local + transfer)
            ic, id1, id2, il1, il2, il3, il4, _ = state
            order, t_dc1, t_dc2, t_l1, t_l2, t_l3, t_l4 = action
            eff = [il1+t_l1, il2+t_l2, il3+t_l3, il4+t_l4]
            total_stockouts += sum(max(0, d - e) for d, e in zip(demands, eff))

            next_d = self.mdp.get_next_demand_state(d_state)
            state  = self.mdp.get_next_state(state, action, demands, next_d)

        return {
            'average':      np.mean(rewards),
            'total':        sum(rewards),
            'profitable':   sum(1 for r in rewards if r > 0) / n_periods * 100,
            'stockouts':    total_stockouts / n_periods,
        }

    def run_comparison(self, n_periods=200):
        print("\n" + "=" * 70)
        print(" POLICY COMPARISON SIMULATION ")
        print("=" * 70)

        results = {}
        for name in ['random', 'basestock', 'optimal']:
            print(f"\nSimulating {name} policy ({n_periods} periods)...")
            results[name] = self.simulate(name, n_periods)
            r = results[name]
            print(f"  Avg reward/period: ${r['average']:.2f}  |  "
                  f"Profitable: {r['profitable']:.0f}%  |  "
                  f"Stockouts/period: {r['stockouts']:.1f}")

        baseline = results['random']['average']
        print("\n" + "=" * 70)
        print(f"{'Policy':<20} {'Avg Reward':<15} {'vs Random':<12} {'Stockouts/Period'}")
        print("-" * 65)
        for name in ['random', 'basestock', 'optimal']:
            r   = results[name]
            pct = ((r['average'] - baseline) / abs(baseline) * 100
                   if baseline != 0 else 0)
            label = {'random': 'Baseline', 'basestock': f'{pct:+.0f}%', 'optimal': f'{pct:+.0f}%'}[name]
            print(f"{name.capitalize():<20} ${r['average']:>9.2f}    "
                  f"{label:<12}  {r['stockouts']:>8.1f}")
        print("=" * 70)

        return results


# ======================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" MULTI-ECHELON INVENTORY OPTIMIZATION")
    print(" Policy Iteration vs Baselines")
    print("=" * 70)

    mdp = MultiEchelonMDP(simplified=True)

    # --- Step 1: Policy Iteration ------------------------------------
    pi_solver = MultiEchelonPI(mdp)
    pi_policy, pi_V = pi_solver.run(max_iter=10)

    # --- Step 2: Policy Comparison -----------------------------------
    comp = PolicyComparison(mdp, pi_policy)
    results = comp.run_comparison(n_periods=300)

    # --- Step 3: Summary ---------------------------------------------
    avg_v = np.mean(list(pi_V.values()))
    print("\n" + "=" * 70)
    print(" KEY FINDINGS")
    print("=" * 70)
    print(f"  Average State Value (PI):  ${avg_v:.2f}")
    rand_avg = results['random']['average']
    bs_avg   = results['basestock']['average']
    pi_avg   = results['optimal']['average']
    if rand_avg != 0:
        bs_imp  = (bs_avg - rand_avg) / abs(rand_avg) * 100
        pi_imp  = (pi_avg - rand_avg) / abs(rand_avg) * 100
        pi_v_bs = (pi_avg - bs_avg)   / abs(bs_avg)   * 100 if bs_avg != 0 else 0
        print(f"  Base-Stock vs Random:      {bs_imp:+.1f}%")
        print(f"  PI-Optimal vs Random:      {pi_imp:+.1f}%")
        print(f"  PI-Optimal vs Base-Stock:  {pi_v_bs:+.1f}%")
    print("=" * 70)
