import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class IEEE96OTS(gym.Env):
    """
    DC Optimal Power Flow with Optimal Transmission Switching (OTS)

    Single-step episode (one dispatch + switching decision per episode)

    Network: IEEE RTS-96 (24-bus, 38-line)

    Implements the MIP formulation from Fisher et al. (2008),
    "Optimal Transmission Switching", IEEE Trans. Power Syst. 23(3).

    Action space: Box(n_gen + n_line)
        action[0:n_gen]            — generator dispatch in MW (continuous)
        action[n_gen:n_gen+n_line] — line switching z_k in [0, 1],
                                     thresholded at 0.5 to binary
                                     (z_k = 1: line closed, z_k = 0: line open)

    Observation space: Box(1 + n_line + n_gen + n_line)
        [load_scale (1), normalised line flows (n_line),
         normalised generator dispatch (n_gen), line switch state (n_line)]

    OTS constraints (Fisher et al. eq. 3, 5a, 5b, 6):
        (1)   theta_min <= theta_n <= theta_max  [voltage angle bounds: -1 to 1 rad]
        (3)   P_nk^min * z_k <= P_nk <= P_nk^max * z_k
        (5a)  B_k(theta_n - theta_m) - P_nk + (1-z_k)*M >= 0
        (5b)  B_k(theta_n - theta_m) - P_nk - (1-z_k)*M <= 0
        (6)   sum(1 - z_k) <= j   [GUB: at most j lines open at once]
        Constraint 1 is enforced by clipping theta to [-1, 1] after the power
        flow solve and penalising violations in the reward.
        Constraints 5a/5b are enforced exactly by rebuilding the B matrix
        using only closed lines. Constraint 6 is enforced by keeping only
        the j lines with the strongest open signal (lowest z_raw) open.

    Parameters
    ----------
    max_open_lines : int or None
        j in constraint (6). Maximum number of lines allowed to be open
        simultaneously. None means unconstrained (paper's base case).
    """

    def __init__(self, max_open_lines=None):
        super().__init__()
        # GUB parameter j (constraint 6): None = unconstrained
        self.max_open_lines = max_open_lines

        # Generator data
        gen_df = pd.read_excel("RTS96_SystemData_WithWind.xlsx", sheet_name="Generator")
        self.gen_bus = gen_df["Bus Number"].to_numpy() - 1
        self.p_max = gen_df["Capacity (MW)"].to_numpy()
        self.p_min = gen_df["Minimum generation (MW)"].to_numpy()
        self.n_gen = len(self.gen_bus)

        self.seg_1 = gen_df["Seg 1"].to_numpy()
        self.seg_2 = gen_df["Seg 2"].to_numpy()
        self.seg_3 = gen_df["Seg 3"].to_numpy()
        self.seg_4 = gen_df["Seg 4"].to_numpy()

        self.seg_cost_1 = gen_df["Cost 1"].to_numpy()
        self.seg_cost_2 = gen_df["Cost 2"].to_numpy()
        self.seg_cost_3 = gen_df["Cost 3"].to_numpy()
        self.seg_cost_4 = gen_df["Cost 4"].to_numpy()

        self.no_load_cost = gen_df["NoLoadCost"].to_numpy()

        self.max_cost = sum(
            self.no_load_cost[g]
            + self.seg_cost_1[g] * self.seg_1[g]
            + self.seg_cost_2[g] * self.seg_2[g]
            + self.seg_cost_3[g] * self.seg_3[g]
            + self.seg_cost_4[g] * self.seg_4[g]
            for g in range(self.n_gen)
        )

        # Line data
        line_df = pd.read_excel("RTS96_SystemData_WithWind.xlsx", sheet_name="Line")
        self.from_bus = line_df["From Bus"].to_numpy() - 1
        self.to_bus = line_df["To Bus"].to_numpy() - 1
        self.b = line_df["susceptance (pu)"].to_numpy()
        self.f_max = line_df["Capacity (MW)"].to_numpy()
        self.n_line = len(self.from_bus)
        self.b_base = self.b

        # Bus data
        bus_df = pd.read_excel("RTS96_SystemData_WithWind.xlsx", sheet_name="Bus")
        self.peak_demand = bus_df["Load (MW)"].to_numpy()
        self.n_bus = len(self.peak_demand)

        self.demand = self.peak_demand.copy()

        # Load factor
        load_factor_df = pd.read_excel("RTS96_SystemData_WithWind.xlsx", sheet_name="load factor", index_col=0)
        self.load_factor = load_factor_df.loc["Load factor"].to_numpy()

        # Action space: generator dispatch + line switching decisions
        gen_high = np.maximum(self.p_max, self.p_min + 1.0)
        self.action_space = spaces.Box(
            low=np.concatenate([self.p_min,          np.zeros(self.n_line)]).astype(np.float32),
            high=np.concatenate([gen_high,            np.ones(self.n_line)]).astype(np.float32),
            dtype=np.float32
        )

        # Observation space: load_scale + line flows + gen dispatch + switch state
        obs_size = 1 + self.n_line + self.n_gen + self.n_line
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        # Voltage angle bounds — constraint (1): theta_min <= theta_n <= theta_max
        self.theta_min = -1.0
        self.theta_max =  1.0

        # Big-M constant for constraints (5a) and (5b)
        self.M = 1000

        self.current_flows = np.zeros(self.n_line)
        self.current_bus_balance = np.zeros(self.n_bus)
        self.current_dispatch = np.zeros(self.n_gen)
        self.current_switching = np.ones(self.n_line)   # all lines closed initially

        self._needs_reset = True
        self.reset()

    def _build_B(self, z):
        """Build nodal susceptance matrix using only closed lines (z_k = 1)."""
        bz = self.b_base * z                          # zero out open lines
        B = np.zeros((self.n_bus, self.n_bus))
        np.add.at(B, (self.from_bus, self.from_bus),  bz)
        np.add.at(B, (self.to_bus,   self.to_bus),    bz)
        np.add.at(B, (self.from_bus, self.to_bus),   -bz)
        np.add.at(B, (self.to_bus,   self.from_bus), -bz)
        return B

    def compute_line_flows(self, theta, z):
        """Flow on each line; open lines (z_k = 0) carry zero flow (constraint 3/5a/5b)."""
        return self.b_base * (theta[self.from_bus] - theta[self.to_bus]) * z

    def compute_bus_balance(self, P, flows):
        balance = -self.demand.copy()
        np.add.at(balance, self.gen_bus, P)
        np.add.at(balance, self.from_bus, -flows)
        np.add.at(balance, self.to_bus,    flows)
        return balance

    def _piecewise_cost(self, P):
        seg_limits = [self.seg_1, self.seg_2, self.seg_3, self.seg_4]
        seg_costs  = [self.seg_cost_1, self.seg_cost_2, self.seg_cost_3, self.seg_cost_4]

        total = 0.0
        for g in range(self.n_gen):
            cost_g    = self.no_load_cost[g]
            remaining = float(P[g])
            for s_lim, s_cost in zip(seg_limits, seg_costs):
                if remaining <= 0:
                    break
                alloc      = min(remaining, float(s_lim[g]))
                cost_g    += s_cost[g] * alloc
                remaining -= alloc
            total += cost_g
        return total

    def _get_obs(self):
        total_demand = float(np.sum(self.demand))
        peak_total   = float(np.sum(self.peak_demand))
        load_scale   = total_demand / peak_total if peak_total > 0 else 0.0

        flow_ratio = np.zeros(self.n_line)
        for k in range(self.n_line):
            if self.f_max[k] > 0:
                flow_ratio[k] = self.current_flows[k] / self.f_max[k]

        gen_ratio = np.zeros(self.n_gen)
        for g in range(self.n_gen):
            if self.p_max[g] > 0:
                gen_ratio[g] = self.current_dispatch[g] / self.p_max[g]

        obs = np.concatenate([
            [load_scale],
            flow_ratio,
            gen_ratio,
            self.current_switching,   # z_k state appended to observation
        ]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        lf_min = float(self.load_factor.min())
        lf_max = float(self.load_factor.max())
        lf = float(self.np_random.uniform(lf_min, lf_max))
        self.demand = self.peak_demand * lf

        self.current_bus_balance = np.zeros(self.n_bus)
        # current_switching is retained from the previous episode so the agent
        # sees the last topology in the next episode's observation,
        # consistent with how current_flows and current_dispatch are handled

        self._needs_reset = False
        return self._get_obs(), {}

    def step(self, action):
        # --- Parse generator dispatch ---
        P = np.array(action[:self.n_gen])
        seg_max = self.seg_1 + self.seg_2 + self.seg_3 + self.seg_4
        P = np.clip(P, self.p_min, np.minimum(self.p_max, seg_max))
        self.current_dispatch = P

        # --- Parse line switching (threshold continuous [0,1] -> binary z_k) ---
        z_raw = np.clip(np.array(action[self.n_gen:self.n_gen + self.n_line]), 0.0, 1.0)
        z = (z_raw >= 0.5).astype(float)

        # Enforce GUB constraint (6): sum(1 - z_k) <= j
        # If too many lines are open, close the ones with the weakest open signal.
        if self.max_open_lines is not None:
            # Find which lines the agent decided to open (z_k = 0 means open)
            open_indices = []
            for k in range(self.n_line):
                if z[k] == 0.0:
                    open_indices.append(k)

            # If agent opened more lines than allowed by j, trim the excess
            if len(open_indices) > self.max_open_lines:
                # Sort open lines by how confident the agent was (lowest z_raw = most confident)
                open_indices_by_confidence = sorted(open_indices, key=lambda k: z_raw[k])

                # Keep only the j most confident opens
                keep_open = open_indices_by_confidence[:self.max_open_lines]

                # Start with all lines closed
                z = np.ones(self.n_line)

                # Reopen only the j allowed lines
                for k in keep_open:
                    z[k] = 0.0

        self.current_switching = z

        # --- Net injections ---
        injections = -self.demand.copy()
        # for g in range(self.n_gen):
        #     injections[self.gen_bus[g]] += P[g]
        np.add.at(injections, self.gen_bus, P)

        # --- Build B matrix using only closed lines (OTS constraints 5a/5b) ---
        B = self._build_B(z)
        B_reduced = B[1:, 1:]

        # --- DC power flow (bus 0 is slack) ---
        try:
            theta = np.concatenate([[0.0], np.linalg.solve(B_reduced, injections[1:])])
        except np.linalg.LinAlgError:
            self._needs_reset = True
            return self._get_obs(), -50.0, True, False, {"error": "singular_B_matrix"}

        # --- Constraint (1): theta_min <= theta_n <= theta_max [-1, 1] rad ---
        theta = np.clip(theta, self.theta_min, self.theta_max)

        # Flows on active lines only (open lines carry zero flow — constraint 3)
        flows = self.compute_line_flows(theta, z)
        self.current_flows = flows

        bus_balance = self.compute_bus_balance(P, flows)
        self.current_bus_balance = bus_balance

        # --- Reward components (raw, unweighted) ---
        # Constraint weights are NOT fixed here; they are learned by the SAC
        # training algorithm (see Train_SAC_RTS96_OTS.py).
        # The environment reward is the pure piecewise cost signal so the
        # critic learns to predict cost.  All penalty weights are applied
        # exclusively inside the actor-loss update.

        # 1. Dispatch cost: piecewise cost normalised by max possible cost
        generation_cost = self._piecewise_cost(P)
        cost_term = generation_cost / self.max_cost   # in [0, 1]

        total_demand = float(np.sum(self.demand))

        # 2. Generator capacity violation (raw, unweighted)
        gen_cap_penalty = float(np.sum(
            np.maximum(0.0, P - self.p_max) ** 2
            + np.maximum(0.0, self.p_min - P) ** 2
        )) / (np.sum(self.p_max ** 2) + 1e-8)

        # 3. Piecewise segment consistency (raw, unweighted)
        seg_max = self.seg_1 + self.seg_2 + self.seg_3 + self.seg_4
        seg_consistency_penalty = float(np.sum(
            (np.clip(P, 0.0, seg_max) - P) ** 2
        )) / (np.sum(seg_max ** 2) + 1e-8)

        # 4. Thermal limit violation: |F_k| > F_max * z_k  (raw, unweighted)
        flow_violation = np.array([
            max(0.0, abs(flows[k]) - self.f_max[k] * z[k])
            for k in range(self.n_line)
        ])
        flow_penalty = float(np.sum(flow_violation ** 2)) / (
            np.sum(self.f_max ** 2) + 1e-8
        )

        # 5. Kirchhoff residual — hard BigM check + soft penalty for closed lines
        kirchhoff_residual = 0.0
        kirchhoff_violated = False
        for k in range(self.n_line):
            n, m = self.from_bus[k], self.to_bus[k]
            angle_term = self.b_base[k] * (theta[n] - theta[m])
            slack = (1 - z[k]) * self.M
            if (angle_term - flows[k] + slack) < 0 or (angle_term - flows[k] - slack) > 0:
                kirchhoff_violated = True
            if z[k] == 1.0:
                kirchhoff_residual += (angle_term - flows[k]) ** 2
        kirchhoff_penalty = kirchhoff_residual / (self.n_line * (self.M ** 2) + 1e-8)

        if kirchhoff_violated:
            self._needs_reset = True
            return self._get_obs(), -50.0, True, False, {"error": "bigM_constraint_violated"}

        # 6. Per-bus power balance (raw, unweighted)
        balance_penalty = float(np.sum(bus_balance ** 2)) / (total_demand ** 2 + 1e-8)

        # 7. Reference bus angle (raw, unweighted)
        refbus_penalty = float(theta[0] ** 2)

        # 8. Topology bonus: raw cost improvement from switching (no BETA weight)
        topology_bonus = max(0.0, (self.max_cost - generation_cost) / self.max_cost)

        # Environment reward: four meaningful components at unit weight.
        # topology_bonus is included only when switching is allowed (max_open_lines > 0)
        # because with j=0 it reduces to (1 - cost_term), which is redundant with
        # -cost_term and adds no new learning signal.
        reward = (
            -cost_term
            - balance_penalty
            - flow_penalty
            - gen_cap_penalty
        )
        if self.max_open_lines != 0:
            reward += topology_bonus

        self._needs_reset = True

        flow_violation_mw = float(np.sum(flow_violation))
        n_open = int(self.n_line - np.sum(z))

        return self._get_obs(), reward, True, False, {
            # Diagnostics
            "bus_balance_mw":            bus_balance.tolist(),
            "flow_violation_mw":         flow_violation_mw,
            "agent_dispatch":            P.tolist(),
            "lines_open":                int(n_open),
            "switch_state":              z.tolist(),
            "generation_cost":           float(generation_cost),
            "open_line_indices":         [int(k) for k in np.where(z == 0.0)[0]],
            # Raw unweighted components — stored in ComponentReplayBuffer and
            # used with trainable weights inside the actor-loss update
            "cost_term":                 float(cost_term),
            "balance_penalty":           float(balance_penalty),
            "flow_penalty":              float(flow_penalty),
            "gen_cap_penalty":           float(gen_cap_penalty),
            "kirchhoff_penalty":         float(kirchhoff_penalty),
            "seg_consistency_penalty":   float(seg_consistency_penalty),
            "refbus_penalty":            float(refbus_penalty),
            "topology_bonus":            float(topology_bonus),
        }
