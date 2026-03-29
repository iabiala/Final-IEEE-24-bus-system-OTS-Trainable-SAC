"""
Training script — IEEE RTS-96 Optimal Transmission Switching (OTS).

Imports the custom SAC algorithm from ots_sac.py and the environment
from final_RTS96_OTS.py, then trains, evaluates, and plots results.

Run
---
    python train_ots.py
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd

from stable_baselines3.common.callbacks import BaseCallback

from final_RTS96_OTS import IEEE96OTS
from ots_sac import OTSTrainableSAC


SEED           = 42
MAX_OPEN_LINES = 0          # set to None for unconstrained, or 1–7 for OTS
TOTAL_STEPS    = 200_000
RUN_DIR        = "runs"     # directory where models are saved

os.makedirs(RUN_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Callback
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        reward = self.locals.get("rewards")
        if reward is not None:
            self.rewards.append(float(reward[0]))
        return True


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Training
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

env      = IEEE96OTS(max_open_lines=MAX_OPEN_LINES)
callback = RewardCallback()

model = OTSTrainableSAC(
    "MlpPolicy",
    env,
    verbose=1,
    seed=SEED,
    learning_rate=3e-4,
    buffer_size=200_000,
    batch_size=256,
    gamma=0.0,
    tau=0.005,
    ent_coef=0.1,
    weight_reg=0.1,
    learning_starts=5000,
    train_freq=1,
    gradient_steps=1,
    policy_kwargs=dict(net_arch=[256, 256])
)

model.learn(total_timesteps=TOTAL_STEPS, callback=callback)

j_label  = MAX_OPEN_LINES if MAX_OPEN_LINES is not None else "unconstrained"
save_path = os.path.join(RUN_DIR, f"sac_rts96_ots_j{j_label}_{TOTAL_STEPS // 1000}k")
model.save(save_path)
print(f"Model saved → {save_path}.zip")

print(f"Learned w_balance : {float(model.policy.w_balance.item()):.4f}")
print(f"Learned w_flow    : {float(model.policy.w_flow.item()):.4f}")
print(f"Learned w_gen_cap : {float(model.policy.w_gen_cap.item()):.4f}")
print(f"j = {j_label}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Evaluation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

N_EVAL       = 10
eval_results = []

print("\n" + "=" * 70)
print("POLICY GENERALIZATION EVALUATION (10 episodes)")
print("=" * 70)

for ep in range(N_EVAL):
    obs, _     = env.reset(seed=SEED + ep)
    demand_now = float(np.sum(env.demand))
    action, _  = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    balance_err = abs(sum(info["agent_dispatch"]) - demand_now)
    flow_viol   = info["flow_violation_mw"]
    lines_open  = info["lines_open"]

    eval_results.append({
        "episode":           ep + 1,
        "reward":            reward,
        "balance_err_mw":    balance_err,
        "flow_violation_mw": flow_viol,
        "lines_open":        lines_open,
        "generation_cost":   info["generation_cost"],
    })

    print(f"\nEpisode {ep + 1:>2} | Reward: {reward:>8.4f} | "
          f"Balance err: {balance_err:>7.2f} MW | "
          f"Flow viol: {flow_viol:>7.2f} MW | "
          f"Lines open: {lines_open:>2} | "
          f"Gen cost: ${info['generation_cost']:>10.2f}")

# ── Summary ───────────────────────────────────────────────────────────
rewards    = [r["reward"]             for r in eval_results]
bal_errors = [r["balance_err_mw"]    for r in eval_results]
flow_viols = [r["flow_violation_mw"] for r in eval_results]
gen_costs  = [r["generation_cost"]   for r in eval_results]

print("\n" + "=" * 70)
print("SUMMARY ACROSS 10 EPISODES")
print("=" * 70)
print(f"{'Metric':<25} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
print("-" * 70)
for label, vals in [
    ("Reward",              rewards),
    ("Balance error (MW)",  bal_errors),
    ("Flow violation (MW)", flow_viols),
    ("Generation cost ($)", gen_costs),
]:
    print(f"{label:<25} {np.mean(vals):>10.4f} {np.std(vals):>10.4f} "
          f"{np.min(vals):>10.4f} {np.max(vals):>10.4f}")

# ── Per-Generator Dispatch & Segment Cost Breakdown ───────────────────
def segment_cost_breakdown(env, dispatch):
    seg_limits = [env.seg_1, env.seg_2, env.seg_3, env.seg_4]
    seg_costs  = [env.seg_cost_1, env.seg_cost_2, env.seg_cost_3, env.seg_cost_4]
    results = []
    for g in range(env.n_gen):
        remaining = float(dispatch[g])
        seg_mw, seg_cost = [], []
        for s_lim, s_cost in zip(seg_limits, seg_costs):
            alloc = max(min(remaining, float(s_lim[g])), 0.0)
            seg_mw.append(alloc)
            seg_cost.append(alloc * float(s_cost[g]))
            remaining -= alloc
        no_load    = float(env.no_load_cost[g])
        total_cost = no_load + sum(seg_cost)
        results.append({"seg_mw": seg_mw, "seg_cost": seg_cost,
                         "no_load_cost": no_load, "total_cost": total_cost})
    return results

last_dispatch = info["agent_dispatch"]
breakdown     = segment_cost_breakdown(env, last_dispatch)

print("\n--- Per-Generator Dispatch & Segment Costs - Episode 10 ---")
header = (f"{'Gen':>4}  {'Bus':>4}  {'Disp(MW)':>9}  {'Pmin':>7}  {'Pmax':>7}  "
          f"{'NoLoad($)':>10}  "
          f"{'S1 MW':>7}{'S1 $':>8}  {'S2 MW':>7}{'S2 $':>8}  "
          f"{'S3 MW':>7}{'S3 $':>8}  {'S4 MW':>7}{'S4 $':>8}  "
          f"{'Total($)':>10}")
print(header)
print("-" * len(header))
total_cost_all = 0.0
for g in range(env.n_gen):
    b_g     = breakdown[g]
    seg_str = "  ".join(
        f"{b_g['seg_mw'][s]:>7.2f}{b_g['seg_cost'][s]:>8.2f}" for s in range(4)
    )
    print(f"{g+1:>4}  {env.gen_bus[g]+1:>4}  {last_dispatch[g]:>9.2f}  "
          f"{env.p_min[g]:>7.2f}  {env.p_max[g]:>7.2f}  "
          f"{b_g['no_load_cost']:>10.2f}  {seg_str}  {b_g['total_cost']:>10.2f}")
    total_cost_all += b_g["total_cost"]
print("-" * len(header))
print(f"{'TOTAL':>{len(header) - 10}}{total_cost_all:>10.2f}")

# ── Switching topology for last episode ───────────────────────────────
print("\n--- Line Switching State - Episode 10 ---")
print(f"Lines open ({info['lines_open']}): {info['open_line_indices']}")

# ── Per-Bus Demand ────────────────────────────────────────────────────
print("\n--- Per-Bus Demand - Episode 10 (MW) ---")
print(f"{'Bus':>4}  {'Demand':>10}")
print("-" * 18)
for b in range(env.n_bus):
    print(f"{b+1:>4}  {env.demand[b]:>10.2f}")

# ── Training curve ────────────────────────────────────────────────────
window   = min(4000, len(callback.rewards) // 10)
smoothed = pd.Series(callback.rewards).rolling(window).mean()

plt.figure(figsize=(10, 5))
plt.plot(callback.rewards, color='darkgray', alpha=0.5,
         linewidth=0.5, label='Raw reward')
plt.plot(smoothed, color='blue', linewidth=1.5,
         label=f'Sliding average (window={window})')
plt.xlabel("Timestep")
plt.ylabel("Reward")
plt.title("Trainable SAC — RTS-96 OTS  (trainable constraint weights)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
