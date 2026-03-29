"""
Evaluation script for trained OTS SAC models.

Loads each saved model (j=0 through j=7) from RUN_DIR and evaluates them
across four load scenarios:
    - LF=0.60  (off-peak)
    - LF=0.70
    - LF=0.80
    - LF=0.90

Outputs:
    - Per-scenario cost, balance error, flow violation, lines opened
    - Cost savings vs j=0 baseline
    - Which lines were opened at each load level
    - Comparison plots and Excel file saved to RUN_DIR

Models are expected at:
    <RUN_DIR>/sac_rts96_ots_j<j>_<timesteps>k.zip
matching the filenames produced by train_ots.py.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from final_RTS96_OTS import IEEE96OTS
from ots_sac import OTSTrainableSAC


# ── Configuration ─────────────────────────────────────────────────────────────

SEED     = 42
J_VALUES = [0, 1, 2, 3, 4, 5, 6, 7]

# Load scenarios: name → load factor applied to peak demand
SCENARIOS = {
    "LF=0.60": 0.60,
    "LF=0.70": 0.70,
    "LF=0.80": 0.80,
    "LF=0.90": 0.90,
}

# Must match RUN_DIR and TOTAL_STEPS in train_ots.py
RUN_DIR = "runs"

# Timesteps used per j — update to match what was used when training each model
J_TIMESTEPS = {
    0: 200_000,
    1: 200_000,
    2: 200_000,
    3: 200_000,
    4: 200_000,
    5: 200_000,
    6: 200_000,
    7: 200_000,
}


def model_path(j):
    """Return the .zip path for a given j value."""
    timesteps = J_TIMESTEPS.get(j, 1_000_000)
    fname     = f"sac_rts96_ots_j{j}_{timesteps // 1000}k"
    return os.path.join(RUN_DIR, fname)


# ── Helper: evaluate one model across all scenarios ───────────────────────────

def evaluate_model(model, env):
    """Run the model deterministically on each load scenario."""
    results = {}

    for scenario_name, lf in SCENARIOS.items():
        obs, _ = env.reset(seed=SEED)
        env.demand = env.peak_demand * lf
        obs = env._get_obs()

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, _, _, info = env.step(action)

        balance_err = abs(
            float(np.sum(info["agent_dispatch"])) - float(np.sum(env.demand))
        )

        results[scenario_name] = {
            "reward"          : float(reward),
            "generation_cost" : info["generation_cost"],
            "balance_err_mw"  : balance_err,
            "flow_viol_mw"    : info["flow_violation_mw"],
            "lines_open"      : info["lines_open"],
            "open_indices"    : info["open_line_indices"],
            "demand_mw"       : float(np.sum(env.demand)),
            "dispatched_mw"   : float(np.sum(info["agent_dispatch"])),
            "w_balance"       : float(model.policy.w_balance.item()),
            "w_flow"          : float(model.policy.w_flow.item()),
            "w_gen_cap"       : float(model.policy.w_gen_cap.item()),
        }

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

all_results = []

print("=" * 80)
print("OTS MODEL EVALUATION")
print("=" * 80)

for j in J_VALUES:
    fpath = model_path(j)

    if not os.path.exists(fpath + ".zip"):
        print(f"\n[SKIP] j={j} — model file not found: {fpath}.zip")
        continue

    print(f"\n{'─' * 60}")
    print(f"  Loading model: j={j}  ({fpath}.zip)")
    print(f"{'─' * 60}")

    env   = IEEE96OTS(max_open_lines=j)
    model = OTSTrainableSAC.load(fpath, env=env)

    print(f"  Learned weights — w_balance: {model.policy.w_balance.item():.4f} | "
          f"w_flow: {model.policy.w_flow.item():.4f} | "
          f"w_gen_cap: {model.policy.w_gen_cap.item():.4f}")

    scenario_results = evaluate_model(model, env)

    for scenario_name, r in scenario_results.items():
        print(f"  {scenario_name:<10} | "
              f"Cost: ${r['generation_cost']:>10.2f} | "
              f"Reward: {r['reward']:>8.4f} | "
              f"Demand: {r['demand_mw']:>8.2f} MW | "
              f"Dispatched: {r['dispatched_mw']:>8.2f} MW | "
              f"Bal err: {r['balance_err_mw']:>7.2f} MW | "
              f"Flow viol: {r['flow_viol_mw']:>7.2f} MW | "
              f"Lines open: {r['lines_open']} {r['open_indices']}")

    all_results.append({"j": j, "label": f"j={j}", "results": scenario_results})


if not all_results:
    print("\nNo models found. Train models first using train_ots.py.")
    exit()


# ── Cost savings table ────────────────────────────────────────────────────────

baseline = next((r for r in all_results if r["j"] == 0), None)

if baseline is not None:
    print("\n" + "=" * 80)
    print("COST SAVINGS vs j=0 BASELINE")
    print("=" * 80)

    for scenario_name in SCENARIOS:
        base_cost = baseline["results"][scenario_name]["generation_cost"]
        print(f"\n  Scenario: {scenario_name}  (base cost = ${base_cost:.2f})")
        print(f"  {'j':>4}  {'Cost ($)':>12}  {'Saving (%)':>10}  "
              f"{'Lines Open':>10}  Lines Opened")
        print(f"  {'─' * 65}")

        for r in all_results:
            cost    = r["results"][scenario_name]["generation_cost"]
            n_open  = r["results"][scenario_name]["lines_open"]
            indices = r["results"][scenario_name]["open_indices"]
            saving  = 100 * (base_cost - cost) / base_cost if base_cost > 0 else 0.0
            print(f"  {r['label']:>4}  {cost:>12.2f}  {saving:>9.1f}%  "
                  f"{n_open:>10}  {indices}")


# ── Export results to Excel ───────────────────────────────────────────────────

os.makedirs(RUN_DIR, exist_ok=True)
EXCEL_FILE = os.path.join(RUN_DIR, "ots_test_results.xlsx")

with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:

    # Sheet 1: Raw results — one row per (j, scenario)
    raw_rows = []
    for r in all_results:
        for scenario_name, s in r["results"].items():
            base_cost = baseline["results"][scenario_name]["generation_cost"] \
                        if baseline else None
            saving    = 100 * (base_cost - s["generation_cost"]) / base_cost \
                        if base_cost and base_cost > 0 else None
            raw_rows.append({
                "j"                  : r["label"],
                "Scenario"           : scenario_name,
                "Generation Cost ($)": round(s["generation_cost"], 2),
                "Savings vs j=0 (%)": round(saving, 2) if saving is not None else 0.0,
                "Reward"             : round(s["reward"], 4),
                "Balance Error (MW)" : round(s["balance_err_mw"], 4),
                "Flow Violation (MW)": round(s["flow_viol_mw"], 4),
                "Demand (MW)"        : round(s["demand_mw"], 2),
                "Dispatched (MW)"    : round(s["dispatched_mw"], 2),
                "Lines Open"         : s["lines_open"],
                "Open Line Indices"  : str(s["open_indices"]),
                "w_balance"          : round(s["w_balance"], 4),
                "w_flow"             : round(s["w_flow"], 4),
                "w_gen_cap"          : round(s["w_gen_cap"], 4),
            })
    pd.DataFrame(raw_rows).to_excel(writer, sheet_name="Raw Results", index=False)

    # Sheet 2: Cost savings pivot — rows = j, columns = scenarios
    if baseline is not None:
        savings_rows = []
        for r in all_results:
            row = {"j": r["label"]}
            for scenario_name in SCENARIOS:
                base_cost = baseline["results"][scenario_name]["generation_cost"]
                cost      = r["results"][scenario_name]["generation_cost"]
                row[f"{scenario_name} Cost ($)"]   = round(cost, 2)
                row[f"{scenario_name} Saving (%)"] = round(
                    100 * (base_cost - cost) / base_cost if base_cost > 0 else 0.0, 2)
            savings_rows.append(row)
        pd.DataFrame(savings_rows).to_excel(writer, sheet_name="Cost Savings", index=False)

    # Sheet 3: Lines opened — rows = j, columns = scenarios
    lines_rows = []
    for r in all_results:
        row = {"j": r["label"]}
        for scenario_name in SCENARIOS:
            row[f"{scenario_name} Lines Open"]   = r["results"][scenario_name]["lines_open"]
            row[f"{scenario_name} Line Indices"] = str(r["results"][scenario_name]["open_indices"])
        lines_rows.append(row)
    pd.DataFrame(lines_rows).to_excel(writer, sheet_name="Lines Opened", index=False)

    # Sheet 4: Learned weights per j
    weights_rows = []
    for r in all_results:
        first = next(iter(r["results"].values()))
        weights_rows.append({
            "j"         : r["label"],
            "w_balance" : round(first["w_balance"], 4),
            "w_flow"    : round(first["w_flow"], 4),
            "w_gen_cap" : round(first["w_gen_cap"], 4),
        })
    pd.DataFrame(weights_rows).to_excel(writer, sheet_name="Learned Weights", index=False)

print(f"\nResults saved → {EXCEL_FILE}")
print(f"  Sheets: 'Raw Results', 'Cost Savings', 'Lines Opened', 'Learned Weights'")


# ── Plot 1: Cost savings vs j for each scenario ───────────────────────────────

if baseline is not None:
    fig, ax = plt.subplots(figsize=(11, 5))

    for scenario_name in SCENARIOS:
        base_cost = baseline["results"][scenario_name]["generation_cost"]
        labels    = [r["label"] for r in all_results]
        savings   = [
            100 * (base_cost - r["results"][scenario_name]["generation_cost"]) / base_cost
            for r in all_results
        ]
        ax.plot(labels, savings, marker="o", linewidth=1.5, label=scenario_name)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Max open lines (j)")
    ax.set_ylabel("Cost savings vs j=0 (%)")
    ax.set_title("OTS Cost Savings by Load Scenario")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RUN_DIR, "test_cost_savings_by_scenario.png"), dpi=150)
    print(f"\nPlot saved → {os.path.join(RUN_DIR, 'test_cost_savings_by_scenario.png')}")
    plt.show()


# ── Plot 2: Generation cost vs j for each scenario ────────────────────────────

fig, ax = plt.subplots(figsize=(11, 5))

for scenario_name in SCENARIOS:
    labels = [r["label"] for r in all_results]
    costs  = [r["results"][scenario_name]["generation_cost"] for r in all_results]
    ax.plot(labels, costs, marker="o", linewidth=1.5, label=scenario_name)

ax.set_xlabel("Max open lines (j)")
ax.set_ylabel("Generation cost ($)")
ax.set_title("Generation Cost vs Line-Opening Budget (j)")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "test_generation_cost_vs_j.png"), dpi=150)
print(f"Plot saved → {os.path.join(RUN_DIR, 'test_generation_cost_vs_j.png')}")
plt.show()


# ── Plot 3: Average lines opened vs j ─────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 4))
labels    = [r["label"] for r in all_results]
avg_opens = [
    np.mean([r["results"][s]["lines_open"] for s in SCENARIOS])
    for r in all_results
]
ax.bar(labels, avg_opens, color="steelblue")
ax.set_xlabel("Max open lines (j)")
ax.set_ylabel("Average lines opened")
ax.set_title("Average Number of Lines Opened per j")
ax.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "test_lines_opened_vs_j.png"), dpi=150)
print(f"Plot saved → {os.path.join(RUN_DIR, 'test_lines_opened_vs_j.png')}")
plt.show()


# ── Plot 4: Learned weights per j ─────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 4))
labels    = [r["label"] for r in all_results]
w_balance = [next(iter(r["results"].values()))["w_balance"] for r in all_results]
w_flow    = [next(iter(r["results"].values()))["w_flow"]    for r in all_results]
w_gen_cap = [next(iter(r["results"].values()))["w_gen_cap"] for r in all_results]

x = np.arange(len(labels))
width = 0.25
ax.bar(x - width, w_balance, width, label="w_balance",  color="steelblue")
ax.bar(x,         w_flow,    width, label="w_flow",     color="darkorange")
ax.bar(x + width, w_gen_cap, width, label="w_gen_cap",  color="seagreen")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel("Max open lines (j)")
ax.set_ylabel("Learned weight value")
ax.set_title("Learned Constraint Weights per j")
ax.legend()
ax.grid(axis="y")
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, "test_learned_weights_vs_j.png"), dpi=150)
print(f"Plot saved → {os.path.join(RUN_DIR, 'test_learned_weights_vs_j.png')}")
plt.show()

print("\nDone.")
