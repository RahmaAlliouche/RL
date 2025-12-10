# per_action_shap_plots.py
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

CSV = "auto_response_log.csv"
OUT_DIR = "shap_plots"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV)

# detect feature list from SHAP_ columns (in order)
shap_cols = [c for c in df.columns if c.startswith("SHAP_")]
if not shap_cols:
    raise ValueError("No SHAP_ columns found in CSV.")

feature_names = [c.replace("SHAP_", "") for c in shap_cols]

# overall summary plot
shap_matrix = df[shap_cols].values
feature_values = df[feature_names].values

plt.figure(figsize=(8, 6))
shap.summary_plot(shap_matrix, features=feature_values, feature_names=feature_names, show=False)
plt.title("SHAP summary (all actions)")
plt.savefig(os.path.join(OUT_DIR, "shap_summary_all.png"), bbox_inches="tight")
plt.close()
print("Saved shap_summary_all.png")

# per-action plots
action_map = {0: "block_ip", 1: "rate_limit", 2: "alert_admin", 3: "do_nothing"}
for action_code, action_name in action_map.items():
    df_action = df[df["Action"] == action_code]
    if df_action.empty:
        print(f"No rows for action {action_name}, skipping.")
        continue
    shap_matrix_action = df_action[shap_cols].values
    feature_values_action = df_action[feature_names].values
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_matrix_action, features=feature_values_action, feature_names=feature_names, show=False)
    plt.title(f"SHAP summary for action: {action_name} ({len(df_action)} steps)")
    out = os.path.join(OUT_DIR, f"shap_summary_{action_name}.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")
