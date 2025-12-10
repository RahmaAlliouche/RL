import numpy as np
import pandas as pd

class TrafficSimulator:
    def __init__(self, csv_path):
        """
        Simulator for DDoS traffic for RL-based auto-response.
        Automatically adapts to your dataset columns.
        """

        # Load your CSV
        self.data = pd.read_csv(csv_path)

        # Your final feature list (10 features)
        self.feature_cols = [
            "Srate", "Drate", "Rate", "Protocol Type",
            "flow_duration", "syn_count", "ack_count",
            "Tot size", "IAT", "Weight"
        ]

        # If "src_ip" does not exist, create synthetic IPs
        if "src_ip" not in self.data.columns:
            print("⚠️ No src_ip column detected — generating synthetic IPs.")
            self.data["src_ip"] = self.data.index % 50  # 50 unique IP addresses

        self.ip_col = "src_ip"
        self.label_col = "label"

        # Convert label → attack / benign
        self.data["is_attack"] = self.data[self.label_col].apply(
            lambda x: 1 if "DDoS" in str(x) else 0
        )

        self.total_steps = len(self.data)
        self.current_step = 0

        # Track mitigation actions per IP
        self.blocked_ips = set()
        self.rate_limited_ips = {}

    def reset(self):
        """Reset episode to beginning."""
        self.current_step = 0
        self.blocked_ips = set()
        self.rate_limited_ips = {}
        return self.get_observation()

    def get_observation(self):
        """Return feature vector at current step (modified by actions)."""
        if self.current_step >= self.total_steps:
            return np.zeros(len(self.feature_cols), dtype=np.float32)

        row = self.data.iloc[self.current_step]
        obs = row[self.feature_cols].values.astype(np.float32)

        src_ip = row[self.ip_col]

        # Apply rate-limit effect
        if src_ip in self.rate_limited_ips:
            obs = obs * 0.5  # reduce all features by half

        # Apply block effect
        if src_ip in self.blocked_ips:
            obs = np.zeros_like(obs)

        return obs

    def apply_action_and_advance(self, action):
        """
        Actions:
        0 = do nothing
        1 = alert admin
        2 = rate limit IP
        3 = block IP
        """

        if self.current_step >= self.total_steps:
            return 0, True

        row = self.data.iloc[self.current_step]
        src_ip = row[self.ip_col]
        is_attack = row["is_attack"]

        reward = 0

        # --- Action processing ---
        if action == 3:  # block
            self.blocked_ips.add(src_ip)
            reward += 10 if is_attack else -10

        elif action == 2:  # rate limit
            self.rate_limited_ips[src_ip] = True
            reward += 6 if is_attack else -5

        elif action == 1:  # alert
            reward += 1  # small positive reward (always helpful)

        elif action == 0:  # do nothing
            if is_attack:
                reward -= 20

        # Move to next traffic record
        self.current_step += 1
        done = self.current_step >= self.total_steps

        return reward, done
