import os
from stable_baselines3 import PPO
from envs.simple_spread_env import make_env
from envs.partial_obs_wrapper import PARTIALOBSWrapper
from envs.mappo_wrapper import GlobalStateWrapper
from training.metrics_factory import UniversalMARLMetrics


class BlindMAPPOWrapper(GlobalStateWrapper):
    """Combines Blind with Global State."""

    def __init__(self, env):
        # Apply the blindfold first
        blind_env = PARTIALOBSWrapper(env, radius=0.5)
        # Then create the global state from the blinded observations
        super().__init__(blind_env)


def train_mappo_blind(seed=42):
    print(f"\n>>> Initializing BLIND MAPPO Environment (Seed: {seed}) <<<")

    # We pass the combined wrapper
    env = make_env(n_agents=3, max_cycles=25, n_envs=8, wrapper_class=BlindMAPPOWrapper)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./logs/mappo_blind/"
    )

    metrics_callback = UniversalMARLMetrics()

    print(f"Training started: MAPPO_Blind_2M_Seed{seed}")

    model.learn(
        total_timesteps=2000000,
        callback=metrics_callback,
        tb_log_name=f"MAPPO_Blind_Seed{seed}"
    )

    os.makedirs("./models", exist_ok=True)
    model.save(f"./models/mappo_blind_seed{seed}")
    print("Model saved successfully.")


if __name__ == "__main__":
    train_mappo_blind(seed=42)