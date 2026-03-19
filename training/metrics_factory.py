import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from envs.metrics_buffer import SHARED_METRICS


class UniversalMARLMetrics(BaseCallback):
    def _on_step(self) -> bool:
        # Do nothing. The wrapper handles the data injection.
        return True

    def _on_rollout_end(self) -> None:
        # READ DIRECTLY FROM EXTERNAL RAM STICK
        if SHARED_METRICS["collisions"]:
            self.logger.record("env_metrics/avg_collisions_per_step", np.mean(SHARED_METRICS["collisions"]))
            self.logger.record("env_metrics/avg_observation_rate", np.mean(SHARED_METRICS["obs_rates"]))

            # WIPE THE RAM STICK FOR THE NEXT ROLLOUT
            SHARED_METRICS["collisions"].clear()
            SHARED_METRICS["obs_rates"].clear()