import numpy as np
from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper


class PARTIALOBSWrapper(BaseParallelWrapper):
    """
    Masks landmarks and other agents that fall outside the visibility radius.
    """

    def __init__(self, env, radius=0.5):
        super().__init__(env)
        self.radius = radius

    def _mask_obs(self, obs_dict):
        masked_obs = {}
        for agent, obs in obs_dict.items():
            new_obs = obs.copy()

            # Simple Spread Obs Structure:
            # [vel_x, vel_y, pos_x, pos_y, land1_x, land1_y, land2_x, land2_y, land3_x, land3_y, agent1_x, agent1_y, agent2_x, agent2_y]

            # Mask Landmarks (Indices 4 to 9)
            for i in range(4, 10, 2):
                dist = np.linalg.norm(new_obs[i:i + 2])
                if dist > self.radius:
                    new_obs[i:i + 2] = [10.0, 10.0]  # Move it out of bounds logically

            # Mask Other Agents (Indices 10 to 13)
            for i in range(10, 14, 2):
                dist = np.linalg.norm(new_obs[i:i + 2])
                if dist > self.radius:
                    new_obs[i:i + 2] = [10.0, 10.0]  # Move it out of bounds logically

            masked_obs[agent] = new_obs
        return masked_obs

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._mask_obs(obs), info

    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        return self._mask_obs(obs), rewards, terms, truncs, infos