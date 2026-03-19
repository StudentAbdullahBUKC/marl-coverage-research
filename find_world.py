import os
import sys
# Add paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from envs.simple_spread_env import make_env

env = make_env(n_agents=3, max_cycles=25, n_envs=1)

print("\n" + "="*50)
print("SEARCHING FOR WORLD OBJECT...")
curr = env
depth = 0
found = False

while depth < 10:
    print(f"Depth {depth}: {type(curr)}")
    if hasattr(curr, 'world'):
        print(f"!!! FOUND WORLD AT DEPTH {depth} !!!")
        found = True
        break
    if hasattr(curr, 'venv'):
        curr = curr.venv
    elif hasattr(curr, 'env'):
        curr = curr.env
    elif hasattr(curr, 'envs'):
        curr = curr.envs[0]
    else:
        break
    depth += 1

if not found:
    print("Could not find world. Please paste this output.")
print("="*50 + "\n")
env.close()