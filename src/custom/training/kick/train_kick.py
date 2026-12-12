"""ywj-kick-20261212: PPO training of the standing kick (run from a fresh output directory).

    python train_kick.py --iterations 1500 --envs 1024 [--resume path/checkpoint.pt]
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from kick_env import make_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

parser = argparse.ArgumentParser()
parser.add_argument("--iterations", type=int, default=1500)
parser.add_argument("--envs", type=int, default=1024)
parser.add_argument("--save-every", type=int, default=250)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--entropy-coef", type=float, default=.005)
parser.add_argument("--resume", type=Path, default=None)
args = parser.parse_args()

out = Path.cwd()
if list(out.glob("iteration_*")):
    parser.error("use a fresh output directory")
torch.manual_seed(args.seed)
started = time.monotonic()
env = ManagerBasedRlEnv(make_cfg(args.envs), device="cuda:0")
wrapped = RslRlVecEnvWrapper(env, clip_actions=None)
obs = wrapped.get_observations()
assert obs["actor"].shape == (args.envs, 98), obs["actor"].shape
assert torch.isfinite(obs["actor"]).all()

agent = unitree_g1_ppo_runner_cfg()
agent.max_iterations = args.iterations
agent.seed = args.seed
agent.algorithm.entropy_coef = args.entropy_coef
agent.save_interval = 1
agent.logger = "tensorboard"
agent.upload_model = False
agent.experiment_name = "ywj_kick"
(out/"agent.json").write_text(json.dumps(asdict(agent), indent=2, default=str))


class KickRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        count = self.current_learning_iteration + 1
        if count % args.save_every and count != args.iterations:
            return
        checkpoint = out/("iteration_%05d" % count)
        if checkpoint.exists():
            return
        checkpoint.mkdir()
        super().save(str(checkpoint/"checkpoint.pt"), infos)
        self.export_policy_to_onnx(str(checkpoint), "kick_policy.onnx")
        module = self.alg.get_policy().as_onnx(verbose=False).cpu().eval()
        x = torch.randn((50, 98), generator=torch.Generator().manual_seed(1))*.25
        with torch.no_grad():
            expected = torch.cat([module(row[None]) for row in x]).numpy()
        np.savez(checkpoint/"export_parity.npz", inputs=x.numpy(), expected=expected)
        print("KICK_CHECKPOINT", checkpoint, "%.0f s" % (time.monotonic()-started), flush=True)


runner = KickRunner(wrapped, asdict(agent), log_dir=str(out/"logs"), device="cuda:0")
if args.resume is not None:
    runner.load(str(args.resume), map_location="cuda:0")
wrapped.reset()
runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
(out/"done.json").write_text(json.dumps({"iterations": args.iterations,
                                         "wall_seconds": time.monotonic()-started}, indent=2))
env.close()
