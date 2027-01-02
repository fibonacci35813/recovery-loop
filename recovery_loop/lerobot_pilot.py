"""Let a model that was trained with LeRobot drive our robot. It sees the two cameras instead of the 40 numbers.

    recovery-loop export                                              the recordings as LeRobot datasets
    lerobot-train --dataset.repo_id=local/task --dataset.root=runs/full/lerobot/task --policy.type=act ...
    recovery-loop drive outputs/train/<...>/checkpoints/last/pretrained_model --jobs 20

The actions in the export are steps (how far to move, how to turn), so they are added to the last command here.
"""
from __future__ import annotations

import numpy as np

from .export import ACTION, STATE
from .robot import Try, rot


def state_now(y: Try) -> np.ndarray:
    """the same 17 numbers as observation.state in the export"""
    q = y.w.d.qpos
    return np.r_[q[:7], q[7:9].sum(), y.p, y.R[:, 0], y.R[:, 1]].astype(np.float32)


class LeRobotPilot:
    def __init__(self, path, instruction, device=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.torch, self.device = torch, device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = self.device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": self.device}})
        self.wanted = set(cfg.input_features or {})
        sizes = [f.shape[-1] for k, f in (cfg.input_features or {}).items() if "images" in k]
        self.say, self.size, self.artist = instruction, sizes[0] if sizes else 224, None        # pictures in the size it was trained with
        self.fresh()

    def tell(self, instruction):
        self.say = instruction
        return self.fresh()

    def fresh(self):
        self.policy.reset()
        return self

    def next(self, y: Try):
        from .picture import CAMERAS, Artist
        torch = self.torch
        if self.artist is None:
            self.artist = Artist(y.w, self.size, self.size)
        x = {"observation.state": torch.from_numpy(state_now(y)), "observation.readings": torch.from_numpy(y.sense())}
        x |= {f"observation.images.{c}": torch.from_numpy(self.artist.now(c, y.w)).permute(2, 0, 1).float() / 255 for c in CAMERAS}
        x = {k: v[None] for k, v in x.items() if k in self.wanted} | {"task": [self.say]}
        with torch.inference_mode():
            a = self.policy.select_action(self.pre(x))
            a = a if torch.is_tensor(a) else a.batch["action"]
            a = self.post(a).float().cpu().numpy().reshape(-1)[:len(ACTION)]
        return y.p + a[:3], rot(a[3:6]) @ y.R, bool(a[6] > .5)


def drive(path, jobs=10, first=1, knocked=True, log=print):
    """the trained model alone in the robot world. Returns the share of finished jobs"""
    from .cli import believed
    from .demos import JOB
    from .mishaps import knock
    from .twin import robot_world
    w, pilot, good = robot_world(believed()), None, 0
    for s in range(first, first + jobs):
        r = np.random.default_rng(s)
        y, at = Try(w, s), int(r.integers(5, 200)) if knocked else None
        pilot = (pilot or LeRobotPilot(path, JOB)).fresh()
        while y.n < 1200 and not y.done and y.idle < 400 and not w.gone():
            if y.n == at:
                knock(y, r)
                pilot.fresh()
            y.go(*pilot.next(y))
        good += y.done
        log(f"job {s}: {'done' if y.done else 'not done'} after {y.n / 10:.0f} s")
    log(f"{good} of {jobs} jobs finished")
    return good / jobs


assert len(STATE) == 17
