"""The shipped checkpoints and demonstration sets: where they are, how to load them safely, how to rebuild them."""
# ---------------------------------------------------------------------------------------------------------------
# Every file in checkpoints/ is written by one entry of tools/train/nb4.py, named after the file (cartpole_dr.pt is
# written by the entry cartpole_dr). A file may be missing (a fresh clone, or a git-lfs placeholder in its place) or
# stale (written by an older configuration). Loading through this module turns both into one clear error that names
# the file and the command that rebuilds it, instead of a pickle error or a silently different policy.
#
# A .pt file holds {"state_dict", "config", "metrics"}: tensors and plain Python containers only, so that it loads
# with weights_only=True. A .npz demonstration set holds plain arrays only (it loads with allow_pickle=False); its
# config and metrics are stored as JSON strings under the keys "config" and "metrics".
# ---------------------------------------------------------------------------------------------------------------
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

__all__ = ["ROOT", "CHECKPOINTS", "checkpoint_path", "require", "check_config", "load_checkpoint", "load_ppo",
           "load_student", "save_demos", "load_demos", "fingerprint", "policy_fingerprint", "plain"]

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
_LFS_POINTER = b"version https://git-lfs"


def _rebuild(name):
    """The command that rebuilds checkpoints/<name>: the training entry is the file name without its suffix."""
    return f"python tools/train/nb4.py {Path(name).stem}"


def checkpoint_path(name):
    """Path of checkpoints/<name>, where name is a file name such as "cartpole_dr.pt" or "pick_demos.npz"."""
    return CHECKPOINTS / name


def require(name):
    """Path of checkpoints/<name>; FileNotFoundError naming the rebuild command if it is missing or a placeholder."""
    path = checkpoint_path(name)
    if path.is_file():
        with open(path, "rb") as f:
            if not f.read(len(_LFS_POINTER)).startswith(_LFS_POINTER):
                return path
    raise FileNotFoundError(f"checkpoints/{name} is missing; rebuild it with: {_rebuild(name)}")


def plain(value):
    """value with tuples turned into lists and NumPy or torch numbers and arrays into Python ones (as JSON stores them)."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def check_config(config, expected, name=None):
    """Raise ValueError naming every key of `expected` whose value in `config` differs or is missing."""
    differing = [k for k in expected if k not in config or plain(config[k]) != plain(expected[k])]
    if differing:
        details = "; ".join(f"{k!r}: expected {expected[k]!r}, the file has "
                            f"{repr(config[k]) if k in config else 'nothing'}" for k in differing)
        where = f"checkpoints/{name}" if name else "the checkpoint"
        hint = f"; rebuild it with: {_rebuild(name)}" if name else ""
        raise ValueError(f"{where} was written with a different configuration ({details}){hint}")


def load_checkpoint(name, expected=None):
    """{"state_dict", "config", "metrics"} of checkpoints/<name> (loaded on the CPU with weights_only=True), checked."""
    path = require(name)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # truncated, damaged or not a checkpoint at all
        raise RuntimeError(f"checkpoints/{name} cannot be read ({type(e).__name__}); "
                           f"rebuild it with: {_rebuild(name)}") from e
    check_config(checkpoint["config"], expected or {}, name)
    return checkpoint


def load_ppo(name, expected=None, device="cpu"):
    """(model, obs_norm, config, metrics) of a policy written by r101.learn.ppo.save_policy, config checked."""
    from r101.learn.ppo import load_policy
    load_checkpoint(name, expected)  # the clear errors: missing, damaged, stale
    return load_policy(checkpoint_path(name), device)


def load_student(name, teacher, expected=None, device="cpu"):
    """(estimator, config, metrics) of a student written by r101.learn.adapt.save_student, config checked, and
    refused unless it was trained for these teacher weights: `teacher` is the teacher's file name in checkpoints/
    or the (model, obs_norm) of a teacher trained in the notebook. A student's estimates mean something only to the
    exact teacher it was trained with."""
    from r101.learn.adapt import load_student as load
    if isinstance(teacher, str):
        printed = fingerprint(load_checkpoint(teacher)["state_dict"])
        load_checkpoint(name, {**(expected or {}), "teacher_fingerprint": printed})  # missing, damaged, stale, unpaired
        return load(checkpoint_path(name), device)
    # A teacher trained in the notebook: rebuilding the student would pair it with the shipped teacher, not this one.
    printed = policy_fingerprint(*teacher)
    config = load_checkpoint(name, expected)["config"]  # missing, damaged, stale
    if config.get("teacher_fingerprint") != printed:
        partner = config.get("teacher", "the teacher named in its config")
        raise ValueError(
            f"checkpoints/{name} was trained for another teacher (its teacher_fingerprint is "
            f"{config.get('teacher_fingerprint')!r}, this teacher's is {printed!r}): load the shipped teacher it was "
            f"trained with, hub.load_ppo({partner!r}), or train a student for this teacher with "
            f"r101.learn.adapt.train_student")
    return load(checkpoint_path(name), device)


def save_demos(path, arrays, config, metrics):
    """Write a dict of arrays to a compressed .npz, with config and metrics as JSON strings; nothing pickled."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:  # a file object: numpy would otherwise append .npz to any other suffix
        np.savez_compressed(f, **arrays, config=np.array(json.dumps(plain(config))),
                            metrics=np.array(json.dumps(plain(metrics))))


def load_demos(name, expected=None):
    """(arrays, config, metrics) of the demonstration set checkpoints/<name>, its config checked against expected."""
    path = require(name)
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
    except Exception as e:
        raise RuntimeError(f"checkpoints/{name} cannot be read ({type(e).__name__}); "
                           f"rebuild it with: {_rebuild(name)}") from e
    config, metrics = (json.loads(str(arrays.pop(k))) for k in ("config", "metrics"))
    check_config(config, expected or {}, name)
    return arrays, config, metrics


def fingerprint(state_dict):
    """A short hash of a state_dict's names and values: which exact weights a file was built on."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()[:16]


def policy_fingerprint(model, obs_norm):
    """fingerprint of a PPO policy as r101.learn.ppo.save_policy would store it: its weights and its normaliser."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state.update({f"obs_norm.{k}": v for k, v in obs_norm.state_dict().items()})
    return fingerprint(state)
