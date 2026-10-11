import os, subprocess, sys
import matplotlib as mpl
import pytest, torch
from r101 import core

def test_mps_fallback_is_set_before_torch():
    code = "import r101.core, os; print(os.environ['PYTORCH_ENABLE_MPS_FALLBACK'])"
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stdout.strip() == "1"

def test_pick_device_order(monkeypatch):
    monkeypatch.delenv("R101_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert core.pick_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert core.pick_device().type == "cpu"

def test_pick_device_override_and_unavailable(monkeypatch):
    monkeypatch.setenv("R101_DEVICE", "cpu")
    assert core.pick_device().type == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        core.pick_device("mps")

def test_scaled(monkeypatch):
    monkeypatch.setattr(core, "FAST", False); assert core.scaled(1000) == 1000
    monkeypatch.setattr(core, "FAST", True); assert core.scaled(1000) == 50 and core.scaled(1000, fast=7) == 7 and core.scaled(3) == 1

def test_smooth_keeps_length():
    assert len(core.smooth(list(range(25)), 10)) == 25

def test_use_style_keeps_backend():
    before = mpl.get_backend()
    core.use_style()
    assert mpl.get_backend() == before and mpl.rcParams["axes.spines.top"] is False

def test_import_does_not_import_torch():
    code = "import sys, r101; print('torch' in sys.modules, 'mujoco' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False False"
