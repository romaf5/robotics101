import sys, types
import numpy as np
import pytest
from r101 import doctor

def fake_viz(monkeypatch, shape):
    mod = types.ModuleType("r101.viz")
    mod.render = lambda model, data, camera=None, width=480, height=360: np.random.randint(0, 256, shape, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "r101.viz", mod)

def test_render_check_passes_with_correct_image(monkeypatch):
    fake_viz(monkeypatch, (120, 160, 3))
    doctor.check_render()

def test_render_check_fails_on_wrong_shape_and_main_returns_1(monkeypatch, capsys):
    fake_viz(monkeypatch, (60, 80, 3))
    with pytest.raises(RuntimeError, match="shape"):
        doctor.check_render()
    assert doctor.main() == 1
    assert "FAILED check_render" in capsys.readouterr().out

def test_render_check_skipped_without_viz(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "r101.viz", None)
    doctor.check_render()
    assert "render check skipped: r101.viz not available yet" in capsys.readouterr().out
