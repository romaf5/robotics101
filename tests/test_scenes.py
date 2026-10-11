import ast, pathlib, pytest
pytestmark = pytest.mark.video
SCENES = pathlib.Path(__file__).resolve().parents[1] / "tools" / "manim_scenes"

def narration(path):
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("say", "narrate") and node.args:
            a = node.args[0]
            assert isinstance(a, ast.Constant) and isinstance(a.value, str), f"{path.name}:{node.lineno} narration must be a string literal"
            out.append((node.lineno, " ".join(a.value.split())))
    return sorted(out)

def test_spoken_uses_longest_match():
    import voice
    assert voice.spoken("SE(3) and RRT* in MuJoCo") == "S E three and R R T star in moo jo co"

def test_spoken_respects_word_boundaries():
    import voice
    assert voice.spoken("a PDF file") == "a PDF file"
    assert voice.spoken("the URL") == "the URL"
    assert voice.spoken("PD control") == "P D control"
    assert voice.spoken("an A* search, 50% of the time") == "an A star search, 50 percent of the time"

def test_unreadable_flags_symbols_and_unknown_acronyms():
    import voice
    assert voice.unreadable("torque τ grows") == ["τ"]
    assert voice.unreadable("the XYZQ method") == ["XYZQ"]
    assert voice.unreadable("PID and IK on a 7-DoF arm, 3 times.") == []

def test_unreadable_uses_the_same_word_boundaries():
    import voice
    assert voice.unreadable("a PDF file") == ["PDF"]
    assert voice.unreadable("the URL") == ["URL"]
    assert voice.unreadable("PD control") == []

def test_importing_the_tools_loads_no_tts():
    import sys, voice, render
    assert voice.KokoroService._pipe is None and "kokoro" not in sys.modules

def test_style_contract():
    import numpy as np, style
    assert len(style.PARTS) == 22 and set(style.LOOP) == set(range(1, 23))
    d = style.loop_diagram({"control", "model"})
    assert set(d.boxes) == {"sense", "estimate", "plan", "control", "act", "model"}
    assert d.boxes["control"].lit and d.boxes["model"].lit and not d.boxes["plan"].lit
    assert all(lit <= set(d.boxes) for lit in style.LOOP.values())
    assert np.allclose(style.proj([1, 2, 3]), [1 + 0.9, 3 + 0.6, 0])

def test_proj_draws_right_handed_frames():
    import numpy as np, style
    x, y, z = (style.proj(e)[:2] for e in np.eye(3))
    assert x[0] > 0 and abs(x[1]) < 1e-9          # x points right
    assert z[1] > 0 and abs(z[0]) < 1e-9          # z points up
    assert y[0] > 0 and y[1] > 0                  # +y recedes: up and to the right
    assert x[0] * z[1] - x[1] * z[0] > 0          # 2-D cross product of projected x and z is positive

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_planar_arm_joints(n):
    import numpy as np, style
    arm = style.planar_arm([np.pi / 2] + [0.0] * (n - 1), [1.0] * n, base=[1, 0, 0])
    assert arm.joints.shape == (n + 1, 3)
    assert np.allclose(arm.joints, [[1, k, 0] for k in range(n + 1)])
    assert np.allclose(arm.joints[-1], arm.ee.get_center())
    assert len(arm.points) == 0                   # .points is Manim's own (empty for a VGroup), not the joints
    arm.shift([0, -1, 0]); arm.get_center()       # bounding box works for any number of links

@pytest.mark.parametrize("n", [1, 3])
def test_arm_to_moves_rigidly_and_updates_joints(n):
    import numpy as np, style
    L = [1.0, 0.8, 0.6][:n]
    q0, q1 = np.zeros(n), np.linspace(1.2, -0.5, n)
    arm = style.planar_arm(q0, L, base=[-2, -1, 0], scale=0.5).shift([1, 1, 0])
    anim = style.arm_to(arm, q1)
    anim.interpolate_mobject(0.5)
    links = [np.linalg.norm(l.get_end() - l.get_start()) for l in arm.links]
    assert np.allclose(links, 0.5 * np.array(L))  # no stretching mid-move
    anim.interpolate_mobject(1.0)
    expected = style.planar_arm(q1, L, base=[-1, 0, 0], scale=0.5).joints
    assert np.allclose(arm.q, q1) and np.allclose(arm.joints, expected)
    assert np.allclose(arm.ee.get_center(), expected[-1])

def test_srt_to_vtt():
    import render
    vtt = render.srt_to_vtt("1\n00:00:01,500 --> 00:00:02,250\nhello\n")
    assert vtt.startswith("WEBVTT\n\n") and "00:00:01.500 --> 00:00:02.250" in vtt

@pytest.mark.parametrize("path", sorted(SCENES.glob("part[0-9][0-9]_*.py")), ids=lambda p: p.name)
def test_scene_file_contract(path):
    import voice
    n = int(path.name[4:6]); src = path.read_text()
    assert f"class Part{n:02d}(" in src
    lines = narration(path)
    bad = [(ln, voice.unreadable(t)) for ln, t in lines if voice.unreadable(t)]
    assert not bad, f"narration the voice cannot read: {bad}"
    if n > 0:
        words = sum(len(t.split()) for _, t in lines)
        assert 450 <= words <= 800, f"{path.name}: {words} narration words"
        assert "loop_outro(self" in src and "title_card(self" in src
