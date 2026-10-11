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

def test_spoken_expands_plurals_and_possessives():
    import voice
    assert voice.spoken("VLAs") == "V L As"
    assert voice.spoken("two VLAs and GPUs, three PIDs") == "two V L As and G P Us, three P I Ds"
    assert voice.spoken("the GPU's memory") == "the G P U's memory"
    assert voice.spoken("RRTs and RRT* trees") == "R R Ts and R R T star trees"
    assert voice.spoken("one DoF, six DoFs") == "one degrees of freedom, six degrees of freedom"
    assert voice.spoken("the CoM and two CoMs") == "the center of mass and two centers of mass"
    assert voice.spoken("e.g. 50% vs. A*") == "for example 50 percent versus A star"  # symbol-ending keys unchanged
    assert voice.spoken("LiDAR, an IMU, URDF and MJCF") == "lie dar, an I M U, U R D F and M J C F"
    assert voice.spoken("the PDFs") == "the PDFs"  # still no match inside a longer word

def test_unreadable_flags_plural_acronyms():
    import voice
    assert voice.unreadable("the XYZs") == ["XYZs"]
    assert voice.unreadable("the XYZ's output") == ["XYZ"]
    assert voice.unreadable("two VLAs, the GPU's memory, PIDs and DoFs") == []

def test_unreadable_flags_arrows_and_operators():
    import voice
    assert voice.unreadable("sense -> estimate") == ["->"]
    assert voice.unreadable("plan <- goal => act") == ["<-", "=>"]
    assert voice.unreadable("x^2 + y = 3") == ["+", "=", "^"]
    assert voice.unreadable("the optimum q* and x_t") == ["*", "_"]
    assert voice.unreadable("A* and RRT* search, a 7-DoF arm") == []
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

def test_contact_sheet_frames_cover_the_whole_video():
    import preview
    idx = preview.frame_indices(268, 15.0, 32)                # a 17.9 s preview at 15 fps
    assert len(idx) == 32 and idx[-1] == 267 and 0 < idx[0] <= 15   # first tile within 1 s, last = final frame
    idx = preview.frame_indices(3600, 15.0, 32)               # 4 minutes: still 32 tiles, ending on the last frame
    assert len(idx) == 32 and idx[-1] == 3599 and idx[0] == 15
    idx = preview.frame_indices(3600, 15.0, 8, start=60, end=120)
    assert len(idx) == 8 and idx[0] > 900 and idx[-1] == 1800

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

def test_box3d_ring3d_path3d_are_projected_3d_shapes():
    import numpy as np, style
    from r101.geometry import rotz
    box = style.box3d(rotz(np.pi / 2), p=[1, 0, 0], size=(2, 1, 0.5))
    assert len(box.edges) == 12 and box.corners.shape == (8, 3)
    assert np.allclose(np.abs(box.corners - [1, 0, 0]).max(axis=0), [0.5, 1, 0.25])   # x and y extents swapped by the turn
    ends = {tuple(np.round(e.get_start(), 6)) for e in box.edges} | {tuple(np.round(e.get_end(), 6)) for e in box.edges}
    assert ends == {tuple(np.round(style.proj(c), 6)) for c in box.corners}
    ring = style.ring3d([0, 0, 2], radius=1.5, p=[0, 0, 1])                          # horizontal circle at height 1
    pts = np.array(ring.get_anchors())
    assert np.allclose(ring.get_center(), style.proj([0, 0, 1]), atol=1e-2)
    assert np.isclose(pts[:, 1].max() - pts[:, 1].min(), 2 * 1.5 * 0.30, atol=0.01)  # screen height: the y diameter, receding
    assert np.allclose(pts[0], pts[-1])                                              # closed
    arc = style.ring3d([0, 0, 1], radius=1.0, angle=np.pi / 2, start=[1, 0, 0])
    assert np.allclose(arc.get_start(), style.proj([1, 0, 0])) and np.allclose(arc.get_end(), style.proj([0, 1, 0]))
    path = style.path3d([[0, 0, 0], [1, 0, 0], [1, 1, 1]])
    assert np.allclose(path.get_start(), 0) and np.allclose(path.get_end(), style.proj([1, 1, 1]))

def test_num_matrix_updates_in_place(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.eye(2), places=2, colors=style.AXIS_COLORS[:2]).shift([2, 1, 0])
    assert len(m.entries) == 2 and len(m.entries[0]) == 2 and len(m.columns) == 2
    centre = m.entries[1][0].get_center().copy()
    m.set_values([[0.5, -0.25], [-1e-9, 3.0]])
    assert m.entries[0][1].get_value() == -0.25
    assert m.entries[1][0].get_value() == 0 and not np.signbit(m.entries[1][0].get_value())   # no "-0.00" on screen
    assert np.allclose(m.entries[1][0].get_center()[1], centre[1], atol=0.05)                # stays in its slot
    assert m.entries[0][0].get_x() < m.entries[0][1].get_x() and m.entries[0][0].get_y() > m.entries[1][0].get_y()

def test_rebuild_replaces_the_mobject_every_frame():
    import numpy as np, style
    dot = style.Dot([0, 0, 0])
    anim = style.rebuild(dot, lambda a: style.Dot([2 * a, 0, 0]), rate_func=style.linear)
    anim.interpolate_mobject(0.25)
    assert np.allclose(dot.get_center(), [0.5, 0, 0])

@pytest.fixture
def tex_tmp(tmp_path, monkeypatch):
    """Compile TeX for new digit strings into a temporary directory, not into the repository's media/ cache."""
    import style
    monkeypatch.setattr(style.config, "tex_dir", str(tmp_path / "Tex"))

def test_num_matrix_copy_is_independent(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.eye(2))
    c = m.copy()
    c.set_values([[5, 6], [7, 8]])
    assert [[e.get_value() for e in row] for row in m.entries] == [[1, 0], [0, 1]]
    assert [[e.get_value() for e in row] for row in c.entries] == [[5, 6], [7, 8]]
    assert isinstance(m, style.NumMatrix) and c.entries[0][0] is not m.entries[0][0]

def test_num_matrix_block_is_sized_from_the_slots_not_the_digits(tex_tmp):
    import numpy as np, style
    m = style.num_matrix(np.zeros((4, 4)), cell=(1.4, 0.8)).shift([1, -0.5, 0])
    wide = m.block(range(3), range(3))
    assert np.isclose(wide.width, 3 * 1.4) and np.isclose(wide.height, 3 * 0.8)
    col = m.block(range(3), [3], buff=-0.05)
    assert np.isclose(col.width, 1.4 - 0.1) and np.isclose(col.get_left()[0], wide.get_right()[0] + 0.05)
    assert np.allclose(wide.get_center(), (m.slots[0].get_center() + m.slots[10].get_center()) / 2)
    before = (wide.width, wide.get_center().copy())
    m.set_values(-np.pi * np.ones((4, 4)))                     # wider digits: a block built now is the same
    again = m.block(range(3), range(3))
    assert np.isclose(again.width, before[0]) and np.allclose(again.get_center(), before[1])
    m.scale(0.5)
    assert np.isclose(m.block([0], [0]).width, 0.7)            # follows the matrix when it is scaled

def test_end_act_keeps_the_header_and_what_is_named():
    import style
    scene = style.Scene()
    scene.header, kept, gone = style.Dot(), style.Dot(), style.Dot()
    scene.add(scene.header, kept, gone)
    played = []
    scene.play = lambda *a, **k: played.append(a)
    style.end_act(scene, keep=[kept])
    assert scene.header in scene.mobjects and kept in scene.mobjects and gone not in scene.mobjects and len(played) == 1

def test_emphasis_colour_is_not_a_role_colour():
    import style
    roles = [style.Q_C, style.X_C, style.F_C, style.EST_C, style.LEARN_C, style.REF_C, *style.AXIS_COLORS]
    assert style.EMPH not in roles and style.INK == style.WHITE and style.LIT_C == style.X_C
