"""Part 0 - smoke test of the pipeline (not a lesson): voice, subtitles, the arm, a 3-D frame and the loop diagram."""
from style import *


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


class Part00(R101Scene):
    def construct(self):
        lengths = [1.7, 1.4, 1.0]
        arm = planar_arm([0.9, -0.5, -0.6], lengths, base=[-4.6, -2.3, 0])
        frame = triad(rot_z(0.5), p=[2.6, 0, -1.2], length=1.6, labels=True)
        name = label("a frame in SE(3)").next_to(frame, DOWN, buff=0.4)
        with self.say("This is the smoke test of the video pipeline: a planar arm, and a frame in SE(3) drawn "
                      "with its red, green and blue axes.") as tr:
            self.play(FadeIn(arm.base), Create(arm.links), FadeIn(arm.joints), FadeIn(arm.ee), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in frame.axes], lag_ratio=0.3), FadeIn(frame.labels),
                      FadeIn(name), run_time=1.5)
            self.play(arm_to(arm, [0.4, 0.9, 0.7]), run_time=max(1.0, tr.get_remaining_duration() - 0.2))
        clear_act(self)

        title = T("Part 0 · smoke test", size=40)
        dark = loop_diagram()
        VGroup(title, dark).arrange(DOWN, buff=0.45).move_to(ORIGIN)
        lit = loop_diagram({"control"}).move_to(dark)
        with self.say("Physics will come from MuJoCo, and every Part ends on the robot loop, here with the control "
                      "box lit.") as tr:
            self.play(FadeIn(title, shift=0.2 * DOWN), FadeIn(dark), run_time=1.5)
            self.wait(max(0.0, tr.get_remaining_duration() - 2.0))
            self.play(Transform(dark.boxes["control"], lit.boxes["control"]), run_time=1)
        self.wait(1.5)
