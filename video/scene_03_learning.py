"""Scene 3 - one complete, verified perceptron update."""

from manim import *

from components import (
    axes_labels,
    boundary_line,
    caption,
    chapter_header,
    make_axes,
    plot_point,
    section_label,
)
from styles import (
    BG,
    BLUE,
    BODY_FONT,
    GREEN,
    MUTED,
    RED,
    TEXT,
    YELLOW,
)

from project_data import manual_example


class PerceptronLearning(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = manual_example()

        header = chapter_header(3, "Learning from Mistakes")
        self.play(FadeIn(header), run_time=0.7)

        # ------------------------------------------------------------------
        # The update rule
        # ------------------------------------------------------------------
        rule = MathTex(
            r"\hat{y}=\mathrm{step}(\mathbf{w}\cdot\mathbf{x}+b)",
            r"\qquad e=y-\hat{y}",
            r"\qquad \mathbf{w}\leftarrow\mathbf{w}+\eta\,e\,\mathbf{x}",
            r"\qquad b\leftarrow b+\eta\,e",
            font_size=30,
        )
        rule.move_to([0.25, 2.70, 0])
        self.play(Write(rule), run_time=1.4)
        self.wait(1.0)

        eta_note = VGroup(
            MathTex(r"\eta", font_size=28, color=YELLOW),
            Text(
                "learning rate: how far one correction moves the parameters",
                font=BODY_FONT,
                font_size=20,
                color=MUTED,
            ),
        ).arrange(RIGHT, buff=0.14)
        eta_note.move_to([0.25, 1.98, 0])

        error_note = VGroup(
            MathTex(r"e\in\{-1,0,+1\}", font_size=27, color=YELLOW),
            Text(
                "error: wrong predictions update; correct ones do nothing",
                font=BODY_FONT,
                font_size=20,
                color=MUTED,
            ),
        ).arrange(RIGHT, buff=0.18)
        error_note.move_to([0.25, 1.48, 0])

        self.play(
            FadeIn(eta_note, shift=UP * 0.10),
            Indicate(rule[2], color=YELLOW, scale_factor=1.04),
            run_time=1.0,
        )
        self.play(
            FadeIn(error_note, shift=UP * 0.10),
            Indicate(rule[1], color=YELLOW, scale_factor=1.04),
            run_time=1.0,
        )
        self.wait(3.6)

        # ------------------------------------------------------------------
        # Worked example, left panel (tall plane)
        # ------------------------------------------------------------------
        axes = make_axes(
            x_range=(-1.0, 3.5, 1),
            y_range=(-1.0, 10.0, 2),
            x_length=4.5,
            y_length=5.2,
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-4.40, -0.92, 0])
        self.play(
            FadeOut(eta_note),
            FadeOut(error_note),
            Create(axes),
            FadeIn(labels),
            run_time=0.9,
        )

        point = plot_point(
            axes,
            (2.0, 3.0),
            GREEN,
            label=r"\mathbf{x}=(2,3)",
            label_direction=UL,
            label_size=24,
        )
        true_label = MathTex(r"y=1", font_size=25, color=GREEN)
        true_label.next_to(point[0], RIGHT, buff=0.18).shift(UP * 0.1)
        self.play(FadeIn(point), FadeIn(true_label), run_time=0.9)

        before = boundary_line(
            axes, data["w_before"], data["b_before"], color=YELLOW, stroke_width=4
        )
        before.set_stroke(opacity=0.75)
        before_label = MathTex(r"\mathrm{before}", font_size=22, color=YELLOW)
        before_label.next_to(axes.c2p(-0.2, 9.2), RIGHT, buff=0.05)
        self.play(Create(before), FadeIn(before_label), run_time=1.1)
        self.wait(1.0)

        # ------------------------------------------------------------------
        # Given values and the score
        # ------------------------------------------------------------------
        given = VGroup(
            section_label("WORKED EXAMPLE", BLUE, font_size=15),
            MathTex(
                r"\mathbf{x}=\begin{bmatrix}2\\3\end{bmatrix},\quad "
                r"\mathbf{w}=\begin{bmatrix}-0.2\\0.1\end{bmatrix}",
                font_size=27,
            ),
            MathTex(
                r"b=-0.5,\qquad y=1,\qquad \eta=0.1",
                font_size=27,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        given.move_to([3.45, 1.72, 0])

        z_head = MathTex(
            r"z=\mathbf{w}\cdot\mathbf{x}+b"
            r"=(-0.2)(2)+(0.1)(3)-0.5",
            font_size=25,
        )
        z_head.next_to(given, DOWN, buff=0.34, aligned_edge=LEFT)
        z_head.set_x(3.45)
        z_value = MathTex(r"=-0.4+0.3-0.5=-0.6", font_size=25, color=RED)
        z_value.next_to(z_head, DOWN, buff=0.10, aligned_edge=LEFT)
        z_value.set_x(3.45)

        self.play(FadeIn(given, shift=LEFT * 0.12), run_time=0.9)
        self.wait(0.6)
        self.play(Write(z_head), run_time=1.2)
        self.play(Write(z_value), run_time=0.8)
        self.wait(1.2)

        pred_line = MathTex(
            r"\hat{y}=\mathrm{step}(-0.6)=0",
            r"\qquad e=1-0=1",
            font_size=26,
        )
        pred_line[0:1].set_color(RED)
        pred_line[1:2].set_color(YELLOW)
        pred_line.next_to(z_value, DOWN, buff=0.22, aligned_edge=LEFT)
        pred_line.set_x(3.45)
        self.play(Write(pred_line), run_time=1.2)
        self.wait(1.2)

        # ------------------------------------------------------------------
        # Weight and bias updates
        # ------------------------------------------------------------------
        w_head = MathTex(
            r"\mathbf{w}_{new}"
            r"=\begin{bmatrix}-0.2\\0.1\end{bmatrix}"
            r"+0.1(1)\begin{bmatrix}2\\3\end{bmatrix}",
            font_size=26,
        )
        w_head.next_to(pred_line, DOWN, buff=0.26, aligned_edge=LEFT)
        w_head.set_x(3.45)
        w_value = MathTex(
            r"=\begin{bmatrix}-0.2\\0.1\end{bmatrix}"
            r"+\begin{bmatrix}0.2\\0.3\end{bmatrix}"
            r"=\begin{bmatrix}0\\0.4\end{bmatrix}",
            font_size=26,
            color=GREEN,
        )
        w_value.next_to(w_head, DOWN, buff=0.08, aligned_edge=LEFT)
        w_value.set_x(3.45)

        b_line = MathTex(
            r"b_{new}=-0.5+0.1(1)=-0.4",
            font_size=26,
            color=GREEN,
        )
        b_line.next_to(w_value, DOWN, buff=0.18, aligned_edge=LEFT)
        b_line.set_x(3.45)

        self.play(Write(w_head), run_time=1.4)
        self.play(Write(w_value), run_time=1.0)
        self.wait(0.8)
        self.play(Write(b_line), run_time=1.2)
        self.wait(1.2)

        # ------------------------------------------------------------------
        # Boundary moves to classify the point correctly
        # ------------------------------------------------------------------
        after = boundary_line(
            axes, data["w_after"], data["b_after"], color=GREEN, stroke_width=4
        )
        after_label = MathTex(r"\mathrm{after}", font_size=22, color=GREEN)
        after_label.next_to(axes.c2p(2.7, 1.0), UP, buff=0.08)

        cap = caption("The correction adds a multiple of x to w and ηe to b.")
        self.play(FadeIn(cap), run_time=0.4)
        self.play(
            Transform(before, after),
            Transform(before_label, after_label),
            run_time=2.0,
        )
        self.wait(1.2)

        score_now = MathTex(
            r"z_{new}=0(2)+0.4(3)-0.4=0.8\ \ge 0"
            r"\ \Rightarrow\ \hat{y}_{new}=1\ \checkmark",
            font_size=24,
            color=GREEN,
        )
        score_now.next_to(b_line, DOWN, buff=0.38, aligned_edge=LEFT)
        score_now.set_x(3.45)
        self.play(FadeIn(score_now, shift=UP * 0.1), run_time=0.9)
        self.wait(1.6)

        # ------------------------------------------------------------------
        # Score moves across the threshold
        # ------------------------------------------------------------------
        number_line = NumberLine(
            x_range=[-2, 3, 1],
            length=5.0,
            color=MUTED,
            include_numbers=True,
            font_size=18,
            tick_size=0.04,
        )
        number_line.move_to([3.70, -2.80, 0])
        threshold = Line(
            number_line.n2p(0) + UP * 0.28,
            number_line.n2p(0) + DOWN * 0.28,
            color=GREEN,
            stroke_width=3,
        )
        threshold_label = MathTex(r"z=0", font_size=18, color=GREEN)
        threshold_label.next_to(threshold, UP, buff=0.10)
        marker = Dot(number_line.n2p(-0.6), radius=0.075, color=RED)
        marker_label = MathTex(r"-0.6", font_size=18, color=RED)
        marker_label.next_to(marker, DOWN, buff=0.20)

        self.play(FadeIn(number_line), FadeIn(threshold), FadeIn(threshold_label), run_time=0.8)
        self.play(FadeIn(marker), FadeIn(marker_label), run_time=0.5)
        self.wait(0.6)

        target = Dot(number_line.n2p(0.8), radius=0.075, color=GREEN)
        target_label = MathTex(r"0.8", font_size=18, color=GREEN)
        target_label.next_to(target, DOWN, buff=0.20)
        self.play(
            Transform(marker, target),
            Transform(marker_label, target_label),
            run_time=1.4,
        )
        cap2 = caption("One update moves the score from the wrong side of zero to the right side.")
        self.play(FadeOut(cap), FadeIn(cap2), run_time=0.5)
        self.wait(1.4)

        # ------------------------------------------------------------------
        # The three error cases and the no-update outcome
        # ------------------------------------------------------------------
        self.play(
            FadeOut(given),
            FadeOut(z_head),
            FadeOut(z_value),
            FadeOut(pred_line),
            FadeOut(w_head),
            FadeOut(w_value),
            FadeOut(b_line),
            FadeOut(score_now),
            FadeOut(number_line),
            FadeOut(threshold),
            FadeOut(threshold_label),
            FadeOut(marker),
            FadeOut(marker_label),
            run_time=0.6,
        )

        cases_title = section_label("ERROR AND UPDATE", BLUE, font_size=15)
        cases = MathTex(
            r"\begin{array}{c|c|c|c}"
            r"y & \hat{y} & e & \mathrm{update}\\ \hline"
            r"1 & 0 & +1 & +\eta\mathbf{x}\\"
            r"0 & 1 & -1 & -\eta\mathbf{x}\\"
            r"1 & 1 & 0 & \mathrm{none}\\"
            r"0 & 0 & 0 & \mathrm{none}"
            r"\end{array}",
            font_size=24,
        )
        cases_group = VGroup(cases_title, cases).arrange(
            DOWN, aligned_edge=LEFT, buff=0.14
        )
        cases_group.move_to([3.55, 0.55, 0])
        self.play(FadeIn(cases_title), Write(cases), run_time=1.6)
        self.wait(1.4)

        no_update = VGroup(
            MathTex(r"\mathrm{reuse}\ \mathbf{x}=(2,3):\quad z=0.8", font_size=24),
            MathTex(
                r"\hat{y}=1=y\ \Rightarrow\ e=0\ \Rightarrow\ \mathrm{no\ change}",
                font_size=24,
                color=GREEN,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        no_update.next_to(cases_group, DOWN, buff=0.60, aligned_edge=LEFT)
        self.play(FadeIn(no_update, shift=UP * 0.12), run_time=1.0)
        self.wait(1.4)

        verified = VGroup(
            MathTex(
                r"\mathbf{w}_{new}=(0,0.4),\quad b_{new}=-0.4",
                font_size=25,
                color=GREEN,
            ),
            Text(
                "Checked against Perceptron.update at render time.",
                font=BODY_FONT,
                font_size=16,
                color=MUTED,
            ),
        ).arrange(DOWN, buff=0.10)
        verified.next_to(no_update, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(verified), run_time=0.8)
        cap3 = caption("A correct prediction produces e = 0, so the parameters stay fixed.")
        self.play(FadeOut(cap2), FadeIn(cap3), run_time=0.5)
        self.wait(2.8)

        # ------------------------------------------------------------------
        # Why the score crosses zero, and how eta sets the step size
        # ------------------------------------------------------------------
        self.play(
            FadeOut(cases_group),
            FadeOut(no_update),
            FadeOut(verified),
            run_time=0.6,
        )
        rate_title = section_label("LEARNING RATE").move_to([3.30, 2.30, 0])
        delta_z = MathTex(
            r"\Delta z=\eta\,e\,(\|\mathbf{x}\|^{2}+1)=14\eta",
            font_size=26,
            color=TEXT,
        )
        delta_z.next_to(rate_title, DOWN, buff=0.25).set_x(3.30)
        delta_check = MathTex(
            r"z_{new}=z+\Delta z=-0.6+1.4=0.8",
            font_size=24,
            color=GREEN,
        )
        delta_check.next_to(delta_z, DOWN, buff=0.16).set_x(3.30)

        rate_table = MathTex(
            r"\begin{array}{c|c|c|c}"
            r"\eta & \mathbf{w}_{new} & b_{new} & \Delta z\\ \hline"
            r"0.05 & (-0.1,\,0.25) & -0.45 & 0.7\\"
            r"0.1 & (0,\,0.4) & -0.4 & 1.4\\"
            r"0.5 & (0.8,\,1.6) & 0.0 & 7.0"
            r"\end{array}",
            font_size=21,
        )
        rate_table.next_to(delta_check, DOWN, buff=0.42).set_x(3.30)
        rate_note = Text(
            "Larger η takes a bigger step; the rule itself is unchanged.",
            font=BODY_FONT,
            font_size=17,
            color=MUTED,
        )
        rate_note.next_to(rate_table, DOWN, buff=0.26).set_x(3.30)
        rate_note.set_width(5.2)

        self.play(FadeIn(rate_title), Write(delta_z), run_time=1.2)
        self.play(Write(delta_check), run_time=1.0)
        self.wait(2.0)
        self.play(Write(rate_table), run_time=2.0)
        self.play(FadeIn(rate_note), run_time=0.6)
        cap4 = caption("The update raises z by η(‖x‖²+1); η controls the size of the step.")
        self.play(FadeOut(cap3), FadeIn(cap4), run_time=0.5)
        self.wait(5.5)

        self.play(
            FadeOut(
                VGroup(
                    header,
                    rule,
                    plane,
                    point,
                    true_label,
                    before,
                    before_label,
                    cases_group,
                    no_update,
                    verified,
                    cap3,
                    rate_title,
                    delta_z,
                    delta_check,
                    rate_table,
                    rate_note,
                    cap4,
                )
            ),
            run_time=0.9,
        )
