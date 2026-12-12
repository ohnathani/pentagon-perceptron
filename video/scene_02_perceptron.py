"""Scene 2 - the perceptron pipeline and its decision boundary."""

from manim import *

from components import (
    axes_labels,
    boundary_line,
    caption,
    chapter_header,
    make_axes,
    plot_point,
    section_label,
    step_curve,
    vector_arrow,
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


class BinaryPerceptron(Scene):
    def construct(self):
        self.camera.background_color = BG
        header = chapter_header(2, "The Binary Perceptron")
        self.play(FadeIn(header), run_time=0.7)

        # ------------------------------------------------------------------
        # Forward pipeline (fixed positions, arrows drawn after placement)
        # ------------------------------------------------------------------
        def node(label, color):
            circle = Circle(
                radius=0.27,
                stroke_color=color,
                stroke_width=2,
                fill_color=color,
                fill_opacity=0.10,
            )
            text = MathTex(label, font_size=28, color=color)
            return VGroup(circle, text)

        def box(tex, color, width):
            rect = RoundedRectangle(
                corner_radius=0.10,
                width=width,
                height=0.82,
                stroke_color=color,
                stroke_width=2,
                fill_color=color,
                fill_opacity=0.07,
            )
            text = MathTex(tex, font_size=27, color=color)
            return VGroup(rect, text)

        inputs = VGroup(node("x_1", GREEN), node("x_2", GREEN)).arrange(
            DOWN, buff=0.20
        )
        inputs.move_to([-5.65, 2.48, 0])
        input_tag = section_label("INPUTS", GREEN, font_size=14)
        input_tag.next_to(inputs, LEFT, buff=0.18)

        sum_box = box(r"z=\mathbf{w}\cdot\mathbf{x}+b", BLUE, 2.9)
        sum_box.move_to([-2.95, 2.48, 0])
        sum_tag = section_label("WEIGHTED SUM", MUTED, font_size=14)
        sum_tag.next_to(sum_box, UP, buff=0.10)

        step_box = box(r"\mathrm{step}", YELLOW, 1.25)
        step_box.move_to([-0.20, 2.48, 0])
        step_tag = section_label("ACTIVATION", MUTED, font_size=14)
        step_tag.next_to(step_box, UP, buff=0.10)

        output = node(r"\hat{y}", YELLOW)
        output.move_to([2.30, 2.48, 0])
        output_tag = section_label("PREDICTION", YELLOW, font_size=14)
        output_tag.next_to(output, RIGHT, buff=0.18)

        def connect(left, right):
            return Arrow(
                left.get_right(),
                right.get_left(),
                buff=0.10,
                color=MUTED,
                stroke_width=2.4,
                max_tip_length_to_length_ratio=0.16,
            )

        arrow_a = connect(inputs, sum_box)
        arrow_b = connect(sum_box, step_box)
        arrow_c = connect(step_box, output)

        self.play(FadeIn(inputs), FadeIn(input_tag), run_time=0.6)
        self.play(GrowArrow(arrow_a), FadeIn(sum_box), FadeIn(sum_tag), run_time=0.7)
        self.play(GrowArrow(arrow_b), FadeIn(step_box), FadeIn(step_tag), run_time=0.7)
        self.play(GrowArrow(arrow_c), FadeIn(output), FadeIn(output_tag), run_time=0.7)
        self.wait(1.8)

        rule = MathTex(
            r"z=w_1x_1+w_2x_2+b",
            r"\qquad",
            r"\hat{y}=",
            r"\begin{cases}1 & z\ge 0\\0 & z<0\end{cases}",
            font_size=31,
        )
        rule.move_to([-0.35, 1.28, 0])
        self.play(Write(rule), run_time=1.1)
        self.wait(1.0)

        # ------------------------------------------------------------------
        # A concrete forward pass
        # ------------------------------------------------------------------
        forward = MathTex(
            r"\mathbf{x}=(2,1.5),\quad \mathbf{w}=(1,0.5),\quad b=-0.5",
            font_size=25,
            color=MUTED,
        )
        forward.move_to([-0.35, 0.70, 0])
        score_calc = MathTex(
            r"z=(1)(2)+(0.5)(1.5)-0.5=2.25",
            font_size=27,
            color=TEXT,
        )
        score_calc.next_to(forward, DOWN, buff=0.12)
        prediction = MathTex(
            r"\hat{y}=\mathrm{step}(2.25)=1",
            font_size=27,
            color=GREEN,
        )
        prediction.next_to(score_calc, DOWN, buff=0.12)

        self.play(FadeIn(forward), run_time=0.6)
        self.play(Write(score_calc), run_time=0.9)
        self.play(
            FadeIn(prediction, shift=UP * 0.08),
            Indicate(output, color=GREEN, scale_factor=1.15),
            run_time=0.8,
        )
        self.wait(1.8)
        self.play(
            FadeOut(forward),
            FadeOut(score_calc),
            FadeOut(prediction),
            run_time=0.5,
        )

        # ------------------------------------------------------------------
        # Decision boundary on the left
        # ------------------------------------------------------------------
        axes = make_axes(
            x_range=(-2.6, 2.6, 1),
            y_range=(-2.0, 2.0, 1),
            x_length=4.8,
            y_length=3.69,  # equal scale on both axes
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-3.85, -1.62, 0])
        self.play(Create(axes), FadeIn(labels), run_time=0.8)

        # Algebra of the boundary, shown on the free right-hand side.
        derive_title = section_label("BOUNDARY EQUATION").move_to([3.55, 0.60, 0])
        derive_1 = MathTex(
            r"w_1x_1+w_2x_2+b=0",
            font_size=28,
            color=TEXT,
        )
        derive_1.next_to(derive_title, DOWN, buff=0.18)
        derive_2 = MathTex(
            r"x_2=-\frac{w_1}{w_2}x_1-\frac{b}{w_2}",
            font_size=28,
            color=TEXT,
        )
        derive_2.next_to(derive_1, DOWN, buff=0.14)
        derive_3 = MathTex(
            r"x_2=-2x_1+1",
            font_size=29,
            color=YELLOW,
        )
        derive_3.next_to(derive_2, DOWN, buff=0.14)

        self.play(FadeIn(derive_title), Write(derive_1), run_time=0.9)
        self.play(Write(derive_2), run_time=0.9)
        self.play(Write(derive_3), run_time=0.7)
        cap_derive = caption("Set z = 0 and solve for x₂: the boundary is a straight line.")
        self.play(FadeIn(cap_derive), run_time=0.4)
        self.wait(2.6)

        w = (1.0, 0.5)
        b = -0.5
        line = boundary_line(axes, w, b, color=YELLOW)
        line.set_stroke(width=4)

        w_arrow = vector_arrow(
            axes, w, BLUE, label=r"\mathbf{w}", label_size=25, stroke_width=4
        )

        positive = MathTex(r"z>0", font_size=23, color=GREEN)
        positive.move_to(axes.c2p(1.45, 1.60))
        negative = MathTex(r"z<0", font_size=23, color=RED)
        negative.move_to(axes.c2p(-1.35, -1.35))

        self.play(Create(line), run_time=0.9)
        self.play(GrowArrow(w_arrow[0]), FadeIn(w_arrow[1]), run_time=0.7)
        self.play(FadeIn(positive), FadeIn(negative), run_time=0.5)
        cap = caption("The boundary is the set of points where z = 0.")
        self.play(FadeOut(cap_derive), FadeIn(cap), run_time=0.5)
        self.wait(1.4)

        # ------------------------------------------------------------------
        # Classify two points
        # ------------------------------------------------------------------
        point_a = plot_point(axes, (1.6, 1.2), GREEN, radius=0.095)
        point_b = plot_point(axes, (-1.6, -0.8), RED, radius=0.095)
        score_a = MathTex(r"z=1.70\ \Rightarrow\ 1", font_size=19, color=GREEN)
        score_a.next_to(point_a[0], UP, buff=0.16)
        score_b = MathTex(r"z=-2.50\ \Rightarrow\ 0", font_size=19, color=RED)
        score_b.next_to(point_b[0], DOWN, buff=0.16)

        cap2 = caption("A point's side of the line is its predicted class.")
        self.play(FadeIn(point_a), FadeIn(point_b), run_time=0.5)
        self.play(
            FadeOut(cap),
            FadeOut(positive),
            FadeOut(negative),
            FadeIn(score_a),
            FadeIn(score_b),
            FadeIn(cap2),
            run_time=0.7,
        )
        self.play(
            Indicate(point_a[0], color=GREEN, scale_factor=1.4),
            Indicate(point_b[0], color=RED, scale_factor=1.4),
            run_time=1.0,
        )
        self.wait(1.0)

        # Replace the symbolic derivation with term-by-term checks.
        self.play(
            FadeOut(derive_title),
            FadeOut(derive_1),
            FadeOut(derive_2),
            FadeOut(derive_3),
            run_time=0.5,
        )
        class_title = section_label("CHECK THE CLASS").move_to([3.55, 0.60, 0])
        class_1 = MathTex(
            r"\mathbf{x}=(1.6,1.2):\ z=1.6+0.6-0.5=1.70\ge 0\ \Rightarrow\ 1",
            font_size=22,
            color=GREEN,
        )
        class_1.next_to(class_title, DOWN, buff=0.22).set_x(3.55)
        class_2 = MathTex(
            r"\mathbf{x}=(-1.6,-0.8):\ z=-1.6-0.4-0.5=-2.50<0\ \Rightarrow\ 0",
            font_size=22,
            color=RED,
        )
        class_2.next_to(class_1, DOWN, buff=0.18).set_x(3.55)
        distance_note = Text(
            r"Distance to the boundary: $|z|\,/\,\|\mathbf{w}\|$.",
            font=BODY_FONT,
            font_size=20,
            color=MUTED,
        )
        distance_note.next_to(class_2, DOWN, buff=0.26).set_x(3.55)

        self.play(FadeIn(class_title), run_time=0.4)
        self.play(Write(class_1), run_time=0.9)
        self.play(Write(class_2), run_time=0.9)
        self.play(FadeIn(distance_note), run_time=0.5)
        self.wait(3.2)

        # ------------------------------------------------------------------
        # Weights rotate the boundary
        # ------------------------------------------------------------------
        w2 = (0.6, 1.5)
        new_line = boundary_line(axes, w2, b, color=YELLOW)
        new_line.set_stroke(width=4)
        new_w_arrow = vector_arrow(
            axes, w2, BLUE, label=r"\mathbf{w}'", label_size=25, stroke_width=4
        )
        weight_note = MathTex(
            r"\mathbf{w}:\ (1,0.5)\ \to\ (0.6,1.5)",
            font_size=22,
            color=BLUE,
        )
        weight_note.move_to([3.60, 0.35, 0])
        normal_note = MathTex(
            r"\mathbf{w}\perp\{\mathbf{x}:\mathbf{w}\cdot\mathbf{x}+b=0\}",
            font_size=23,
            color=TEXT,
        )
        normal_note.next_to(weight_note, DOWN, buff=0.30)

        cap3 = caption("Changing the weights rotates the boundary; w stays perpendicular.")
        self.play(
            FadeOut(cap2),
            FadeOut(score_a),
            FadeOut(score_b),
            FadeOut(point_a),
            FadeOut(point_b),
            FadeOut(class_title),
            FadeOut(class_1),
            FadeOut(class_2),
            FadeOut(distance_note),
            run_time=0.5,
        )
        self.play(
            Transform(line, new_line),
            Transform(w_arrow, new_w_arrow),
            FadeIn(weight_note),
            FadeIn(normal_note),
            run_time=1.6,
        )
        self.play(FadeIn(cap3), run_time=0.4)
        self.wait(2.8)

        # ------------------------------------------------------------------
        # Bias translates the boundary
        # ------------------------------------------------------------------
        b2 = 0.9
        shifted_line = boundary_line(axes, w2, b2, color=YELLOW)
        shifted_line.set_stroke(width=4)
        old_point = axes.c2p(0.0, 1.0 / 3.0)
        new_point = axes.c2p(-0.322, -0.471)
        shift_arrow = DoubleArrow(
            old_point,
            new_point,
            buff=0,
            color=MUTED,
            stroke_width=2.2,
            max_tip_length_to_length_ratio=0.18,
        )
        shift_label = MathTex(r"b:\ -0.5\to 0.9", font_size=21, color=YELLOW)
        shift_bg = BackgroundRectangle(
            shift_label, color=BG, fill_opacity=0.92, buff=0.08
        )
        shift_bg.next_to(shift_arrow, RIGHT, buff=0.10)
        shift_label.move_to(shift_bg)

        cap4 = caption("The bias moves the boundary along its normal; it does not rotate it.")
        shift_amount = MathTex(
            r"\frac{|\Delta b|}{\|\mathbf{w}'\|}"
            r"=\frac{|0.9-(-0.5)|}{\sqrt{0.6^2+1.5^2}}"
            r"\approx 0.87",
            font_size=24,
            color=YELLOW,
        )
        shift_amount.next_to(normal_note, DOWN, buff=0.42).set_x(3.60)
        self.play(FadeOut(cap3), run_time=0.3)
        self.play(
            Transform(line, shifted_line),
            FadeIn(shift_arrow),
            FadeIn(shift_bg),
            FadeIn(shift_label),
            FadeIn(cap4),
            run_time=1.4,
        )
        self.play(FadeIn(shift_amount), run_time=0.8)
        self.wait(2.4)

        # ------------------------------------------------------------------
        # Step activation on the right
        # ------------------------------------------------------------------
        step_axes = make_axes(
            x_range=(-3.0, 3.0, 1),
            y_range=(-0.25, 1.35, 1),
            x_length=4.2,
            y_length=2.55,
        )
        step_labels = VGroup(
            MathTex("z", font_size=23, color=MUTED).next_to(
                step_axes.x_axis.get_end(), DOWN, buff=0.10
            ),
            MathTex(r"\hat{y}", font_size=23, color=MUTED).next_to(
                step_axes.y_axis.get_end(), LEFT, buff=0.10
            ),
        )
        step_panel = VGroup(step_axes, step_labels).move_to([3.65, -1.62, 0])
        curve = step_curve(step_axes, color=YELLOW)
        step_title = section_label("STEP ACTIVATION", YELLOW, font_size=15)
        step_title.next_to(step_panel, UP, buff=0.10)

        self.play(
            FadeOut(weight_note),
            FadeOut(normal_note),
            FadeOut(shift_amount),
            FadeOut(shift_arrow),
            FadeOut(shift_bg),
            FadeOut(shift_label),
            FadeOut(cap4),
            run_time=0.5,
        )
        self.play(
            Create(step_axes),
            FadeIn(step_labels),
            FadeIn(step_title),
            run_time=0.7,
        )
        self.play(Create(curve), run_time=1.0)
        cap5 = caption("The step function turns any real score into 0 or 1.")
        self.play(FadeIn(cap5), run_time=0.4)
        self.wait(1.2)

        probe = Dot(step_axes.c2p(-1.2, 0), radius=0.06, color=GREEN)
        probe_label = MathTex(r"z=-1.2\ \Rightarrow\ 0", font_size=20, color=GREEN)
        probe_label.next_to(probe, UP, buff=0.18)
        probe_label.shift(RIGHT * 0.25)
        self.play(FadeIn(probe), FadeIn(probe_label), run_time=0.5)
        self.wait(0.6)

        probe_target = Dot(step_axes.c2p(1.3, 1), radius=0.06, color=GREEN)
        probe_target_label = MathTex(
            r"z=1.3\ \Rightarrow\ 1", font_size=20, color=GREEN
        )
        probe_target_label.next_to(probe_target, DOWN, buff=0.14)
        self.play(
            Transform(probe, probe_target),
            Transform(probe_label, probe_target_label),
            run_time=1.0,
        )
        cap6 = caption("Ties go to class 1: the rule is z ≥ 0, not z > 0.")
        self.play(FadeOut(cap5), FadeIn(cap6), run_time=0.5)
        self.wait(3.0)

        self.play(
            FadeOut(
                VGroup(
                    header,
                    inputs,
                    input_tag,
                    arrow_a,
                    arrow_b,
                    arrow_c,
                    sum_box,
                    sum_tag,
                    step_box,
                    step_tag,
                    output,
                    output_tag,
                    rule,
                    forward,
                    score_calc,
                    prediction,
                    plane,
                    line,
                    w_arrow,
                    positive,
                    negative,
                    step_panel,
                    step_title,
                    curve,
                    probe,
                    probe_label,
                    cap6,
                )
            ),
            run_time=0.9,
        )
