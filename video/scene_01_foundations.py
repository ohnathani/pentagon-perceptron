"""Scene 1 - vectors, dot products, linear combinations, and the bias."""

from manim import *

import numpy as np

from components import (
    axes_labels,
    caption,
    chapter_header,
    make_axes,
    plot_point,
    section_label,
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


class Foundations(Scene):
    def construct(self):
        self.camera.background_color = BG

        # ------------------------------------------------------------------
        # Title card
        # ------------------------------------------------------------------
        title = Text(
            "PENTAGON",
            font=BODY_FONT,
            font_size=74,
            weight="BOLD",
            color=TEXT,
        )
        subtitle = Text(
            "Artificial Intelligence and the Perceptron",
            font=BODY_FONT,
            font_size=34,
            color=TEXT,
        )
        tagline = Text(
            "A Linear Algebra Explainer",
            font=BODY_FONT,
            font_size=22,
            color=MUTED,
        )
        card = VGroup(title, subtitle, tagline).arrange(DOWN, buff=0.34)
        self.play(FadeIn(title, shift=UP * 0.3), run_time=1.2)
        self.play(
            FadeIn(subtitle, shift=UP * 0.2),
            FadeIn(tagline, shift=UP * 0.15),
            run_time=1.0,
        )
        self.wait(3.0)
        self.play(FadeOut(card, shift=UP * 0.3), run_time=0.8)

        # ------------------------------------------------------------------
        # Header, plane, and the data table
        # ------------------------------------------------------------------
        header = chapter_header(1, "Linear Algebra Foundations")
        self.play(FadeIn(header), run_time=0.7)

        axes = make_axes(
            x_range=(-0.6, 3.4, 1),
            y_range=(-0.5, 3.0, 1),
            x_length=6.2,
            y_length=4.9,
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-3.55, -0.95, 0])
        self.play(Create(axes), FadeIn(labels), run_time=1.0)

        self._cap = None

        def say(text: str, run_time: float = 0.4):
            new = caption(text)
            if self._cap is None:
                self.play(FadeIn(new), run_time=run_time)
            else:
                self.play(FadeOut(self._cap), FadeIn(new), run_time=run_time)
            self._cap = new

        say("A data set is a list of examples. Each example has features.")
        self.wait(0.8)

        data_label = section_label("DATA AS VECTORS")
        data_label.move_to([3.55, 2.62, 0])
        table = MathTex(
            r"\begin{array}{cc|c}"
            r"x_1 & x_2 & y\\ \hline"
            r"0.6 & 0.8 & 0\\"
            r"2.0 & 1.5 & 1\\"
            r"2.6 & 0.9 & 0\\"
            r"1.1 & 2.3 & 1"
            r"\end{array}",
            font_size=31,
        )
        table.next_to(data_label, DOWN, buff=0.22)
        self.play(FadeIn(data_label), Write(table), run_time=1.2)
        self.wait(1.4)

        rows = [(0.6, 0.8, 0), (2.0, 1.5, 1), (2.6, 0.9, 0), (1.1, 2.3, 1)]
        dots = VGroup()
        for x1, x2, label in rows:
            dots.add(
                plot_point(
                    axes,
                    (x1, x2),
                    GREEN if label == 1 else RED,
                    radius=0.095,
                )
            )
        self.play(
            LaggedStart(*[FadeIn(d, scale=0.6) for d in dots], lag_ratio=0.30),
            run_time=2.0,
        )
        say("Plot the two features: each row becomes one point in the plane.")
        self.wait(2.0)

        # Keep only the sample x = (2, 1.5) and fade the table.
        self.play(
            FadeOut(data_label),
            FadeOut(table),
            FadeOut(VGroup(dots[0], dots[2], dots[3])),
            run_time=0.8,
        )
        dots[1].set_color(GREEN)
        self.wait(0.3)

        # ------------------------------------------------------------------
        # Input vector and its components
        # ------------------------------------------------------------------
        x_vec = np.array([2.0, 1.5])
        x_arrow = vector_arrow(axes, x_vec, GREEN, label=r"\mathbf{x}", label_size=34)
        x_dot = Dot(axes.c2p(*x_vec), radius=0.085, color=GREEN)
        x1_dash = DashedLine(
            axes.c2p(2, 0), axes.c2p(2, 1.5), color=GREEN, dash_length=0.09
        )
        x2_dash = DashedLine(
            axes.c2p(0, 1.5), axes.c2p(2, 1.5), color=GREEN, dash_length=0.09
        )
        x1_label = MathTex("x_1=2", font_size=23, color=GREEN)
        x1_label.next_to(axes.c2p(1, 0), DOWN, buff=0.20)
        x2_label = MathTex("x_2=1.5", font_size=23, color=GREEN)
        x2_label.next_to(axes.c2p(0, 1.5), LEFT, buff=0.14)

        self.play(GrowArrow(x_arrow[0]), FadeIn(x_dot), run_time=1.0)
        self.play(
            Create(x1_dash),
            Create(x2_dash),
            FadeIn(x1_label),
            FadeIn(x2_label),
            run_time=0.9,
        )
        say("A point with two features is a vector: an arrow from the origin.")
        self.wait(2.0)

        # ------------------------------------------------------------------
        # Notation panel and weight vector
        # ------------------------------------------------------------------
        notation_title = section_label("NOTATION")
        x_eq = MathTex(
            r"\mathbf{x}=\begin{bmatrix}x_1\\x_2\end{bmatrix}",
            font_size=34,
            color=GREEN,
        )
        w_eq = MathTex(
            r"\mathbf{w}=\begin{bmatrix}w_1\\w_2\end{bmatrix}",
            font_size=34,
            color=BLUE,
        )
        b_eq = MathTex(r"b \in \mathbb{R}", font_size=34, color=YELLOW)
        notation = VGroup(notation_title, x_eq, w_eq, b_eq).arrange(
            DOWN, aligned_edge=LEFT, buff=0.16
        )
        notation.move_to([3.55, 1.62, 0])
        self.play(FadeIn(notation, shift=LEFT * 0.2), run_time=0.8)

        w_vec = np.array([1.0, 0.5])
        w_arrow = vector_arrow(axes, w_vec, BLUE, label=r"\mathbf{w}", label_size=34)
        self.play(GrowArrow(w_arrow[0]), FadeIn(w_arrow[1]), run_time=1.0)
        say("The weights are a second vector: one coefficient per feature.")
        self.wait(2.0)

        # ------------------------------------------------------------------
        # Dot product, term by term
        # ------------------------------------------------------------------
        self.play(FadeOut(notation), run_time=0.4)
        dot_title = section_label("DOT PRODUCT").move_to([3.55, 1.55, 0])
        dot_line = MathTex(
            r"\mathbf{w}\cdot\mathbf{x}",
            r"=",
            r"(1)(2)",
            r"+",
            r"(0.5)(1.5)",
            font_size=33,
        )
        dot_line[2].set_color(YELLOW)
        dot_line[4].set_color(YELLOW)
        dot_line.next_to(dot_title, DOWN, buff=0.24)
        dot_line.set_x(3.55)

        dot_value = MathTex(
            r"=", r"2 + 0.75", r"=", r"2.75", font_size=33
        )
        dot_value[1].set_color(YELLOW)
        dot_value[3].set_color(GREEN)
        dot_value.next_to(dot_line, DOWN, buff=0.20)
        dot_value.set_x(3.55)

        self.play(FadeIn(dot_title), Write(dot_line), run_time=1.1)
        self.play(
            Indicate(dot_line[2], color=YELLOW, scale_factor=1.12),
            Indicate(x1_label, color=YELLOW, scale_factor=1.12),
            run_time=1.0,
        )
        say("Multiply matching components, then add the products.")
        self.play(
            Indicate(dot_line[4], color=YELLOW, scale_factor=1.12),
            Indicate(x2_label, color=YELLOW, scale_factor=1.12),
            run_time=1.0,
        )
        self.play(Write(dot_value), run_time=0.8)
        self.wait(1.2)

        # ------------------------------------------------------------------
        # Geometric reading: projection
        # ------------------------------------------------------------------
        dot_norm = float(w_vec @ x_vec) / float(w_vec @ w_vec)
        proj = dot_norm * w_vec
        proj_arrow = Arrow(
            axes.c2p(0, 0),
            axes.c2p(*proj),
            buff=0,
            color=BLUE,
            stroke_width=4,
            stroke_opacity=0.75,
            max_tip_length_to_length_ratio=0.14,
        )
        perp = DashedLine(
            axes.c2p(*x_vec),
            axes.c2p(*proj),
            color=MUTED,
            stroke_width=2,
            dash_length=0.08,
        )
        proj_label = MathTex(r"\mathrm{projection}", font_size=21, color=BLUE)
        proj_label.next_to(axes.c2p(*proj), DOWN, buff=0.16)
        angle_label = MathTex(r"\theta", font_size=24, color=MUTED)
        angle_label.move_to(axes.c2p(0.62, 0.36))

        self.play(Create(proj_arrow), Create(perp), FadeIn(proj_label), FadeIn(angle_label), run_time=1.2)
        say("Geometrically, the dot product measures how much x points along w.")
        self.wait(2.4)

        formula = MathTex(
            r"\mathbf{w}\cdot\mathbf{x}=\|\mathbf{w}\|\,\|\mathbf{x}\|\cos\theta",
            font_size=31,
            color=TEXT,
        )
        formula.move_to([3.55, -0.62, 0])
        self.play(Write(formula), run_time=0.9)
        self.wait(1.2)

        matrix_form = MathTex(
            r"z=\begin{bmatrix}w_1 & w_2\end{bmatrix}"
            r"\begin{bmatrix}x_1\\x_2\end{bmatrix}+b",
            font_size=34,
            color=TEXT,
        )
        matrix_form.move_to([3.55, -1.55, 0])
        self.play(Write(matrix_form), run_time=1.0)
        say("The same operation written as a matrix-vector product.")
        self.wait(1.4)

        # ------------------------------------------------------------------
        # Add the bias: the complete score
        # ------------------------------------------------------------------
        combo = MathTex(
            r"z",
            r"=",
            r"w_1x_1",
            r"+",
            r"w_2x_2",
            r"+",
            r"b",
            font_size=38,
        )
        combo[2].set_color(YELLOW)
        combo[4].set_color(YELLOW)
        combo[6].set_color(YELLOW)
        combo.move_to([3.55, 0.55, 0])
        b_value = MathTex(r"b=-0.5", font_size=28, color=YELLOW)
        b_value.next_to(combo, DOWN, buff=0.16)

        self.play(
            FadeOut(dot_title),
            FadeOut(dot_line),
            FadeOut(dot_value),
            FadeOut(formula),
            FadeOut(matrix_form),
            run_time=0.5,
        )
        combo.move_to([3.55, 0.45, 0])
        self.play(Write(combo), run_time=0.9)
        self.play(FadeIn(b_value, shift=UP * 0.1), run_time=0.5)
        say("The bias is added after the weighted sum. It does not depend on x.")
        self.wait(0.6)

        z_value = MathTex(
            r"z=2.75-0.5=2.25",
            font_size=31,
            color=TEXT,
        )
        z_value.next_to(b_value, DOWN, buff=0.22)
        self.play(Write(z_value), run_time=0.7)
        self.wait(1.5)

        # A compact takeaway block replaces the detailed arithmetic.
        takeaway = VGroup(
            section_label("THE LINEAR SCORE"),
            MathTex(
                r"z=\mathbf{w}\cdot\mathbf{x}+b",
                font_size=38,
                color=TEXT,
            ),
            Text(
                "A weighted sum of the features, shifted by b.",
                font=BODY_FONT,
                font_size=20,
                color=MUTED,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        takeaway.move_to([3.55, -0.95, 0])
        self.play(
            FadeOut(combo),
            FadeOut(b_value),
            FadeOut(z_value),
            FadeOut(formula),
            run_time=0.5,
        )
        self.play(FadeIn(takeaway, shift=UP * 0.12), run_time=0.9)
        say("This single number is the linear score used by the perceptron.")
        self.wait(5.2)

        everything = VGroup(
            header,
            plane,
            dots[1],
            x_arrow,
            x_dot,
            x1_dash,
            x2_dash,
            x1_label,
            x2_label,
            w_arrow,
            proj_arrow,
            perp,
            proj_label,
            angle_label,
            takeaway,
            self._cap,
        )
        self.play(FadeOut(everything), run_time=0.9)
