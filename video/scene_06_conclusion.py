"""Scene 6 - what the experiments showed and the closing sentence."""

from manim import *

from components import bullet_list, chapter_header, section_label
from styles import (
    BG,
    BLUE,
    BODY_FONT,
    GREEN,
    GRID,
    MUTED,
    RED,
    TEAL,
    TEXT,
    YELLOW,
)


class Conclusion(Scene):
    def construct(self):
        self.camera.background_color = BG
        header = chapter_header(6, "Conclusion")
        self.play(FadeIn(header), run_time=0.7)

        # ------------------------------------------------------------------
        # Concepts (left) and verified results (right)
        # ------------------------------------------------------------------
        heading_left = section_label("THE MATHEMATICAL FOUNDATION")
        heading_left.move_to([-6.55, 2.35, 0])
        heading_left.set_x(-6.85 + heading_left.width / 2)

        bullets = bullet_list(
            [
                "A data point is a vector of features.",
                "Weights are coefficients on those features.",
                "The dot product produces a linear score.",
                "The bias shifts the decision boundary.",
                "Separability decides what one perceptron can learn.",
            ],
            font_size=23,
            buff=0.24,
        )
        bullets.next_to(heading_left, DOWN, aligned_edge=LEFT, buff=0.26)

        self.play(FadeIn(heading_left), run_time=0.5)
        self.play(
            LaggedStart(
                *[FadeIn(row, shift=RIGHT * 0.15) for row in bullets],
                lag_ratio=0.22,
            ),
            run_time=2.8,
        )
        self.wait(2.0)

        results = [
            ("AND gate", "100%", GREEN),
            ("Synthetic · train / test", "100% / 100%", GREEN),
            ("XOR · one perceptron", "50%", RED),
            ("XOR · 2→8→8→2 MLP", "100%", GREEN),
            ("MNIST · 784→128→64→10", "97.98% test", YELLOW),
        ]
        labels_col = VGroup(
            *[
                Text(name, font=BODY_FONT, font_size=20, color=TEXT)
                for name, _, _ in results
            ]
        )
        scores_col = VGroup(
            *[
                Text(value, font=BODY_FONT, font_size=20, color=color)
                for _, value, color in results
            ]
        )
        labels_col.arrange(DOWN, aligned_edge=LEFT, buff=0.26)
        scores_col.arrange(DOWN, aligned_edge=RIGHT, buff=0.26)

        card_left, card_right = 1.35, 6.55
        for label, score in zip(labels_col, scores_col):
            label.set_x(card_left + label.width / 2)
            score.set_x(card_right - score.width / 2)
            score.set_y(label.get_center()[1])

        rows = VGroup(labels_col, scores_col)
        rows.move_to([3.95, 0.10, 0])

        frame = RoundedRectangle(
            corner_radius=0.12,
            width=(card_right - card_left) + 0.6,
            height=labels_col.height + 0.7,
            stroke_color=GRID,
            stroke_width=1.5,
            fill_color=GRID,
            fill_opacity=0.18,
        )
        frame.move_to(rows)

        heading_right = section_label("VERIFIED RESULTS")
        heading_right.next_to(frame, UP, aligned_edge=LEFT, buff=0.18)

        self.play(FadeIn(heading_right), run_time=0.5)
        self.play(
            FadeIn(frame),
            LaggedStart(*[FadeIn(row) for row in rows], lag_ratio=0.18),
            run_time=1.8,
        )
        self.wait(3.0)

        takeaway = Text(
            "One perceptron draws one straight boundary; separability decides whether it can fit.",
            font=BODY_FONT,
            font_size=24,
            color=MUTED,
        )
        takeaway.set_width(13.0)
        takeaway.move_to([0, -2.65, 0])
        self.play(FadeIn(takeaway, shift=UP * 0.10), run_time=0.9)
        self.wait(2.8)

        # ------------------------------------------------------------------
        # Limits, extensions, and the three regimes
        # ------------------------------------------------------------------
        self.play(
            FadeOut(
                VGroup(
                    bullets,
                    heading_left,
                    frame,
                    rows,
                    heading_right,
                    takeaway,
                )
            ),
            run_time=0.7,
        )

        limits_heading = section_label("WHAT THE EXPERIMENTS REVEAL")
        limits_heading.move_to([-6.55, 2.55, 0])
        limits_heading.set_x(-6.85 + limits_heading.width / 2)

        limits = bullet_list(
            [
                "One perceptron draws one straight boundary.",
                "AND and the synthetic data are separable, so training stops.",
                "XOR is not separable: the mistakes never reach zero.",
                "A nonlinear hidden layer bends the space and solves XOR.",
                "The MLP keeps the same linear-algebra operations at its core.",
            ],
            font_size=21,
            buff=0.26,
        )
        limits.next_to(limits_heading, DOWN, aligned_edge=LEFT, buff=0.28)

        self.play(FadeIn(limits_heading), run_time=0.5)
        self.play(
            LaggedStart(
                *[FadeIn(row, shift=RIGHT * 0.15) for row in limits],
                lag_ratio=0.20,
            ),
            run_time=3.0,
        )
        self.wait(2.2)

        regimes_title = section_label("THREE REGIMES", YELLOW)
        regimes_title.move_to([4.35, 1.55, 0])
        regimes = VGroup(
            VGroup(
                Text("separable", font=BODY_FONT, font_size=21, color=GREEN),
                MathTex(r"\Rightarrow", font_size=24, color=MUTED),
                Text("converges", font=BODY_FONT, font_size=21, color=GREEN),
            ).arrange(RIGHT, buff=0.20),
            VGroup(
                Text("not separable", font=BODY_FONT, font_size=21, color=RED),
                MathTex(r"\Rightarrow", font_size=24, color=MUTED),
                Text("cycles", font=BODY_FONT, font_size=21, color=RED),
            ).arrange(RIGHT, buff=0.20),
            VGroup(
                Text("nonlinear", font=BODY_FONT, font_size=21, color=YELLOW),
                MathTex(r"\Rightarrow", font_size=24, color=MUTED),
                Text("hidden layers solve it", font=BODY_FONT, font_size=21, color=TEAL),
            ).arrange(RIGHT, buff=0.20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.34)
        regimes.next_to(regimes_title, DOWN, aligned_edge=LEFT, buff=0.28)
        regimes.set_x(4.35)
        regimes_frame = RoundedRectangle(
            corner_radius=0.12,
            width=regimes.width + 0.6,
            height=regimes.height + 0.8,
            stroke_color=GRID,
            stroke_width=1.5,
            fill_color=GRID,
            fill_opacity=0.18,
        )
        regimes_frame.move_to(VGroup(regimes_title, regimes))
        regimes_frame.set_z_index(-1)

        self.play(FadeIn(regimes_title), FadeIn(regimes_frame), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(row, shift=RIGHT * 0.12) for row in regimes], lag_ratio=0.3),
            run_time=1.8,
        )
        cap = Text(
            "The dot product stays; the data changes.",
            font=BODY_FONT,
            font_size=19,
            color=MUTED,
        )
        cap.next_to(regimes_frame, DOWN, buff=0.24)
        self.play(FadeIn(cap), run_time=0.6)
        self.wait(3.2)

        # ------------------------------------------------------------------
        # Closing sentence
        # ------------------------------------------------------------------
        closing_text = (
            "Linear algebra provides the mathematical foundation for "
            "representing data, learning relationships, and making predictions."
        )
        closing = Text(
            closing_text,
            font=BODY_FONT,
            font_size=32,
            color=TEXT,
            line_spacing=1.2,
        )
        closing.set_width(12.4)
        closing.move_to([0, -2.45, 0])

        closing_frame = RoundedRectangle(
            corner_radius=0.16,
            width=12.9,
            height=closing.height + 0.72,
            stroke_color=BLUE,
            stroke_width=2,
            fill_color=BLUE,
            fill_opacity=0.06,
        )
        closing_frame.move_to(closing)

        self.play(
            FadeOut(VGroup(limits, limits_heading, regimes_title, regimes, regimes_frame, cap)),
            run_time=0.7,
        )
        self.play(
            FadeIn(closing_frame, shift=UP * 0.15),
            FadeIn(closing, shift=UP * 0.15),
            run_time=1.8,
        )
        self.wait(8.0)
        self.play(FadeOut(VGroup(header, closing_frame, closing)), run_time=1.0)
