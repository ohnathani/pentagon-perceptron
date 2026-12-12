"""Scene 4 - the three required experiments: AND, synthetic data, XOR."""

from manim import *

import numpy as np

from components import (
    axes_labels,
    boundary_line,
    caption,
    chapter_header,
    make_axes,
    plot_point,
    section_label,
    stat_card,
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

from project_data import load_perceptron_experiments


class ExperimentAND(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = load_perceptron_experiments()["and"]
        X, y = data["X"], data["y"]
        states = data["states"]
        mistakes = data["mistakes"]

        header = chapter_header(4, "Three Experiments")
        subtitle = Text(
            "1 · AND gate", font=BODY_FONT, font_size=29, color=YELLOW
        )
        subtitle.next_to(header, DOWN, aligned_edge=LEFT, buff=0.30)
        self.play(FadeIn(header), FadeIn(subtitle), run_time=0.8)

        axes = make_axes(
            x_range=(-0.45, 1.55, 1),
            y_range=(-0.45, 1.55, 1),
            x_length=4.9,
            y_length=4.7,
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-3.75, -1.10, 0])
        self.play(Create(axes), FadeIn(labels), run_time=0.8)

        dots = VGroup()
        for xi, yi in zip(X, y):
            color = GREEN if yi == 1 else RED
            dots.add(plot_point(axes, xi, color, radius=0.115))
        tags = VGroup()
        for xi, yi in zip(X, y):
            tag = MathTex(
                rf"({int(xi[0])},{int(xi[1])})",
                font_size=21,
                color=MUTED,
            )
            tag.next_to(axes.c2p(*xi), DOWN if yi == 0 else UP, buff=0.14)
            tags.add(tag)

        self.play(
            LaggedStart(*[FadeIn(d, scale=0.6) for d in dots], lag_ratio=0.16),
            run_time=1.0,
        )
        self.play(FadeIn(tags), run_time=0.6)
        cap = caption("The AND gate labels only (1,1) as positive.")
        self.play(FadeIn(cap), run_time=0.4)
        self.wait(1.2)

        table_title = section_label("TRUTH TABLE", MUTED, font_size=15)
        table = MathTex(
            r"\begin{array}{cc|c}"
            r"x_1 & x_2 & y\\ \hline"
            r"0 & 0 & 0\\"
            r"0 & 1 & 0\\"
            r"1 & 0 & 0\\"
            r"1 & 1 & 1"
            r"\end{array}",
            font_size=29,
        )
        table_group = VGroup(table_title, table).arrange(
            DOWN, aligned_edge=LEFT, buff=0.14
        )
        table_group.move_to([3.20, 2.30, 0])
        self.play(FadeIn(table_title), Write(table), run_time=1.2)
        self.wait(1.2)

        # The boundary enters the visible region at epoch 5.
        cap2 = caption("An epoch is one full pass over the four examples.")
        self.play(FadeOut(cap), FadeIn(cap2), run_time=0.5)
        self.wait(1.8)
        cap2b = caption("From epoch 5 the boundary is visible; earlier lines lie outside this view.")
        self.play(FadeOut(cap2), FadeIn(cap2b), run_time=0.5)
        self.wait(1.4)
        line = boundary_line(
            axes, states[4][0], states[4][1], color=YELLOW, stroke_width=4
        )
        epoch_text = MathTex(r"\mathrm{epoch}\ 5", font_size=25, color=YELLOW)
        epoch_text.move_to([3.20, 1.18, 0])
        self.play(Create(line), FadeIn(epoch_text), run_time=1.2)
        self.wait(1.2)

        for epoch_index, epoch_name in ((5, 6), (6, 7)):
            new_line = boundary_line(
                axes, states[epoch_index][0], states[epoch_index][1], color=YELLOW
            )
            new_line.set_stroke(width=4)
            new_epoch = MathTex(
                rf"\mathrm{{epoch}}\ {epoch_name}", font_size=25, color=YELLOW
            )
            new_epoch.move_to([3.20, 1.18, 0])
            self.play(
                Transform(line, new_line),
                Transform(epoch_text, new_epoch),
                run_time=1.7,
            )
            self.wait(1.6)

        final_epoch = MathTex(
            r"\mathrm{epoch}\ 8:\ 0\ \mathrm{mistakes}",
            font_size=24,
            color=GREEN,
        )
        final_epoch.move_to([3.20, 1.18, 0])
        self.play(
            Transform(epoch_text, final_epoch),
            Indicate(line, color=GREEN, scale_factor=1.0),
            run_time=0.9,
        )
        self.wait(1.0)

        final_box = stat_card(
            "FINAL RESULT",
            [
                "8 epochs · 0 final mistakes",
                "training accuracy 100%",
                "w = (1.0, 0.5), b = -1.5",
                "predictions (0,0,0,1) = labels ✓",
            ],
            width=4.35,
            font_size=20,
        )
        final_box.move_to([3.20, -0.05, 0])
        self.play(FadeIn(final_box, shift=UP * 0.12), run_time=0.9)
        self.wait(1.0)

        # Tie at (1,1): the last score is exactly zero.
        cap3 = caption("At (1,1) the score is exactly 0; the z ≥ 0 tie rule keeps class 1.")
        self.play(
            FadeOut(cap2b),
            FadeIn(cap3),
            Indicate(dots[3][0], color=GREEN, scale_factor=1.5),
            run_time=1.1,
        )
        self.wait(2.4)

        # Mistake count per epoch: actual history.
        chart = make_axes(
            x_range=(0, 8.5, 1),
            y_range=(0, 3.5, 1),
            x_length=3.9,
            y_length=1.55,
        )
        chart.move_to([3.20, -2.30, 0])
        chart_title = section_label("MISTAKES PER EPOCH", MUTED, font_size=14)
        chart_title.next_to(chart, UP, buff=0.06)
        bars = VGroup()
        for index, count in enumerate(mistakes, start=1):
            height = chart.c2p(0, count)[1] - chart.c2p(0, 0)[1]
            bar = Rectangle(
                width=0.24,
                height=max(height, 0.025),
                stroke_width=0,
                fill_color=GREEN if count == 0 else RED,
                fill_opacity=0.80,
            )
            bar.move_to(chart.c2p(index + 0.0, count / 2.0))
            bars.add(bar)
        self.play(FadeIn(chart_title), Create(chart), run_time=0.7)
        self.play(
            LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in bars], lag_ratio=0.12),
            run_time=1.6,
        )
        self.wait(2.2)

        self.play(
            FadeOut(
                VGroup(
                    header,
                    subtitle,
                    plane,
                    dots,
                    tags,
                    table_group,
                    line,
                    epoch_text,
                    final_box,
                    chart,
                    chart_title,
                    bars,
                    cap3,
                )
            ),
            run_time=0.9,
        )


class ExperimentSynthetic(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = load_perceptron_experiments()["linear"]

        header = chapter_header(4, "Three Experiments")
        subtitle = Text(
            "2 · Synthetic linearly separable data",
            font=BODY_FONT,
            font_size=27,
            color=YELLOW,
        )
        subtitle.next_to(header, DOWN, aligned_edge=LEFT, buff=0.30)
        self.play(FadeIn(header), FadeIn(subtitle), run_time=0.8)

        axes = make_axes(
            x_range=(-2.2, 2.2, 1),
            y_range=(-2.2, 2.2, 1),
            x_length=5.1,
            y_length=5.1,
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-3.80, -0.95, 0])
        self.play(Create(axes), FadeIn(labels), run_time=0.8)

        train_dots = VGroup()
        for xi, yi in zip(data["X_train"], data["y_train"]):
            train_dots.add(
                Dot(
                    axes.c2p(*xi),
                    radius=0.034,
                    color=GREEN if yi == 1 else RED,
                    fill_opacity=0.82,
                    stroke_width=0,
                )
            )
        test_marks = VGroup()
        for xi, yi in zip(data["X_test"], data["y_test"]):
            test_marks.add(
                Square(
                    side_length=0.082,
                    stroke_color=GREEN if yi == 1 else RED,
                    stroke_width=1.5,
                    fill_opacity=0.0,
                ).move_to(axes.c2p(*xi))
            )

        self.play(
            LaggedStart(*[FadeIn(d) for d in train_dots], lag_ratio=0.004),
            run_time=2.2,
        )
        self.play(
            LaggedStart(*[FadeIn(s) for s in test_marks], lag_ratio=0.008),
            run_time=1.2,
        )
        cap = caption("300 points generated with a known separating line; 240 train, 60 test.")
        self.play(FadeIn(cap), run_time=0.5)
        self.wait(2.2)

        legend = VGroup(
            VGroup(
                Dot(radius=0.055, color=GREEN),
                Text("class 1 · train", font=BODY_FONT, font_size=17, color=MUTED),
            ).arrange(RIGHT, buff=0.12),
            VGroup(
                Dot(radius=0.055, color=RED),
                Text("class 0 · train", font=BODY_FONT, font_size=17, color=MUTED),
            ).arrange(RIGHT, buff=0.12),
            VGroup(
                Square(side_length=0.11, stroke_color=GREEN, stroke_width=1.5),
                Text("held-out test", font=BODY_FONT, font_size=17, color=MUTED),
            ).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend.move_to([3.35, 2.15, 0])
        self.play(FadeIn(legend), run_time=0.6)

        info = stat_card(
            "DATASET",
            ["300 points", "240 train / 60 test", "margin 0.4 · seed 42"],
            width=4.35,
            font_size=20,
        )
        info.move_to([3.35, 0.65, 0])
        self.play(FadeIn(info, shift=UP * 0.10), run_time=0.8)
        self.wait(1.6)

        # Unique boundary states from the first epoch (actual replay).
        trace = []
        for weights, bias, step, _index, mistake_count in data["sample_trace"]:
            if np.linalg.norm(weights) < 0.05:
                continue
            if trace and np.allclose(weights, trace[-1][0]) and np.isclose(bias, trace[-1][1]):
                continue
            trace.append((weights.copy(), float(bias), int(mistake_count), int(step)))
        trace = trace[:8]

        cap2 = caption("Each correction rotates or shifts the line; eight mistakes occur in epoch 1.")
        self.play(FadeOut(cap), FadeIn(cap2), run_time=0.5)

        first_weights, first_bias, first_mistakes, first_step = trace[0]
        line = boundary_line(
            axes, first_weights, first_bias, color=YELLOW, stroke_width=4
        )
        trace_label = MathTex(
            rf"\mathrm{{mistake}}\ {first_mistakes},\ \mathrm{{sample}}\ {first_step}",
            font_size=21,
            color=YELLOW,
        )
        trace_label.move_to([3.35, -1.05, 0])
        self.play(Create(line), FadeIn(trace_label), run_time=1.0)
        self.wait(0.8)

        for weights, bias, mistake_count, step in trace[1:]:
            new_line = boundary_line(
                axes, weights, bias, color=YELLOW, stroke_width=4
            )
            new_label = MathTex(
                rf"\mathrm{{mistake}}\ {mistake_count},\ \mathrm{{sample}}\ {step}",
                font_size=21,
                color=YELLOW,
            )
            new_label.move_to([3.35, -1.05, 0])
            self.play(
                Transform(line, new_line),
                Transform(trace_label, new_label),
                run_time=1.1,
            )
            self.wait(0.70)

        epoch2 = MathTex(
            r"\mathrm{epoch}\ 2:\ 0\ \mathrm{mistakes}\ \Rightarrow\ \mathrm{stop}",
            font_size=20,
            color=GREEN,
        )
        epoch2.move_to([3.35, -1.05, 0])
        self.play(
            Transform(trace_label, epoch2),
            Indicate(line, color=GREEN, scale_factor=1.0),
            run_time=0.9,
        )
        self.wait(1.0)

        stats = stat_card(
            "FINAL RESULT",
            [
                "2 epochs · 0 final mistakes",
                "train accuracy 100%",
                "test accuracy 100%",
                "w = (0.2526, 0.3265), b = 0.0",
            ],
            width=4.35,
            font_size=20,
        )
        stats.move_to([3.35, -2.20, 0])
        self.play(FadeIn(stats, shift=UP * 0.12), run_time=1.0)
        cap_test = caption("All 60 held-out points fall on the correct side of the final line.")
        self.play(
            FadeOut(cap2),
            FadeIn(cap_test),
            Indicate(test_marks, color=GREEN, scale_factor=1.12),
            run_time=1.4,
        )
        self.wait(2.4)

        cap3 = caption("The perceptron finds a separating line, not necessarily a maximum-margin one.")
        self.play(FadeOut(cap_test), FadeIn(cap3), run_time=0.5)
        self.wait(3.4)

        self.play(
            FadeOut(
                VGroup(
                    header,
                    subtitle,
                    plane,
                    train_dots,
                    test_marks,
                    legend,
                    info,
                    line,
                    trace_label,
                    stats,
                    cap3,
                )
            ),
            run_time=0.9,
        )


class ExperimentXOR(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = load_perceptron_experiments()["xor"]
        X, y = data["X"], data["y"]

        header = chapter_header(4, "Three Experiments")
        subtitle = Text(
            "3 · XOR: not linearly separable",
            font=BODY_FONT,
            font_size=27,
            color=YELLOW,
        )
        subtitle.next_to(header, DOWN, aligned_edge=LEFT, buff=0.30)
        self.play(FadeIn(header), FadeIn(subtitle), run_time=0.8)

        axes = make_axes(
            x_range=(-0.45, 1.45, 1),
            y_range=(-0.45, 1.45, 1),
            x_length=4.8,
            y_length=4.7,
        )
        labels = axes_labels(axes)
        plane = VGroup(axes, labels).move_to([-3.80, -1.05, 0])
        self.play(Create(axes), FadeIn(labels), run_time=0.8)

        dots = VGroup()
        for xi, yi in zip(X, y):
            dots.add(
                plot_point(
                    axes,
                    xi,
                    GREEN if yi == 1 else RED,
                    radius=0.12,
                )
            )
        tags = VGroup()
        for xi, yi in zip(X, y):
            tag = MathTex(
                rf"({int(xi[0])},{int(xi[1])})",
                font_size=21,
                color=MUTED,
            )
            tag.next_to(axes.c2p(*xi), DOWN if yi == 0 else UP, buff=0.14)
            tags.add(tag)
        self.play(
            LaggedStart(*[FadeIn(d, scale=0.6) for d in dots], lag_ratio=0.18),
            run_time=1.0,
        )
        self.play(FadeIn(tags), run_time=0.5)

        table_title = section_label("TRUTH TABLE", MUTED, font_size=15)
        table = MathTex(
            r"\begin{array}{cc|c}"
            r"x_1 & x_2 & y\\ \hline"
            r"0 & 0 & 0\\"
            r"0 & 1 & 1\\"
            r"1 & 0 & 1\\"
            r"1 & 1 & 0"
            r"\end{array}",
            font_size=28,
        )
        table_group = VGroup(table_title, table).arrange(
            DOWN, aligned_edge=LEFT, buff=0.14
        )
        table_group.move_to([3.20, 2.25, 0])
        self.play(FadeIn(table_title), Write(table), run_time=1.1)
        cap = caption("Opposite corners share a label: the classes alternate.")
        self.play(FadeIn(cap), run_time=0.4)
        self.wait(1.4)

        # Try three different lines; compute which corners each one misses.
        candidate_specs = [
            (np.array([1.0, 0.0]), -0.5),
            (np.array([0.0, 1.0]), -0.5),
            (np.array([1.0, 1.0]), -1.25),
        ]
        candidates = []
        for weights, bias in candidate_specs:
            scores = X @ weights + bias
            predicted = (scores >= 0).astype(int)
            wrong = np.flatnonzero(predicted != y)
            assert len(wrong) > 0, "candidate line must leave a mistake"
            line = boundary_line(axes, weights, bias, color=YELLOW, stroke_width=4)
            candidates.append((line, int(wrong[0])))

        candidate = candidates[0][0]
        cap2 = caption("Try a vertical line, a horizontal line, then a diagonal.")
        self.play(FadeOut(cap), FadeIn(cap2), run_time=0.4)
        self.play(Create(candidate), run_time=0.8)
        self.play(Circumscribe(dots[candidates[0][1]], color=RED, run_time=0.9))
        self.wait(0.5)
        for new_candidate, wrong_index in candidates[1:]:
            self.play(Transform(candidate, new_candidate), run_time=1.0)
            self.play(Circumscribe(dots[wrong_index], color=RED, run_time=0.9))
            self.wait(0.4)

        cap3 = caption("Every straight line misclassifies at least one corner.")
        self.play(FadeOut(cap2), FadeIn(cap3), run_time=0.4)
        self.wait(0.8)

        # Impossibility inequalities.
        proof = VGroup(
            section_label("WHY NO LINE CAN WORK", RED, font_size=15),
            MathTex(
                r"b<0,\qquad w_2+b\ge 0",
                font_size=24,
                color=TEXT,
            ),
            MathTex(
                r"w_1+b\ge 0,\qquad w_1+w_2+b<0",
                font_size=24,
                color=TEXT,
            ),
            MathTex(
                r"\Rightarrow\ -2b\le w_1+w_2<-b",
                font_size=26,
                color=YELLOW,
            ),
            MathTex(
                r"\Rightarrow\ b\ge 0,\ \text{contradicting } b<0",
                font_size=22,
                color=RED,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        proof.move_to([3.20, 0.90, 0])

        self.play(FadeOut(candidate), FadeOut(table_group), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(p) for p in proof], lag_ratio=0.28),
            run_time=1.8,
        )
        cap4 = caption("The four labels impose contradictory inequalities: no weights and bias satisfy them.")
        self.play(FadeOut(cap3), FadeIn(cap4), run_time=0.5)
        self.wait(2.2)

        conv_note = VGroup(
            Text(
                "Convergence theorem: separable ⇒ finite mistakes.",
                font=BODY_FONT,
                font_size=18,
                color=TEXT,
            ),
            Text(
                "Not separable: no guarantee, so it cycles.",
                font=BODY_FONT,
                font_size=18,
                color=MUTED,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        conv_note.next_to(proof, DOWN, buff=0.30, aligned_edge=LEFT)
        self.play(FadeIn(conv_note, shift=UP * 0.08), run_time=1.0)
        self.wait(3.4)

        # Actual training behaviour.
        self.play(FadeOut(proof), FadeOut(conv_note), run_time=0.6)
        cap_train = caption("Training on XOR: the mistake count keeps oscillating.")
        self.play(FadeOut(cap4), FadeIn(cap_train), run_time=0.5)
        chart_axes = make_axes(
            x_range=(0, 200, 50),
            y_range=(0, 4.5, 1),
            x_length=5.3,
            y_length=2.0,
        )
        chart_axes.move_to([3.20, -0.55, 0])
        chart_title = section_label("MISTAKES PER EPOCH · NEVER REACHES ZERO", RED, font_size=14)
        chart_title.next_to(chart_axes, UP, buff=0.08)
        mistakes = data["mistakes"]
        graph = chart_axes.plot_line_graph(
            x_values=list(range(1, len(mistakes) + 1)),
            y_values=mistakes,
            add_vertex_dots=False,
            line_color=RED,
            stroke_width=2.2,
        )
        chart_x = Text("epoch", font=BODY_FONT, font_size=16, color=MUTED)
        chart_x.next_to(chart_axes.x_axis.get_end(), DOWN, buff=0.10)
        chart_y = Text("mistakes", font=BODY_FONT, font_size=16, color=MUTED)
        chart_y.next_to(chart_axes.y_axis.get_end(), LEFT, buff=0.08)

        self.play(FadeIn(chart_title), Create(chart_axes), FadeIn(chart_x), FadeIn(chart_y), run_time=0.9)
        self.play(Create(graph), run_time=3.4)
        self.wait(3.8)

        stats = stat_card(
            "FINAL RESULT",
            [
                "200 epochs · accuracy 50%",
                "minimum mistakes 1 · zero-mistake epochs 0",
                "w = (-0.1, 0.0), b = -0.2",
            ],
            width=5.0,
            font_size=18,
        )
        stats.move_to([3.20, -2.62, 0])
        self.play(FadeIn(stats, shift=UP * 0.10), run_time=0.9)
        cap5 = caption("Every epoch still makes 1–4 mistakes; the count never reaches zero.")
        self.play(FadeOut(cap_train), FadeIn(cap5), run_time=0.5)
        self.wait(4.6)

        self.play(
            FadeOut(
                VGroup(
                    header,
                    subtitle,
                    plane,
                    dots,
                    tags,
                    chart_axes,
                    chart_title,
                    chart_x,
                    chart_y,
                    graph,
                    stats,
                    cap5,
                )
            ),
            run_time=0.9,
        )
