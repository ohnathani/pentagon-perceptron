"""Scene 5 - the MLP extension, nonlinearity, and verified results."""

from manim import *

from components import (
    axes_labels,
    caption,
    chapter_header,
    make_axes,
    network_diagram,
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
    PURPLE,
    RED,
    TEAL,
    TEXT,
    YELLOW,
)

from project_data import load_xor_mlp, xor_boundary_paths


class MLPExtension(Scene):
    def construct(self):
        self.camera.background_color = BG
        data = load_xor_mlp()
        model = data["model"]

        header = chapter_header(5, "Extension: Neural Networks")
        self.play(FadeIn(header), run_time=0.7)

        # ------------------------------------------------------------------
        # Network diagram
        # ------------------------------------------------------------------
        network = network_diagram(
            [2, 8, 8, 2],
            x_positions=[-4.0, -1.3, 1.4, 4.1],
            node_radius=0.14,
            node_gap=0.42,
            colors=[TEAL, BLUE, PURPLE, GREEN],
        )
        network.scale(0.82).move_to([-2.70, 1.62, 0])

        self.play(Create(network[0]), run_time=1.3)
        self.play(
            LaggedStart(*[FadeIn(layer) for layer in network[1:]], lag_ratio=0.28),
            run_time=1.4,
        )

        layer_labels = VGroup()
        names = ["input\n2", "hidden\n8", "hidden\n8", "output\n2"]
        for layer, name in zip(network[1:], names):
            label = Text(
                name,
                font=BODY_FONT,
                font_size=16,
                color=MUTED,
                line_spacing=1.0,
            )
            label.next_to(layer, DOWN, buff=0.20)
            layer_labels.add(label)
        self.play(FadeIn(layer_labels), run_time=0.7)

        forward_cap = caption("The MLP stacks linear layers, with a nonlinearity between them.")
        self.play(FadeIn(forward_cap), run_time=0.4)
        self.wait(1.2)

        # ------------------------------------------------------------------
        # Forward-pass equations, one layer at a time
        # ------------------------------------------------------------------
        equations = VGroup(
            MathTex(r"\mathbf{z}^{(1)}=\mathbf{x}W^{(1)}+\mathbf{b}^{(1)}", font_size=24),
            MathTex(r"\mathbf{a}^{(1)}=\mathrm{ReLU}(\mathbf{z}^{(1)})", font_size=24),
            MathTex(r"\mathbf{z}^{(2)}=\mathbf{a}^{(1)}W^{(2)}+\mathbf{b}^{(2)}", font_size=24),
            MathTex(r"\mathbf{a}^{(2)}=\mathrm{ReLU}(\mathbf{z}^{(2)})", font_size=24),
            MathTex(r"\mathbf{z}^{(3)}=\mathbf{a}^{(2)}W^{(3)}+\mathbf{b}^{(3)}", font_size=24),
            MathTex(r"\mathbf{p}=\mathrm{softmax}(\mathbf{z}^{(3)})", font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        equations.move_to([3.85, 1.55, 0])

        for index, equation in enumerate(equations):
            layer = network[1 + min(index // 2 + 1, 3)]
            self.play(
                Write(equation),
                Indicate(layer, color=YELLOW, scale_factor=1.16),
                run_time=0.9,
            )
            self.wait(0.55)

        dims = section_label(
            "row-vector convention (models/mlp.py)",
            MUTED,
            font_size=14,
        )
        dims.next_to(equations, DOWN, buff=0.14, aligned_edge=LEFT)
        shapes = VGroup(
            MathTex(
                r"\mathbf{x}:1{\times}2\qquad W^{(1)}:2{\times}8",
                font_size=18,
                color=MUTED,
            ),
            MathTex(
                r"W^{(2)}:8{\times}8\qquad W^{(3)}:8{\times}2",
                font_size=18,
                color=MUTED,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        shapes.next_to(dims, DOWN, buff=0.10, aligned_edge=LEFT)
        self.play(FadeIn(dims), FadeIn(shapes), run_time=0.9)

        softmax_note = Text(
            "softmax → class probabilities",
            font=BODY_FONT,
            font_size=17,
            color=YELLOW,
        )
        softmax_note.next_to(shapes, DOWN, buff=0.18, aligned_edge=LEFT)
        self.play(FadeIn(softmax_note, shift=UP * 0.08), run_time=0.8)

        params = MathTex(
            r"2(8)+8+8(8)+8+8(2)+2=114",
            font_size=19,
            color=YELLOW,
        )
        params.next_to(softmax_note, DOWN, buff=0.18, aligned_edge=LEFT)
        example = Text(
            r"x=(0,0) → P(0)=0.9978",
            font=BODY_FONT,
            font_size=16,
            color=MUTED,
        )
        example.next_to(params, DOWN, buff=0.14, aligned_edge=LEFT)
        self.play(FadeIn(params), run_time=0.8)
        self.play(FadeIn(example), run_time=0.7)
        cap_bp = caption("Cross-entropy loss; backpropagation supplies the gradients.")
        self.play(FadeOut(forward_cap), FadeIn(cap_bp), run_time=0.5)
        self.wait(2.2)

        cap_depth = caption("Every layer is a matrix product plus a bias; ReLU acts elementwise.")
        self.play(FadeOut(cap_bp), FadeIn(cap_depth), run_time=0.5)
        self.wait(3.0)

        # ------------------------------------------------------------------
        # ReLU and why nonlinearity matters
        # ------------------------------------------------------------------
        relu_axes = make_axes(
            x_range=(-3.0, 3.0, 1),
            y_range=(-0.5, 3.0, 1),
            x_length=3.8,
            y_length=2.35,
        )
        relu_axes.move_to([-4.85, -2.20, 0])
        relu_labels = VGroup(
            MathTex("z", font_size=20, color=MUTED).next_to(
                relu_axes.x_axis.get_end(), DOWN, buff=0.08
            ),
            MathTex(r"\mathrm{ReLU}(z)", font_size=20, color=MUTED).next_to(
                relu_axes.y_axis.get_end(), LEFT, buff=0.08
            ),
        )
        relu_curve = relu_axes.plot(
            lambda z: max(0.0, z),
            x_range=[-3.0, 3.0],
            color=YELLOW,
            stroke_width=4,
            use_smoothing=False,
        )
        relu_title = MathTex(
            r"\mathrm{ReLU}(z)=\max(0,z)",
            font_size=25,
            color=YELLOW,
        )
        relu_title.next_to(
            VGroup(relu_axes, relu_labels), UP, buff=0.12
        )

        self.play(FadeOut(forward_cap), FadeOut(cap_depth), run_time=0.3)
        self.play(
            Create(relu_axes),
            FadeIn(relu_labels),
            FadeIn(relu_title),
            run_time=0.9,
        )
        self.play(Create(relu_curve), run_time=1.1)
        cap_relu = caption("ReLU keeps positive scores and clips negative ones to zero.")
        self.play(FadeIn(cap_relu), run_time=0.4)
        self.wait(1.6)

        collapse = VGroup(
            Text(
                "Without a nonlinear activation:",
                font=BODY_FONT,
                font_size=18,
                color=MUTED,
            ),
            MathTex(
                r"W^{(2)}(W^{(1)}\mathbf{x}+\mathbf{b}^{(1)})+\mathbf{b}^{(2)}",
                font_size=18,
                color=YELLOW,
            ),
            MathTex(
                r"=(W^{(2)}W^{(1)})\mathbf{x}+\mathbf{b}'",
                font_size=18,
                color=YELLOW,
            ),
            Text(
                "Two linear layers collapse into one linear map.",
                font=BODY_FONT,
                font_size=18,
                color=TEXT,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        collapse.move_to([2.70, -2.55, 0])
        self.play(
            FadeOut(VGroup(dims, shapes, softmax_note, params, example)),
            FadeIn(collapse, shift=UP * 0.10),
            run_time=1.2,
        )
        cap_linear = caption("Nonlinear activations create bends; depth alone does not.")
        self.play(FadeOut(cap_relu), FadeIn(cap_linear), run_time=0.5)
        self.wait(3.0)

        # Clear for the actual results.
        self.play(
            FadeOut(
                VGroup(
                    network,
                    layer_labels,
                    equations,
                    dims,
                    shapes,
                    softmax_note,
                    relu_axes,
                    relu_labels,
                    relu_curve,
                    relu_title,
                    collapse,
                    cap_linear,
                )
            ),
            run_time=0.9,
        )

        # ------------------------------------------------------------------
        # Actual XOR decision boundary (trained 2-8-8-2 network)
        # ------------------------------------------------------------------
        axes = make_axes(
            x_range=(-0.35, 1.35, 1),
            y_range=(-0.35, 1.35, 1),
            x_length=4.2,
            y_length=4.2,
        )
        labels = axes_labels(axes)
        plot = VGroup(axes, labels).move_to([-3.30, -0.95, 0])
        plot_title = Text(
            "actual XOR decision boundary",
            font=BODY_FONT,
            font_size=19,
            color=MUTED,
        )
        plot_title.next_to(plot, UP, buff=0.14)
        plot_title.align_to(axes, LEFT)

        self.play(Create(axes), FadeIn(labels), FadeIn(plot_title), run_time=0.9)

        points = VGroup()
        tags = VGroup()
        for xi, yi in zip(data["X"], data["y"]):
            points.add(
                plot_point(
                    axes,
                    xi,
                    GREEN if yi == 1 else RED,
                    radius=0.10,
                )
            )
            tag = MathTex(
                rf"({int(xi[0])},{int(xi[1])})",
                font_size=19,
                color=MUTED,
            )
            tag.next_to(axes.c2p(*xi), DOWN if yi == 0 else UP, buff=0.13)
            tags.add(tag)

        paths = xor_boundary_paths(model)
        boundary = VGroup()
        for path in paths:
            coords = [axes.c2p(float(x), float(y)) for x, y in path[::2]]
            curve = VMobject(stroke_color=YELLOW, stroke_width=3.5)
            curve.set_points_as_corners(coords)
            boundary.add(curve)

        self.play(FadeIn(points), FadeIn(tags), run_time=0.9)
        self.play(Create(boundary), run_time=2.0)

        cards = VGroup(
            stat_card(
                "XOR · 2 → 8 → 8 → 2",
                [
                    "training accuracy 100%",
                    "final loss 0.000589",
                    "114 parameters",
                ],
                width=4.35,
                font_size=19,
            ),
            stat_card(
                "MNIST · 784 → 128 → 64 → 10",
                [
                    "test accuracy 97.98%",
                    "109,386 parameters",
                    "202 test mistakes",
                ],
                width=4.35,
                font_size=19,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        cards.move_to([3.45, 0.10, 0])

        self.play(FadeIn(cards, shift=UP * 0.12), run_time=1.2)
        cap = caption("ReLU bends the input space; the output layer then separates XOR.")
        self.play(FadeIn(cap), run_time=0.4)
        self.wait(2.4)

        cap_mnist = caption("The same pattern scales to ten MNIST classes: 97.98% test accuracy.")
        self.play(FadeOut(cap), FadeIn(cap_mnist), run_time=0.5)
        self.wait(4.6)

        self.play(
            FadeOut(
                VGroup(header, plot, plot_title, points, tags, boundary, cards, cap_mnist)
            ),
            run_time=0.9,
        )
