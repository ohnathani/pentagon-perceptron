"""Reusable Manim components for the Pentagon explainer."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from manim import (
    Arrow,
    Axes,
    Circle,
    Dot,
    DashedLine,
    FadeIn,
    Line,
    MathTex,
    Mobject,
    RoundedRectangle,
    Text,
    VGroup,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    UL,
    UR,
    ORIGIN,
    DEGREES,
    always_redraw,
)

from styles import (
    BG,
    BLUE,
    BODY_FONT,
    BODY_SIZE,
    GRID,
    GREEN,
    MUTED,
    PURPLE,
    RED,
    SMALL_SIZE,
    TEAL,
    TEXT,
    TINY_SIZE,
    TITLE_SIZE,
    YELLOW,
)


def chapter_header(number: int, title: str) -> VGroup:
    """Small chapter marker in the top-left corner."""
    kicker = Text(
        "PENTAGON  ·  LINEAR ALGEBRA",
        font=BODY_FONT,
        font_size=TINY_SIZE,
        color=MUTED,
    )
    headline = Text(
        f"{number:02d}   {title}",
        font=BODY_FONT,
        font_size=TITLE_SIZE - 8,
        color=TEXT,
        weight="SEMIBOLD",
    )
    block = VGroup(kicker, headline).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    rule = Line(ORIGIN, RIGHT * 2.6, color=BLUE, stroke_width=2)
    rule.next_to(headline, DOWN, aligned_edge=LEFT, buff=0.14)
    header = VGroup(block, rule).to_corner(UL, buff=0.42)
    return header


def caption(text: str, width: float = 12.4) -> VGroup:
    """One-line takeaway anchored at the bottom of the frame."""
    label = Text(
        text,
        font=BODY_FONT,
        font_size=BODY_SIZE - 5,
        color=MUTED,
    )
    if label.width > width:
        label.scale_to_fit_width(width)
    label.to_edge(DOWN, buff=0.34)
    return label


def make_axes(
    x_range=(-3.0, 3.0, 1.0),
    y_range=(-2.0, 3.0, 1.0),
    x_length: float = 6.8,
    y_length: float = 4.9,
) -> Axes:
    """A clean coordinate plane without a background grid."""
    return Axes(
        x_range=list(x_range),
        y_range=list(y_range),
        x_length=x_length,
        y_length=y_length,
        axis_config={
            "color": MUTED,
            "stroke_width": 2,
            "include_tip": True,
            "tip_width": 0.16,
            "tip_height": 0.16,
            "font_size": 20,
        },
        tips=True,
    )


def axes_labels(axes: Axes, x_label: str = "x_1", y_label: str = "x_2") -> VGroup:
    x = MathTex(x_label, font_size=30, color=MUTED)
    x.next_to(axes.x_axis.get_end(), DOWN, buff=0.12)
    y = MathTex(y_label, font_size=30, color=MUTED)
    y.next_to(axes.y_axis.get_end(), LEFT, buff=0.12)
    return VGroup(x, y)


def plot_point(
    axes: Axes,
    xy,
    color,
    label: str | None = None,
    radius: float = 0.085,
    label_direction=UR,
    label_size: int = 24,
) -> VGroup:
    dot = Dot(axes.c2p(*xy), radius=radius, color=color)
    group = VGroup(dot)
    if label is not None:
        text = MathTex(label, font_size=label_size, color=color)
        text.next_to(dot, label_direction, buff=0.10)
        group.add(text)
    return group


def vector_arrow(
    axes: Axes,
    vector,
    color,
    label: str | None = None,
    label_size: int = 28,
    stroke_width: float = 5,
    label_offset=ORIGIN,
) -> VGroup:
    vector = np.asarray(vector, dtype=float)
    start = axes.c2p(0, 0)
    end = axes.c2p(vector[0], vector[1])
    arrow = Arrow(
        start,
        end,
        buff=0,
        color=color,
        stroke_width=stroke_width,
        max_tip_length_to_length_ratio=0.14,
    )
    group = VGroup(arrow)
    if label is not None:
        text = MathTex(label, font_size=label_size, color=color)
        anchor = axes.c2p(vector[0], vector[1])
        text.move_to(anchor + label_offset)
        # Keep the tag just beyond the arrow tip.
        direction = anchor - start
        if np.linalg.norm(direction) > 1e-6:
            direction = direction / np.linalg.norm(direction)
            text.shift(direction * 0.28)
        group.add(text)
    return group


def boundary_line(
    axes: Axes,
    weights,
    bias: float,
    color: str = YELLOW,
    stroke_width: float = 4,
    x_range: tuple[float, float] | None = None,
    opacity: float = 1.0,
):
    """Draw w1*x1 + w2*x2 + b = 0 inside the axes' visible range."""
    w1, w2 = (float(weights[0]), float(weights[1]))

    xmin, xmax = axes.x_range[0], axes.x_range[1]
    if x_range is not None:
        xmin, xmax = x_range
    ymin, ymax = axes.y_range[0], axes.y_range[1]

    if abs(w2) > 1e-9:
        # Collect intersections with the four sides of the visible box,
        # then draw only the part of the line that lies inside it.
        candidates = []
        for x in (xmin, xmax):
            y = (-w1 * x - bias) / w2
            if ymin - 1e-9 <= y <= ymax + 1e-9:
                candidates.append((x, y))
        if abs(w1) > 1e-9:
            for y in (ymin, ymax):
                x = (-w2 * y - bias) / w1
                if xmin - 1e-9 <= x <= xmax + 1e-9:
                    candidates.append((x, y))

        unique = []
        for point in candidates:
            if not any(
                abs(point[0] - other[0]) < 1e-7
                and abs(point[1] - other[1]) < 1e-7
                for other in unique
            ):
                unique.append(point)

        if len(unique) < 2:
            # The line lies outside the axes: return an invisible stub.
            return Line(ORIGIN, ORIGIN, stroke_opacity=0)

        best = None
        best_length = -1.0
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                dx = unique[i][0] - unique[j][0]
                dy = unique[i][1] - unique[j][1]
                length = dx * dx + dy * dy
                if length > best_length:
                    best_length = length
                    best = (unique[i], unique[j])
        start, end = best
        return Line(
            axes.c2p(*start),
            axes.c2p(*end),
            color=color,
            stroke_width=stroke_width,
            stroke_opacity=opacity,
        )

    # Vertical line.
    if abs(w1) < 1e-9:
        return Line(ORIGIN, ORIGIN, stroke_opacity=0)
    x = -bias / w1
    if not (xmin - 1e-9 <= x <= xmax + 1e-9):
        return Line(ORIGIN, ORIGIN, stroke_opacity=0)
    return Line(
        axes.c2p(x, ymin),
        axes.c2p(x, ymax),
        color=color,
        stroke_width=stroke_width,
        stroke_opacity=opacity,
    )


def formula_card(
    *expressions: str,
    color: str = TEXT,
    font_size: int = 40,
    buff: float = 0.28,
    fill_opacity: float = 0.06,
) -> VGroup:
    lines = VGroup(
        *[MathTex(expr, font_size=font_size, color=color) for expr in expressions]
    ).arrange(DOWN, buff=buff, aligned_edge=LEFT)
    frame = RoundedRectangle(
        corner_radius=0.12,
        width=lines.width + 0.55,
        height=lines.height + 0.45,
        stroke_color=GRID,
        stroke_width=1.5,
        fill_color=GRID,
        fill_opacity=fill_opacity,
    )
    frame.move_to(lines)
    return VGroup(frame, lines)


def step_curve(axes: Axes, color: str = YELLOW) -> VGroup:
    """The 0/1 step activation, with the z >= 0 tie convention."""
    z0, z1 = axes.x_range[0], axes.x_range[1]
    y0, y1 = axes.y_range[0], axes.y_range[1]

    low = Line(axes.c2p(z0, 0), axes.c2p(0, 0), color=color, stroke_width=4)
    jump = DashedLine(axes.c2p(0, 0), axes.c2p(0, 1), color=color, stroke_width=3)
    high = Line(
        axes.c2p(0, 1),
        axes.c2p(z1, 1),
        color=color,
        stroke_width=4,
    )

    open_dot = Dot(axes.c2p(0, 0), radius=0.055, color=color)
    open_ring = Circle(
        radius=0.075,
        color=color,
        stroke_width=2,
        fill_color=BG,
        fill_opacity=1,
    ).move_to(axes.c2p(0, 0))
    closed_dot = Dot(axes.c2p(0, 1), radius=0.065, color=color)

    return VGroup(low, jump, high, open_ring, closed_dot)


def network_diagram(
    layer_sizes: Sequence[int],
    x_positions: Sequence[float] | None = None,
    node_radius: float = 0.15,
    layer_gap: float = 2.7,
    node_gap: float = 0.50,
    colors: Sequence[str] | None = None,
) -> VGroup:
    """Fully connected layer diagram; returns one VGroup per layer + edges."""
    n_layers = len(layer_sizes)
    if x_positions is None:
        total = (n_layers - 1) * layer_gap
        x_positions = [-total / 2 + i * layer_gap for i in range(n_layers)]
    if colors is None:
        colors = [TEAL, BLUE, PURPLE, GREEN]

    layers = []
    centers = []
    for layer_index, count in enumerate(layer_sizes):
        ys = (np.arange(count) - (count - 1) / 2) * node_gap
        nodes = VGroup(
            *[
                Circle(
                    radius=node_radius,
                    stroke_width=0,
                    fill_color=colors[layer_index % len(colors)],
                    fill_opacity=0.9,
                ).move_to([x_positions[layer_index], y, 0])
                for y in ys
            ]
        )
        layers.append(nodes)
        centers.append([np.array([x_positions[layer_index], y, 0]) for y in ys])

    edges = VGroup()
    for layer_index in range(n_layers - 1):
        for start in centers[layer_index]:
            for end in centers[layer_index + 1]:
                edges.add(
                    Line(
                        start,
                        end,
                        stroke_color=MUTED,
                        stroke_width=1,
                        stroke_opacity=0.16,
                    )
                )

    return VGroup(edges, *layers)


def layer_caption(text: str, x: float, y: float, color: str = MUTED) -> Text:
    label = Text(text, font=BODY_FONT, font_size=SMALL_SIZE, color=color)
    label.move_to([x, y, 0])
    return label


def stat_card(
    title: str | None,
    lines: Sequence[str],
    width: float = 4.6,
    font_size: int = 21,
    title_size: int = 18,
    line_color: str = TEXT,
) -> VGroup:
    """Framed text card used for experiment statistics."""
    parts = []
    if title:
        parts.append(
            Text(title, font=BODY_FONT, font_size=title_size, color=MUTED)
        )
    body = VGroup(
        *[
            Text(line, font=BODY_FONT, font_size=font_size, color=line_color)
            for line in lines
        ]
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    parts.append(body)
    content = VGroup(*parts).arrange(DOWN, aligned_edge=LEFT, buff=0.12)

    frame = RoundedRectangle(
        corner_radius=0.12,
        width=width,
        height=content.height + 0.50,
        stroke_color=GRID,
        stroke_width=1.5,
        fill_color=GRID,
        fill_opacity=0.18,
    )
    frame.move_to(content)
    return VGroup(frame, content)


def bullet_list(
    items: Sequence[str],
    font_size: int = 21,
    color: str = TEXT,
    marker_color: str = BLUE,
    buff: float = 0.16,
    marker_radius: float = 0.05,
) -> VGroup:
    """Left-aligned rows of a dot marker and a sentence."""
    rows = VGroup()
    for item in items:
        marker = Dot(radius=marker_radius, color=marker_color)
        text = Text(item, font=BODY_FONT, font_size=font_size, color=color)
        rows.add(VGroup(marker, text).arrange(RIGHT, buff=0.16))
    rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    return rows


def section_label(text: str, color: str = MUTED, font_size: int = 17) -> Text:
    """Tiny all-caps label used above a panel."""
    return Text(text, font=BODY_FONT, font_size=font_size, color=color)
