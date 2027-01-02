"""The page shell every surface shares (ui-v2 P3 visual pass).

Header, left nav, a scrolling content column with one max width and one
gutter, the right rail, and the footer. Pages pass their title, a one-line
description and the body; the spacing scale and layout live here once, so
the pages cannot drift apart.
"""

from __future__ import annotations

from typing import Any

import reflex as rx

from ..chrome import BpFooter, BpHeader, BpLeftNav, BpSideRail

CONTENT_MAX_WIDTH = "1320px"


def table_row(*cells: rx.Component, header: bool = False, **props: Any) -> rx.Component:
    """Keep the visual grid while exposing rows and cells to assistive technology."""
    role = "columnheader" if header else "cell"
    return rx.grid(*(rx.box(cell, role=role, min_width="0") for cell in cells), role="row", **props)


def table_scroll_container(
    *children: rx.Component,
    label: str,
    min_width: str = "520px",
) -> rx.Component:
    """Keyboard-focusable horizontal scroll region around a fixed-track table.

    Replaces ``overflow: hidden`` wrappers so narrow viewports (320px / 400%
    zoom) and 200% text resize can pan horizontally with pointer or keyboard
    without clipping table columns (WCAG 2.2 AA 1.4.10 / 2.1.1).
    """
    return rx.box(
        rx.flex(
            *children,
            role="table",
            aria_label=label,
            direction="column",
            width="100%",
            style={"min_width": min_width},
        ),
        role="region",
        aria_label=f"{label} table",
        tab_index=0,
        class_name="bp-table-scroll",
        width="100%",
        style={
            "background": "var(--bp-surface)",
            "border": "1px solid var(--bp-border)",
            "border_radius": "var(--bp-r-2)",
            "overflow_x": "auto",
            "max_width": "100%",
        },
    )


def page_title(title: str, description: Any = None, info: str | None = None) -> rx.Component:
    from .info_tip import with_tip

    children = [
        with_tip(
            rx.heading(
                title,
                size="7",
                as_="h1",
                style={
                    "color": "var(--bp-text)",
                    "font_weight": "600",
                    "letter_spacing": "-0.02em",
                },
            ),
            info,
        )
    ]
    if description is not None:
        children.append(
            rx.text(
                description,
                size="2",
                style={"color": "var(--bp-muted)", "max_width": "72ch", "line_height": "1.55"},
            )
        )
    return rx.flex(*children, direction="column", gap="var(--space-2)", width="100%")


def bp_page(
    *body: rx.Component,
    active: str,
    title: str,
    description: Any = None,
    on_mount: Any = None,
    rail: bool = True,
    info: str | None = None,
) -> rx.Component:
    """One page: header, nav, the content column, the rail and the footer."""
    content_kwargs: dict[str, Any] = {}
    if on_mount is not None:
        content_kwargs["on_mount"] = on_mount
    row = [
        BpLeftNav(active=active),
        rx.scroll_area(
            rx.flex(
                page_title(title, description, info),
                *body,
                role="main", id="bp-content", tab_index=-1,
                direction="column",
                gap="var(--space-6)",
                padding=rx.breakpoints(initial="var(--space-4)", md="var(--space-6)", xl="var(--space-7)"),
                max_width=CONTENT_MAX_WIDTH,
                width="100%",
                margin_x="auto",
                **content_kwargs,
            ),
            flex_grow="1",
            class_name="bp-shell-main",
            style={"min_width": "0", "min_height": "0"},
            type="auto",
            scrollbars="vertical",
        ),
    ]
    if rail:
        row.append(BpSideRail())
    return rx.flex(
        rx.el.a("Skip to main content", href="#bp-content", class_name="bp-skip"),
        BpHeader(),
        rx.flex(
            *row,
            flex_grow="1",
            width="100%",
            class_name="bp-shell-body",
            style={"min_height": "0", "min_width": "0"},
        ),
        BpFooter(),
        direction="column",
        min_height="100vh",
        width="100%",
        class_name="bp-shell",
        style={"background": "var(--bp-bg)", "overflow_x": "clip"},
    )


__all__ = ["CONTENT_MAX_WIDTH", "bp_page", "page_title", "table_row", "table_scroll_container"]
