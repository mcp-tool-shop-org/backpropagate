"""Offline WCAG 2.2 AA Reflow (320px / 400% zoom) & Resize Text (200%) tests.

Verifies Stitch P1 [d7fd4d7b] across all seven Reflex UI routes without
starting a server or touching GPU/network:

- ``TOKENS_CSS`` defines responsive breakpoints (<=1024px, <=768px, <=480px)
  that stack ``BpLeftNav`` and ``BpSideRail`` vertically instead of locking
  508px horizontally.
- All 7 routes use a ``min-height: 100vh`` shell (no viewport-locked
  ``height: 100vh`` or ``overflow: hidden`` shell body).
- ``BpHeader``, ``BpFooter``, and ``FIELD_STYLE`` use ``min-height`` and
  flex-wrap so 200% text resize never clips controls.
- All data tables (Runs, Models, Hyperparameters, Checkpoints) live inside
  keyboard-focusable horizontal scroll regions (``role="region"``,
  ``tabIndex=0``, ``overflow-x: auto``) instead of ``overflow: hidden``
  clipped wrappers.
"""

from __future__ import annotations

import importlib
import json
import re

import pytest

from backpropagate.ui_theme import TOKENS_CSS


def _render_json(component) -> str:
    return json.dumps(component.render(), default=str)


def _walk(component):
    yield component
    for child in getattr(component, "children", None) or []:
        if hasattr(child, "children"):
            yield from _walk(child)


def _find_by_class(component, cls_name: str):
    out = []
    for node in _walk(component):
        cn = getattr(node, "class_name", None)
        if cn is not None:
            tokens = str(cn).strip().strip('"').strip("'").split()
            if cls_name in tokens:
                out.append(node)
    return out


# =============================================================================
# 1. Pure-CSS / TOKENS_CSS responsive reflow contracts (no Reflex required)
# =============================================================================


class TestTokensCssReflow:
    def test_shell_uses_min_height_and_clip_overflow(self):
        assert ".bp-shell {" in TOKENS_CSS
        assert "min-height: 100vh;" in TOKENS_CSS
        assert "overflow-x: clip;" in TOKENS_CSS
        assert "overflow-y: auto;" in TOKENS_CSS

    def test_tablet_and_narrow_breakpoint_stacks_rails(self):
        m = re.search(r"@media\s*\(max-width:\s*1024px\)\s*\{(.+?)\n\}\n", TOKENS_CSS, re.S)
        assert m is not None, "missing @media (max-width: 1024px) breakpoint"
        block = m.group(1)
        assert ".bp-shell-body" in block
        assert "flex-direction: column;" in block
        assert ".bp-left-nav" in block
        assert ".bp-side-rail" in block
        assert "width: 100%;" in block
        assert "max-width: 100%;" in block
        assert ".bp-left-nav-list" in block
        assert "flex-wrap: wrap;" in block
        assert ".bp-shell-main" in block
        assert "overflow: visible;" in block

    def test_narrow_breakpoints_unstick_action_bar_and_tighten_padding(self):
        assert "@media (max-width: 768px)" in TOKENS_CSS
        assert "position: static;" in TOKENS_CSS
        assert "@media (max-width: 480px)" in TOKENS_CSS
        assert ".bp-table-scroll" in TOKENS_CSS
        assert "overflow-x: auto;" in TOKENS_CSS


# =============================================================================
# 2. Reflex component tree tests (offline, no server)
# =============================================================================

rx = pytest.importorskip("reflex", reason="reflex is required (install backpropagate[ui])")


class TestChromeAndFieldResize:
    def test_field_style_uses_min_height_not_fixed_height(self):
        from backpropagate.ui_app.components.field import FIELD_STYLE

        assert FIELD_STYLE.get("min_height") == "38px"
        assert FIELD_STYLE.get("height") == "auto"

    def test_header_uses_min_height_and_wraps(self):
        from backpropagate.ui_app.chrome import BpHeader

        comp = BpHeader()
        rendered = _render_json(comp)
        assert "bp-header" in rendered
        assert '"minHeight"' in rendered or "min-height" in rendered or "minHeight" in rendered
        assert "60px" in rendered
        # Must not lock fixed height: 60px on the header container
        assert '"height": "\\"60px\\""' not in rendered
        assert "wrap:" in rendered or "flexWrap" in rendered

    def test_footer_uses_min_height_and_wraps(self):
        from backpropagate.ui_app.chrome import BpFooter

        comp = BpFooter()
        rendered = _render_json(comp)
        assert "bp-footer" in rendered
        assert "minHeight" in rendered or "min-height" in rendered
        assert "32px" in rendered
        assert '"height": "\\"32px\\""' not in rendered
        assert "wrap:" in rendered or "flexWrap" in rendered

    def test_left_nav_delegates_width_to_responsive_css(self):
        from backpropagate.ui_app.chrome import BpLeftNav

        comp = BpLeftNav(active="train")
        rendered = _render_json(comp)
        assert "bp-left-nav" in rendered
        assert "bp-left-nav-list" in rendered
        assert "bp-left-nav-spacer" in rendered
        assert "bp-nav-link" in rendered
        # Width/height must come from CSS classes so @media (max-width: 1024px)
        # can collapse/stack the rail without inline-style lock-in.
        assert "208px" not in rendered

    def test_side_rail_delegates_width_to_responsive_css(self):
        from backpropagate.ui_app.chrome import BpSideRail

        comp = BpSideRail()
        rendered = _render_json(comp)
        assert "bp-side-rail" in rendered
        assert "300px" not in rendered


class TestTableScrollContainer:
    def test_scroll_container_exposes_keyboard_focusable_region(self):
        from backpropagate.ui_app.components.page import table_row, table_scroll_container

        comp = table_scroll_container(
            table_row(rx.text("Col A"), rx.text("Col B"), header=True, columns="1fr 1fr"),
            label="Sample",
            min_width="500px",
        )
        rendered = _render_json(comp)
        assert "bp-table-scroll" in rendered
        assert 'role": "\\"region\\""' in rendered or "region" in rendered
        assert "Sample table" in rendered
        assert "tabIndex" in rendered
        assert "overflowX" in rendered or "overflow-x" in rendered
        assert "500px" in rendered
        assert 'role": "\\"table\\""' in rendered or "Sample" in rendered


_ALL_SEVEN_ROUTES = [
    ("train", "backpropagate.ui_app.pages.train:train_page"),
    ("multi_run", "backpropagate.ui_app.pages.multi_run:multi_run_page"),
    ("export", "backpropagate.ui_app.pages.export:export_page"),
    ("dataset", "backpropagate.ui_app.pages.dataset:dataset_page"),
    ("runs", "backpropagate.ui_app.pages.runs:runs_page"),
    ("run_detail", "backpropagate.ui_app.pages.run_detail:run_detail_page"),
    ("models", "backpropagate.ui_app.pages.models:models_page"),
]


class TestAllSevenRoutesReflow:
    @pytest.mark.parametrize(("name", "import_path"), _ALL_SEVEN_ROUTES)
    def test_route_shell_is_not_viewport_locked_or_clipped(self, name, import_path):
        mod_name, func_name = import_path.split(":")
        comp = getattr(importlib.import_module(mod_name), func_name)()
        rendered = _render_json(comp)

        # Shell classes present on every route
        for cls in (
            "bp-shell",
            "bp-shell-body",
            "bp-shell-main",
            "bp-left-nav",
            "bp-side-rail",
            "bp-header",
            "bp-footer",
        ):
            assert cls in rendered, f"{name} missing class {cls}"

        # Root shell uses min-height: 100vh, not fixed height: 100vh
        shell_nodes = _find_by_class(comp, "bp-shell")
        assert len(shell_nodes) == 1, f"{name} should have one .bp-shell root"
        shell_rendered = _render_json(shell_nodes[0])
        assert "minHeight" in shell_rendered or "min-height" in shell_rendered
        assert "100vh" in shell_rendered
        assert '"height": "\\"100vh\\""' not in shell_rendered

        # Body row does NOT clip overflowing children with overflow: hidden
        body_nodes = _find_by_class(comp, "bp-shell-body")
        assert len(body_nodes) == 1, f"{name} should have one .bp-shell-body"
        body_style = getattr(body_nodes[0], "style", {}) or {}
        assert body_style.get("overflow") != "hidden", f"{name} .bp-shell-body still clips overflow"

    @pytest.mark.parametrize(
        ("import_path", "expected_region_labels"),
        [
            ("backpropagate.ui_app.pages.runs:runs_page", ["Runs table"]),
            ("backpropagate.ui_app.pages.models:models_page", ["Models table"]),
            (
                "backpropagate.ui_app.pages.run_detail:run_detail_page",
                ["Hyperparameters table", "Checkpoints table"],
            ),
        ],
    )
    def test_table_pages_use_focusable_scroll_regions(self, import_path, expected_region_labels):
        mod_name, func_name = import_path.split(":")
        comp = getattr(importlib.import_module(mod_name), func_name)()
        rendered = _render_json(comp)

        scroll_nodes = _find_by_class(comp, "bp-table-scroll")
        assert len(scroll_nodes) == len(expected_region_labels)
        for label in expected_region_labels:
            assert label in rendered
        for node in scroll_nodes:
            node_json = _render_json(node)
            assert "tabIndex" in node_json
            assert "region" in node_json
            assert "overflowX" in node_json or "overflow-x" in node_json
            node_style = getattr(node, "style", {}) or {}
            assert node_style.get("overflow") != "hidden"

    @pytest.mark.parametrize(
        "import_path",
        [
            "backpropagate.ui_app.pages.multi_run:multi_run_page",
            "backpropagate.ui_app.pages.export:export_page",
            "backpropagate.ui_app.pages.run_detail:run_detail_page",
        ],
    )
    def test_form_and_metadata_grids_collapse_on_narrow_viewports(self, import_path):
        mod_name, func_name = import_path.split(":")
        comp = getattr(importlib.import_module(mod_name), func_name)()
        rendered = _render_json(comp)
        # Fixed multi-column tracks that break 320px reflow should be gone
        assert "repeat(3, 1fr)" not in rendered
        assert '"1fr 1fr"' not in rendered

    def test_dataset_cleanup_length_grid_uses_responsive_breakpoints(self):
        from backpropagate.ui_app.pages.dataset import _cleanup_group

        rendered = _render_json(_cleanup_group())
        assert "repeat(2, 1fr)" not in rendered
        assert "initial" in rendered and "sm" in rendered
