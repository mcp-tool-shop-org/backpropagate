"""Unit tests for scripts/build_ui_frontend.py's web.zip builder (#310).

Only the pure zip-building helpers are tested here — the full pipeline
(`main()`) runs a real `reflex run --env prod` build and needs the [ui]
extra plus network access, same doctrine as test_build_msix.py.
"""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "build_ui_frontend", REPO_ROOT / "scripts" / "build_ui_frontend.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load()


def _make_web_dir(root: Path) -> Path:
    """A miniature .web tree: real frontend output + the two WACK-flagged
    node_modules build-tool shim spots + the machine-local install marker."""
    web = root / ".web"

    build = web / "build" / "client"
    build.mkdir(parents=True)
    (build / "index.html").write_text("<html></html>", encoding="utf-8")
    (build / "assets" / "entry-abc123.js").parent.mkdir(parents=True)
    (build / "assets" / "entry-abc123.js").write_text("console.log('app')", encoding="utf-8")

    # node_modules/.bin/*.exe|.cmd — the npm/bun "isolated" linker's wrapper
    # shims. Nested a few levels deep, same as bun's real layout.
    bin_dir = web / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "vite.exe").write_bytes(b"vite-shim")
    (bin_dir / "esbuild.cmd").write_text("@echo off\n", encoding="utf-8")
    (bin_dir / "prettier.exe").write_bytes(b"prettier-shim")
    # A nested co-dependency copy under an @radix-ui root, same isolated-
    # linker nesting the MAX_PATH comment describes — .bin shims appear at
    # every nesting depth, not just the top.
    nested_bin = web / "node_modules" / "@radix-ui" / "react-dialog" / "node_modules" / ".bin"
    nested_bin.mkdir(parents=True)
    (nested_bin / "rollup.exe").write_bytes(b"rollup-shim-nested")

    # node_modules/@esbuild/win32-x64/esbuild.exe — esbuild's native binary.
    esbuild_native = web / "node_modules" / "@esbuild" / "win32-x64"
    esbuild_native.mkdir(parents=True)
    (esbuild_native / "esbuild.exe").write_bytes(b"esbuild-native-binary")

    # A real runtime dependency file living under node_modules (NOT .bin,
    # NOT @esbuild) — must never be pruned.
    react_dir = web / "node_modules" / "react" / "cjs"
    react_dir.mkdir(parents=True)
    (react_dir / "react.production.js") .write_text("module.exports = {}", encoding="utf-8")

    # Machine-local install marker — already excluded before this PR.
    (web / "reflex.install_frontend_packages.cached").write_text("1", encoding="utf-8")

    return web


class TestIsPrunedNodeModulesShim:
    def test_bin_exe_and_cmd_are_pruned(self, mod):
        assert mod._is_pruned_node_modules_shim("node_modules/.bin/vite.exe")
        assert mod._is_pruned_node_modules_shim("node_modules/.bin/esbuild.cmd")

    def test_bin_shim_pruned_at_any_nesting_depth(self, mod):
        rel = "node_modules/@radix-ui/react-dialog/node_modules/.bin/rollup.exe"
        assert mod._is_pruned_node_modules_shim(rel)

    def test_esbuild_native_binary_is_pruned(self, mod):
        assert mod._is_pruned_node_modules_shim("node_modules/@esbuild/win32-x64/esbuild.exe")

    def test_real_runtime_files_are_not_pruned(self, mod):
        assert not mod._is_pruned_node_modules_shim("node_modules/react/cjs/react.production.js")
        assert not mod._is_pruned_node_modules_shim("build/client/index.html")
        assert not mod._is_pruned_node_modules_shim("build/client/assets/entry-abc123.js")
        # a non-.bin, non-@esbuild .exe under node_modules is NOT pruned —
        # the exclusion is deliberately narrow.
        assert not mod._is_pruned_node_modules_shim("node_modules/some-pkg/tool.exe")

    def test_bin_non_executable_files_are_not_pruned(self, mod):
        # .bin can also hold non-shim support files; only .exe/.cmd are shims.
        assert not mod._is_pruned_node_modules_shim("node_modules/.bin/vite.exe.LICENSE.txt")


class TestWebZipMembers:
    def test_shims_and_marker_excluded_real_files_kept(self, mod, tmp_path):
        web = _make_web_dir(tmp_path)
        members = {p.relative_to(web).as_posix() for p in mod.web_zip_members(web)}

        assert "node_modules/.bin/vite.exe" not in members
        assert "node_modules/.bin/esbuild.cmd" not in members
        assert "node_modules/.bin/prettier.exe" not in members
        assert (
            "node_modules/@radix-ui/react-dialog/node_modules/.bin/rollup.exe" not in members
        )
        assert "node_modules/@esbuild/win32-x64/esbuild.exe" not in members
        assert "reflex.install_frontend_packages.cached" not in members

        assert "build/client/index.html" in members
        assert "build/client/assets/entry-abc123.js" in members
        assert "node_modules/react/cjs/react.production.js" in members


class TestBuildWebZip:
    def test_zip_excludes_shims_and_preserves_real_frontend_files(self, mod, tmp_path):
        web = _make_web_dir(tmp_path)
        zip_path = tmp_path / "out" / "web.zip"

        info = mod.build_web_zip(web, zip_path)

        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            assert zf.read("build/client/index.html") == b"<html></html>"
            assert zf.read("node_modules/react/cjs/react.production.js") == b"module.exports = {}"

        assert "node_modules/.bin/vite.exe" not in names
        assert "node_modules/.bin/esbuild.cmd" not in names
        assert "node_modules/.bin/prettier.exe" not in names
        assert "node_modules/@radix-ui/react-dialog/node_modules/.bin/rollup.exe" not in names
        assert "node_modules/@esbuild/win32-x64/esbuild.exe" not in names
        assert "reflex.install_frontend_packages.cached" not in names

        assert info["members"] == len(names)
        # 4 shims pruned (vite, esbuild.cmd, prettier, nested rollup) + the
        # esbuild native binary; the install marker is excluded separately
        # and not counted as a "pruned shim".
        assert info["pruned_shims"] == 5
        assert info["sha256"] == __import__("hashlib").sha256(zip_path.read_bytes()).hexdigest()

    def test_real_output_survives_a_zip_with_no_node_modules_at_all(self, mod, tmp_path):
        web = tmp_path / ".web"
        (web / "build").mkdir(parents=True)
        (web / "build" / "index.html").write_text("<html></html>", encoding="utf-8")
        zip_path = tmp_path / "web.zip"

        info = mod.build_web_zip(web, zip_path)

        assert info["pruned_shims"] == 0
        with zipfile.ZipFile(zip_path) as zf:
            assert zf.namelist() == ["build/index.html"]
