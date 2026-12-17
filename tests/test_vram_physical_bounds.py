# VRAM calibration: physical-bounds check on fitted coefficients (#329).
"""``backpropagate.vram_calibration.check_physical_bounds`` (pure CPU, no
GPU required): every modelled term (``load_gib``, ``floor_gib``,
``lin_bytes``, ``fixed_gib``) is bounded by a ceiling derived from dtype
byte widths and, when known, the model's own architecture, so a fit that
silently absorbed an unmodelled cost fails loudly (``PhysicalBoundViolation``,
naming the exact term, its fitted value and the ceiling) instead of shipping
a wrong number.

Real-world shapes (hidden size, vocab, layers, intermediate size, text-only
parameter count) for the three fixtures below come from this repo's own
``docs/receipts/2026-10-e3-vram/arch/*.json`` and the existing floor_gib
figures already documented in ``vram_calibration``'s module docstring and
the handbook (0.98 GiB Llama 3.2 1B, 2.03 GiB Qwen2.5 7B, 2.37 GiB Qwen3.5
4B): this file recomputes those same figures from vocab/hidden to show the
ceiling formula matches the documented, previously-measured numbers.
"""

from __future__ import annotations

import math

import pytest

from backpropagate import vram_calibration as vc

GIB = vc.GIB
MACHINE = {"gpu": "Test GPU", "vram_gib": 24.0, "torch": "2.10", "transformers": "5.5",
           "unsloth": "2026.5", "attention": "sdpa-efficient"}

# ---- real architectures (docs/receipts/2026-10-e3-vram/arch/*.json) -----------------

LLAMA_1B = {
    "params": 1_235_814_400, "hidden_size": 2048, "vocab_size": 128256,
    "num_hidden_layers": 16, "intermediate_size": 8192,
}
QWEN25_7B = {
    "params": 7_615_616_512, "hidden_size": 3584, "vocab_size": 152064,
    "num_hidden_layers": 28, "intermediate_size": 18944,
}
QWEN35_4B = {
    "params": 4_205_751_296, "hidden_size": 2560, "vocab_size": 248320,
    "num_hidden_layers": 32, "intermediate_size": 9216,
}
ARCHES = {"llama-3.2-1b": LLAMA_1B, "qwen2.5-7b": QWEN25_7B, "qwen3.5-4b": QWEN35_4B}


def _floor_exact(arch: dict) -> float:
    return 4.0 * arch["vocab_size"] * arch["hidden_size"] / GIB


def _lin_checkpointed(arch: dict) -> float:
    """Bytes/token with gradient checkpointing on: what the probes measure."""
    return 4.0 * arch["vocab_size"] + 30.0 * arch["hidden_size"]


def _lin_ceiling(arch: dict) -> float:
    exact = _lin_checkpointed(arch)
    inter = arch["intermediate_size"]
    exact += arch["num_hidden_layers"] * (20.0 * arch["hidden_size"] + 6.0 * inter)
    return exact * (1.0 + vc.LIN_BYTES_MARGIN)


def _load_ceiling(arch: dict) -> float:
    return arch["params"] * 4.0 / GIB * (1.0 + vc.LOAD_GIB_MARGIN) + vc.CUDA_CONTEXT_OVERHEAD_GIB


def _floor_ceiling(arch: dict) -> float:
    return _floor_exact(arch) * (1.0 + vc.FLOOR_GIB_MARGIN)


def _full_ft_fixed_ceiling(arch: dict) -> float:
    return arch["params"] * vc.FULL_FT_FIXED_BYTES_CEILING / GIB


def _cal(**kw) -> vc.Calibration:
    base = {
        "model": "org/m", "mode": "lora", "base_4bit": True, "machine": MACHINE,
        "load_gib": 1.0, "floor_gib": 1.0, "quad_bytes": 0.0, "lin_bytes": 500_000.0,
        "probe_trainable_params": 850_000, "max_residual_pct": 1.0,
        "seq_min": 1024, "seq_max": 2048, "optim": "adamw_8bit",
    }
    base.update(kw)
    return vc.Calibration(**base)


# ---- the floor_gib formula matches the documented, previously-measured figures ------


@pytest.mark.parametrize(
    ("name", "expected_gib"),
    [("llama-3.2-1b", 0.98), ("qwen2.5-7b", 2.03), ("qwen3.5-4b", 2.37)],
)
def test_floor_formula_matches_the_documented_measurements(name, expected_gib):
    assert _floor_exact(ARCHES[name]) == pytest.approx(expected_gib, abs=0.01)


@pytest.mark.parametrize(
    ("name", "expected_bytes"),
    [("llama-3.2-1b", 574_464.0), ("qwen2.5-7b", 715_776.0), ("qwen3.5-4b", 1_070_080.0)],
)
def test_checkpointed_lin_bytes_matches_the_formula_in_the_child(name, expected_bytes):
    # Same formula as ``_child``'s ``formula_lin`` and ``estimate_vram``'s
    # ``token_bytes`` with gradient checkpointing on (the probes' own mode).
    assert _lin_checkpointed(ARCHES[name]) == pytest.approx(expected_bytes)


# ---- legitimate real-world calibrations pass cleanly --------------------------------


@pytest.mark.parametrize("name", list(ARCHES))
def test_legitimate_lora_4bit_calibration_passes(name):
    arch = ARCHES[name]
    cal = _cal(
        model=name, mode="lora", base_4bit=True,
        load_gib=arch["params"] * 0.7 / GIB,  # nf4 base, ~0.7 bytes/param measured
        floor_gib=_floor_exact(arch),
        lin_bytes=_lin_checkpointed(arch),
        fixed_gib=0.0,
    )
    vc.check_physical_bounds(cal, **arch)  # must not raise


@pytest.mark.parametrize("name", list(ARCHES))
def test_legitimate_lora_16bit_calibration_passes(name):
    arch = ARCHES[name]
    cal = _cal(
        model=name, mode="lora", base_4bit=False,
        load_gib=arch["params"] * 2.0 / GIB,  # bf16 base
        floor_gib=_floor_exact(arch),
        lin_bytes=_lin_checkpointed(arch) * 1.1,  # a probe reading a bit above the floor formula
        fixed_gib=0.0,
    )
    vc.check_physical_bounds(cal, **arch)


@pytest.mark.parametrize("name", list(ARCHES))
def test_legitimate_full_finetune_calibration_passes(name):
    arch = ARCHES[name]
    cal = _cal(
        model=name, mode="full", base_4bit=False,
        load_gib=arch["params"] * 2.0 / GIB,  # bf16 weights, no nf4 in full fine-tuning
        floor_gib=_floor_exact(arch),
        lin_bytes=_lin_checkpointed(arch),
        fixed_gib=arch["params"] * vc.FULL_FT_TRAIN_BYTES / GIB,  # measured 8-bit AdamW cost
    )
    vc.check_physical_bounds(cal, **arch)


def test_existing_fixtures_from_the_other_test_modules_pass():
    """The synthetic calibrations used throughout
    ``tests/test_vram_calibration*.py`` (load_gib=1.0, floor_gib=1.0,
    lin_bytes in the hundreds of thousands) must never be rejected, with or
    without the real Llama 3.2 1B shape."""
    cal = _cal(load_gib=1.0, floor_gib=1.0, lin_bytes=70_000.0, fixed_gib=0.0)
    vc.check_physical_bounds(cal)  # no architecture given: generic ceilings
    vc.check_physical_bounds(cal, **LLAMA_1B)  # the real shape: still well under


def test_unmeasured_rows_skip_the_lin_bytes_check():
    """``lin_bytes=None`` (no informative probe fit this card) is not a
    violation; the check simply has nothing to bound."""
    cal = _cal(lin_bytes=None, quad_bytes=None)
    vc.check_physical_bounds(cal, **LLAMA_1B)


# ---- overflowing load_gib ------------------------------------------------------------


@pytest.mark.parametrize("name", list(ARCHES))
def test_load_gib_overflow_raises_naming_the_term(name):
    arch = ARCHES[name]
    ceiling = _load_ceiling(arch)
    cal = _cal(load_gib=ceiling * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **arch)
    err = excinfo.value
    assert err.term == "load_gib"
    assert err.value == pytest.approx(ceiling * 1.001)
    assert err.ceiling == pytest.approx(ceiling)
    assert "load_gib" in str(err)


@pytest.mark.parametrize("name", list(ARCHES))
def test_load_gib_just_under_the_ceiling_passes(name):
    arch = ARCHES[name]
    cal = _cal(load_gib=_load_ceiling(arch) * 0.999)
    vc.check_physical_bounds(cal, **arch)


def test_load_gib_without_params_falls_back_to_the_generic_ceiling():
    cal = _cal(load_gib=vc.GENERIC_GIB_CEILING * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation, match="load_gib"):
        vc.check_physical_bounds(cal)  # no params: generic ceiling applies
    vc.check_physical_bounds(_cal(load_gib=vc.GENERIC_GIB_CEILING * 0.5))


# ---- overflowing floor_gib -----------------------------------------------------------


@pytest.mark.parametrize("name", list(ARCHES))
def test_floor_gib_overflow_raises_naming_the_term(name):
    arch = ARCHES[name]
    ceiling = _floor_ceiling(arch)
    cal = _cal(floor_gib=ceiling * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **arch)
    assert excinfo.value.term == "floor_gib"
    assert excinfo.value.ceiling == pytest.approx(ceiling)


@pytest.mark.parametrize("name", list(ARCHES))
def test_floor_gib_just_under_the_ceiling_passes(name):
    arch = ARCHES[name]
    cal = _cal(floor_gib=_floor_ceiling(arch) * 0.999)
    vc.check_physical_bounds(cal, **arch)


def test_floor_gib_without_shape_falls_back_to_the_generic_ceiling():
    cal = _cal(floor_gib=vc.GENERIC_GIB_CEILING * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation, match="floor_gib"):
        vc.check_physical_bounds(cal)


# ---- overflowing lin_bytes ------------------------------------------------------------


@pytest.mark.parametrize("name", list(ARCHES))
def test_lin_bytes_overflow_raises_naming_the_term(name):
    arch = ARCHES[name]
    ceiling = _lin_ceiling(arch)
    cal = _cal(lin_bytes=ceiling * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **arch)
    assert excinfo.value.term == "lin_bytes"
    assert excinfo.value.ceiling == pytest.approx(ceiling)


@pytest.mark.parametrize("name", list(ARCHES))
def test_lin_bytes_just_under_the_ceiling_passes(name):
    arch = ARCHES[name]
    cal = _cal(lin_bytes=_lin_ceiling(arch) * 0.999)
    vc.check_physical_bounds(cal, **arch)


def test_lin_bytes_without_shape_falls_back_to_the_generic_ceiling():
    cal = _cal(lin_bytes=vc.GENERIC_LIN_BYTES_CEILING * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation, match="lin_bytes"):
        vc.check_physical_bounds(cal)
    vc.check_physical_bounds(_cal(lin_bytes=vc.GENERIC_LIN_BYTES_CEILING * 0.5))


def test_lin_bytes_ceiling_uses_architecture_without_layer_count():
    """Without ``num_hidden_layers`` the ceiling is the checkpointed formula
    only (no worst-case per-layer addend) -- still never rejects a real
    measurement, which is always far below even that narrower ceiling."""
    arch = LLAMA_1B
    narrow_ceiling = _lin_checkpointed(arch) * (1.0 + vc.LIN_BYTES_MARGIN)
    cal = _cal(lin_bytes=narrow_ceiling * 0.5)
    vc.check_physical_bounds(cal, hidden_size=arch["hidden_size"], vocab_size=arch["vocab_size"])
    with pytest.raises(vc.PhysicalBoundViolation, match="lin_bytes"):
        vc.check_physical_bounds(
            _cal(lin_bytes=narrow_ceiling * 1.001),
            hidden_size=arch["hidden_size"], vocab_size=arch["vocab_size"],
        )


# ---- fixed_gib: zero for LoRA, bounded for full fine-tuning --------------------------


def test_fixed_gib_nonzero_for_lora_is_always_an_error():
    cal = _cal(mode="lora", fixed_gib=0.01)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **LLAMA_1B)
    assert excinfo.value.term == "fixed_gib"
    # No architecture needed: this is a structural rule of the LoRA mode.
    with pytest.raises(vc.PhysicalBoundViolation):
        vc.check_physical_bounds(cal)


def test_fixed_gib_zero_for_lora_passes():
    vc.check_physical_bounds(_cal(mode="lora", fixed_gib=0.0), **LLAMA_1B)


@pytest.mark.parametrize("name", list(ARCHES))
def test_fixed_gib_overflow_in_full_mode_raises_naming_the_term(name):
    arch = ARCHES[name]
    ceiling = _full_ft_fixed_ceiling(arch)
    cal = _cal(mode="full", fixed_gib=ceiling * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **arch)
    assert excinfo.value.term == "fixed_gib"
    assert excinfo.value.ceiling == pytest.approx(ceiling)


@pytest.mark.parametrize("name", list(ARCHES))
def test_fixed_gib_just_under_the_ceiling_in_full_mode_passes(name):
    arch = ARCHES[name]
    cal = _cal(mode="full", fixed_gib=_full_ft_fixed_ceiling(arch) * 0.999)
    vc.check_physical_bounds(cal, **arch)


def test_fixed_gib_overflow_in_full_mode_without_params_falls_back_to_generic():
    cal = _cal(mode="full", fixed_gib=vc.GENERIC_GIB_CEILING * 1.001)
    with pytest.raises(vc.PhysicalBoundViolation, match="fixed_gib"):
        vc.check_physical_bounds(cal)


# ---- NaN / Inf / negative values are always rejected ---------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1.0])
@pytest.mark.parametrize("field", ["load_gib", "floor_gib", "fixed_gib"])
def test_nan_inf_and_negative_values_are_rejected(field, bad):
    cal = _cal(**{field: bad})
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **LLAMA_1B)
    assert excinfo.value.term == field


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_lin_bytes_nan_inf_and_negative_are_rejected(bad):
    cal = _cal(lin_bytes=bad)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **LLAMA_1B)
    assert excinfo.value.term == "lin_bytes"


def test_none_is_not_a_finite_number_error_for_the_required_fields():
    """``load_gib`` / ``floor_gib`` / ``fixed_gib`` are never ``None`` on a
    real ``Calibration`` (the dataclass types them as plain ``float``), but
    a hand-built or corrupted row should still be rejected cleanly rather
    than raising ``TypeError`` deep in the comparison."""
    cal = _cal(load_gib="not a number")  # type: ignore[arg-type]
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **LLAMA_1B)
    assert excinfo.value.term == "load_gib"


# ---- wired into calibrate(): a bad fit is never saved --------------------------------


def _probe(batch, seq, lin):
    return {"batch": batch, "seq": seq, "overhead_gib": batch * lin * seq / GIB}


def test_calibrate_refuses_to_save_a_fit_that_overflows_its_physical_ceiling(
    monkeypatch, tmp_path
):
    """The child reports the real Llama 3.2 1B shape; a ``load_gib`` from a
    broken measurement (here: absurdly large) must raise instead of being
    written to the store."""
    import io
    import json as _json

    store = tmp_path / "cal.json"
    monkeypatch.setenv("BACKPROPAGATE_VRAM_CALIBRATION", str(store))
    monkeypatch.setattr(vc, "machine_fingerprint", lambda: MACHINE)

    probes = [_probe(2, 2048, 574_464.0)]
    broken_load_gib = _load_ceiling(LLAMA_1B) * 2.0  # no physical weights this big
    result = {
        "event": "result", "load_gib": broken_load_gib, "floor_gib": 0.98,
        "trainable_params": 851_968, "formula_quad": 0.0, "formula_lin": 574_464.0,
        "probes": probes, "optim": "adamw_8bit",
        "model_params": LLAMA_1B["params"], "hidden_size": LLAMA_1B["hidden_size"],
        "vocab_size": LLAMA_1B["vocab_size"], "num_hidden_layers": LLAMA_1B["num_hidden_layers"],
        "intermediate_size": LLAMA_1B["intermediate_size"],
    }
    lines = ["CALIBRATION " + _json.dumps(result)]

    class _FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("\n".join(lines) + "\n")

        def wait(self):
            return 0

        def poll(self):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(vc.subprocess, "Popen", lambda *a, **k: _FakeProc())
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.calibrate("meta-llama/Llama-3.2-1B-Instruct")
    assert excinfo.value.term == "load_gib"
    assert not store.exists()  # never saved


def test_calibrate_still_saves_a_legitimate_fit_with_architecture_metadata(
    monkeypatch, tmp_path
):
    import io
    import json as _json

    store = tmp_path / "cal.json"
    monkeypatch.setenv("BACKPROPAGATE_VRAM_CALIBRATION", str(store))
    monkeypatch.setattr(vc, "machine_fingerprint", lambda: MACHINE)

    probes = [_probe(2, 2048, 574_464.0), _probe(4, 1024, 574_464.0)]
    result = {
        "event": "result", "load_gib": 1.06, "floor_gib": 0.98,
        "trainable_params": 851_968, "formula_quad": 0.0, "formula_lin": 574_464.0,
        "probes": probes, "optim": "adamw_8bit",
        "model_params": LLAMA_1B["params"], "hidden_size": LLAMA_1B["hidden_size"],
        "vocab_size": LLAMA_1B["vocab_size"], "num_hidden_layers": LLAMA_1B["num_hidden_layers"],
        "intermediate_size": LLAMA_1B["intermediate_size"],
    }
    lines = ["CALIBRATION " + _json.dumps(result)]

    class _FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("\n".join(lines) + "\n")

        def wait(self):
            return 0

        def poll(self):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(vc.subprocess, "Popen", lambda *a, **k: _FakeProc())
    cal = vc.calibrate("meta-llama/Llama-3.2-1B-Instruct")
    assert store.exists() and cal.load_gib == 1.06


def test_calibrate_without_architecture_metadata_still_uses_the_generic_ceiling(
    monkeypatch, tmp_path
):
    """An older child (or one that failed to report the shape) omits the
    new fields; the generic ceiling still applies and a legitimate fit is
    unaffected."""
    import io
    import json as _json

    store = tmp_path / "cal.json"
    monkeypatch.setenv("BACKPROPAGATE_VRAM_CALIBRATION", str(store))
    monkeypatch.setattr(vc, "machine_fingerprint", lambda: MACHINE)

    result = {
        "event": "result", "load_gib": 1.06, "floor_gib": 0.98,
        "trainable_params": 851_968, "formula_quad": 0.0, "formula_lin": 574_464.0,
        "probes": [], "optim": "adamw_8bit",
    }
    lines = ["CALIBRATION " + _json.dumps(result)]

    class _FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("\n".join(lines) + "\n")

        def wait(self):
            return 0

        def poll(self):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(vc.subprocess, "Popen", lambda *a, **k: _FakeProc())
    cal = vc.calibrate("meta-llama/Llama-3.2-1B-Instruct")
    assert store.exists() and cal.load_gib == 1.06


# ---- sanity: finite-number helper itself --------------------------------------------


def test_finite_number_helper_rejects_bool_and_non_numeric():
    assert vc._finite_number(1.0) is True
    assert vc._finite_number(True) is False
    assert vc._finite_number("1.0") is False
    assert vc._finite_number(math.nan) is False
    assert vc._finite_number(math.inf) is False


# ---- unit formatting, quad_bytes enforcement, and 4-bit logical param count ----------


def test_violation_message_uses_matching_units_and_clean_nonfinite_wording():
    lin_ceiling = _lin_ceiling(LLAMA_1B)
    with pytest.raises(vc.PhysicalBoundViolation) as exc_lin:
        vc.check_physical_bounds(_cal(lin_bytes=lin_ceiling * 1.1), **LLAMA_1B)
    msg_lin = str(exc_lin.value)
    assert "bytes/token" in msg_lin
    assert "GiB" not in msg_lin

    with pytest.raises(vc.PhysicalBoundViolation) as exc_nan:
        vc.check_physical_bounds(_cal(load_gib=float("nan")), **LLAMA_1B)
    msg_nan = str(exc_nan.value)
    assert "must be a finite number" in msg_nan
    assert "exceeds its physical ceiling" not in msg_nan

    with pytest.raises(vc.PhysicalBoundViolation) as exc_neg:
        vc.check_physical_bounds(_cal(lin_bytes=-5.0), **LLAMA_1B)
    msg_neg = str(exc_neg.value)
    assert "must not be negative" in msg_neg
    assert "exceeds its physical ceiling" not in msg_neg


@pytest.mark.parametrize("bad", [0.01, float("nan"), float("inf"), -1.0])
def test_quad_bytes_nonzero_or_invalid_is_rejected(bad):
    cal = _cal(quad_bytes=bad)
    with pytest.raises(vc.PhysicalBoundViolation) as excinfo:
        vc.check_physical_bounds(cal, **LLAMA_1B)
    assert excinfo.value.term == "quad_bytes"
    if isinstance(bad, float) and math.isfinite(bad) and bad > 0:
        assert "bytes/token^2" in str(excinfo.value)


def test_logical_param_count_unpacks_4bit_quantized_parameters():
    class _PlainParam:
        def __init__(self, n: int) -> None:
            self._n = n

        def numel(self) -> int:
            return self._n

    class _QuantState:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

    class Params4bit:
        def __init__(self, packed_n: int, shape: tuple[int, ...] | None = None) -> None:
            self._n = packed_n
            self.quant_state = _QuantState(shape) if shape is not None else None

        def numel(self) -> int:
            return self._n

    class _FakeNet:
        def parameters(self):
            return [
                _PlainParam(1000),  # embeddings / norms (unquantized)
                Params4bit(500, shape=(50, 20)),  # 1000 logical params packed in 500 uint8s
                Params4bit(250, shape=None),  # fallback: 2x packed numel = 500
            ]

    assert vc._logical_param_count(_FakeNet()) == 2500
