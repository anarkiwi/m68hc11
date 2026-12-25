"""Smoke tests for the developer tools in ``tools/``."""

import importlib.util
import sys
from pathlib import Path

import pytest

import m68hc11

ROOT = Path(__file__).parent.parent


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"tool_{name}", ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", name="bench")
def _bench():
    return _tool("bench")


@pytest.fixture(scope="module", name="compare")
def _compare():
    return _tool("compare")


def test_bench_program_runs_to_the_call_sentinel(bench):
    cpu = bench.machine()
    st = cpu.call(bench.BASE)
    assert cpu.x == 0x0300
    assert st.pc == 0xFFFE


def test_bench_main_prints_a_rate_per_benchmark(bench, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bench", "--calls", "1", "--size", "0x400"])
    bench.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7
    assert all("instructions/s" in line for line in lines)


def test_compare_checkout_with_itself_never_differs(compare):
    ref = compare.load_reference(ROOT)
    assert hasattr(ref, "HC11")
    assert len(compare.VARIANTS) == 3
    for hooks, timer in compare.VARIANTS:
        assert compare.trial((m68hc11.HC11, ref.HC11), 0, 50, hooks, timer) is None


def test_compare_trial_reports_a_broken_core(compare):
    class Broken(m68hc11.HC11):
        """A CPU whose every step corrupts A."""

        def step(self):
            st = super().step()
            self.a ^= 1
            return st

    assert compare.trial((m68hc11.HC11, Broken), 0, 50, False, False) is not None


def test_compare_main_reports_no_differences_against_itself(compare, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["compare", str(ROOT), "--trials", "2", "--steps", "20"])
    assert compare.main() == 0
    assert "no unexpected differences" in capsys.readouterr().out
