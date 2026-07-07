"""Smoke tests for the maia3-policy-uci engine.

Skipped unless the console script is on PATH. They load the model (downloaded on
first run, then cached), so they're integration tests rather than unit tests.
"""

import shutil

import chess
import chess.engine
import pytest

CMD = ["maia3-policy-uci", "--model", "maia3-79m", "--use-uci-history", "--device", "cpu"]

pytestmark = pytest.mark.skipif(
    shutil.which("maia3-policy-uci") is None,
    reason="maia3-policy-uci not on PATH",
)


def _info_strings(extra=None, elo=1500):
    """Run one `go` after 1.e4 and return the engine's info-string lines."""
    engine = chess.engine.SimpleEngine.popen_uci(CMD + (extra or []))
    try:
        engine.configure({"SelfElo": elo, "OppoElo": elo})
        board = chess.Board()
        board.push_san("e4")  # Black to move, with history
        strings = []
        with engine.analysis(board, chess.engine.Limit(nodes=1)) as analysis:
            for info in analysis:
                s = info.get("string")
                if s:
                    strings.append(s)
        return strings
    finally:
        engine.quit()


def _policy(strings):
    out = {}
    for s in strings:
        parts = s.split()
        if len(parts) == 3 and parts[1] == "policy":
            out[parts[0]] = float(parts[2])
    return out


def test_policy_sums_to_100_and_wdl_present():
    strings = _info_strings()

    policy = _policy(strings)
    assert policy, "no policy lines emitted"
    assert abs(sum(policy.values()) - 100.0) < 1.0

    wdl = next((s for s in strings if s.startswith("position wdl")), None)
    assert wdl is not None, "no position WDL emitted"
    _, _, w, d, l = wdl.split()
    assert abs((int(w) + int(d) + int(l)) - 1000) <= 2


def test_policy_shifts_with_elo():
    """Beginners play the obvious 1...e5 far more than stronger players do."""
    strings = _info_strings(extra=["--elos", "600,2100"])

    def e5_at(elo):
        line = next(s for s in strings if s.startswith(f"elo {elo} e7e5 policy "))
        return float(line.split()[-1])

    assert e5_at(600) > e5_at(2100)
