# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Copyright (C) 2026 maia3-policy-uci contributors
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
# details. You should have received a copy of the GNU Affero General Public
# License along with this program. If not, see <https://www.gnu.org/licenses/>.
"""A UCI chess engine that exposes the Maia-3 human-move policy and value.

This is a derivative work of CSSLab/maia3 (AGPL-3.0) and is therefore licensed
AGPL-3.0. It is a standalone UCI engine: it works with any UCI client.

On each ``go`` (one neural-net forward pass — search limits are ignored), this
engine reports, conditioned on the player's Elo:

- the **policy**: a probability per legal move (how likely a human is to play
  it), as ``info string <uci> policy <percent>`` over *all* legal moves. Stock
  ``maia3-uci`` reports only WDL and caps candidates at MultiPV (<= 20).
- the **value (WDL)**: the human win/draw/loss outcome the model predicts for the
  current position, from the side-to-move's perspective, as
  ``info string position wdl <win> <draw> <loss>`` (permille). A standard UCI
  ``info ... score cp ... wdl ...`` line is also emitted so the engine is usable
  in ordinary chess GUIs.

With ``--elos 600,1500,2100`` it emits policy + WDL for each rating in one ``go``,
each line tagged ``elo <n>`` — useful for seeing how move choice and evaluation
shift with skill. Maia-3 conditions on Elo continuously (clamped to 0..5000), so
any rating is valid.

Everything else (model loading, tokenization, Elo conditioning, move mapping) is
reused unchanged from ``maia3``.
"""

import argparse
import sys

import torch
from torch.amp import autocast

from maia3.dataset import get_legal_moves_mask
from maia3.uci import Maia3UCIEngine, cp_from_wdl, parse_args, wdl_from_value_logits
from maia3.utils import seed_everything


class Maia3PolicyEngine(Maia3UCIEngine):
    """Maia3 UCI engine that emits the full per-legal-move policy and the WDL."""

    @torch.no_grad()
    def _evaluate(self, self_elo, oppo_elo):
        """One forward pass at the given Elos.

        Returns ``(policy, position_wdl)`` where ``policy`` is
        ``[(uci, percent), ...]`` over every legal move and ``position_wdl`` is
        ``(win, draw, loss)`` in permille from the side-to-move's perspective
        (``None`` for terminal positions).
        """
        if self.board.is_game_over():
            return [], None

        legal_mask = get_legal_moves_mask(self.board, self.all_moves_dict)
        if not bool(legal_mask.any()):
            return [], None

        tokens = self._tokens_from_history(self.history).unsqueeze(0).to(self.cfg.device)
        self_elos = torch.tensor([self_elo], dtype=torch.long, device=self.cfg.device)
        oppo_elos = torch.tensor([oppo_elo], dtype=torch.long, device=self.cfg.device)

        with autocast("cuda", enabled=self.cfg.use_amp and self.cfg.device.startswith("cuda")):
            logits_move, logits_value, _ = self.model(tokens, self_elos, oppo_elos)

        mask = legal_mask.to(self.cfg.device)
        logits = logits_move[0].float().masked_fill(~mask, float("-inf"))
        probs = torch.softmax(logits, dim=-1)

        policy = []
        for idx in torch.nonzero(mask, as_tuple=False).flatten().tolist():
            move = self._move_from_index(idx)
            if move is not None:
                policy.append((move.uci(), float(probs[idx]) * 100.0))

        position_wdl = wdl_from_value_logits(logits_value[0])
        return policy, position_wdl

    @staticmethod
    def _best_uci(policy):
        return max(policy, key=lambda kv: kv[1])[0] if policy else None

    def cmd_go(self, line):
        self.ensure_model_loaded()
        elos = getattr(self.cfg, "policy_elos", None)

        if elos:
            best_uci = None
            for elo in elos:
                policy, wdl = self._evaluate(elo, elo)
                for uci, pct in policy:
                    print(f"info string elo {elo} {uci} policy {pct:.4f}", flush=True)
                if wdl is not None:
                    print(f"info string elo {elo} position wdl {wdl[0]} {wdl[1]} {wdl[2]}",
                          flush=True)
                if best_uci is None:
                    best_uci = self._best_uci(policy)
            print(f"bestmove {best_uci or '0000'}", flush=True)
            return

        policy, wdl = self._evaluate(self.self_elo, self.oppo_elo)
        best_uci = self._best_uci(policy)

        # Standard UCI score line (position-level WDL) so GUIs can use this engine.
        if wdl is not None:
            print(f"info depth 1 score cp {cp_from_wdl(wdl)} wdl {wdl[0]} {wdl[1]} {wdl[2]} "
                  f"pv {best_uci or '0000'}", flush=True)
        for uci, pct in policy:
            print(f"info string {uci} policy {pct:.4f}", flush=True)
        if wdl is not None:
            print(f"info string position wdl {wdl[0]} {wdl[1]} {wdl[2]}", flush=True)
        print(f"bestmove {best_uci or '0000'}", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    # Pull out our extra flag before handing the rest to maia3's parser.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--elos", type=str, default=None,
                     help="Comma-separated Elos; emit policy + WDL for each (tagged 'elo <n>')")
    ns, rest = pre.parse_known_args(argv)

    cfg = parse_args(rest)
    cfg.policy_elos = (
        [int(x) for x in ns.elos.split(",") if x.strip()] if ns.elos else None
    )
    seed_everything(cfg.seed)
    Maia3PolicyEngine(cfg).run()


if __name__ == "__main__":
    main()
