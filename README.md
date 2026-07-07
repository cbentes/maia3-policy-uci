# maia3-policy-uci

A small UCI chess engine that exposes the **Maia-3 human-move policy** — the
probability, per legal move, that a human at a given Elo would play it.

It wraps [CSSLab/maia3](https://github.com/CSSLab/maia3). The stock `maia3-uci`
prints only WDL on its info lines and caps candidates at `MultiPV` (≤ 20), so it
can't tell you the policy of an *arbitrary* move. This engine computes the
softmax over **all** legal moves and reports each one.

## Output

On every `go` (one neural-net forward pass — search limits are ignored), it
reports two things from Maia-3, conditioned on the player's Elo:

- **Policy** — a probability per legal move (how likely a human is to play it),
  one line per move, as a percentage; policies sum to ~100%.
- **Value (WDL)** — the human win/draw/loss outcome predicted for the current
  position, **from the side-to-move's perspective**, in permille (sums to ~1000).

```
info depth 1 score cp -37 wdl 468 27 505 pv e7e5   # standard UCI line (GUI-usable)
info string e7e5 policy 49.6374
info string c7c5 policy 14.7032
info string d7d5 policy 9.3771
...
info string position wdl 468 27 505               # win/draw/loss, side to move
bestmove e7e5                                      # policy argmax
```

A standard `info ... score cp ... wdl ...` line (derived from the position WDL)
is emitted so the engine works as an ordinary "play like a human at Elo X" engine
in any UCI GUI.

### Policy across rating levels

Pass `--elos` to emit policy + WDL for several ratings in one `go`, each line
tagged `elo <n>`. Maia-3 conditions on Elo **continuously** (clamped to 0–5000),
so any rating works — including well below or above original Maia's 1100–1900
band:

```
$ maia3-policy-uci --model maia3-79m --use-uci-history --elos 600,1500,2100
...
info string elo 600 e7e5 policy 66.0475
info string elo 1500 e7e5 policy 49.6374
info string elo 2100 e7e5 policy 23.9097
info string elo 600 position wdl 419 42 539
...
```

(`SelfElo`/`OppoElo` are ignored in this mode; `bestmove` is the argmax at the
first listed Elo.)

## Install

```bash
pip install git+https://github.com/cbentes/maia3-policy-uci
# Pre-download the model checkpoint (cached after the first run):
maia3-cache --model maia3-79m
```

`maia3` (and thus `torch`) is pulled in as a dependency.

## Usage

As a standalone command:

```bash
maia3-policy-uci --model maia3-79m --use-uci-history --device cpu
```

From any UCI client (here, python-chess):

```python
import chess, chess.engine

engine = chess.engine.SimpleEngine.popen_uci([
    "maia3-policy-uci", "--model", "maia3-79m", "--use-uci-history", "--device", "cpu",
])
engine.configure({"SelfElo": 1500, "OppoElo": 1500})

board = chess.Board(); board.push_san("e4")
with engine.analysis(board, chess.engine.Limit(nodes=1)) as analysis:
    for info in analysis:
        s = info.get("string")
        if s and " policy " in s:
            uci, _, pct = s.split()
            print(uci, pct)
engine.quit()
```

### Options

- `--elos 600,1500,2100` — emit policy + WDL for each rating in one `go` (added
  by this project).
- Inherited from `maia3-uci`: `--model` (e.g. `maia3-79m`), `--device`,
  `--use-uci-history`, and the UCI options `SelfElo` / `OppoElo` / `Elo` (the
  rated level the policy is conditioned on, continuous 0–5000).

Available models: `maia3-5m`, `maia3-23m`, `maia3-79m` (and the 3M ablation).

## License

**AGPL-3.0-or-later** (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)) — it
is a derivative of the AGPL-licensed `maia3`. Run it as a separate process and
communicate over UCI to keep it at arm's length from other code.

## Credits

Maia-3 and the underlying models are by the
[University of Toronto CSSLab](https://github.com/CSSLab/maia3). This project
only adds policy output over UCI.

