"""One training run's log, in its own folder. runs/<prefix>_<timestamp>/ holds
run.log (what the terminal showed), run.jsonl (config, each eval, summary, how it
ended) and checkpoint.pt.

Adapted from llm-final's logger, without wandb.
"""

import io
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path
from types import TracebackType
from typing import Any, NamedTuple, Self, TextIO

import torch

ROOT = Path(__file__).parents[1]  # the repo
RUNS = ROOT / 'runs'
TIME_FORMAT = '%Y-%m-%d %H:%M:%S'  # start and end times, in run.log and run.jsonl
# ANSI colour codes (show paints names in a terminal or notebook), junk in a .log
ANSI = re.compile(r'\x1b\[[0-9;]*m')


class EvalRow(NamedTuple):
    """What train records at each evaluation."""

    step: int
    lr: float
    train_loss: float
    val_loss: float
    # the largest pre-clip gradient norm over the steps since the last eval;
    # nan at step 0
    grad_norm: float


class Tee(io.TextIOBase):
    """Stands in for sys.stdout: each print goes to the terminal and, uncoloured,
    to a file.
    """

    def __init__(self, terminal: TextIO, file: TextIO):
        self.terminal = terminal
        self.file = file

    def write(self, s: str) -> int:
        self.file.write(ANSI.sub('', s))
        return self.terminal.write(s)

    def flush(self) -> None:
        self.terminal.flush()
        self.file.flush()

    def isatty(self) -> bool:  # so show still colours what the terminal gets
        return self.terminal.isatty()


class Run:
    """A run's folder and logs, from creation until finish (or the end of a with
    block).
    """

    def __init__(self, prefix: str, config: dict[str, Any], *, root: Path = RUNS):
        # the timestamp sorts as text, so the last name with a prefix is the latest run
        self.t0 = time.time()
        self.started = time.localtime(self.t0)
        self.name = f'{prefix}_{time.strftime("%Y-%m-%d_%H-%M-%S", self.started)}'
        self.dir = root / self.name
        # never reuse a folder: a second run in the same second fails here
        self.dir.mkdir(parents=True)
        self.jsonl_path = self.dir / 'run.jsonl'
        # line buffered, so a killed run keeps every line printed before it
        self.log_path = self.dir / 'run.log'
        self.log_file = self.log_path.open('w', buffering=1)
        self.terminal = sys.stdout
        sys.stdout = Tee(self.terminal, self.log_file)
        started_at = time.strftime(TIME_FORMAT, self.started)
        self.write({'event': 'start', 'time': started_at})
        self.write({'event': 'config', **config})
        print(self.log_path.relative_to(ROOT, walk_up=True))  # runs/<name>/run.log
        print(f'run started {started_at}')
        for k, v in config.items():  # one line per part: gpt=..., then train=...
            print(f'{k}={v}')

    @property
    def checkpoint_path(self) -> Path:
        return self.dir / 'checkpoint.pt'

    def write(self, line: dict[str, Any]) -> None:
        """One JSON line. NaN and inf as null: Python's json writes NaN, which jq
        rejects.
        """
        clean = {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in line.items()
        }
        with self.jsonl_path.open('a') as f:
            f.write(json.dumps(clean) + '\n')

    def log(self, row: EvalRow, *, elapsed_s: float) -> None:
        line = {'event': 'log', **row._asdict(), 'elapsed_s': elapsed_s}
        if torch.cuda.is_available():
            # peak since the process started, not current, so it shows the largest batch
            line['gpu_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        self.write(line)

    def summary(self, **numbers: float) -> None:
        """A few numbers for the whole run (best val loss and its step)."""
        self.write({'event': 'summary', **numbers})

    def finish(self, *, error: BaseException | None = None) -> None:
        """Write how the run ended and give sys.stdout back. Python still prints the
        traceback of an uncaught error, after this.
        """
        if error is None:
            status = 'finished'
        elif isinstance(error, KeyboardInterrupt):
            status = 'interrupted'
        else:
            status = 'failed'
        # the line a traceback ends with, e.g. "ValueError: loss is nan"
        error_line = (
            None if error is None else traceback.format_exception_only(error)[0].strip()
        )
        finished_at = time.strftime(TIME_FORMAT)
        elapsed_s = round(time.time() - self.t0, 1)
        # the .log's last line says how the run ended; without one, it was killed.
        # After a blank line, apart from whatever the run printed last
        print(
            f'\nrun {status} {finished_at} ({elapsed_s:.0f}s)'
            + (f': {error_line}' if error_line else '')
        )
        self.write(
            {
                'event': 'end',
                'status': status,
                'time': finished_at,
                'elapsed_s': elapsed_s,
                'error': error_line,
            }
        )
        sys.stdout = self.terminal
        self.log_file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.finish(error=error)  # also on an exception, so the files say it failed


def latest_run(prefix: str, *, root: Path = RUNS) -> Path:
    """The newest runs/<prefix>_<timestamp> folder."""
    # a timestamp right after the prefix, so shakespeare doesn't pick up
    # shakespeare_char_...
    name = re.compile(re.escape(prefix) + r'_[\d_-]+')
    runs = sorted(d for d in root.glob(f'{prefix}_*') if name.fullmatch(d.name))
    if not runs:
        raise FileNotFoundError(f'no run named {prefix}_<timestamp> in {root}')
    return runs[-1]
