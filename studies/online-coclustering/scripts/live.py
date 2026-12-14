# Copyright 2026 CiviqHub SAS
# SPDX-License-Identifier: Apache-2.0

"""Draw the stream of the live notebook, or replay it into a GIF or an HTML player.

The stream of ``notebooks/live.ipynb`` is ``data/live_stream.npz``: one week of a small
Project (scenario S0 with the clear tables of :func:`selene_stream.live.clear_tables`,
seed 2), drawn once and committed, so that every replay sees the same events at the same
timestamps. To draw it again (it does not change unless the simulator does)::

    python scripts/live.py --draw data/live_stream.npz

To replay it without Jupyter, into an animation (about a minute)::

    python scripts/live.py --gif build/live/exact.gif
    python scripts/live.py --estimator stored --html build/live/stored.html

``build/`` is not versioned.
"""

import argparse
import time
from pathlib import Path
from typing import get_args

from selene_stream.live import ESTIMATORS, Estimator, Stream, draw_stream, estimator, replay
from selene_stream.view import animate

HERE = Path(__file__).resolve().parent.parent
STREAM = HERE / "data" / "live_stream.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draw", type=Path, help="draw the stream and write it there")
    parser.add_argument("--stream", type=Path, default=STREAM, help="the stream to replay")
    parser.add_argument("--estimator", choices=get_args(Estimator), default="exact")
    parser.add_argument("--start", type=float, default=8.0, help="hours fitted cold first")
    parser.add_argument("--every", type=int, default=2, help="batches per image")
    parser.add_argument("--fps", type=float, default=8.0, help="images per second")
    parser.add_argument("--gif", type=Path, help="write a GIF there")
    parser.add_argument("--html", type=Path, help="write an HTML player there")
    arguments = parser.parse_args()
    if arguments.draw is not None:
        arguments.draw.parent.mkdir(parents=True, exist_ok=True)
        stream = draw_stream()
        stream.save(arguments.draw)
        print(f"wrote {arguments.draw}: {len(stream.log)} events, recipe {stream.recipe}")
    if arguments.gif is None and arguments.html is None:
        return
    stream = Stream.load(arguments.stream)
    name: Estimator = arguments.estimator
    tic = time.perf_counter()
    frames = list(replay(stream, estimator(name), start=arguments.start))
    print(f"replayed {len(frames) - 1} batches in {time.perf_counter() - tic:.1f} s")
    animation = animate(
        stream, frames, title=ESTIMATORS[name], every=arguments.every, interval=1e3 / arguments.fps
    )
    if arguments.gif is not None:
        arguments.gif.parent.mkdir(parents=True, exist_ok=True)
        animation.save(arguments.gif, writer="pillow", fps=arguments.fps)
        print(f"wrote {arguments.gif}")
    if arguments.html is not None:
        arguments.html.parent.mkdir(parents=True, exist_ok=True)
        arguments.html.write_text(animation.to_jshtml(fps=arguments.fps))
        print(f"wrote {arguments.html}")


if __name__ == "__main__":
    main()
