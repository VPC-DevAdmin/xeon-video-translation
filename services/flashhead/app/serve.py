"""Entry point for one or several GPUs.

    python -m app.serve                                 # one GPU (same as uvicorn app.main:app)
    torchrun --nproc_per_node=2 -m app.serve            # Ulysses sequence parallel on two GPUs

Every rank loads the pipeline together (the collectives need all of them). Rank 0
then serves HTTP and warms up; the other ranks follow its model operations."""

import os

import uvicorn

from . import main


def run() -> None:
    port = int(os.environ.get("FLASHHEAD_PORT", "8094"))
    if main.WORLD > 1:
        main._load()
        if main.RANK != 0:
            main.follow()
            return
    uvicorn.run(main.app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    run()
