import asyncio
import threading
import time
import anyio
from app.pipeline.orchestrator import blocking_call


def test_stream_cancellation_drains_inference_and_releases_lease():
    async def run():
        lock = asyncio.Lock()
        completed = threading.Event()
        def work():
            time.sleep(.05)
            completed.set()
        with anyio.move_on_after(.01) as scope:
            async with lock:
                await blocking_call(work)
        assert scope.cancel_called and completed.is_set()
        await asyncio.wait_for(lock.acquire(), .2)
        lock.release()
    asyncio.run(run())


def test_explicit_task_cancellation_waits_for_native_work():
    async def run():
        completed = threading.Event()
        def work():
            time.sleep(.05)
            completed.set()
        task = asyncio.create_task(blocking_call(work))
        await asyncio.sleep(.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert task.cancelled() and completed.is_set()
    asyncio.run(run())
