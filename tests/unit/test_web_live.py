"""Live delivery preserves frame identity while coalescing slow consumers."""

import asyncio
import threading

from cv_object_detection.web.live import LatestResultStream


def test_slow_consumer_receives_latest_frame_without_a_backlog():
    async def check():
        stream = LatestResultStream()
        for index in range(1000):
            stream.publish({"frame_index": index})
        assert await asyncio.wait_for(stream.receive(), 1) == {"frame_index": 999}
        stream.publish({"frame_index": 1000})
        assert await asyncio.wait_for(stream.receive(), 1) == {"frame_index": 1000}
        stream.close()

    asyncio.run(check())


def test_worker_publish_wakes_waiter_and_close_releases_connection():
    async def check():
        stream = LatestResultStream()
        worker = threading.Thread(target=stream.publish, args=({"frame_index": 7},))
        worker.start()
        assert await asyncio.wait_for(stream.receive(), 1) == {"frame_index": 7}
        worker.join(timeout=1)
        stream.close()
        assert await asyncio.wait_for(stream.receive(), 1) is None
        stream.publish({"frame_index": 8})  # A closed browser cannot retain new frames.

    asyncio.run(check())


def test_a_slow_viewer_does_not_hold_back_other_viewers():
    async def check():
        fast, slow = LatestResultStream(), LatestResultStream()
        for index in range(20):
            message = {"frame_index": index}
            fast.publish(message)
            slow.publish(message)
            assert await asyncio.wait_for(fast.receive(), 1) == message
        assert await asyncio.wait_for(slow.receive(), 1) == {"frame_index": 19}
        fast.close()
        slow.close()

    asyncio.run(check())


def test_cancelled_wait_can_be_resumed_after_heartbeat_timeout():
    async def check():
        stream = LatestResultStream()
        receiver = asyncio.create_task(stream.receive())
        await asyncio.sleep(0)
        receiver.cancel()
        try:
            await receiver
        except asyncio.CancelledError:
            pass
        stream.publish({"frame_index": 3})
        assert await asyncio.wait_for(stream.receive(), 1) == {"frame_index": 3}
        stream.close()

    asyncio.run(check())
