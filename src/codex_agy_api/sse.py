"""Server-Sent Events (SSE) heartbeat wrapper to prevent idle timeouts behind reverse proxies."""
from __future__ import annotations

import queue
import threading
from typing import Iterator

OPENAI_SSE_PING = b": keep-alive\n\n"
ANTHROPIC_SSE_PING = b'event: ping\ndata: {"type":"ping"}\n\n'
_DONE = object()


def with_sse_heartbeat(
    source: Iterator[bytes],
    *,
    interval_seconds: float,
    ping: bytes = OPENAI_SSE_PING,
) -> Iterator[bytes]:
    """在上游流长时间无输出（如深度思考）时定期发送心跳帧，防止代理或客户端断开连接。"""
    if interval_seconds <= 0:
        yield from source
        return

    out_queue: queue.Queue[bytes | object | tuple[object, BaseException]] = queue.Queue(maxsize=64)
    error_tag = object()
    cancelled = threading.Event()

    def _pump() -> None:
        try:
            for item in source:
                if cancelled.is_set():
                    break
                while not cancelled.is_set():
                    try:
                        out_queue.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not cancelled.is_set():
                out_queue.put((error_tag, exc))
        finally:
            close_fn = getattr(source, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            try:
                out_queue.put_nowait(_DONE)
            except queue.Full:
                pass

    worker = threading.Thread(target=_pump, daemon=True, name="sse-heartbeat-pump")
    worker.start()
    try:
        while True:
            try:
                item = out_queue.get(timeout=interval_seconds)
            except queue.Empty:
                yield ping
                continue
            if item is _DONE:
                return
            if isinstance(item, tuple) and len(item) == 2 and item[0] is error_tag:
                raise item[1]
            yield item  # type: ignore[misc]
    finally:
        cancelled.set()
        while not out_queue.empty():
            try:
                out_queue.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=1.0)
