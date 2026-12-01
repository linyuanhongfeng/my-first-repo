"""跨进程写入锁。

MCP 服务通常是 stdio 单客户端进程：多个子代理各自启动一个 MCP 进程时，
``threading.RLock`` 只能保护各自进程内的线程，无法阻止任务 JSON、staging
批次和 revision 的跨进程读-改-写竞争。本模块用文件锁把所有 MCP 写操作串行化。

Windows 使用 ``msvcrt.locking``，POSIX 使用 ``fcntl.flock``。锁文件位于
``data/runtime/mcp-write.lock``，属于运行态文件，不进入 Git。
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .paths import get_project_root, runtime_dir

_LOCK_FILE_NAME = "mcp-write.lock"
_LOCK_POLL_SECONDS = 0.05
# 单次写操作正常几百毫秒就完成；等 15 秒还拿不到锁，基本可以确定是异常
# （进程被强杀导致锁未释放），应立即报错而不是让用户干等两分钟。
_DEFAULT_TIMEOUT_SECONDS = 15.0


@contextmanager
def mcp_write_lock(
    root: str | Path | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """获取项目级跨进程写锁；超时抛 ``TimeoutError``。

    只包住真正的写操作（不要包住整个 MCP 进程生命周期），退出 with 即释放。
    """
    base = get_project_root(root)
    folder = runtime_dir(base)
    folder.mkdir(parents=True, exist_ok=True)
    lock_path = folder / _LOCK_FILE_NAME
    handle = lock_path.open("a+b")
    try:
        # msvcrt.locking 需要锁一个真实存在的字节区域。
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        _acquire(handle, timeout)
        try:
            yield
        finally:
            _release(handle)
    finally:
        handle.close()


def _acquire(handle, timeout: float) -> None:
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "等待 MCP 写入锁超时：另一个任务正在写入，请稍后重试"
                ) from None
            time.sleep(_LOCK_POLL_SECONDS)


def _release(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        # 进程退出或文件已关闭时系统会自动释放锁，不覆盖原始异常。
        pass
