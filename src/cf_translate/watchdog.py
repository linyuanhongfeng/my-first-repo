"""MCP 服务的父进程存活看护。

Windows 没有 Unix 的进程组信号传播：父进程退出时不会自动杀掉子进程，
MCP 服务端会变成孤儿一直挂着。表现出来就是「客户端已关闭 / 重连了，
旧进程还在」，改完代码不生效——因为客户端连的还是旧进程。

为什么不能用 ``os.getppid()`` 轮询：

Windows 的 ppid 是进程创建时写入的静态值，父进程退出后**不会更新**
（不像 Linux 会 reparent 到 1）。所以「ppid 变了」这个判断在 Windows 上
永远不成立，必须改用进程句柄等待父进程结束。

各平台做法：

- Windows：``OpenProcess`` 拿父进程句柄，``WaitForSingleObject`` 阻塞等待；
- POSIX：父进程退出后 ``getppid()`` 会变成 1，轮询即可。

看护只针对**自己的父进程**，不影响同级的其他 MCP 进程或多会话实例。
"""

from __future__ import annotations

import os
import sys
import threading
import time

# POSIX 下的轮询间隔。Windows 走句柄等待，不需要轮询。
_POLL_SECONDS = 5.0


def _wait_parent_windows(ppid: int) -> None:
    """阻塞等待父进程退出（Windows）。"""
    import ctypes

    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, ppid)
    if not handle:
        # 拿不到句柄说明父进程已经没了，直接退出。
        os._exit(0)
    try:
        kernel32.WaitForSingleObject(handle, INFINITE)
    finally:
        kernel32.CloseHandle(handle)
    # 句柄被 signal 说明父进程已退出。
    os._exit(0)


def _wait_parent_posix(ppid: int, interval: float = _POLL_SECONDS) -> None:
    """轮询等待父进程退出（POSIX）。"""
    while True:
        time.sleep(interval)
        # 父进程退出后子进程会被 init 收养，ppid 变成 1。
        if os.getppid() != ppid or os.getppid() == 1:
            os._exit(0)


def _watch_parent(interval: float = _POLL_SECONDS) -> None:
    ppid = os.getppid()
    if ppid <= 0:
        return
    if sys.platform == "win32":
        _wait_parent_windows(ppid)
    else:
        _wait_parent_posix(ppid, interval)


def start_parent_watchdog(interval: float = _POLL_SECONDS) -> threading.Thread:
    """启动父进程看护线程，返回该线程（守护线程，不阻塞退出）。"""
    thread = threading.Thread(
        target=_watch_parent,
        args=(interval,),
        name="parent-watchdog",
        daemon=True,
    )
    thread.start()
    return thread
