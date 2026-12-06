import sys
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import CDLL, c_void_p
from functools import cache


@cache
def _objc_runtime() -> CDLL:
    runtime = CDLL("/usr/lib/libobjc.A.dylib")
    runtime.objc_autoreleasePoolPush.argtypes = ()
    runtime.objc_autoreleasePoolPush.restype = c_void_p
    runtime.objc_autoreleasePoolPop.argtypes = (c_void_p,)
    runtime.objc_autoreleasePoolPop.restype = None
    return runtime


@contextmanager
def autorelease_pool() -> Iterator[None]:
    if sys.platform != "darwin":
        yield
        return

    runtime = _objc_runtime()
    token = runtime.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        runtime.objc_autoreleasePoolPop(token)
