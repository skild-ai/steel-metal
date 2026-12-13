"""Schedule the independent reset probes and the closed-loop Steel rollout."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import mlx.core as mx

objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]


@contextmanager
def autorelease_pool():
    pool = objc.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        objc.objc_autoreleasePoolPop(pool)


class WalkWorkers(ExitStack):
    def __enter__(self):
        from steel_walk_feedback import Exchange

        super().__enter__()
        self.exchange = Exchange
        self.physics = self.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-physics"))
        self.probes = self.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-probes"))
        self.probe_stream = self.probe_job = None
        return self

    def complete(self, exchange, controls, advance, final_value):
        def run():
            try:
                with autorelease_pool():
                    for i in range(controls):
                        inputs = exchange.receive(i)
                        exchange.publish(i, advance(i, inputs))
            except BaseException:
                exchange.cancel()
                raise

        job = self.physics.submit(run)
        try:
            mx.eval(final_value)
        except BaseException:
            exchange.cancel()
            job.exception()
            raise
        job.result()

    def schedule_probes(self, advance):
        def run():
            # MLX creates a stream in the thread which owns it.
            if self.probe_stream is None:
                self.probe_stream = mx.new_stream(mx.gpu)
            with autorelease_pool(), mx.stream(self.probe_stream):
                advance()

        self.probe_job = self.probes.submit(run)

    def finish_probes(self):
        if self.probe_job is not None:
            try:
                self.probe_job.result()
            finally:
                self.probe_job = None
