import signal

_INTERRUPTED = False


def _sigint_handler(signum, frame):
    global _INTERRUPTED
    _INTERRUPTED = True
    print("\n[Ctrl+C detected; saving state after the current item]")


def setup_interrupt_handler():
    signal.signal(signal.SIGINT, _sigint_handler)
