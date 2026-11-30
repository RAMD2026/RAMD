"""Debug output, shown only with --verbose."""

VERBOSE = False


def set_verbose(on: bool) -> None:
    global VERBOSE
    VERBOSE = bool(on)


def debug(*args, **kwargs) -> None:
    if VERBOSE:
        print(*args, **kwargs)
