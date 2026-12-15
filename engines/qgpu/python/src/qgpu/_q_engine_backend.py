"""Entry-point bridge for q_engine backend discovery."""


def get_backends():
    from q_engine.backends.qgpu import get_backends as _get_backends
    return _get_backends()
