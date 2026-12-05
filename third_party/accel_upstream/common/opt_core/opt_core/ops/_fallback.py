try:
    from fpf_engines import FPFFallback
except Exception:

    class FPFFallback(Exception):

        def __init__(self, reason):
            super().__init__(reason)
            self.reason = reason
__all__ = ['FPFFallback']
