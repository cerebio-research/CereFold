from __future__ import annotations

class Refused(RuntimeError):

    def __init__(self, reason: str, cell: dict | None=None):
        self.reason = reason
        self.cell = cell or {}
        super().__init__(f'triattn_exact refused: {reason} cell={self.cell}')
