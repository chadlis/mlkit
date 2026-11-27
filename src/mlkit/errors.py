"""The refusals of the kit: a code a reader of several repositories can match, and the exit number of `docs/design.md`, section 6."""

EXIT_OK = 0
EXIT_INVALID = 2
EXIT_STOP = 3
EXIT_FEATURE = 4
EXIT_OPEN_STOP = 5
EXIT_DATA = 6
EXIT_GATE = 7
EXIT_BUDGET = 8
EXIT_HELD_OUT = 9


class KitError(Exception):
    def __init__(self, code: str, exit: int, message: str, details: dict | None = None):
        super().__init__(message)
        self.code, self.exit, self.message, self.details = code, exit, message, details or {}
