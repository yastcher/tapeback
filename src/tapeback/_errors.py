"""The errors whose message is all a person needs."""


class TapebackError(RuntimeError):
    """What tapeback will not or cannot do, and why. A command ends with it in a line, and the tray
    logs one; an error of any other class is a defect, and keeps its traceback."""
