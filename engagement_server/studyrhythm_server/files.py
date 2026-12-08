"""Where the program's files are, run from its folder or as the exe."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def resource(*parts):
    """A file of the base layer (the icon): in the exe's unpacked files, or beside the code when it is run from its folder."""
    return os.path.join(getattr(sys, "_MEIPASS", HERE), *parts)


def workspace(*parts):
    """A file of the workspace folder (settings.json, data/): beside the code, or for the exe in the 01_workspace next to it."""
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "01_workspace", *parts)
    return os.path.join(HERE, *parts)
