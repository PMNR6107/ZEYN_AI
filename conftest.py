"""
Pytest configuration for ZEYN_AI.
Ensures root directory is on sys.path and provides test utilities.
"""

import os
import socket
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def get_free_port() -> int:
    """Finds an unused ephemeral port on localhost to eliminate port collisions."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
