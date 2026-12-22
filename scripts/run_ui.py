#!/usr/bin/env python3
"""Run the Streamlit UI."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Run Streamlit app."""
    app_path = Path(__file__).parent.parent / "app" / "main.py"

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", "8501",
        "--server.address", "localhost",
    ])


if __name__ == "__main__":
    main()
