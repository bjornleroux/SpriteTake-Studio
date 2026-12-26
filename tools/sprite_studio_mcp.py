"""Absolute-path entry point for MCP hosts that don't set a working directory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.mcp_server import main

if __name__ == "__main__":
    main()
