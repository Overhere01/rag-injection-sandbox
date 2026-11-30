"""RAG Injection Sandbox: test any RAG app against indirect prompt injection hidden in its documents."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORKSPACE = Path(os.getenv("RIS_WORKSPACE", ROOT / "workspace"))  # everything a user creates lives here
WORKSPACE.mkdir(parents=True, exist_ok=True)
