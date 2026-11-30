import os
import tempfile

# Every test session gets its own workspace (database, caches), set before `ris` is imported.
os.environ["RIS_WORKSPACE"] = tempfile.mkdtemp(prefix="ris-test-")
