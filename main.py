import io
import sys

# Ensure stdout/stderr are valid in --windowed / --noconsole mode
class NullWriter(io.StringIO):
    def write(self, s):
        return len(s) if s else 0
    def flush(self):
        pass

if sys.stdout is None:
    sys.stdout = NullWriter()
elif hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if sys.stderr is None:
    sys.stderr = NullWriter()
elif hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from gui import run_gui

if __name__ == "__main__":
    run_gui()
