import sys

from .core import isolated
from .core.cli import main
from .core.usage import invoke

isolated.restart_argv = [sys.executable, "-m", "tools.dk", *sys.argv[1:]]   # a landing may restart the command
raise SystemExit(invoke(main))
