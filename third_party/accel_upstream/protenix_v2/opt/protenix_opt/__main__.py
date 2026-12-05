import sys
from . import _core
_core.gate()
_why = _core.producer_refusal()
if _why:
    sys.stderr.write(f'[protenix-opt] NOT ACTIVE: {_why}\n')
    sys.stderr.flush()
    sys.exit(3)
from .cli import main
if __name__ == '__main__':
    sys.exit(main())
