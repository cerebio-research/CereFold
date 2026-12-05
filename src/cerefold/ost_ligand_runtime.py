"""Run native OST with a diagnostic residue-pair serialization compatibility fix."""
import runpy
import sys
from pathlib import Path


def pair_notation(original, residue):
    if isinstance(residue, (tuple, list)):
        return [pair_notation(original, r) for r in residue]
    return original(residue)


def main(argv=None):
    script = Path(sys.executable).resolve().parent.parent / 'libexec/openstructure/ost-compare-ligand-structures'
    namespace = runpy.run_path(str(script))
    native_main = namespace['_Main']
    globals_ = native_main.__globals__
    original = globals_['_QualifiedResidueNotation']
    original_argv = sys.argv
    try:
        globals_['_QualifiedResidueNotation'] = lambda residue: pair_notation(original, residue)
        sys.argv = [str(script), *(argv if argv is not None else original_argv[1:])]
        return native_main()
    finally:
        globals_['_QualifiedResidueNotation'] = original
        sys.argv = original_argv


if __name__ == '__main__':
    main()
