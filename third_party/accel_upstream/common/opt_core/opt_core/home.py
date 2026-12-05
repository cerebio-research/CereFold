from __future__ import annotations
import os
import sys
from typing import Iterable, Mapping, Optional, Sequence
ENV_TREE = 'MODEL_OPT'

class HomeError(RuntimeError):
    pass

def tree_home(package_file: str, *, env_tree: str=ENV_TREE, env_home: Optional[str]=None, levels: int=2, require: Iterable[str]=(), environ: Optional[Mapping[str, str]]=None) -> str:
    environ = os.environ if environ is None else environ
    if env_home and environ.get(env_home):
        (home, how) = (os.path.abspath(environ[env_home]), f'${env_home}')
    elif env_tree and environ.get(env_tree):
        (home, how) = (os.path.abspath(environ[env_tree]), f'${env_tree}')
    else:
        d = os.path.dirname(os.path.abspath(package_file))
        for _ in range(levels):
            d = os.path.dirname(d)
        (home, how) = (d, f'{levels} levels above the package')
    missing = [r for r in require if not os.path.exists(os.path.join(home, r))]
    if missing:
        variables = ' or '.join((v for v in (env_home, env_tree) if v))
        raise HomeError(f"engine directory {home} ({how}) lacks {', '.join(missing)}: set {variables} to the engine directory")
    return home

def opt_home(package_file: str, **kw) -> str:
    return os.path.join(tree_home(package_file, **kw), 'opt')

def kit_path(tree: str, *rel: str) -> str:
    return os.path.join(tree, *rel)

def place_on_sys_path(entries: Sequence[str], *, after: Optional[str]=None, path: Optional[list]=None) -> list:
    path = sys.path if path is None else path
    entries = [os.path.abspath(e) for e in entries]
    for e in entries:
        while e in path:
            path.remove(e)
    at = 0
    if after is not None and after in path:
        at = path.index(after) + 1
    for (i, e) in enumerate(entries):
        path.insert(at + i, e)
    return path
