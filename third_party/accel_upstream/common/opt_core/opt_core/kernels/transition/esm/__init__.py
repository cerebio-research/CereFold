import importlib
import sys
SIBLING_NAMES = ('ef2_t16_nvjit', 'ef2_t16_transition')

def bind_names():
    bound = {}
    for name in SIBLING_NAMES:
        mod = sys.modules.get(name)
        if mod is None:
            mod = importlib.import_module(__name__ + '.' + name)
            mod = sys.modules.setdefault(name, mod)
        bound[name] = getattr(mod, '__file__', None)
    return bound
