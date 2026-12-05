import importlib
_LAZY = ('fab_batched', 'bias_layout')

def __getattr__(name):
    if name in _LAZY:
        return importlib.import_module(__name__ + '.' + name)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))

def __dir__():
    return sorted(list(globals()) + list(_LAZY))
