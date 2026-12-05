import os
SWITCH = 'PROTENIX_ROOT_FROZEN'
ROOT_ENV = 'PROTENIX_ROOT_DIR'
STOCK_DEFAULT_MODEL_NAME = 'protenix_base_default_v1.0.0'
DATA_CACHES = ('common/components.cif', 'common/components.cif.rdkit_mol.pkl', 'common/obsolete_release_date.csv', 'common/clusters-by-entity-40.txt')
TEMPLATE_CACHES = ('common/release_date_cache.json', 'common/obsolete_to_successor.json')
ESM_MARKERS = ('esm', 'ism')

def switch_on(environ) -> bool:
    return (environ.get(SWITCH) or '').strip() == '1'

def _option(argv, names, default):
    val = default
    it = iter(range(len(argv)))
    for i in it:
        a = argv[i]
        for n in names:
            if a == n and i + 1 < len(argv):
                val = argv[i + 1]
            elif a.startswith(n + '='):
                val = a[len(n) + 1:]
    return val

def effective(argv) -> dict:
    model = _option(argv, ('-n', '--model_name'), STOCK_DEFAULT_MODEL_NAME)
    tmpl = str(_option(argv, ('--use_template',), 'false')).strip().lower() in ('1', 'true', 'yes', 'y', 't')
    return {'model_name': model, 'use_template': tmpl}

def relpaths(model_name: str, use_template: bool) -> list:
    return list(DATA_CACHES) + (list(TEMPLATE_CACHES) if use_template else []) + [f'checkpoint/{model_name}.pt']

def check(environ, argv) -> str | None:
    if not switch_on(environ):
        return None
    eff = effective(argv)
    root = environ.get(ROOT_ENV)
    if any((m in eff['model_name'] for m in ESM_MARKERS)):
        return f"{SWITCH}=1 and --model_name {eff['model_name']} downloads the ESM checkpoints beside its own (stock/src/runner/inference.py:349-378); they are not frozen inputs of this kit — choose a checkpoint under {ROOT_ENV}/checkpoint/"
    rels = relpaths(eff['model_name'], eff['use_template'])
    missing = rels if not root else [r for r in rels if not os.path.isfile(os.path.join(root, r))]
    if not missing:
        return None
    return f"{SWITCH}=1 and frozen inputs absent under {ROOT_ENV}={root!r}: {missing} — the stock CLI would download them (stock/src/runner/inference.py:291-347; model_name {eff['model_name']}{(', --use_template on' if eff['use_template'] else '')}); nothing runs"
