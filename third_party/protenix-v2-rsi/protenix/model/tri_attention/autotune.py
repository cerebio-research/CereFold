from __future__ import annotations
import builtins
import json
import logging
import os
import time
from multiprocessing import Lock
from typing import Any, Callable, Dict, List, Optional
import triton
from protenix.model.tri_attention.autotune_helpers import config_dir, config_to_dict, device_capability, dict_to_config
FILE_LOCK = Lock()
logger = logging.getLogger(__name__)

class Autotuner(triton.runtime.Autotuner):

    def __init__(self, fn: Callable, arg_names: List[str], configs: List[triton.Config], key: List[str], reset_to_zero: List[str], restore_value: List[str], pre_hook: Optional[Callable]=None, post_hook: Optional[Callable]=None, prune_configs_by: Optional[Dict]=None, warmup: Optional[int]=None, rep: Optional[int]=None, use_cuda_graph: bool=False) -> None:
        super().__init__(fn, arg_names, configs, key, reset_to_zero, restore_value, pre_hook, post_hook, prune_configs_by, warmup, rep, use_cuda_graph)
        self.cache_file = None
        if config_dir is not None:
            config_dir.mkdir(parents=True, exist_ok=True)
            self.cache_file = config_dir / f'{fn.__name__}_{device_capability}.json'
            if self.cache_file.exists():
                try:
                    with FILE_LOCK, open(self.cache_file, 'rb') as f:
                        self.cache = {k: dict_to_config(v) for (k, v) in json.load(f).items()}
                except Exception as e:
                    print(f'Warning: Could not load autotune cache from {self.cache_file}: {e}')
                    self.cache = {}

    def _write_cache_to_disk(self) -> None:
        if self.cache_file is None:
            return
        temp_file = f'{self.cache_file}.{os.getpid()}.tmp'
        try:
            with FILE_LOCK:
                with open(temp_file, 'w') as f:
                    json.dump({k: config_to_dict(v) for (k, v) in self.cache.items()}, f, indent=4)
                os.replace(temp_file, self.cache_file)
        except Exception as e:
            print(f'Warning: Failed to write autotune cache: {e}')
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        self.nargs = dict(zip(self.arg_names, args))
        used_cached_result = True
        if len(self.configs) > 1:
            all_args = {**self.nargs, **kwargs}
            _args = {k: v for (k, v) in all_args.items() if k in self.arg_names}
            key = [_args[key] for key in self.keys if key in _args]
            for (_, arg) in _args.items():
                if hasattr(arg, 'dtype'):
                    key.append(str(arg.dtype))
            key = '_'.join(map(str, key))
            if key not in self.cache:
                used_cached_result = False
                pruned_configs = self.prune_configs(kwargs)
                bench_start = time.time()
                timings = {config: self._bench(*args, config=config, **kwargs) for config in pruned_configs}
                bench_end = time.time()
                self.bench_time = bench_end - bench_start
                self.cache[key] = builtins.min(timings, key=timings.get)
                full_nargs = {**self.nargs, **kwargs, **self.cache[key].all_kwargs()}
                self.pre_hook(full_nargs, reset_only=True)
                self.configs_timings = timings
                self._write_cache_to_disk()
            config = self.cache[key]
        else:
            config = self.configs[0]
        self.best_config = config
        if os.getenv('TRITON_PRINT_AUTOTUNING', None) == '1' and (not used_cached_result):
            print(f'Triton autotuning for function {self.base_fn.__name__} finished after {self.bench_time:.2f}s; best config selected: {self.best_config};')
        if config.pre_hook is not None:
            full_nargs = {**self.nargs, **kwargs, **config.all_kwargs()}
            config.pre_hook(full_nargs)
        ret = self.fn.run(*args, **kwargs, **config.all_kwargs())
        self.nargs = None
        return ret

def autotune(configs: List[triton.Config], key: List[str], prune_configs_by: Optional[Dict]=None, reset_to_zero: Optional[List[str]]=None, restore_value: Optional[List[str]]=None, pre_hook: Optional[Callable]=None, post_hook: Optional[Callable]=None, warmup: Optional[int]=None, rep: Optional[int]=None, use_cuda_graph: bool=False, do_bench: Optional[Callable]=None) -> Callable:

    def decorator(fn: Callable) -> Autotuner:
        return Autotuner(fn, fn.arg_names, configs, key, reset_to_zero, restore_value, pre_hook=pre_hook, post_hook=post_hook, prune_configs_by=prune_configs_by, warmup=warmup, rep=rep, use_cuda_graph=use_cuda_graph)
    return decorator
