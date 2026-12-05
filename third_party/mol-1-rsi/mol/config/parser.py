import argparse
import copy
import shlex
import sys
from typing import Any, Optional, Union
import yaml
from ml_collections.config_dict import ConfigDict
from mol.config.types import DefaultNoneWithType, get_bool_value, GlobalConfigValue, ListValue, RequiredValue, ValueMaybeNone

class ArgumentNotSet(object):
    pass

class ConfigManager(object):

    def __init__(self, global_configs: dict, fill_required_with_null: bool=False):
        self.global_configs = global_configs
        self.fill_required_with_null = fill_required_with_null
        (self.config_infos, self.default_configs) = self.get_config_infos()

    def get_value_info(self, value) -> tuple[Any, Optional[Any], Optional[bool], Optional[bool]]:
        if isinstance(value, DefaultNoneWithType):
            return (value.dtype, None, True, False)
        elif isinstance(value, ValueMaybeNone):
            return (value.dtype, value.value, True, False)
        elif isinstance(value, RequiredValue):
            if self.fill_required_with_null:
                return (value.dtype, None, True, False)
            else:
                return (value.dtype, None, False, True)
        elif isinstance(value, GlobalConfigValue):
            return self.get_value_info(self.global_configs[value.global_key])
        elif isinstance(value, ListValue):
            return (value.dtype, value.value, False, False)
        elif isinstance(value, list):
            return (type(value[0]), value, False, False)
        else:
            return (type(value), value, False, False)

    def _get_config_infos(self, config_dict: dict) -> dict:
        all_keys = {}
        default_configs = {}
        for (key, value) in config_dict.items():
            assert '.' not in key
            if isinstance(value, dict):
                (children_keys, children_configs) = self._get_config_infos(value)
                all_keys.update({f'{key}.{child_key}': child_value_type for (child_key, child_value_type) in children_keys.items()})
                default_configs[key] = children_configs
            else:
                value_info = self.get_value_info(value)
                all_keys[key] = value_info
                default_configs[key] = value_info[1]
        return (all_keys, default_configs)

    def get_config_infos(self):
        return self._get_config_infos(self.global_configs)

    def _merge_configs(self, new_configs: dict, global_configs: dict, local_configs: dict, prefix='') -> ConfigDict:
        for (key, value) in local_configs.items():
            if isinstance(value, dict):
                continue
            full_key = f'{prefix}.{key}' if prefix else key
            (dtype, default_value, allow_none, required) = self.config_infos[full_key]
            if full_key in new_configs and (not isinstance(new_configs[full_key], ArgumentNotSet)):
                if allow_none and new_configs[full_key] in ['None', 'none', 'null']:
                    local_configs[key] = None
                elif dtype == bool:
                    local_configs[key] = get_bool_value(new_configs[full_key])
                elif isinstance(value, (ListValue, list)):
                    local_configs[key] = [dtype(s) for s in new_configs[full_key].strip().split(',')] if new_configs[full_key].strip() else []
                else:
                    local_configs[key] = dtype(new_configs[full_key])
            elif isinstance(value, GlobalConfigValue):
                local_configs[key] = global_configs[value.global_key]
            else:
                if not allow_none and default_value is None:
                    raise Exception(f'config {full_key} not allowed to be none')
                local_configs[key] = default_value
        for (key, value) in local_configs.items():
            if not isinstance(value, dict):
                continue
            self._merge_configs(new_configs, global_configs, value, f'{prefix}.{key}' if prefix else key)

    def merge_configs(self, new_configs: dict) -> ConfigDict:
        configs = copy.deepcopy(self.global_configs)
        self._merge_configs(new_configs, configs, configs)
        return ConfigDict(configs)

def parse_configs(configs: dict, arg_str: str=None, fill_required_with_null: bool=False) -> ConfigDict:
    manager = ConfigManager(configs, fill_required_with_null=fill_required_with_null)
    parser = argparse.ArgumentParser()
    for (key, (dtype, default_value, allow_none, required)) in manager.config_infos.items():
        parser.add_argument('--' + key, type=str, default=ArgumentNotSet(), required=required)
    merged_configs = manager.merge_configs(vars(parser.parse_args(shlex.split(arg_str))) if arg_str else {})
    return merged_configs

def parse_sys_args() -> str:
    args = sys.argv[1:]
    pairs = []
    for (k, v) in zip(args[::2], args[1::2]):
        assert k.startswith('--')
        pairs += [k, v]
    return shlex.join(pairs)

def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_config(config: Union[ConfigDict, dict], path: str) -> None:
    with open(path, 'w') as f:
        if isinstance(config, ConfigDict):
            config = config.to_dict()
        yaml.safe_dump(config, f)
