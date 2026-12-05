from contextlib import contextmanager
import biotite.structure as struc
import numpy as np

def report_stats(data: dict):
    columns = [list(data[namespace].keys()) for namespace in data]
    columns = sum(columns, [])
    columns = sorted(set(columns))
    output_lines = []
    output_lines.append('                                     ' + ''.join([f'{c:>10s}' for c in columns]))
    for namespace in data:
        output_lines.append(f'{namespace[:35]:35s}  ' + ''.join([f'  {data[namespace].get(c, 0):8d}' for c in columns]))
    print('\n'.join(output_lines))

class MMCIFStatsSummary:

    def __init__(self):
        self.logger_dict = {}
        self.data = {}

    def add_logger(self, pdbid: str) -> 'MMCIFStatsLogger':
        if pdbid in self.logger_dict:
            print(f'WARNING: {pdbid} data stats logger exist, new logger initiated.')
        self.logger_dict[pdbid] = MMCIFStatsLogger(pdbid)
        return self.logger_dict[pdbid]

    def merge_data(self, data: dict):
        for namespace in data:
            if namespace not in self.data:
                self.data[namespace] = {}
            for key in data[namespace]:
                if key not in self.data[namespace]:
                    self.data[namespace][key] = 0
                self.data[namespace][key] += int(data[namespace][key] != 0)

    def report(self):
        print('----------------------------------------------------')
        print(f'statistics for all {len(self.logger_dict)} pdbids')
        report_stats(self.data)
        print('----------------------------------------------------')

    def get_data(self) -> dict:
        return self.data

    def get_logger_data(self) -> dict:
        return {pdbid: logger.get_data() for (pdbid, logger) in self.logger_dict.items()}

    def get_logger_dict(self) -> dict:
        return self.logger_dict

    @classmethod
    def from_logger_dict(cls, logger_dict: dict) -> 'MMCIFStatsSummary':
        summary = MMCIFStatsSummary()
        summary.logger_dict = logger_dict
        for logger in logger_dict.values():
            summary.merge_data(logger.data)
        return summary

class MMCIFStatsLogger:

    def __init__(self, pdbid: str=None):
        self.pdbid = pdbid
        self.data = {}
        self.atom_array = None

    def reset_pdbid(self, pdbid: str):
        self.pdbid = pdbid

    def get_data(self) -> dict:
        return self.data

    @contextmanager
    def log(self, namespace: str, atom_array: struc.AtomArray, components: list[str]):
        if namespace not in self.data:
            self.data[namespace] = {}
        self.atom_array = atom_array
        counts = self.count_component(components)
        yield self
        new_counts = self.count_component(components)
        for (component, count, new_count) in zip(components, counts, new_counts):
            if component not in self.data[namespace]:
                self.data[namespace][component] = 0
            self.data[namespace][component] += new_count - count
        self.atom_array = None

    def log_one(self, namespace: str, component: str, count: int=1):
        if namespace not in self.data:
            self.data[namespace] = {}
        if component not in self.data[namespace]:
            self.data[namespace][component] = 0
        self.data[namespace][component] += int(count)

    def report(self):
        print('----------------------------------------------------')
        print(f'statistics for pdbid:{self.pdbid}')
        report_stats(self.data)
        print('----------------------------------------------------')

    def count_component(self, components: list[str]=None) -> list[int]:
        assert self.atom_array is not None
        components = [] if components is None else components
        if len(self.atom_array) == 0:
            return [0] * len(components)
        counts = []
        for component_type in components:
            if component_type == 'atom':
                counts.append(len(self.atom_array))
            elif component_type == 'bond':
                counts.append(self.atom_array.bonds.get_bond_count())
            elif component_type == 'residue':
                counts.append(struc.get_residue_count(self.atom_array))
            elif component_type == 'chain':
                counts.append(struc.get_chain_count(self.atom_array))
            elif component_type == 'mol':
                counts.append(len(np.unique(self.atom_array.mol_id)))
            elif component_type == 'entity':
                counts.append(len(np.unique(self.atom_array.label_entity_id)))
            else:
                raise NotImplementedError(f'Unknown component type: {component_type}')
        counts = [int(c) for c in counts]
        return counts
