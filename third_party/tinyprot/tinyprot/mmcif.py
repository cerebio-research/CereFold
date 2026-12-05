from collections import defaultdict
import pandas as pd

# Adapted from
# https://github.com/biopython/biopython/blob/master/Bio/PDB/MMCIF2Dict.py

# Copyright (C) 2002, Thomas Hamelryck (thamelry@binf.ku.dk)
#
# This file is part of the Biopython distribution and governed by your
# choice of the "Biopython License Agreement" or the "BSD 3-Clause License".
# Please see the LICENSE file that should have been included as part of this
# package.


quote_chars = ["'", '"']
whitespace_chars = [" ", "\t"]


def _splitline(line):
    # See https://www.iucr.org/resources/cif/spec/version1.1/cifsyntax for the syntax
    in_token = False
    # quote character of the currently open quote, or None if no quote open
    quote_open_char = None
    start_i = 0
    for i, c in enumerate(line):
        if c in whitespace_chars:
            if in_token and not quote_open_char:
                in_token = False
                yield line[start_i:i]
        elif c in quote_chars:
            if not quote_open_char and not in_token:
                quote_open_char = c
                in_token = True
                start_i = i + 1
            elif c == quote_open_char and (
                i + 1 == len(line) or line[i + 1] in whitespace_chars
            ):
                quote_open_char = None
                in_token = False
                yield line[start_i:i]
        elif c == "#" and not in_token:
            # Skip comments. "#" is a valid non-comment char inside of a
            # quote and inside of an unquoted token (!?!?), so we need to
            # check that the current char is not in a token.
            return
        elif not in_token:
            in_token = True
            start_i = i
    if in_token:
        yield line[start_i:]
    if quote_open_char:
        raise ValueError("Line ended with quote open: " + line)


def _tokenize(handle):
    empty = True
    for line in handle:
        empty = False
        if line.startswith("#"):
            continue
        elif line.startswith(";"):
            # The spec says that leading whitespace on each line must be
            # preserved while trailing whitespace mLoadeday be stripped.  The
            # trailing newline must be stripped.
            token_buffer = [line[1:].rstrip()]
            for line in handle:
                line = line.rstrip()
                if line.startswith(";"):
                    yield "\n".join(token_buffer)
                    line = line[1:]
                    if line and line[0] not in whitespace_chars:
                        raise ValueError("Missing whitespace")
                    break
                token_buffer.append(line)
            else:
                raise ValueError("Missing closing semicolon")
        yield from _splitline(line.strip())
    if empty:
        raise ValueError("Empty file.")


def read_mmcif(f):
    import time

    start = time.time()
    cif = {}  # defaultdict(dict)

    ###### reading #########
    loop_flag = False
    key = None
    tokens = _tokenize(f)
    try:
        token = next(tokens)
    except StopIteration:
        return  # for Python 3.7 and PEP 479
    cif[token[0:5]] = token[5:]
    if not token[0:5].startswith("data_"):
        raise ValueError("The input mmCIF file must begin with a 'data_' directive.")
    i = 0
    n = 0
    for token in tokens:
        if token.lower() == "loop_":
            loop_flag = True
            keys = []
            i = 0
            n = 0
            continue
        elif loop_flag:
            # The second condition checks we are in the first column
            # Some mmCIF files (e.g. 4q9r) have values in later columns
            # starting with an underscore and we don't want to read
            # these as keys
            if token.startswith("_") and (n == 0 or i % n == 0):
                if i > 0:
                    loop_flag = False
                else:
                    cif[token] = []
                    keys.append(token)
                    n += 1
                    continue
            else:
                cif[keys[i % n]].append(token)
                i += 1
                continue
        if key is None:
            key = token
        else:
            cif[key] = token  # [token]
            key = None

    # print(f'Loaded in {time.time() - start} seconds')
    ############ cleaning #########

    start = time.time()
    groups = defaultdict(list)
    for key in cif.keys():
        if key == "data_":
            continue
        group, tag = key.split(".")
        groups[group].append(tag)

    for group in groups:
        cif[group] = {}
        for tag in groups[group]:
            cif[group][tag] = cif[f"{group}.{tag}"]
            del cif[f"{group}.{tag}"]

        if type(cif[group][tag]) is list:
            cif[group] = pd.DataFrame(
                data=zip(*cif[group].values()), columns=cif[group].keys()
            )

    # print(f'Cleaned in {time.time() - start} seconds')
    for key in [
        "_entity",
        "_pdbx_entity_branch",
        "_pdbx_entity_branch_list",
        "_pdbx_branch_scheme",
        "_entity_poly",
        "_entity_poly_seq",
        "_pdbx_entity_nonpoly",
        "_struct_conn",
        "_struct_asym",
        "_pdbx_struct_oper_list",
        "_pdbx_struct_assembly_gen",
    ]:
        if key in cif:
            if type(cif[key]) is not pd.DataFrame:
                cif[key] = pd.DataFrame([cif[key]])
    for key in cif:
        if type(cif[key]) is pd.DataFrame:
            df = cif[key]
            df = df.convert_dtypes()
            for col in df.columns:
                # avoid converting int/float-looking CCD codes
                if "comp_id" in col or "mon_id" in col:
                    continue
                try:
                    df[col] = pd.to_numeric(df[col])
                except:
                    pass
            cif[key] = df
    return cif


def write_mmcif(cif):
    lines = ["data_"]
    for key in cif:
        if type(cif[key]) is pd.DataFrame:
            lines.append("loop_")
            df = cif[key]
            for col in df:
                lines.append(f"{key}.{col}")
            # Vectorized row serialization: iterrows()+map(str) builds a Series
            # per row and dominates the cost of writing a structure. astype(str)
            # + str.cat run in pandas C (releasing the GIL) and are byte-identical.
            if df.shape[1] and len(df):
                s = df.astype(str)
                joined = (
                    s.iloc[:, 0]
                    if s.shape[1] == 1
                    else s.iloc[:, 0].str.cat(
                        [s.iloc[:, i] for i in range(1, s.shape[1])], sep=" "
                    )
                )
                lines.extend(joined.tolist())
            lines.append("#")
        elif type(cif[key]) is dict:
            for subkey in cif[key]:
                lines.append(f"{key}.{subkey} {cif[key][subkey]}")
    return "\n".join(lines)
