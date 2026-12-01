#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Read one table of an `xctrace export --xpath ...` XML file into dicts.

xctrace writes each distinct value once with an `id` and repeats it as `ref`;
this resolves the references. Each row becomes {column mnemonic: (fmt, raw)}.
Usage as a library: rows(path) -> list[dict]; as a script: prints the first rows.
"""
import sys
import xml.etree.ElementTree as ET


def rows(path):
    tree = ET.parse(path)
    root = tree.getroot()
    schema = root.find('.//schema')
    columns = [c.findtext('mnemonic') for c in schema.findall('col')]
    ids = {}

    def resolve(element):
        ref = element.get('ref')
        if ref is not None:
            return ids[ref]
        value = (element.get('fmt'), element.text, element)
        if element.get('id') is not None:
            ids[element.get('id')] = value
        for child in element:
            resolve(child)
        return value

    result = []
    for row in root.iter('row'):
        values = {}
        for column, element in zip(columns, list(row)):
            if element.tag == 'sentinel':
                values[column] = (None, None, None)
            else:
                values[column] = resolve(element)
        result.append(values)
    return result


if __name__ == '__main__':
    for r in rows(sys.argv[1])[: int(sys.argv[2]) if len(sys.argv) > 2 else 20]:
        print({k: v[0] for k, v in r.items()})
