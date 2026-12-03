# -*- coding: utf-8 -*-
import json
import pathlib

d = pathlib.Path('reports/run_20261127_121905_06f0d3')
man = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
print(json.dumps(man, ensure_ascii=False, indent=1)[:4000])
print('---- report head ----')
print((d / 'report.md').read_text(encoding='utf-8')[:2500])