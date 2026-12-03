# -*- coding: utf-8 -*-
import json
import pathlib

root = pathlib.Path('reports')
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    man = d / 'manifest.json'
    if not man.exists():
        continue
    try:
        m = json.loads(man.read_text(encoding='utf-8'))
    except Exception:
        continue
    fm = m.get('final_metric') or m.get('metric')
    print(' | '.join(str(x) for x in (
        d.name, m.get('task_id'), m.get('status'),
        'plan=' + str(m.get('planner_source')), 'attr=' + str(m.get('attribution_source')),
        'metric=' + json.dumps(fm, ensure_ascii=False)[:70],
        'llm=' + str(m.get('llm_enabled')),
    )))