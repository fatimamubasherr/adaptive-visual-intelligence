"""Rebuild the static explorer from the CSV and local simulation."""
import base64
import csv
import json
from pilot import ROOT, swatches, scores

with (ROOT / 'results.csv').open() as f:
    rows = list(csv.DictReader(f))
out = []
for shift in (0, .5, 1):
    data = {}
    pool, labels = swatches(1000, 100, shift)
    for method in ('frozen','random','margin'):
        group = [r for r in rows if float(r['shift']) == shift and r['method'] == method]
        assert [int(r['seed']) for r in group] == list(range(30))
        data[method] = dict(
            misses=[int(r['missed']) for r in group],
            alarms=[int(r['false_alarms']) for r in group],
            examples=[[int(i),int(labels[int(i)]),base64.b64encode(pool[int(i)]).decode()]
                      for i in group[0]['selected'].split()])
    data['pool'] = scores(pool).tolist()
    data['cuts'] = {r['method']: float(r['threshold']) for r in rows
                    if float(r['shift']) == shift and int(r['seed']) == 0}
    out.append(data)
template = (ROOT/'template.html').read_text()
(ROOT/'docs').mkdir(exist_ok=True)
(ROOT/'docs/index.html').write_text(template.replace('/*RESULTS*/null',json.dumps(out)).replace('/*CSV*/null',json.dumps((ROOT/'results.csv').read_text())))
