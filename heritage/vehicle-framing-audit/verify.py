"""Replay decisions from frozen detections without a network or model file."""
from pathlib import Path
from collections import Counter
import json

def classify(left, width):
    if left is None:
        return 'missed'
    x = left['box_xyxy'][0]
    return 'predicted_clipped' if x <= 0 else 'border_risk' if x <= width else 'detected'

results = {}
for p in sorted(Path(__file__).parent.glob('*-visibility.json')):
    d = json.loads(p.read_text())
    c = Counter()
    for i,row in enumerate(d['frames']):
        assert row['frame'] == i
        state = classify(row['left_subject'], d['policy']['border_margin_px'])
        assert state == row['state']
        c[state] += 1
    for key in ('missed','predicted_clipped','border_risk'):
        assert c[key] == d['summary'][key+'_frames']
    results[p.name.split('-visibility')[0]] = c['border_risk']+c['predicted_clipped']
    print(p.name, sum(c.values()), c)
assert len(results)==7 and results['baseline']==94 and results['front-one']==0
assert classify(None,12)=='missed'
