from pathlib import Path
from build import analyze_physics, build_timeline, load_impact_events, add_switchyard_events
from collections import Counter
import json

data = Path(__file__).parent/'data'
analysis, arrays = analyze_physics(data/'state.npz',data/'events.json')
timeline = build_timeline(analysis, arrays)
impacts = load_impact_events(data/'impacts.json')
out = add_switchyard_events(timeline, analysis, arrays, impacts)
actual = [[e['id'],e['kind'],e['start'],e.get('end')] for e in out['events']]
expected = json.loads((data/'times.json').read_text())
print(len(actual),len(expected),Counter(row[1] for row in actual))
assert sorted(actual)==sorted(expected)
print('All historical event IDs, kinds, start and end times match.')
