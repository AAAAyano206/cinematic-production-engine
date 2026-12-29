"""Read the immutable proposals and replay their outputs without fitting."""
from pathlib import Path
import json
import numpy as np
import proposer
root=Path(__file__).parent/'results'
def read(p):return json.loads((root/p).read_text())
n=0
for group in read('test.json')['groups'].values():
    for name,row in group['scores'].items():
        x=proposer.propose(read('programs/'+name+'.json'),[t['public'] for t in group['tasks']])
        np.testing.assert_allclose(x,[q['proposal_kn'] for q in row['trials']],rtol=0,atol=1.e-10)
        n+=len(x)
if n!=352:raise ValueError(n)
print('matched',n)
