"""Regenerate policy proposals from public development data, without opening any new tasks."""
import sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import learner,router,refine
from learner import read,here
def check():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        learner.search(path/'generation')
        router.here=path
        router.assemble()
        refine.here=path
        refine.assemble()
        def ignore_time(f):
            obj=read(f)
            if isinstance(obj,dict):obj.pop('seconds',None)
            return obj
        local=sorted(p.name for p in (path/'generation').glob('*.json'))
        saved=sorted(p.name for p in (here/'generation').glob('*.json'))
        if local!=saved:raise ValueError('missing programs')
        for name in local:
            if ignore_time(path/'generation'/name)!=ignore_time(here/'generation'/name):
                raise ValueError(name)
        print(len(local),'policy files regenerated, excluding elapsed times')
if __name__=='__main__':check()
