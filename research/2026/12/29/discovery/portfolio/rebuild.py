"""Rebuild method-level decisions from public observations in a fresh directory."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile,time

HERE=Path(__file__).resolve().parent
STEPS=(('program','archive'),('matched','matched'),('causal','causal'),('evidence','learning'),
       ('local','localized'),('residual','residual'))
def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def load(p):
    return json.loads(p.read_bytes())
def reject(condition,msg):
    if condition:raise ValueError(msg)
def audit(data):
    eq=data['matched']['trials']
    same=eq['live']['after']==eq['cut']['after']
    c=data['causal']['log'];l=data['learning']['history']
    for j,t in enumerate(c):
        reject(t['accept'] and t['equivalent'] and j>0,'identical program admitted')
        reject(not t['accept'] and t['after']!=t['live']['parent'],'failed rollback')
        reject(t['live']['parent']!=t['cut']['parent'],'different parents')
    for r in l:
        reject(bool(r['collisions']) and r['accept'],'duplicate')
    local=data['localized']['log'];errors=data['residual']['log']
    for t in local:
        if t['accepted']:
            reject(bool(t['duplicates']),'same local result')
            q=t['branches']['live'];best=q['options'][q['pick']]
            reject(not best['eligible'] or max(best['means']+best['peaks'])>1+1e-10,'local regression')
    for t in errors:
        if t['chosen']['accept']:
            for name in ['means','worst']:
                reject(any(a>b+1e-12 for a,b in zip(t['chosen']['metrics']['live'][name],t['start'][name],strict=True)),'residual regression')
    counts={k:sum(x)for k,x in [('causal',[r['accept']for r in c]),('learning',[r['accept']for r in l]),
        ('local',[r['accepted']for r in local]),('residual',[r['chosen']['accept']for r in errors])]}
    identical_to_erased=c[-1]['after']==data['archive']['arms']['erase'][-1]['after']
    return dict(same_matched_program=same,causal_matches_erased=identical_to_erased,updates=counts,
        # Archival verification is never an authorization to access held-out data.
        blind_started=False,production=False)
def run():
    start=time.monotonic();reports={};data={}
    # A scratch directory under the experiment preserves relative project imports.
    with tempfile.TemporaryDirectory(dir=HERE.parent,prefix='.rebuild-') as raw:
        tmp=Path(raw)
        for name in ['episodes.py','sources.json']+[f'{k}.py' for k,_ in STEPS]:shutil.copyfile(HERE/name,tmp/name)
        for name,output in STEPS:
            result=subprocess.run([sys.executable,'-B',str(tmp/(name+'.py'))],cwd=tmp,
               env=dict(os.environ,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'),
               text=True,capture_output=True,timeout=180)
            if result.returncode:raise RuntimeError(result.stderr)
            a=load(HERE/(output+'.json'));b=load(tmp/(output+'.json'))
            a.pop('seconds');b.pop('seconds')
            reject(canonical(a)!=canonical(b),'mismatched reconstruction '+name)
            reports[name]=canonical(b);data[output]=b
    return dict(audit(data),rebuilt=reports,seconds=time.monotonic()-start)
if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False))
