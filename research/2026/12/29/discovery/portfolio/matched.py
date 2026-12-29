from program import *
def reconstruct(h):
    history=h['live'];parent=history[3]['parent']
    extra=seed_archive()
    for row in history[:3]:
        for t in row['options']:extra.extend(t['addition']['body']['members'])
    trials={}
    for mode in ('live','cut','erase','restart','scheduled'):
        row=cycle(parent,3,mode,extra,measure(parent))
        if mode=='live':ensure(digest(row)==digest({k:v for k,v in history[3].items()if k!='after'}),'rebuild')
        after=parent+[row['options'][row['best']]['addition']] if row['accept']else parent
        trials[mode]=dict(row,after=after)
    return trials
if __name__=='__main__':
    t=time.monotonic();db=reconstruct(read(home/'archive.json')['arms'])
    for k,v in db.items():print(k,v['accept'],v['best'],digest(v['after'])[:12])
    write(home/'matched.json',dict(trials=db,seconds=time.monotonic()-t))
