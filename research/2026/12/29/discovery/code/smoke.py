"""Pilot protocol on public inputs only. Exercise the veto path with corruptions."""
from blind import *
from copy import deepcopy
def main():
    p=episode('tire',1,193601);a=p['arms']
    ensure(a['classic-fit']['indices']==a['m3']['indices'],'same labels')
    ensure(a['classic-design']['indices']==a['classic']['indices'],'traditional pick')
    ensure(a['passive']['indices']==a['fixed']['indices'],'passive')
    ensure(a['parent-design']['indices']==a['m2']['indices'],'parent points')
    ensure(a['parent-fit']['indices']==a['m3']['indices'],'child points')
    rows=[dict(p,batch=i//2+1,task=TEST[i%2]) for i in range(4)]
    y=[target('tire',np.array(p['q'])).tolist()]*4
    ensure(not score(rows,y,False)['eligible'],'no intervals')
    for key,value in [('indices',[1]*24),('indices',list(range(25))),('pred',[np.nan]*128),('pred',[1]*129),('bought',[])]:
        altered=deepcopy(rows)
        altered[0]['arms']['m3'][key]=value
        try:score(altered,y,False)
        except ValueError:continue
        raise RuntimeError(key)
    print('smoke: five matched inputs and five corruption cases passed')
if __name__=='__main__':main()
