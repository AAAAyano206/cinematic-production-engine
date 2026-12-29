from pathlib import Path
import numpy as np,json,sys
p=Path(sys.argv[1]);a=json.loads((p/'scores.json').read_text())
pred=json.loads((p/'predictions.json').read_text())
y=np.array(json.loads((p/'truth.json').read_text())['y'])
t={k:np.array(v)for k,v in a['tables'].items()}
names=['悬架','轮胎','双体','带','柱','压溃盒','液压']
o=['# 七族新工况 · 连续校正','',
   '|方法|'+ '|'.join(names)+'|','|---|'+'---:|'*7]
for k,v in t.items():
    values=v[...,0].reshape(2,7,4).mean((0,2))
    o.append('|'+k+'|'+'|'.join(f'{x:.6f}'for x in values)+'|')
o+=['','误差为峰值位移的平均绝对误差，单位毫米。每个系统两批四格等权。各任务值域不同，不做跨任务毫米数求和。','',
    '|二次提名对照|均值改善至少 2%|均值退步|均值相等|95 分位退步|最坏退步|区间下界为正的系统|','|---|---:|---:|---:|---:|---:|---:|']
for n,c in a['controls'].items():
    o.append(f"|{n}|{c['gain']}|{c['harm']}|{c['ties']}|{c['tail'][1]}|{c['tail'][2]}|{sum(x[0]>0 for x in c['ci'])}|")
o+=['','## 事后上限','',
    '即使逐题偷看真值，所有在两端点之间做凸组合的程序都无法越过对应线段。将真值投影到该线段上，得到最有利的绝对误差下界。逐频率分别偷看答案比实际共享一份预测更宽松。这一上限只作反证，不能用作候选预测。','',
    '|批次与任务|本轮观测|权重能改变的预测数|理论上仍可能胜外部对照的格数|实际胜外部对照的格数|','|---|---|---:|---:|---:|']
ext=np.min([t[k][...,0] for k in ('cut','frozen','blank','old-cut','old-restart','old-blank','fixed','classic')],axis=0)
total=0;won=0;distinct=0
for i,r in enumerate(pred['cases']):
    def val(k):return np.array(r['predictions'][k]).reshape(2,64).repeat(2,axis=0)
    x,b=val('shadow'),val('augmented')
    lo,hi=np.minimum(x,b),np.maximum(x,b)
    second=val('second')
    assert np.all(second>=lo-1e-8) and np.all(second<=hi+1e-8)
    ideal=abs(y[i]-np.clip(y[i],lo,hi)).mean(1)
    score=int((ideal<=.98*ext[i]).sum());total+=score
    win=int((t['second'][i,:,0]<=.98*ext[i]).sum());won+=win
    count=int((abs(x-b)>1e-9).sum()/2)
    distinct+=int((abs(val('first')-second)>1e-9).sum()/2)
    o.append(f"|{i//7+1} {names[i%7]}|{', '.join(r['pair'])}|{count}|{score}|{win}|")
o+=['',f'外部对照含 cut、frozen、blank、old-cut、old-restart、old-blank、fixed、classic。均值一项的事后上限为 {total}/56，二次提名实得 {won}/56。两提名有 {distinct}/1792 个不同预测，阈值 1e-9 mm。','',
    '[全部误差和区间](scores.json) · [预测及提案历史](predictions.json) · [两频率真值](truth.json) · [封存协议](protocol.md)']
(p/'table.md').write_text('\n'.join(o)+'\n')
print(a['first'],a['second'],a['eligible'],a['seconds'],pred['seconds'],sum(v['unique']for v in pred['cases']),total,won,distinct)
