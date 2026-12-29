from pathlib import Path
import numpy as np,json,sys
p=Path(sys.argv[1])
pred=json.loads((p/'predictions.json').read_text())
truth=json.loads((p/'truth.json').read_text())
a=json.loads((p/'scores.json').read_text())
t={k:np.array(v)for k,v in a['tables'].items()}
labels=['悬架','轮胎','双体','带','柱','压溃盒','液压']
out=['# 累计冲量重建 · 两批独立新工况','',
    '表中为峰值位移平均绝对误差，每格 64 个工况，每系统 8 格，单位毫米。按系统单列，禁止不同系统毫米值相加。','',
    '|方法|'+ '|'.join(labels)+'|','|---|'+'---:|'*7]
for k,z in t.items():
    out.append('|'+k+'|'+'|'.join(f'{v:.6f}'for v in z[...,0].reshape(2,7,4).mean((0,2)))+'|')
out+=['','|二次提名的对照|均值改善至少 2%|均值退步|完全相等|95 分位退步|最坏退步|区间下界为正的系统|','|---|---:|---:|---:|---:|---:|---:|']
for k,c in a['controls'].items():
    out.append(f"|{k}|{c['gain']}|{c['harm']}|{c['ties']}|{c['tail'][1]}|{c['tail'][2]}|{sum(l>0 for l,h in c['ci'])}|")
out+=['','## 轨迹和末段速度','',
      '以下箭头均为旧轨迹 original 到冲量约束 second。结果按原生 4800 Hz 评价。末速为最后 5 ms 的平均斜率，几何分离速度与末速可能不同。仅在单向力适用的组评价再加速违例。','',
      '|组|启用|位移轨迹误差 mm|末速误差 m/s|正加速度条数|末点取峰条数|已分离条数|','|---|---|---|---|---|---|---|']
for i,r in enumerate(truth['times']):
    x=r['measures'];b=x['original'];c=x['second']
    def cmp(k):return f"{b[k]:.4f} → {c[k]:.4f}"
    v=str(b['violations'])+' → '+str(c['violations']) if r['enabled'] else '不适用'
    out.append(f"|{i//7+1} {labels[i%7]}|{'启用'if r['enabled']else '回退'}|{cmp('curve')}|{cmp('last_speed')}|{v}|{b['peak_at_end']} → {c['peak_at_end']}|{r['released']}|")
out+=['','## 逐格复查','','|批次与系统|条件|局部回归|第一次|第二次|切断继承|冻结|直接轨迹|无投影|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for i in range(14):
    for j,v in enumerate(['原始','变频率','变材料','两者皆变']):
        line='|'.join('%.6f'%t[k][i,j,0]for k in ('anchor','first','second','cut','frozen','original','free'))
        out.append(f"|{i//7+1} {labels[i%7]}|{v}|{line}|")
(p/'table.md').write_text('\n'.join(out)+'\n')
print(a['first'],a['second'],a['eligible'],a['seconds'],pred['seconds'])
for key in ['curve','last_speed','violations','peak_at_end','release_proxy_mae']:
    print(key,[sum(row['measures'][k][key] for row in truth['times'] if row['enabled'])for k in ['original','second']])
