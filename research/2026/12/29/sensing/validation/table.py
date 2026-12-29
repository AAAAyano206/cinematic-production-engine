from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[1]
res=json.loads((root/'results/scores.json').read_text())
rows=res['tables']
out=['# 新题对照与最早失效格','',
     '单位为毫米。每格 64 个配对工况。正值差表示该项误差较大。所有退步均保留。','',
     '|臂|带平均|柱平均|16 格中最大误差|负预测数|','|---|---:|---:|---:|---:|']
for name,arm in rows.items():
    a,b=arm['by_task']
    s=np.array(arm['cells'])
    out.append(f"|{name}|{a:.6f}|{b:.6f}|{s[:,:,2].max():.6f}|{s[:,:,3].sum():.0f}|")
for k in 'AB':
    out.extend(['',f'## {k} 逐格平均绝对误差','',
                '|批|任务|变化|起点|提名一|提名二|切断|重启|同点局部|未保护|门开启|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|'])
    for i in range(4):
        for j,cell in enumerate(('无','频率','材料','两项')):
            cells='|'.join('%.6f'%rows[k+a]['cells'][i][j][0] for a in
                           ['start','first','second','cut','restart','local','raw'])
            gate=rows[k+'second']['gates'][i][j//2]
            out.append(f"|{i//2+1}|{['带','柱'][i%2]}|{cell}|{cells}|{'开' if gate else '关'}|")
    out.extend(['','|相对提名二的对照|提名二至少好 2% 的格数|提名二退步格数|带差值区间|柱差值区间|','|---|---:|---:|---|---|'])
    for n,c in res['decisions'][k]['controls'].items():
        ci='|'.join(f'{l:.6f} 至 {u:.6f}'for l,u in c['ci'])
        out.append(f"|{n}|{c['win']}|{c['worse']}|{ci}|")
out.extend(['','区间按对照误差减提名二误差计算，正值有利于提名二。95 分位、逐格最大值、负预测数及各项区间详见[机器记录](../results/scores.json)。'])
(root/'review/table.md').write_text('\n'.join(out)+'\n')
