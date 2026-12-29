"""Write legible results only after both batches are complete."""
import json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
v=json.loads((r/'verdict.json').read_text())
names=dict(m0='初始',ancestor='真实亲代',m2='第二代',cut='打乱成绩',fresh='完全重置',legacy='上轮切断',unaligned='关闭校正',fixed='固定回归',reset='旧重置',leader='一代全局冠军')
labels=dict(base='正常材料 4800',clock='正常材料 9600',material='外推材料 4800',both='外推材料 9600')
print('# 两批材料与积分频率的配对实测\n')
print('每格 64 道题。单位 mm，每项依次为平均误差、最大误差、误差不超过 1 mm 的题数。实际父代与第一代开发冠军分开。')
for j,b in enumerate(v['batches'],1):
    print(f'\n## 第 {j} 批\n')
    print('|方法|'+'|'.join(labels.values())+'|')
    print('|---|'+'---:|'*4)
    for n,label in names.items():
        rows=[b['cells'][c][n] for c in labels]
        print('|'+label+'|'+'|'.join(f"{d['mean']:.4f} / {d['worst']:.4f} / {d['hits']}" for d in rows)+'|')
    print('\n第二代的单独时钟效应 {clock:+.5f}，单独材料效应 {material:+.5f}，交互项 {interaction:+.5f} mm。正值表示误差增加。'.format(**b['effects']))
    if b['failed']:
        print('\n未通过项\n')
        for c,k,reason in b['failed']:print('-',labels[c],names[k],dict(worst='最大误差增加',mean='均值未降足 2%',hits='命中减少',control='第二代未领先该对照至少 2%')[reason])
    else:print('\n本批四格数值门槛全部通过。')
print('\n## 分层配对 97.5% 区间\n')
print('对照误差减第二代误差。每次重抽独立工况，保留块内四次配对。区间只针对本次两次拟合。\n')
for k,x in v['paired95'].items():print(f"- {names[k]}　{x[0]:+.5f} 至 {x[1]:+.5f} mm")
print(f"\n共 {v['calls']} 次物理调用，实耗 {v['seconds']:.2f} 秒。机器裁判"+('通过。' if v['bounded_evidence'] else '否决。'))
