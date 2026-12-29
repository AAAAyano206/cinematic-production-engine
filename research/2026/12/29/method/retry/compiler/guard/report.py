from judge import *
names=dict(m2='起点',parent='亲代',live='继承',fixed='固定回归',cut='旧打乱',fresh='旧全重置',reset='退回起始残差和构造器',shuffle='错配反馈',discard='随机供体和错误',**{'no-recipe':'只切断构造器继承'},raw='无保护诊断')
print('# 同一物理题逐格比较\n\n每格 64 题，依次为均值、最大值、1 mm 内的题数。位移单位为 mm。\n')
for i in [1,2]:
    d=data(f'result-{i}.json');stats=d['results']
    print(f'## 第 {i} 批\n\n|方法|正常 4800|正常 9600|材料外推 4800|材料外推 9600|\n|---|---:|---:|---:|---:|')
    for k,n in names.items():
        a=stats[k]
        print('|'+n+'|'+'|'.join(f"{a['mean'][j]:.5f} / {a['worst'][j]:.5f} / {a['hits'][j]}"for j in range(4))+'|')
    print()
    for k in ('parent','live'):
        a,b,c,e=stats[k]['mean']
        print(f'{names[k]}单改频率 {b-a:+.5f}，单改材料 {c-a:+.5f}，交互 {e-c-b+a:+.5f} mm。\n')
    print(f"去重后运行 {d['calls']} 次，{d['seconds']:.2f} 秒。\n")
