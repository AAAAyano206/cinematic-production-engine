from verify import *
v=read(folder/'verdict.json')
tasks=['双体碰撞','Cushion 顶框']
print('# 封存盲测的逐项结果\n\n每格 64 个工况，依次为平均绝对误差、第 95 百分位、最大绝对误差，单位毫米。括号内为负预测数。各任务的量纲相同，物理含义不同。完整预测与实测在 results 目录。\n')
for i,cs in enumerate(v['decisions']):
    print(f'## 第 {i//2+1} 批 · {tasks[i%2]}\n')
    print('|方法|正常 4800|正常 9600|外推 4800|外推 9600|\n|---|---:|---:|---:|---:|')
    for arm in ARMS:
        def entry(a):return f"{a['mean']:.5f} / {a['p95']:.5f} / {a['worst']:.5f} ({a['negative']})"
        print('|'+arm+'|'+'|'.join(entry(cs[c]['stats'][arm])for c in CELLS)+'|')
    a,b,c,d=[cs[k]['stats']['m3']['mean']for k in CELLS]
    print(f'\n终代单改频率 {b-a:+.5f} mm，单改材料 {c-a:+.5f} mm，交互 {d-b-c+a:+.5f} mm。\n')
    for k,s in cs.items():
        print(f"- {k}　逐代没通过的指标 "+' → '.join(', '.join(q)or'通过' for q in s['steps'])+'。未胜过 '+('、'.join(s['controls'])or'无')+'。')
    print()
print('## 配对误差差值\n\n对照减终代，正值代表终代较好。按任务和工况配对。区间限制见 [统计设计](stats.md)。\n\n|对照|碰撞区间|顶框区间|\n|---|---:|---:|')
for k,vals in v['intervals'].items():
    print('|'+k+'|'+'|'.join(f'{a:+.6f} ~ {b:+.6f}'for a,b in vals)+'|')
