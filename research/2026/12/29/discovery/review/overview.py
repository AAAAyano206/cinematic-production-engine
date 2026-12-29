from verify import *
v=read(folder/'verdict.json')
print('实验时长与物理调用',v['seconds'],v['calls'])
for i,task in enumerate(TEST):
    cells=[q for p in v['decisions'][i::2]for q in p.values()]
    print(task,'steps',[sum(not t['steps'][j]for t in cells)for j in range(3)])
    for arm in ARMS:
        a=[t['stats'][arm]for t in cells]
        print(arm,'%.5f %.5f'%(np.mean([b['mean']for b in a]),max(b['worst']for b in a)),sum(b['negative']for b in a),sum(arm not in t['controls']for t in cells)if arm not in ('m0','m1','m2','m3')else '-')
