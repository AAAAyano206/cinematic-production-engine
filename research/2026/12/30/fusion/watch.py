"""Build a local, single-decoder review table. No server or tracking."""
import json
from pathlib import Path
d=Path(__file__).parent
episodes=[
('生成盲测','neural','Full · Focus · Legacy · Memory','上排历史基准。下排同种子、同物理引导、同相机，比较部件损伤记忆。'),
('两机位','evidence','Top · 联合主镜 · 低机位 · 结构诊断','主镜、低机位、结构诊断共享运动包。后两者仅用于取证。'),
('运动返工','motion','Top · Frame30 · Fail30 · Union30','左下为全接触斑失败反例，右下为剪切力矩返工版。'),
('结构反馈','beam','Top · Intact30 · Union30 · Safe30','右上和左下比较连接失效的增量。')]
pairs=json.loads((d/'pairs.json').read_text())
rows=[(label,n,legend,tip,pairs[n]['fps']) for label,n,legend,tip in episodes if n in pairs]
rows+=[('单片 · Full','../2026-12-29-reframe/full','历史摄影基准','仅作画面对照。',24)]
rows+=[('单片 · '+n,n,'原始机位','以原速计时。暂停后可单帧复查。',p['fps']) for n,p in pairs.items() if n not in [r[1] for r in rows]]
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>四秒联合审片 | 对照放映室</title>
<style>body{background:#101618;color:#e8eae7;font:16px system-ui;max-width:1180px;margin:auto;padding:2vw}header,nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center}h1{font-size:23px;margin-right:auto}small,output{color:#8dd8c5}video{width:100%;max-height:66vh;background:black}button,select{font:inherit;background:#263438;color:inherit;padding:8px 12px;border:1px solid #4d656b;border-radius:7px}button:hover,button[aria-pressed=true]{background:#155749}p{line-height:1.55}output{font-variant-numeric:tabular-nums}</style>
<header><h1>四秒联合审片　<small>未通过联合验收</small></h1><select id="shot" aria-label="选择对照组"></select><button id="speed">切到五倍慢放</button></header>
<video id="screening" controls muted playsinline preload="metadata"></video>
<nav><button id="prev">前一帧</button><button id="next">后一帧</button><button data-t=".91">侧碰</button><button data-t="1.52">绊轮</button><button data-t="1.75">离墩</button><button data-t="2.825">落顶</button><button data-t="3.55">倒扣滑行</button><output id="clock"></output></nav>
<p id="caption"></p><small>四屏按左上、右上、左下、右下排列。事件按钮跳到检查窗口，不能代替接触判定。时间与零基帧号按原速换算。</small>
<script>
const rows=ROWS, el=id=>document.getElementById(id),v=el('screening'),s=el('shot');
let k=1,fps=24;
rows.forEach(([title],i)=>s.add(new Option(title,i)));
function stamp(){let t=v.currentTime/k;el('clock').textContent=t.toFixed(3)+' s  ·  F'+Math.min(4*fps-1,Math.floor(t*fps+.001))+'  ·  '+fps+' fps'}
function seek(t){v.pause();v.currentTime=Math.min(4-1/fps,Math.max(t,0))*k;stamp()}
function load(time){let [title,n,legend,tip,f]=rows[s.selectedIndex];fps=f;v.onloadedmetadata=()=>seek(time);v.src=n+'/'+(k===1?'normal':'slow')+'.mp4';el('caption').textContent=legend+'　'+tip;el('speed').textContent=k===1?'切到五倍慢放':'切到原速'}
s.onchange=()=>load(v.currentTime/k);el('speed').onclick=()=>{let t=v.currentTime/k;k=6-k;load(t)};
document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>seek(Number(b.dataset.t)));
for(let [id,a] of [['prev',-1],['next',1]])el(id).onclick=()=>seek((Math.floor(v.currentTime/k*fps+.001)+a+.01)/fps);
v.ontimeupdate=stamp;load(0)
</script></html>"""
for _,n,*_ in rows:
    for f in ['normal','slow']:assert (d/n/(f+'.mp4')).is_file()
(d/'watch.html').write_text(html.replace('ROWS',json.dumps(rows,ensure_ascii=False)))
