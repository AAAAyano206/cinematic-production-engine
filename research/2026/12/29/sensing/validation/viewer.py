"""Self-contained displacement and load viewer for two preselected failures."""
from pathlib import Path
import json
import numpy as np
p=Path(__file__).resolve().parents[1]/'impulse'
data=[]
for i in (0,1):
    with np.load(p/f'example-{i}.npz')as f:
        data.append({k:f[k].round(6).tolist()for k in ('truth','original','second','cut','force')})
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>压溃盒 · 300 毫秒</title><style>
*{box-sizing:border-box}body{margin:0;background:#11171b;color:#ebf1f2;font:16px/1.65 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:32px 4vw}h1{font-size:clamp(26px,5vw,42px);line-height:1.2;margin:8px 0}p,small{color:#a4b5be}small{letter-spacing:.12em}select{font:inherit;color:white;background:#203038;border:1px solid #63818e;padding:5px 10px;border-radius:6px}section{margin-top:22px;padding:18px;background:#182228;border-radius:10px}header,.row{display:flex;align-items:center;flex-wrap:wrap;gap:8px 24px}header{justify-content:space-between}b,output{font-variant-numeric:tabular-nums}input{accent-color:#80efd2;cursor:pointer}input[type=range]{width:100%}canvas{display:block;touch-action:pan-y;width:100%;height:clamp(290px,41vw,420px)}#load{height:138px}label{white-space:nowrap}strong{color:#85eaca}footer{font-size:14px;color:#acbcc4;margin-top:16px}
</style><main><small>RSI　/　七系统新工况　/　压溃盒</small>
<header><h1>压溃后，撞击体去哪了？</h1><select id="batch"><option>第一批</option><option>第二批</option></select></header>
<p>两批各取直接轨迹法峰值误差最大的一题。曲线来自独立留出的数值求解。负位移表示撞击体已越过起始位置向外运动。</p>
<section><header><b>撞击体位移 · mm</b><strong id="time"></strong></header><div class="row" id="legend"></div><canvas id="chart"></canvas><input aria-label="时间" type="range" min="0" max="1440" value="480" id="cursor"><header><b>模拟接触力 · kN</b><output id="force"></output></header><canvas id="load"></canvas><div class="row" id="read"></div></section>
<p id="note"></p><footer>按原生 4800 Hz 采样。接触力是模拟真值，只用于对照。图中不包含实车数据。勾选曲线可重新缩放。移动指针或拖动滑块可逐步查看，使用方向键可精调。力在每个时间步的更新区间内取值，最后一个节点没有后续力样本。</footer></main>
<script>
const data=DATA_HERE, $=id=>document.getElementById(id), keys=['truth','second','cut','original'], names=['模拟真值','冲量约束','切断继承','直接轨迹'], colors=['#83efcf','#ffbb66','#acacff','#fd8591'];
$('legend').innerHTML=names.map((n,i)=>'<label style="color:'+colors[i]+'"><input type="checkbox" id="k'+i+'" '+(i===3?'':'checked')+'>'+n+'</label>').join('');
function draw(id,curves,colors,at){
const can=$(id),w=can.clientWidth,h=can.clientHeight,r=window.devicePixelRatio||1;can.width=w*r;can.height=h*r;
let ctx=can.getContext('2d');ctx.scale(r,r);ctx.font='12px system-ui';let lo=0,hi=1;for(let a of curves){lo=Math.min(lo,...a);hi=Math.max(hi,...a)}
let d=(hi-lo)*.08;lo-=d;hi+=d;
let X=i=>54+(w-72)*i/1440,Y=v=>12+(h-42)*(hi-v)/(hi-lo);
for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4;ctx.fillStyle='#adc0ca';ctx.fillText(v.toFixed(1),1,Y(v)+3);ctx.fillStyle='#31434c';ctx.fillRect(54,Y(v),w-72,1)}
for(let i=0;i<=300;i+=60){ctx.fillStyle='#adc0ca';ctx.fillText(i,X(i*4.8)-8,h-9)}
ctx.fillStyle='#729097';ctx.fillRect(54,Y(0),w-72,1);
curves.forEach((a,j)=>{ctx.beginPath();ctx.lineWidth=2;ctx.strokeStyle=colors[j];a.forEach((v,i)=>{if(i===0)ctx.moveTo(X(i),Y(v));else ctx.lineTo(X(i),Y(v))});ctx.stroke()});
ctx.fillStyle='#e9f2f5';ctx.fillRect(X(at),9,1,h-35);
}
function render(){let n=$('batch').selectedIndex,a=data[n],i=Number($('cursor').value);
let ids=keys.map((k,j)=>j).filter(j=>$('k'+j).checked);
$('time').textContent=(i/4.8).toFixed(2)+' ms';
$('read').innerHTML=ids.map(j=>'<b style="color:'+colors[j]+'">'+names[j]+'　'+a[keys[j]][i].toFixed(2)+' mm</b>').join('');
$('force').textContent=i===1440?'窗口结束':(a.force[i]/1000).toFixed(3)+' kN';
draw('chart',ids.map(j=>a[keys[j]]),ids.map(j=>colors[j]),i);draw('load',[a.force.map(x=>x/1000)],['#84b9ec'],i);
$('note').textContent=n===0?'第一批中，真值峰值为 9.24 mm。约束把直接轨迹的 2061.44 mm 压到 12.18 mm，但卸载后预测几乎静止，未复现回弹。':'第二批中，真值峰值为 104.73 mm，冲量约束预测为 126.79 mm。窗口末端，模拟撞击体已退至 −118.83 mm，约束模型仍在 +43.75 mm。';}
for(let id of ['chart','load'])$(id).onpointermove=e=>{$('cursor').value=Math.round(1440*(e.clientX-e.currentTarget.getBoundingClientRect().left-54)/(e.currentTarget.clientWidth-72));render()};
window.addEventListener('resize',render);document.addEventListener('input',render);render();
</script></html>"""
(p/'viewer.html').write_text(page.replace('DATA_HERE',json.dumps(data,separators=(',',':'))))
