"""Build results/viewer.html from the four released trace bundles and scores (requires NumPy)."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
HZ = 4800
STEPS = 1536
ARMS = ("truth", "second", "third", "cut")
CHANNELS = ("q", "v", "f")


def events(q, v, f):
    """Mirror the released judge's boundary and second-contact conventions."""
    index = np.arange(len(q))
    positive = q > 0

    def first(mask):
        matches = np.flatnonzero(mask)
        return int(matches[0]) if matches.size else len(q)

    pressed = first(positive)
    separation = first(~positive & (index > pressed))
    slowdown = np.r_[False, (v[:-1] > 0) & (v[1:] <= 0)]
    unload = first(slowdown & (index > pressed) & (index < separation))
    recontact = first(positive & (index > separation))
    end = first(~positive & (index > recontact))
    rebound = -float(v[separation]) if separation < len(q) else None
    return {
        "unload": unload if unload < len(q) else None,
        "separation": separation if separation < len(q) else None,
        "recontact": recontact if recontact < len(q) else None,
        "end": end if end < len(q) else None,
        "peak": max(0.0, float(q.max())) * 1000,
        "rebound": rebound if rebound is not None and rebound >= 0 else None,
        "impulse": float(f[recontact:end].sum()) / HZ if recontact < len(f) else None,
        "censored": recontact < len(q) and end == len(q),
    }


def payload():
    scores = json.loads((RESULTS / "scores.json").read_text(encoding="utf-8"))
    groups = []
    for group_index in range(4):
        with np.load(RESULTS / f"case-{group_index}.npz", allow_pickle=False) as bundle:
            indices = bundle["indices"]
            query = bundle["query"]
            if query.shape != (len(indices), 3) or not np.isfinite(query).all():
                raise ValueError(f"Invalid query coordinates for case {group_index}")
            traces = {}
            for arm in ARMS:
                channels = tuple(bundle[f"{arm}_{channel}"] for channel in CHANNELS)
                for channel, values, length in zip(CHANNELS, channels, (STEPS + 1, STEPS + 1, STEPS)):
                    if values.shape != (len(indices), length) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid trace shape or values: case {group_index}, {arm}_{channel}")
                traces[arm] = channels
            samples = []
            for row, index in enumerate(indices):
                points = {arm: tuple(channel[row] for channel in traces[arm]) for arm in ARMS}
                readouts = {arm: events(*points[arm]) for arm in ARMS}
                packed = np.concatenate([channel for arm in ARMS for channel in points[arm]])
                samples.append({
                    "index": int(index),
                    "query": query[row].tolist(),
                    "events": readouts,
                    "trace": b64encode(packed.astype("<f8", copy=False).tobytes()).decode("ascii"),
                })
        groups.append({
            "system": ("alpha", "beta")[group_index % 2],
            "batch": group_index // 2 + 1,
            "samples": samples,
            "scores": {
                arm: [
                    {
                        "peak": scores["tables"][arm]["stats"][group_index][condition][0][0],
                        "event": scores["tables"][arm]["stats"][group_index][condition][1][0],
                        "miss": scores["tables"][arm]["fn"][group_index][condition][4],
                        "falseAlarm": scores["tables"][arm]["fp"][group_index][condition][4],
                    }
                    for condition in (0, 2)
                ]
                for arm in ARMS if arm != "truth"
            },
        })
    return {
        "hz": HZ,
        "steps": STEPS,
        "groups": groups,
        "strict": {arm: scores["summary"][arm]["strict"] for arm in ("second", "third")},
        "cells": sum(len(group) for group in scores["truth_counts"]),
    }


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-__SCRIPT_HASH__'; style-src 'sha256-__STYLE_HASH__'; base-uri 'none'; form-action 'none'">
<title>接触事件审查｜大场面复刻研究</title>
<style>__STYLE__</style>
</head>
<body>
<header class="hero">
  <div class="wrap intro">
    <div>
      <p class="eyebrow">大场面复刻研究 / 事件盲测</p>
      <h1>接触事件审查</h1>
      <p class="lede">从压入到分离，再到第二次接触。逐帧比较仿真参考、第二代、第三代和切断项继承对照。</p>
    </div>
    <div class="outcome">
      <span>相对亲代严格通过</span>
      <div><span>第二代 <strong id="strict-second"></strong></span><span>第三代 <strong id="strict-third"></strong></span></div>
      <small>覆盖两批、两系统、两种材料与两种评分频率</small>
    </div>
  </div>
</header>
<main class="wrap">
  <section class="panel controls" aria-label="选择轨迹和比较方法">
    <div class="selectors">
      <label for="system">系统<select id="system"></select></label>
      <label for="batch">批次<select id="batch"></select></label>
      <label for="sample">审查样本<select id="sample"></select></label>
    </div>
    <div class="sample-context"><span id="coverage"></span><span id="query"></span></div>
    <fieldset id="arms"><legend>显示曲线</legend></fieldset>
  </section>

  <section class="panel timeline" aria-labelledby="timeline-title">
    <div class="section-head">
      <div><h2 id="timeline-title">再接触时间轴</h2><p>粗线标记第二段接触，空心端点表示窗口结束时仍在接触。</p></div>
      <div class="actions">
        <button type="button" id="focus">聚焦再接触</button>
        <button type="button" id="reset">全时段</button>
      </div>
    </div>
    <div id="tracks" class="tracks"></div>
    <div class="timeline-axis"><span id="time-start"></span><span>时间（ms）</span><span id="time-end"></span></div>
    <div class="slider">
      <label for="cursor">读数游标</label>
      <input type="range" id="cursor" min="0" step="1">
      <output id="time" for="cursor"></output>
    </div>
    <p class="hint">点击曲线或时间轴定位。也可聚焦游标后用方向键逐步查看。</p>
    <div class="table-scroll" tabindex="0" aria-label="游标数值">
      <table><thead><tr><th scope="col">方法</th><th scope="col">位移（mm）</th><th scope="col">速度（m/s）</th><th scope="col">接触力（kN）</th></tr></thead><tbody id="readout"></tbody></table>
    </div>
  </section>

  <section class="charts" aria-label="三通道轨迹">
    <article class="panel chart"><h2>有符号位移 <small>mm</small></h2><p>正值对应压入，零线标记接触边界。</p><canvas id="chart-q" role="img" aria-label="有符号位移随时间变化图"></canvas></article>
    <article class="panel chart"><h2>有符号速度 <small>m/s</small></h2><p>正值朝向接触面，负值离开接触面。</p><canvas id="chart-v" role="img" aria-label="有符号速度随时间变化图"></canvas></article>
    <article class="panel chart force"><h2>正面接触力 <small>kN</small></h2><p>显示各步起点读数。末边界只有位移和速度。</p><canvas id="chart-f" role="img" aria-label="正面接触力随时间变化图"></canvas></article>
  </section>

  <section class="panel detail" aria-labelledby="events-title">
    <div class="section-head"><div><h2 id="events-title">当前样本的事件读数</h2><p>时刻取首个符合判据的步边界。冲量积分到第二段接触结束或观测窗末。</p></div></div>
    <div class="table-scroll" tabindex="0" aria-label="当前样本事件表">
      <table class="wide"><thead><tr><th scope="col">方法</th><th scope="col">卸载（ms）</th><th scope="col">分离（ms）</th><th scope="col">回弹（m/s）</th><th scope="col">再接触（ms）</th><th scope="col">再接触冲量（N·s）</th></tr></thead><tbody id="events"></tbody></table>
    </div>
  </section>
  <section class="panel detail" aria-labelledby="scores-title">
    <div class="section-head"><div><h2 id="scores-title">当前条件的盲测评分</h2><p id="score-context"></p></div></div>
    <div class="table-scroll" tabindex="0" aria-label="当前条件评分表">
      <table class="wide scores"><thead><tr><th scope="col">方法</th><th scope="col">峰值平均绝对误差（mm）</th><th scope="col">综合事件损失</th><th scope="col">再接触漏报</th><th scope="col">再接触误报</th></tr></thead><tbody id="scores"></tbody></table>
    </div>
  </section>
  <footer>数据来自 case-0.npz 至 case-3.npz 和 scores.json。再接触指首次分离后再次进入正侵入区间。“未观察”仅对应当前 320 ms 窗口。</footer>
</main>
<script id="audit-data" type="application/json">__DATA__</script>
<script>__SCRIPT__</script>
</body>
</html>
"""

STYLE = """
:root {
  color-scheme: light;
  font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  color: #12253b;
  background: #edf2f6;
  --ink: #12253b;
  --muted: #465c70;
  --line: #dce5ed;
  --teal: #08676c;
  font-synthesis: none;
}
* { box-sizing: border-box; }
body { margin: 0; font-size: 15px; line-height: 1.55; }
.wrap { width: min(1344px, calc(100% - 80px)); margin-inline: auto; }
.hero { color: #f6fbff; background: linear-gradient(115deg, #10253c, #133d50); }
.intro { display: grid; grid-template-columns: minmax(0, 1fr) minmax(310px, 360px); gap: 40px; align-items: end; padding-block: 46px 40px; }
.eyebrow { color: #a1e5df; font-weight: 650; font-size: 13px; letter-spacing: .08em; margin: 0 0 8px; }
h1, h2, p { margin: 0; }
h1 { font-size: clamp(34px, 5vw, 58px); font-weight: 720; line-height: 1.12; letter-spacing: -.035em; }
.lede { color: #d0e1ec; max-width: 640px; margin-top: 16px; }
.outcome { border: 1px solid #71909f; border-radius: 14px; padding: 15px 18px; color: #d9e9f1; font-size: 13px; }
.outcome div { display: flex; gap: 22px; margin-block: 5px; }
.outcome strong { font-size: 23px; color: #fff; font-variant-numeric: tabular-nums; margin-inline-start: 4px; }
.outcome small { font-size: 12px; }
main { padding-block: 24px 34px; display: grid; gap: 15px; }
.panel { min-width: 0; background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 19px 22px; }
.controls { display: grid; gap: 13px; }
.selectors { display: grid; grid-template-columns: 1fr 1fr 2fr; gap: 12px; }
.selectors label { min-width: 0; color: var(--muted); font-size: 13px; font-weight: 650; }
select, button { font: inherit; min-height: 42px; color: var(--ink); border: 1px solid #aabcca; border-radius: 8px; background-color: #fff; }
select { display: block; margin-top: 5px; width: 100%; padding-inline: 8px; }
button { padding-inline: 13px; cursor: pointer; font-weight: 650; font-size: 13px; }
button:hover:enabled { background: #e8f5f4; }
button:disabled { color: #607485; background: #f1f4f7; cursor: default; }
:focus-visible { outline: 3px solid #137f86; outline-offset: 3px; }
.sample-context { display: flex; gap: 4px 20px; flex-wrap: wrap; color: var(--muted); font-size: 13px; }
#arms { display: flex; flex-wrap: wrap; gap: 7px 19px; margin: 0; padding: 0; border: 0; min-width: 0; }
#arms legend { margin-bottom: 4px; font-size: 13px; font-weight: 650; color: var(--muted); padding: 0; }
#arms label { min-height: 36px; display: flex; align-items: center; gap: 6px; cursor: pointer; white-space: nowrap; }
input[type=checkbox], input[type=range] { accent-color: var(--teal); }
input[type=checkbox] { width: 16px; height: 16px; margin: 0; }
.swatch { display: inline-block; width: 22px; border-top: 3px solid; flex: 0 0 22px; vertical-align: middle; margin-right: 3px; }
.truth { --series: #142d47; }
.second { --series: #086d72; }
.third { --series: #7042a6; }
.cut { --series: #aa480f; }
.swatch { border-color: var(--series); }
.swatch.second, .swatch.cut { border-top-style: dashed; }
.swatch.third { border-top-style: dotted; }
.section-head { display: flex; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; gap: 10px 15px; margin-bottom: 13px; }
h2 { font-size: 20px; line-height: 1.3; }
.section-head p, .chart p, .hint, footer { color: var(--muted); font-size: 13px; margin-top: 4px; }
.actions { display: flex; flex-wrap: wrap; gap: 7px; }
.tracks { display: grid; gap: 4px; }
.track { display: grid; grid-template-columns: 93px minmax(0, 1fr); align-items: center; gap: 9px; font-size: 13px; font-weight: 650; }
.track canvas { width: 100%; height: 29px; display: block; cursor: crosshair; border-radius: 5px; }
.timeline-axis { display: flex; justify-content: space-between; margin-left: 102px; margin-top: 3px; color: var(--muted); font-size: 12px; }
.slider { display: grid; grid-template-columns: 93px minmax(0, 1fr) 98px; align-items: center; gap: 9px; font-size: 13px; font-weight: 650; margin-top: 5px; }
.slider input { width: 100%; margin: 0; min-height: 36px; cursor: ew-resize; }
.slider output { text-align: right; font-variant-numeric: tabular-nums; color: var(--teal); }
.hint { margin: 1px 0 9px; }
.charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 15px; }
.chart { padding-bottom: 14px; }
.chart h2 small { color: var(--muted); font-size: 13px; font-weight: 600; margin-inline-start: 5px; }
.chart canvas { width: 100%; height: 248px; display: block; cursor: crosshair; margin-top: 8px; }
.force { grid-column: 1 / -1; }
.table-scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
.wide { min-width: 660px; }
.scores { min-width: 580px; }
th, td { padding: 8px 9px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; padding-left: 5px; }
thead th { color: var(--muted); background: #f3f7f9; font-weight: 650; }
tbody th { font-weight: 650; }
tbody tr:last-child > * { border-bottom: 0; }
td.flag { color: #853707; font-weight: 650; }
footer { margin: 0; padding-inline: 2px; }
@media (max-width: 820px) {
  .wrap { width: calc(100% - 32px); }
  .intro { grid-template-columns: 1fr; gap: 20px; padding-block: 29px 24px; }
  .outcome { max-width: 460px; }
  .charts { grid-template-columns: minmax(0, 1fr); }
  .chart canvas { height: 228px; }
}
@media (max-width: 500px) {
  .wrap { width: calc(100% - 24px); }
  main { padding-top: 13px; gap: 11px; }
  .panel { padding: 13px; border-radius: 11px; }
  .selectors { grid-template-columns: 1fr 1fr; gap: 8px; }
  .selectors label:last-child { grid-column: 1 / -1; }
  .charts { gap: 11px; }
  .track, .slider { grid-template-columns: 66px minmax(0, 1fr); gap: 6px; }
  .slider { grid-template-columns: 66px minmax(0, 1fr) 70px; }
  .timeline-axis { margin-left: 72px; }
  th, td { padding-inline: 4px; }
}
"""
