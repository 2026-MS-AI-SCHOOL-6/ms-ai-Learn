"""day2.tpl.html + 학습 곡선 SVG + 증강 실험 상태 → artifact HTML.
  python3 build_day2.py   (결과: 스크래치패드 hairseg-day2.html, 사본 eval_1112/hairseg-day2.html)
증강 결과가 생기면 AUG 딕셔너리만 채우면 된다."""
import json, os, subprocess, datetime, shutil

D = os.path.dirname(os.path.abspath(__file__))
OUT = "/tmp/claude-1000/-home-azureuser/772795fa-9645-4b3a-bde1-bb3fddfe7225/scratchpad/hairseg-day2.html"
AUG = json.load(open(f"{D}/aug_result.json")) if os.path.exists(f"{D}/aug_result.json") else None

log = [json.loads(l) for l in open("/home/azureuser/outputs/b2_aug/log.jsonl") if "val_jf" in l]
cur = log[-1] if log else None
best = max(log, key=lambda r: r["val_jf"]) if log else None
now = (datetime.datetime.utcnow() + datetime.timedelta(hours=9)).strftime("11/%d %H:%M")

AUG_LIST = """<div class="aug">
  <div class="cond"><b>회전</b>±10° → ±20°</div>
  <div class="cond"><b>밝기·대비</b>±10% → ±25%, 색조 ±20°·채도 ×0.7~1.3 추가</div>
  <div class="cond"><b>화질 저하 (각 20%)</b>블러 3·5px / JPEG 품질 30~70 / 노이즈</div>
  <div class="cond"><b>가림 (30%)</b>넓이 2~10% 사각형, 그 자리 라벨 = 배경</div>
</div>
<p class="note">스케일은 0.75~1.25배 그대로. 데이터가 머리 1.2배 정사각형으로 잘려 머리 크기가 일정하기 때문. B2, 20 epoch(학습률 감소도 20 epoch에 맞춤), 나머지는 기준선과 같음.</p>"""

if AUG:
    ok = AUG["adopt"]
    chip = '<span class="chip done">채택</span>' if ok else '<span class="chip no">+0.01 미달</span>'
    row = (f'<tr><td>증강 강화</td><td>증강 강화, 20 epoch</td><td class="n">{AUG["val_jf"]:.3f}</td>'
           f'<td class="n">{AUG["val_jf"]-0.856:+.3f}</td><td class="n">{AUG.get("test","–")}</td><td class="n">{AUG["ms"]:.0f}ms</td><td>{chip}</td></tr>')
    step = (f'<li class="step {"is-done" if ok else "is-no"}"><div class="rail"><span class="num">8</span></div><div class="body">'
            f'<div class="head"><h2>증강 강화</h2>{chip}<span class="when">15:26 – {AUG["end"]}</span></div>{AUG_LIST}'
            f'<ul><li>val <b>{AUG["val_jf"]:.3f}</b> (J {AUG["val_j"]:.3f} · F {AUG["val_f"]:.3f}), B2 대비 {AUG["val_jf"]-0.856:+.3f}, em.compare: {AUG["verdict"]}</li>'
            f'<li>학습 사진 오차 {1-AUG["train_jf"]:.3f} · val 오차 {1-AUG["val_jf"]:.3f} · 간격 {AUG["train_jf"]-AUG["val_jf"]:.3f} (B2 0.037). 간격은 줄었지만 val이 아니라 학습 사진 점수가 내려와서 줄었음.</li></ul></div></li>')
else:
    prog = (f'epoch {cur["epoch"]+1}/20 · 지금 val {cur["val_jf"]:.3f} (최고 {best["val_jf"]:.3f})' if cur else "첫 epoch 진행 중")
    row = (f'<tr><td>증강 강화</td><td>증강 강화, 20 epoch</td><td class="n">{best["val_jf"]:.3f}*</td><td class="n">–</td>'
           f'<td class="n">–</td><td class="n">31ms</td><td><span class="chip run">학습 중</span></td></tr>') if best else \
          '<tr><td>증강 강화</td><td>증강 강화, 20 epoch</td><td class="n">–</td><td class="n">–</td><td class="n">–</td><td class="n">–</td><td><span class="chip run">학습 중</span></td></tr>'
    step = (f'<li class="step is-run"><div class="rail"><span class="num">8</span></div><div class="body">'
            f'<div class="head"><h2>증강 강화</h2><span class="chip run">학습 중</span><span class="when">15:26 – 18:00쯤</span></div>{AUG_LIST}'
            f'<ul><li>{prog}. 끝나면 val 공식 채점 + em.compare로 판정하고, 학습 사진과 val의 간격이 줄었는지 확인.</li>'
            f'<li>위 그래프의 보라 점선이 이 실험입니다 (학습률 일정이 20 epoch라 다른 선과 x축 속도가 다름).</li></ul>'
            f'<p class="note">* 요약 표의 val은 학습 중 최고값(판정 전).</p></div></li>')

def mae_block():
    p = f"{D}/mae.json"
    if not os.path.exists(p):
        return '<p class="note">MAE(학습 사진 vs val) 계산 중입니다.</p>'
    m = json.load(open(p))
    names = {"B2": "B2", "A": "A 경계 가중", "B3": "B3", "AUG": "증강 강화"}
    rows = [(names[k], v) for k, v in m.items() if "val" in v and "train" in v]
    lo, hi = 0.0, max(v["val"] for _, v in rows) * 1.25
    W, x0, x1, rh = 660, 150, 560, 34
    X = lambda x: x0 + (x - lo) / (hi - lo) * (x1 - x0)
    H = 30 + rh * len(rows)
    o = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="모델별 학습 사진과 val의 MAE">']
    for t in [round(hi / 4 * i, 3) for i in range(5)]:
        o.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="8" y2="{H-22}" class="grid"/><text x="{X(t):.1f}" y="{H-6}" class="ax" text-anchor="middle">{t:.3f}</text>')
    for i, (n, v) in enumerate(rows):
        y = 24 + i * rh
        ep = f' (epoch {v["epoch"]})' if n == "증강 강화" else ""
        o.append(f'<text x="{x0-12}" y="{y+4}" class="lb" text-anchor="end">{n}{ep}</text>')
        o.append(f'<line x1="{X(v["train"]):.1f}" x2="{X(v["val"]):.1f}" y1="{y}" y2="{y}" class="gap" style="stroke-dasharray:none;stroke-width:3;stroke-opacity:.5"/>')
        o.append(f'<circle cx="{X(v["train"]):.1f}" cy="{y}" r="6" class="mt"><title>{n} 학습 사진 MAE {v["train"]:.4f}</title></circle>')
        o.append(f'<circle cx="{X(v["val"]):.1f}" cy="{y}" r="6" class="mv"><title>{n} val MAE {v["val"]:.4f}</title></circle>')
        o.append(f'<text x="{X(v["val"])+12:.1f}" y="{y+4}" class="lb">{v["val"]:.4f} · 간격 {v["val"]-v["train"]:.4f}</text>')
    o.append("</svg>")
    return ('<div class="panel"><h3>MAE · 픽셀마다 |머리카락 확률 − 정답(0/1)| 평균, 사진 밖 회색 제외</h3>'
            '<div class="legend"><span><i class="dia" style="background:var(--muted);border-radius:50%;transform:none"></i>학습 사진 1,000장 (증강 없이)</span>'
            '<span><i class="dia" style="background:var(--accent);border-radius:50%;transform:none"></i>val 1,000장</span></div>'
            f'<div class="chartbox">{"".join(o)}</div>'
            '<p class="note">체크포인트를 best·last만 저장해 epoch별 MAE 곡선은 그릴 수 없어, 모델별 최종 시점의 학습 사진과 val MAE를 나란히 비교합니다. 점 사이 선이 길수록 처음 보는 사진에서 더 많이 틀립니다.</p></div>')


svg = subprocess.run(["python3", f"{D}/make_svg.py"], capture_output=True, text=True, check=True).stdout
html = open(f"{D}/day2.tpl.html", encoding="utf-8").read()
html = html.replace("{{ASOF}}", now).replace("{{CURVE}}", svg).replace("{{AUG_ROW}}", row).replace("{{AUG_STEP}}", step).replace("{{MAE}}", mae_block())
open(OUT, "w", encoding="utf-8").write(html)
shutil.copy(OUT, f"{D}/hairseg-day2.html")
print(OUT, len(html), now)
