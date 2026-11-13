"""학습 곡선 SVG 조각 생성 (artifact에 넣음). 색은 CSS 변수(--c1~--c4)로."""
import json, sys
L=lambda p:[json.loads(l) for l in open(p) if 'val_jf' in l]
O="/home/azureuser/outputs"
runs=[("B2","c1",L(f"{O}/b2/log.jsonl")),("A 경계 가중","c2",L(f"{O}/b2_bw/log.jsonl")),("B3","c3",L(f"{O}/b3/log.jsonl"))]
try:
    aug=L(f"{O}/b2_aug/log.jsonl")
    if aug: runs.append(("증강 강화","c4",aug))
except FileNotFoundError: pass
fit=json.load(open(f"{O}/analysis/train_fit.json")); fk={"B2":"B2","A 경계 가중":"A","B3":"B3"}
W,H,x0,x1,y0,y1=660,300,52,560,272,18
X=lambda e:x0+(e-1)/29*(x1-x0)
Y=lambda v:y0-(v-0.07)/(0.21-0.07)*(y0-y1)
o=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="epoch별 val 오차와 학습 사진 오차" class="chart">']
for v in (0.08,0.10,0.12,0.14,0.16,0.18,0.20):
    o.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/><text x="{x0-8}" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{v:.2f}</text>')
for e in (1,5,10,15,20,25,30):
    o.append(f'<text x="{X(e):.1f}" y="{y0+18}" class="ax" text-anchor="middle">{e}</text>')
o.append(f'<text x="{(x0+x1)/2}" y="{H-2}" class="ax" text-anchor="middle">epoch</text>')
ends=[]
for name,c,r in runs:
    pts=" ".join(f"{X(x['epoch']+1):.1f},{Y(1-x['val_jf']):.1f}" for x in r)
    o.append(f'<polyline points="{pts}" class="ln {c}"/>')
    for x in r:
        o.append(f'<circle cx="{X(x["epoch"]+1):.1f}" cy="{Y(1-x["val_jf"]):.1f}" r="7" class="hit"><title>{name} · epoch {x["epoch"]+1} · val 오차 {1-x["val_jf"]:.3f} (J&amp;F {x["val_jf"]:.3f})</title></circle>')
    ends.append((1-r[-1]["val_jf"],name,c,len(r)))
    if name in fk:
        f=fit[fk[name]]; cx,cy=X(f["epoch"]+1),Y(1-f["train_jf"])
        o.append(f'<path d="M{cx:.1f},{cy-7:.1f} L{cx+7:.1f},{cy:.1f} L{cx:.1f},{cy+7:.1f} L{cx-7:.1f},{cy:.1f}Z" class="dm {c}"><title>{name} 학습 사진 1,000장 오차 {1-f["train_jf"]:.3f} (J&amp;F {f["train_jf"]:.3f})</title></path>')
        o.append(f'<text x="{cx-11:.1f}" y="{cy+4:.1f}" class="lb" text-anchor="end">{1-f["train_jf"]:.3f}</text>')
ends.sort()
yl=[Y(v) for v,*_ in ends]
for i in range(1,len(yl)):
    if yl[i]-yl[i-1]<14: yl[i]=yl[i-1]+14
for (v,name,c,n),yy in zip(ends,yl):
    o.append(f'<text x="{x1+12}" y="{yy+4:.1f}" class="lb"><tspan class="k {c}">●</tspan> {name} {v:.3f}</text>')
f=fit["B3"]; cx=X(f["epoch"]+1)
o.append(f'<line x1="{cx+16:.1f}" x2="{cx+16:.1f}" y1="{Y(1-0.8565)+3:.1f}" y2="{Y(1-f["train_jf"])-3:.1f}" class="gap"/>')
o.append(f'<text x="{cx+22:.1f}" y="{(Y(1-0.8565)+Y(1-f["train_jf"]))/2+4:.1f}" class="lb mut">B3 간격 0.059</text>')
o.append('</svg>')
print("\n".join(o))
