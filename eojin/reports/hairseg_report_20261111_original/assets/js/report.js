/* HairSeg report — reads window.REPORT_DATA (assets/data/report_data.js). No network access. */
(function () {
  "use strict";
  const D = window.REPORT_DATA;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const f4 = (x) => (x == null ? "—" : Number(x).toFixed(4));
  const f3 = (x) => (x == null ? "—" : Number(x).toFixed(3));
  const sgn = (x, d = 4) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
  const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  const M = {
    upp: { name: "U-Net++", full: "U-Net++ (ResNet34)", color: "--s-upp", kind: "Fine-tuned" },
    dl: { name: "DeepLabV3+", full: "DeepLabV3+ (ResNet34)", color: "--s-dl", kind: "Fine-tuned" },
    sam: { name: "SAM3", full: "SAM3 Zero-shot", color: "--s-sam", kind: "Zero-shot 기준" },
  };
  const ORDER = ["dl", "upp", "sam"];
  const S = D.scores;
  const TARGET = 0.9;

  /* ---------- theme ---------- */
  const charts = [];
  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    try { localStorage.setItem("hairseg-theme", t); } catch (e) {}
    charts.forEach((fn) => fn());
    drawForest();
  }
  $("#themeBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    setTheme(cur === "dark" ? "light" : "dark");
  });
  $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $$("#toc a").forEach((a) => a.addEventListener("click", () => $("#sidebar").classList.remove("open")));

  /* ---------- scroll spy ---------- */
  const secs = ["summary", "overview", "models", "training", "results", "gallery", "analysis", "repro"].map((id) => document.getElementById(id));
  const spy = new IntersectionObserver((ents) => {
    ents.forEach((e) => {
      if (e.isIntersecting) {
        $$("#toc a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
      }
    });
  }, { rootMargin: "-30% 0px -60% 0px" });
  secs.forEach((s) => s && spy.observe(s));

  /* ---------- helpers ---------- */
  function table(el, head, rows, opts = {}) {
    const right = opts.right || [];
    el.innerHTML =
      "<thead><tr>" + head.map((h, i) => `<th class="${right.includes(i) ? "r" : ""}">${h}</th>`).join("") + "</tr></thead><tbody>" +
      rows.map((r) => `<tr class="${r.hl ? "hl" : ""}">` + (r.cells || r).map((c, i) => `<td class="${right.includes(i) ? "r num" : ""}">${c}</td>`).join("") + "</tr>").join("") +
      "</tbody>";
  }
  const sw = (m) => `<span class="swatch" style="--c:var(${M[m].color})"></span>`;
  function legend(el, items) {
    el.innerHTML = items.map((it) => `<span><i class="${it.dash ? "dash" : ""}" style="--c:${it.c}"></i>${it.label}</span>`).join("");
  }

  /* ---------- hero + KPIs ---------- */
  const cmpT = D.comparison.test, cmpV = D.comparison.val;
  $("#h-upp").textContent = f4(S.upp_test.jf);
  $("#h-delta").textContent = sgn(cmpT.delta_jf.unetpp_minus_deeplab);
  const kpis = [
    { lab: "U-Net++ Test J&F", val: f4(S.upp_test.jf), note: `J ${f4(S.upp_test.j)} · F ${f4(S.upp_test.f)}` },
    { lab: "DeepLabV3+ 대비 개선", val: `<span class="delta-pos">${sgn(cmpT.delta_jf.unetpp_minus_deeplab)}</span>`,
      note: `95% CI ${sgn(cmpT.delta_jf.paired_bootstrap_95ci[0])} ~ ${sgn(cmpT.delta_jf.paired_bootstrap_95ci[1])}` },
    { lab: "목표 0.90 대비", val: pct(S.upp_test.jf / TARGET), note: `남은 격차 ${(TARGET - S.upp_test.jf).toFixed(4)}` },
    { lab: "SAM3 Zero-shot 대비", val: `<span class="delta-pos">${sgn(D.upp_vs_sam_test.jf.mean)}</span>`, note: `SAM3 Test J&F ${f4(S.sam_test.jf)}` },
  ];
  $("#kpis").innerHTML = kpis.map((k) => `<div class="card kpi"><div class="lab">${k.lab}</div><div class="val num">${k.val}</div><div class="note">${k.note}</div></div>`).join("");

  /* ---------- A: dataset + conditions ---------- */
  const ds = D.dataset;
  table($("#dsTable"), ["Split", "합계", "CelebAMask-HQ", "LaPa", "난이도 태그 있음"],
    ["train", "val", "test"].map((s) => {
      const t = ds.splits[s]["celebamask-hq"] + ds.splits[s].lapa;
      return [s === "train" ? "Train" : s === "val" ? "Validation" : "Test", t.toLocaleString(), ds.splits[s]["celebamask-hq"].toLocaleString(),
        ds.splits[s].lapa.toLocaleString(), `${ds.hard[s].toLocaleString()} (${pct(ds.hard[s] / t, 0)})`];
    }), { right: [1, 2, 3, 4] });

  table($("#condTable"), ["항목", "DeepLabV3+", "U-Net++", "SAM3 Zero-shot"], [
    ["학습", "hairseg train 8,000장 · 30 Epoch", "hairseg train 8,000장 · 30 Epoch", "학습 없음 (사전학습 가중치 그대로)"],
    ["체크포인트", `best.pt (Epoch ${S.dl_test.epoch})`, `best.pt (Epoch ${S.upp_test.epoch})`, "facebook/sam3 · sam3.pt"],
    ["입력", "512×512, ImageNet 정규화", "512×512, ImageNet 정규화", D.sam3_meta.preprocessing],
    ["출력 규칙", "argmax(logits) == 2 (머리카락)", "argmax(logits) == 2 (머리카락)", `텍스트 프롬프트 “${D.sam3_meta.prompt}”, conf ${D.sam3_meta.confidence_threshold}, 인스턴스 합집합`],
    ["정밀도", "fp16 AMP", "fp16 AMP", D.sam3_meta.amp],
    ["평가 데이터", "Val 1,000 · Test 1,000", "Val 1,000 · Test 1,000", "Test 1,000"],
    ["채점", "eval_methods.py jf3-v1, ±3px", "eval_methods.py jf3-v1, ±3px", "eval_methods.py jf3-v1, ±3px"],
    ["추론 속도 (T4)", `${(S.dl_test.sec_per_image * 1000).toFixed(1)} ms/장`, `${(S.upp_test.sec_per_image * 1000).toFixed(1)} ms/장`, `${S.sam_test.sec_per_image.toFixed(2)} s/장`],
  ]);

  /* ---------- B: model cards ---------- */
  const cards = {
    dl: { tag: "Encoder–Decoder + ASPP", pts: [
      "ASPP(여러 dilation의 atrous conv)로 넓은 문맥을 모은 뒤, 1/4 해상도 저수준 특징 하나와 합쳐 복원합니다.",
      "가볍고 빠름: 학습 Epoch당 " + Math.round(D.runs.dl.mean_epoch_train_s) + "초, 추론 " + (S.dl_test.sec_per_image * 1000).toFixed(1) + " ms/장.",
      "출력 해상도 복원이 비교적 거칠어 가는 경계에 불리할 수 있는 구조입니다." ] },
    upp: { tag: "Nested U-Net · Dense skip", pts: [
      "인코더 각 단계와 디코더 사이를 중첩된 dense skip 경로로 연결해, 여러 해상도의 특징을 촘촘히 합칩니다.",
      "고해상도 세부 정보가 디코더까지 잘 전달되어 경계 복원에 유리한 구조입니다.",
      "대가: 학습 Epoch당 " + Math.round(D.runs.upp.mean_epoch_train_s) + "초(약 1.4배), 추론 " + (S.upp_test.sec_per_image * 1000).toFixed(1) + " ms/장." ] },
    sam: { tag: "Promptable foundation model", pts: [
      "Meta의 Segment Anything 3. 텍스트 개념 프롬프트(“hair”)로 해당 개념의 모든 인스턴스를 찾습니다.",
      "이번 데이터로 학습하지 않았습니다. 1,000장 중 " + D.sam3_meta.detection.empty + "장은 아무것도 검출하지 못했습니다.",
      "1008×1008 입력의 대형 모델로 " + D.sam3_meta.sec_per_image.toFixed(2) + " s/장, VRAM " + D.sam3_meta.peak_reserved_gib.toFixed(1) + " GiB." ] },
  };
  $("#modelCards").innerHTML = ["dl", "upp", "sam"].map((m) => {
    const s = S[m + "_test"];
    return `<div class="card model-card ${m === "upp" ? "best" : ""}" style="--c:var(${M[m].color});position:relative">
      ${m === "upp" ? '<span class="ribbon">최고 성능</span>' : ""}
      <span class="tag">${M[m].kind} · ${cards[m].tag}</span>
      <h3>${sw(m)}${M[m].full}</h3>
      <div class="score-row num"><div><span>Test J</span><b>${f3(s.j)}</b></div><div><span>Test F</span><b>${f3(s.f)}</b></div><div><span>Test J&amp;F</span><b>${f3(s.jf)}</b></div></div>
      <ul>${cards[m].pts.map((p) => `<li>${p}</li>`).join("")}</ul></div>`;
  }).join("");
  $("#initDl").textContent = f3(D.init.dl.jf);
  $("#initUpp").textContent = f3(D.init.upp.jf);

  /* ---------- Chart.js defaults ---------- */
  function baseOpts(extra = {}) {
    const ink = css("--text-2"), grid = css("--border");
    return Object.assign({
      responsive: true, maintainAspectRatio: false, animation: { duration: 300 },
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: css("--surface"), titleColor: css("--text"), bodyColor: css("--text-2"),
          borderColor: grid, borderWidth: 1, padding: 10, boxPadding: 4, usePointStyle: true,
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { color: ink }, border: { color: grid } },
        y: { grid: { color: grid }, ticks: { color: ink }, border: { display: false } },
      },
    }, extra);
  }
  function makeChart(canvas, build) {
    let chart = null;
    const render = () => { if (chart) chart.destroy(); chart = new Chart(canvas, build()); };
    charts.push(render);
    render();
    return { rerender: render };
  }

  /* ---------- C: training curves ---------- */
  const epochs = D.epochs.dl.map((r) => r.epoch);
  let lossKey = "train_loss", valKey = "val_jf";
  const lossC = makeChart($("#lossChart"), () => ({
    type: "line",
    data: { labels: epochs, datasets: ["dl", "upp"].map((m) => ({
      label: M[m].name, data: D.epochs[m].map((r) => r[lossKey]), borderColor: css(M[m].color), backgroundColor: css(M[m].color),
      borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, tension: 0.25 })) },
    options: baseOpts({ plugins: Object.assign(baseOpts().plugins, { tooltip: Object.assign(baseOpts().plugins.tooltip, {
      callbacks: { title: (i) => "Epoch " + i[0].label, label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(4)}` } }) }),
      scales: Object.assign(baseOpts().scales, { x: Object.assign(baseOpts().scales.x, { title: { display: true, text: "Epoch", color: css("--muted") } }) }) }),
  }));
  legend($("#lossLegend"), ["dl", "upp"].map((m) => ({ c: `var(${M[m].color})`, label: M[m].name })));

  const valC = makeChart($("#valChart"), () => {
    const sets = ["dl", "upp"].map((m) => {
      const best = D.runs[m].best_epoch;
      return {
        label: M[m].name, data: D.epochs[m].map((r) => r[valKey]), borderColor: css(M[m].color), backgroundColor: css(M[m].color),
        borderWidth: 2, tension: 0.25,
        pointRadius: D.epochs[m].map((r) => (r.epoch === best ? 6 : 0)), pointHoverRadius: 5,
        pointBorderColor: css("--surface"), pointBorderWidth: 2,
      };
    });
    if (valKey === "val_jf") sets.push({ label: "목표 0.90", data: epochs.map(() => TARGET), borderColor: css("--ref"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 0 });
    const o = baseOpts();
    o.plugins.tooltip.callbacks = {
      title: (i) => "Epoch " + i[0].label,
      label: (c) => {
        if (c.dataset.label.startsWith("목표")) return null;
        const m = c.datasetIndex === 0 ? "dl" : "upp";
        return ` ${c.dataset.label}: ${c.parsed.y.toFixed(4)}${D.runs[m].best_epoch === +c.label ? "  ★ best" : ""}`;
      },
    };
    o.plugins.tooltip.filter = (c) => !c.dataset.label.startsWith("목표");
    o.scales.x.title = { display: true, text: "Epoch", color: css("--muted") };
    return { type: "line", data: { labels: epochs, datasets: sets }, options: o };
  });
  function valLegend() {
    const it = ["dl", "upp"].map((m) => ({ c: `var(${M[m].color})`, label: `${M[m].name} (best: Epoch ${D.runs[m].best_epoch})` }));
    if (valKey === "val_jf") it.push({ c: "var(--ref)", label: "목표 0.90", dash: true });
    legend($("#valLegend"), it);
  }
  valLegend();
  function seg(el, cb) {
    $$("button", el).forEach((b) => b.addEventListener("click", () => {
      $$("button", el).forEach((x) => x.classList.toggle("on", x === b));
      cb(b.dataset.k);
    }));
  }
  seg($("#lossSeg"), (k) => { lossKey = k; lossC.rerender(); });
  seg($("#valSeg"), (k) => { valKey = k; valLegend(); valC.rerender(); });

  const R = D.runs;
  const bestRow = (m) => D.epochs[m].find((r) => r.epoch === R[m].best_epoch);
  table($("#trainTable"), ["", "DeepLabV3+", "U-Net++"], [
    ["최고 Epoch", R.dl.best_epoch, R.upp.best_epoch],
    ["최고 Val J&F (로그)", f4(R.dl.best_val_jf_logged), f4(R.upp.best_val_jf_logged)],
    ["그때 Val J / F", `${f4(bestRow("dl").val_j)} / ${f4(bestRow("dl").val_f)}`, `${f4(bestRow("upp").val_j)} / ${f4(bestRow("upp").val_f)}`],
    ["총 학습 시간", `${R.dl.total_hours.toFixed(2)} 시간`, `${R.upp.total_hours.toFixed(2)} 시간`],
    ["Epoch당 학습 시간 (평균)", `${Math.round(R.dl.mean_epoch_train_s)} 초`, `${Math.round(R.upp.mean_epoch_train_s)} 초`],
    ["학습 VRAM (최대 reserved)", `${R.dl.peak_train_gib.toFixed(2)} GiB`, `${R.upp.peak_train_gib.toFixed(2)} GiB`],
    ["최종 Train Loss (Ep30)", f4(D.epochs.dl[29].train_loss), f4(D.epochs.upp[29].train_loss)],
    ["상태", R.dl.status, R.upp.status],
  ], { right: [1, 2] });

  const C = R.upp.config;
  table($("#hpTable"), ["항목", "값"], [
    ["GPU", "NVIDIA Tesla T4 16GB (Azure ML Compute Instance)"],
    ["소프트웨어", "Python 3.12.16 · PyTorch 2.10.0+cu128 · segmentation_models_pytorch 0.6.0"],
    ["인코더", `${C.model.encoder} (${C.model.encoder_weights} 사전학습), BN running stats 고정`],
    ["클래스", `${C.model.classes} (배경 / 얼굴 / 머리카락)`],
    ["Epoch · Batch", `${C.experiment.epochs} · ${C.experiment.batch_size}`],
    ["Optimizer", `${C.optimizer.name} · lr ${C.optimizer.learning_rate} · weight decay ${C.optimizer.weight_decay}`],
    ["Scheduler", `${C.scheduler.name} · T_max ${C.scheduler.t_max} · η_min ${C.scheduler.eta_min}`],
    ["Loss", `CE × ${C.loss.ce_weight} + Dice × ${C.loss.dice_weight} · ignore_index ${C.loss.ignore_index}`],
    ["증강", `${C.augmentation.name} (패딩 RGB ${C.augmentation.image_fill_rgb.join(",")}, 마스크 ${C.augmentation.mask_fill})`],
    ["정밀도 · Seed", `${C.experiment.amp} AMP · seed ${C.experiment.seed} (결정론 모드)`],
  ]);

  /* ---------- D: results ---------- */
  let split = "test";
  const barC = makeChart($("#barChart"), () => {
    const ms = split === "test" ? ORDER : ["dl", "upp"];
    const o = baseOpts({ interaction: { mode: "nearest", intersect: true } });
    o.scales.y.min = 0.6; o.scales.y.max = 1.0;
    o.plugins.tooltip.callbacks = { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(4)}` };
    return {
      type: "bar",
      data: { labels: ["J (Jaccard)", "F (Boundary)", "J&F"], datasets: ms.map((m) => ({
        label: M[m].name, data: ["j", "f", "jf"].map((k) => S[`${m}_${split}`][k]),
        backgroundColor: css(M[m].color), borderRadius: 4, borderSkipped: "bottom", borderColor: css("--surface"), borderWidth: 2,
        maxBarThickness: 46 })) },
      options: o,
    };
  });
  function renderScores() {
    const ms = split === "test" ? ORDER : ["dl", "upp"];
    legend($("#barLegend"), ms.map((m) => ({ c: `var(${M[m].color})`, label: M[m].name })));
    const best = Math.max(...ms.map((m) => S[`${m}_${split}`].jf));
    table($("#scoreTable"), ["모델", "Epoch", "J", "F", "J&F"], ms.map((m) => {
      const s = S[`${m}_${split}`];
      return { hl: s.jf === best, cells: [sw(m) + " " + M[m].name, s.epoch ?? "—", f4(s.j), f4(s.f), `<b>${f4(s.jf)}</b>`] };
    }), { right: [1, 2, 3, 4] });
    $("#splitNote").innerHTML = split === "test"
      ? `Test는 학습·모델 선택에 쓰지 않은 데이터입니다. 표의 값은 provenance.json 원본 수치입니다 (반올림 전: U-Net++ J&amp;F ${S.upp_test.jf}).`
      : `Validation은 best Epoch 선택에 쓰였으므로 Test보다 낙관적일 수 있습니다. 재평가 값이 학습 로그와 일치했습니다 (U-Net++ 차이 ${Math.abs(S.upp_val.jf - R.upp.best_val_jf_logged).toExponential(1)}, DeepLabV3+ 차이 ${Math.abs(S.dl_val.jf - R.dl.best_val_jf_logged).toExponential(1)}). SAM3는 Test만 평가했습니다.`;
  }
  renderScores();
  seg($("#splitSeg"), (k) => { split = k; renderScores(); barC.rerender(); });

  $("#gauges").innerHTML = ORDER.map((m) => {
    const v = S[m + "_test"].jf;
    return `<div class="gauge" style="--c:var(${M[m].color})"><div class="row"><span>${sw(m)} ${M[m].name}</span><span class="num"><b>${f4(v)}</b> · 목표의 ${pct(v / TARGET)}</span></div>
      <div class="track"><div class="fill" style="width:${(v * 100).toFixed(2)}%"></div><div class="target" style="left:${TARGET * 100}%"></div></div></div>`;
  }).join("");
  table($("#shareTable"), ["모델", "J&F ≥ 0.90 이미지", "중앙값", "목표까지"], ORDER.map((m) => [
    sw(m) + " " + M[m].name, `${Math.round(D.share_ge_09[m] * 1000)}장 (${pct(D.share_ge_09[m])})`, f4(D.median_jf[m]), f4(TARGET - S[m + "_test"].jf)]), { right: [1, 2, 3] });

  function drawForest() {
    const svg = $("#forest");
    const rows = [];
    ["val", "test"].forEach((sp) => ["j", "f", "jf"].forEach((k) => {
      const d = D.comparison[sp]["delta_" + k];
      rows.push({ label: `${sp === "val" ? "Val" : "Test"} · ${k === "jf" ? "J&F" : k.toUpperCase()}`, mean: d.unetpp_minus_deeplab, lo: d.paired_bootstrap_95ci[0], hi: d.paired_bootstrap_95ci[1], sp });
    }));
    const W = 560, L = 92, Rr = 34, top = 14, rowH = 34;
    const xmin = -0.004, xmax = 0.02;
    const X = (v) => L + ((v - xmin) / (xmax - xmin)) * (W - L - Rr);
    const col = css("--s-upp"), ink = css("--text-2"), surf = css("--surface");
    let h = "";
    [0, 0.005, 0.01, 0.015, 0.02].forEach((t) => {
      h += `<line class="axis" x1="${X(t)}" x2="${X(t)}" y1="${top - 4}" y2="${top + rows.length * rowH}" stroke-width="1"/>`;
      h += `<text x="${X(t)}" y="${top + rows.length * rowH + 16}" text-anchor="middle">${t === 0 ? "0" : "+" + t.toFixed(3)}</text>`;
    });
    h += `<line class="zero" x1="${X(0)}" x2="${X(0)}" y1="${top - 4}" y2="${top + rows.length * rowH}" stroke-width="1.5"/>`;
    rows.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2;
      h += `<g><title>${r.label}: ${sgn(r.mean)} (95% CI ${sgn(r.lo)} ~ ${sgn(r.hi)})</title>
        <text x="0" y="${y + 4}">${r.label}</text>
        <line x1="${X(r.lo)}" x2="${X(r.hi)}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>
        <circle cx="${X(r.mean)}" cy="${y}" r="${r.sp === "test" ? 6 : 5}" fill="${r.sp === "test" ? col : surf}" stroke="${col}" stroke-width="2"/>
        <text x="${X(r.hi) + 8}" y="${y + 4}" style="fill:${ink}">${sgn(r.mean)}</text></g>`;
    });
    svg.setAttribute("viewBox", `0 0 ${W} ${top + rows.length * rowH + 24}`);
    svg.innerHTML = h;
  }
  drawForest();
  table($("#deltaTable"), ["Split", "지표", "평균 차이", "95% CI", "U-Net++ 우세 이미지"],
    ["test", "val"].flatMap((sp) => ["jf", "j", "f"].map((k) => {
      const d = D.comparison[sp]["delta_" + k];
      return [sp === "test" ? "Test" : "Val", k === "jf" ? "J&F" : k.toUpperCase(), `<b>${sgn(d.unetpp_minus_deeplab)}</b>`,
        `${sgn(d.paired_bootstrap_95ci[0])} ~ ${sgn(d.paired_bootstrap_95ci[1])}`, `${d.unetpp_better} / 1000`];
    })), { right: [2, 3, 4] });

  const binLabels = Array.from({ length: 20 }, (_, i) => (i * 0.05).toFixed(2));
  makeChart($("#histChart"), () => {
    const o = baseOpts();
    o.plugins.tooltip.callbacks = { title: (i) => `J&F ${i[0].label} ~ ${(+i[0].label + 0.05).toFixed(2)}`, label: (c) => ` ${c.dataset.label}: ${c.parsed.y}장` };
    o.scales.x.title = { display: true, text: "이미지별 J&F 구간", color: css("--muted") };
    o.scales.y.title = { display: true, text: "이미지 수", color: css("--muted") };
    return { type: "line", data: { labels: binLabels, datasets: ORDER.map((m) => ({
      label: M[m].name, data: D.hist[m], borderColor: css(M[m].color), backgroundColor: css(M[m].color), borderWidth: 2,
      pointRadius: 0, pointHoverRadius: 5, stepped: "middle" })) }, options: o };
  });
  legend($("#histLegend"), ORDER.map((m) => ({ c: `var(${M[m].color})`, label: M[m].name })));

  const groups = [];
  const sg = (m) => S[m + "_test"].subgroups;
  [["celebamask-hq", "CelebAMask-HQ"], ["lapa", "LaPa"], ["normal", "태그 없음 (normal)"], ["hard", "태그 있음 (hard)"]].forEach(([k, lab]) =>
    groups.push([lab, sg("dl")[k].n, sg("dl")[k].jf, sg("upp")[k].jf, sg("sam")[k].jf]));
  const tagKo = { receding_bald: "탈모·M자 이마", bangs: "앞머리", side_face: "측면 얼굴", beard: "수염", eyeglasses: "안경" };
  Object.entries(D.by_tag).forEach(([t, v]) => { if (t !== "(none)") groups.push([`· ${tagKo[t] || t}`, v.n, v.dl.jf, v.upp.jf, v.sam.jf]); });
  table($("#groupTable"), ["그룹", "N", "DeepLabV3+", "U-Net++", "SAM3", "Δ (U++ − DL)"], groups.map((g) =>
    [g[0], g[1], f4(g[2]), `<b>${f4(g[3])}</b>`, f4(g[4]), `<span class="delta-pos">${sgn(g[3] - g[2])}</span>`]), { right: [1, 2, 3, 4, 5] });

  /* ---------- E: gallery ---------- */
  const cats = [["all", "전체"]];
  D.cases.forEach((c) => { if (!cats.find((x) => x[0] === c.cat)) cats.push([c.cat, c.cat_title]); });
  let cat = "all", view = "overlay", cur = D.cases[0].id;
  const img = (id, f) => `assets/img/cases/${id}/${f}`;
  const tagStr = (c) => (c.tags ? c.tags.split(";").map((t) => tagKo[t] || t).join(", ") : "태그 없음");

  $("#catFilters").innerHTML = cats.map(([k, l]) => `<button data-k="${k}" class="${k === "all" ? "on" : ""}">${l}</button>`).join("");
  $$("#catFilters button").forEach((b) => b.addEventListener("click", () => {
    cat = b.dataset.k;
    $$("#catFilters button").forEach((x) => x.classList.toggle("on", x === b));
    const list = D.cases.filter((c) => cat === "all" || c.cat === cat);
    if (!list.find((c) => c.id === cur)) cur = list[0].id;
    renderThumbs(); renderCase();
  }));
  function renderThumbs() {
    const list = D.cases.filter((c) => cat === "all" || c.cat === cat);
    $("#thumbs").innerHTML = list.map((c) => {
      const d = c.scores.upp.jf - c.scores.dl.jf;
      return `<button class="thumb ${c.id === cur ? "on" : ""}" data-id="${c.id}" type="button"><img src="${img(c.id, "orig.jpg")}" alt="${c.id}">
        <div class="cap"><b>${c.cat_title}</b><span class="num">U++ ${sgn(d, 3)}</span></div></button>`;
    }).join("");
    $$("#thumbs .thumb").forEach((t) => t.addEventListener("click", () => { cur = t.dataset.id; renderThumbs(); renderCase(); }));
  }
  function renderCase() {
    const c = D.cases.find((x) => x.id === cur);
    $("#caseTitle").innerHTML = `${c.cat_title} · <span class="mono">${c.id}</span> <span class="muted small">(${c.source}, ${tagStr(c)}, 머리카락 면적 ${pct(c.hair_ratio, 0)})</span>`;
    const best = ["dl", "upp", "sam"].reduce((a, b) => (c.scores[b].jf > c.scores[a].jf ? b : a));
    const sc = (m) => `<span class="sc">J <b>${f3(c.scores[m].j)}</b> · F <b>${f3(c.scores[m].f)}</b> · J&amp;F <b>${f3(c.scores[m].jf)}</b><br>FP ${c[m + "_px"].fp.toLocaleString()}px · FN ${c[m + "_px"].fn.toLocaleString()}px</span>`;
    const z = c.zoom;
    let panels;
    if (view === "zoom") {
      panels = [{ src: img(c.id, "zoom_orig.jpg"), cap: `원본 확대 (x ${z.x}–${z.x + z.size}, y ${z.y}–${z.y + z.size})` }]
        .concat(["dl", "upp", "sam"].map((m) => ({ src: img(c.id, `zoom_${m}_error.jpg`), m })))
        .concat([{ src: img(c.id, "gt.png"), cap: "Ground Truth (전체)" }]);
    } else {
      panels = [{ src: img(c.id, "orig.jpg"), cap: "원본 이미지" }, { src: img(c.id, "gt.png"), cap: "Ground Truth" }]
        .concat(["dl", "upp", "sam"].map((m) => ({ src: img(c.id, `${m}_${view}.jpg`), m })));
    }
    $("#panels").innerHTML = panels.map((p) => `<div class="panel"><figure><img src="${p.src}" alt="${p.m ? M[p.m].name : p.cap}" data-cap="${p.m ? M[p.m].full + " — " + c.id : p.cap}">
      <figcaption>${p.m ? `${sw(p.m)}<b>${M[p.m].name}</b>${p.m === best ? '<span class="winner">최고</span>' : ""}${sc(p.m)}` : p.cap}</figcaption></figure></div>`).join("");
    $$("#panels img").forEach((im) => im.addEventListener("click", () => openLB(im.src, im.dataset.cap)));
    const keys = view === "overlay"
      ? [["#ffffff", "정답 경계 (흰 선)"], ["var(--s-dl)", "DeepLabV3+ 예측"], ["var(--s-upp)", "U-Net++ 예측"], ["var(--s-sam)", "SAM3 예측"]]
      : [["#ebebeb", "정답과 일치 (TP)"], ["#e34948", "과검출 FP: 머리카락 아닌데 예측"], ["#eda100", "미검출 FN: 머리카락인데 놓침"], ["#787878", "채점 제외 영역"]];
    $("#key").innerHTML = keys.map(([c2, l]) => `<span><i style="background:${c2}"></i>${l}</span>`).join("") +
      (view === "overlay" ? '<span class="muted">경계선은 공식 F 점수가 세는 위치에만 그렸습니다. GT의 회색은 채점 제외(255) 영역입니다.</span>' : "");
    $("#caseNote").textContent = view === "zoom"
      ? `DeepLabV3+와 U-Net++ 예측이 가장 많이 다른 160×160 영역을 2배 확대했습니다 (두 모델 불일치 ${z.disagree_px.toLocaleString()}px).`
      : "";
  }
  seg($("#viewSeg"), (k) => { view = k; renderCase(); });
  renderThumbs(); renderCase();

  function openLB(src, cap) { $("#lbImg").src = src; $("#lbCap").textContent = cap; $("#lightbox").classList.add("open"); }
  $("#lightbox").addEventListener("click", () => $("#lightbox").classList.remove("open"));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").classList.remove("open"); });

  /* ---------- F: analysis ---------- */
  const B = (t) => `<span class="badge b-${t}">${{ fact: "확인된 사실", hyp: "가설", idea: "개선 아이디어" }[t]}</span>`;
  const tg = D.by_tag;
  const dT = cmpT;
  const caseById = (id) => D.cases.find((c) => c.id === id);
  const gainCases = D.cases.filter((c) => c.cat === "upp_gain");
  const fpDl = gainCases.reduce((a, c) => a + c.dl_px.fp, 0), fpUpp = gainCases.reduce((a, c) => a + c.upp_px.fp, 0);
  const li = (arr) => arr.map(([t, h]) => `<li>${B(t)}${h}</li>`).join("");
  $("#claimsGain").innerHTML = li([
    ["fact", `Test에서 J ${sgn(dT.delta_j.unetpp_minus_deeplab)}, F ${sgn(dT.delta_f.unetpp_minus_deeplab)}, J&amp;F ${sgn(dT.delta_jf.unetpp_minus_deeplab)}. 개선 폭은 F가 J의 약 ${(dT.delta_f.unetpp_minus_deeplab / dT.delta_j.unetpp_minus_deeplab).toFixed(1)}배로, <b>경계 품질 개선이 주된 차이</b>입니다. 세 지표 모두 95% CI가 0을 넘지 않습니다.`],
    ["fact", `Validation에서도 같은 방향(J&amp;F ${sgn(cmpV.delta_jf.unetpp_minus_deeplab)})이며, 30 Epoch 중 29개 Epoch에서 U-Net++의 Val J&amp;F가 더 높았습니다.`],
    ["fact", `모든 세부 그룹에서 U-Net++가 높았습니다. 개선 폭이 큰 태그는 안경(${sgn(tg.eyeglasses.upp.jf - tg.eyeglasses.dl.jf)}), 수염(${sgn(tg.beard.upp.jf - tg.beard.dl.jf)}), 앞머리(${sgn(tg.bangs.upp.jf - tg.bangs.dl.jf)})이고, 측면 얼굴(${sgn(tg.side_face.upp.jf - tg.side_face.dl.jf)})이 가장 작습니다. 태그 그룹은 N=51~108로 작아 그룹별 신뢰구간은 계산하지 않았습니다.`],
    ["fact", `개선 폭 상위 4장에서 과검출(FP) 픽셀이 DeepLabV3+ ${fpDl.toLocaleString()} → U-Net++ ${fpUpp.toLocaleString()}로 줄었습니다. 배경으로 번지는 예측이 줄어든 것이 주된 차이입니다.`],
    ["hyp", "U-Net++의 dense skip 연결이 고해상도 세부 정보를 디코더에 더 잘 전달해 경계(F)가 개선된 것으로 보입니다. 단, 두 모델 모두 seed 하나로 한 번씩만 학습했으므로, 구간은 <i>이미지 표본</i>에 대한 불확실성이며 학습 무작위성은 반영하지 않습니다."],
  ]);

  const hrq = D.by_hair_ratio;
  $("#claimsF").innerHTML = li([
    ["fact", `세 모델 모두 이미지 대부분에서 F &lt; J입니다 (U-Net++ ${pct(D.f_below_j_share.upp, 1)}, DeepLabV3+ ${pct(D.f_below_j_share.dl, 1)}).`],
    ["fact", `머리카락 면적이 클수록 J는 오르고 F는 내려갑니다. U-Net++ 기준 면적 하위 25%: J ${f3(hrq[0].upp.j)} / F ${f3(hrq[0].upp.f)}, 상위 25%: J ${f3(hrq[3].upp.j)} / F ${f3(hrq[3].upp.f)}.`],
    ["fact", `반면 “경계 복잡도”(경계 길이 ÷ √면적) 4분위에서는 F가 단조롭게 떨어지지 않습니다. 복잡도만으로는 낮은 F를 설명하지 못합니다.`],
    ["fact", `출처별 F 차이가 큽니다: U-Net++ Test F는 LaPa ${f3(S.upp_test.subgroups.lapa.f)}, CelebAMask-HQ ${f3(S.upp_test.subgroups["celebamask-hq"].f)}.`],
    ["hyp", "±3px 허용은 512px 이미지에서 엄격한 기준이고, 잔머리·반투명한 끝처럼 정답 경계 자체가 모호한 곳에서 예측과 주석이 쉽게 3px 넘게 어긋납니다. 긴 머리는 이런 경계가 길어 F가 더 낮아지는 것으로 보입니다."],
    ["hyp", "출처별 F 격차는 데이터셋마다 주석 스타일(경계를 얼마나 세밀하게 그렸는지)이 달라서일 수 있습니다. 라벨 품질 점검으로 확인할 필요가 있습니다."],
    ["hyp", "학습 손실(CE + Dice)이 영역 기반이라 경계 정확도를 직접 최적화하지 않습니다."],
  ]);
  legend($("#fLegend"), ORDER.map((m) => ({ c: `var(${M[m].color})`, label: M[m].name + " F" })));
  let fKey = "by_hair_ratio";
  const fC = makeChart($("#fChart"), () => {
    const q = D[fKey];
    const o = baseOpts({ interaction: { mode: "index", intersect: false } });
    o.scales.y.min = 0.6; o.scales.y.max = 0.85;
    o.plugins.tooltip.callbacks = { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(4)}` };
    const lab = q.map((b) => `Q${b.q} (${b.range[0].toFixed(fKey === "by_hair_ratio" ? 2 : 1)}–${b.range[1].toFixed(fKey === "by_hair_ratio" ? 2 : 1)})`);
    return { type: "bar", data: { labels: lab, datasets: ORDER.map((m) => ({
      label: M[m].name + " F", data: q.map((b) => b[m].f), backgroundColor: css(M[m].color), borderRadius: 4, borderSkipped: "bottom",
      borderColor: css("--surface"), borderWidth: 2, maxBarThickness: 30 })) }, options: o };
  });
  seg($("#fSeg"), (k) => { fKey = k; fC.rerender(); });

  const fail = (id) => caseById(id);
  $("#claimsCases").innerHTML = li([
    ["fact", `고성능 사례(J&amp;F 0.98~0.99)는 모두 짧고 어두운 머리카락이 밝은 배경·피부와 뚜렷이 대비되는 LaPa 이미지입니다. 이런 사진에서는 두 학습 모델의 차이가 거의 없습니다.`],
    ["fact", `실패 사례 <span class="mono">lapa_2139464166_0</span>: 두 학습 모델 모두 <b>니트 모자</b>를 머리카락으로 예측했습니다 (FP ${fail("lapa_2139464166_0").upp_px.fp.toLocaleString()}px). 데이터셋 구성 규칙상 모자 이미지는 제외되었습니다(${ds.build_summary.excluded.hat}장 제외).`],
    ["fact", `U-Net++가 크게 진 사례는 대부분 <b>큰 과검출 덩어리</b>입니다. 머리카락과 비슷한 어두운 배경(<span class="mono">celebamask-hq_05476</span>, FP ${fail("celebamask-hq_05476").upp_px.fp.toLocaleString()}px), 얼굴 옆 손(<span class="mono">celebamask-hq_05847</span>, FP ${fail("celebamask-hq_05847").upp_px.fp.toLocaleString()}px).`],
    ["fact", `반대로 <span class="mono">lapa_3644716421_1</span>(흐린 사진)에서는 U-Net++가 옷과 섞인 머리끝을 놓쳤습니다 (FN ${fail("lapa_3644716421_1").upp_px.fn.toLocaleString()}px, DeepLabV3+ ${fail("lapa_3644716421_1").dl_px.fn.toLocaleString()}px).`],
    ["fact", `SAM3는 “hair” 개념을 학습 데이터의 라벨 정의와 다르게 해석하는 실패가 보입니다. 수염을 머리카락으로 포함(<span class="mono">celebamask-hq_13696</span>, FP ${fail("celebamask-hq_13696").sam_px.fp.toLocaleString()}px), 배경의 다른 사람 머리카락까지 포함(<span class="mono">lapa_11548442344_0</span>). 1,000장 중 ${D.sam3_meta.detection.empty}장은 아무것도 검출하지 못했습니다.`],
    ["hyp", "모자 예시가 학습에 없어서 “머리 위의 어두운 질감 = 머리카락”으로 학습되었을 가능성이 있습니다."],
  ]);

  $("#claimsGap").innerHTML = li([
    ["fact", `U-Net++ Test J&amp;F ${f4(S.upp_test.jf)}는 목표의 ${pct(S.upp_test.jf / TARGET)}입니다. J(${f3(S.upp_test.j)})는 이미 0.9를 넘었고, 격차의 대부분은 F(${f3(S.upp_test.f)})에서 나옵니다. J&amp;F 0.9를 넘으려면 J가 그대로일 때 F가 약 ${(2 * TARGET - S.upp_test.j).toFixed(3)} 이상이어야 합니다.`],
    ["fact", `DeepLabV3+는 마지막 Epoch(30)가 최고점이었고 Cosine 스케줄로 학습률이 거의 0이 된 상태였습니다. U-Net++는 Epoch 25~30 Val J&amp;F가 ${f4(Math.min(...D.epochs.upp.slice(24).map((r) => r.val_jf)))}~${f4(Math.max(...D.epochs.upp.slice(24).map((r) => r.val_jf)))} 범위로 평탄했습니다.`],
    ["hyp", "현재 설정(CE + Dice, ResNet34, batch 4, 30 Epoch)에서는 경계 정밀도의 한계에 가깝고, 같은 구조로 학습만 더 하는 것으로는 큰 개선이 어려워 보입니다."],
    ["hyp", "Train의 70%가 난이도 태그 이미지인 반면 Val/Test는 30%입니다. 분포 차이가 성능을 크게 떨어뜨리지는 않아 보이지만(normal 그룹이 더 높음), 경계 주석 품질과 3px 기준이 근본적인 상한일 수 있습니다."],
    ["hyp", "ResNet34는 비교적 작은 인코더이고, 출력이 512px에서 바로 결정되어 서브픽셀 수준의 머리카락 경계를 표현하기 어렵습니다."],
  ]);

  table($("#nextTable"), ["구분", "방향", "내용", "추가 학습"], [
    [B("idea"), "앙상블", "DeepLabV3+와 U-Net++ best.pt의 softmax 평균. 두 모델이 실패하는 사례가 다르므로(과검출 vs 미검출) 상호 보완 가능성이 있습니다.", "불필요"],
    [B("idea"), "TTA", "좌우 반전(·다중 스케일) 예측 평균. 경계 노이즈 감소 기대.", "불필요"],
    [B("idea"), "경계 중심 학습", "Boundary / Lovász / 거리 기반 손실 추가, 경계 주변 픽셀 가중치. F를 직접 겨냥합니다.", "필요"],
    [B("idea"), "더 큰 인코더", "ResNet50·ConvNeXt·MiT(SegFormer) 등. 문맥 이해로 모자·배경 과검출을 줄이는 효과 기대.", "필요"],
    [B("idea"), "경계 정제", "학습 모델 마스크를 SAM3 박스·포인트 프롬프트로 다듬거나 guided filter / matting으로 후처리.", "불필요~일부"],
    [B("idea"), "데이터", "모자·손·머리카락과 비슷한 배경 등 어려운 음성(negative) 사례 보강, 주석 경계 품질 점검.", "필요"],
    [B("idea"), "평가 신뢰도", "seed 3개 이상 반복 학습으로 모델 간 차이가 학습 무작위성보다 큰지 확인.", "필요"],
  ]);

  /* ---------- G ---------- */
  const g = D.generated_from;
  table($("#reproTable"), ["항목", "값"], [
    ["채점 스크립트", `<code>eval_methods.py</code> · metric ${S.upp_test.metric_version} · 경계 허용 ${S.upp_test.tol}px`],
    ["DeepLabV3+ best.pt SHA256", `<code>${S.dl_test.checkpoint_sha256}</code>`],
    ["U-Net++ best.pt SHA256", `<code>${S.upp_test.checkpoint_sha256}</code>`],
    ["SAM3 sam3.pt SHA256", `<code>${S.sam_test.checkpoint_sha256}</code>`],
    ["DeepLabV3+ config SHA256", `<code>${R.dl.config_sha256}</code>`],
    ["U-Net++ config SHA256", `<code>${R.upp.config_sha256}</code>`],
    ["U-Net++ Test 결과", `<code>${g.upp_test}</code>`],
    ["DeepLabV3+ Test 결과", `<code>${g.dl_test}</code>`],
    ["SAM3 Test 결과", `<code>${g.sam_test}</code>`],
    ["모델 비교 JSON", "<code>final_eval/unetplusplus_resnet34/comparison_deeplabv3plus_vs_unetplusplus.json</code>"],
  ]);
})();
