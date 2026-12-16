(function () {
  "use strict";

  const DATA = window.REPO_DATA;
  if (!DATA) {
    console.error("REPO_DATA not loaded.");
    return;
  }

  const CODE_SNIPPETS = [
    {
      key: "combined",
      label: "Combined",
      title: "datasets/combined/dataset.py — Unified Cleaned Corpus (547k)",
      code: `from datasets.combined import CombinedECGDataset

# Patient-disjoint splits (547,452 cleaned 500 Hz x 10 s ECGs across 22 HDF5 shards)
train_ds = CombinedECGDataset.train("datasets/combined/data", load_error_labels=True, max_error_severity=2)
val_ds   = CombinedECGDataset.val("datasets/combined/data")
test_ds  = CombinedECGDataset.test("datasets/combined/data")

sample = train_ds[0]
# sample["signal"]           -> float32 ndarray (12, 5000)
# sample["source_dataset"]   -> "ptbxl" | "mimic_iv_ecg" | "georgia_ecg" | "chapman_shaoxing" | "code15"
# sample["patient_id"]       -> globally unique "<source>:<patient_id>"
# sample["error_labels"]     -> post-build QC tier & 10 binary flags`,
    },
    {
      key: "ptbxl",
      label: "PTB-XL",
      title: "datasets/ptbxl/dataset.py — Soft Segmentations & Error Filtering",
      code: `from datasets.ptbxl import PTBXLDataset

train_ds = PTBXLDataset.train("datasets/ptbxl/data")
ds = PTBXLDataset(
    root="datasets/ptbxl/data",
    sampling_rate=500,          # 100 or 500 Hz
    load_segmentation=True,     # 24-class Zenodo 7610236 masks (12, 24, 1000)
    load_error_labels=True,     # attaches 24 binary flags from datasets/ptbxl/quality/error_labels.csv
    max_error_severity=2,       # exclude '3_severe_error' (914 records)
)
sample = ds[0]`,
    },
    {
      key: "mimic_iv_ecg",
      label: "MIMIC-IV",
      title: "datasets/mimic_iv_ecg/dataset.py — Sentinel Cleaning & Subject Splits",
      code: `from datasets.mimic_iv_ecg import MIMICIVECGDataset

train_ds = MIMICIVECGDataset.from_subject_split("datasets/mimic_iv_ecg/data", split="train")
ds = MIMICIVECGDataset(
    root="datasets/mimic_iv_ecg/data",
    load_measurements=True,     # merge machine_measurements.csv
    load_note_links=True,       # deduplicated 1-to-1 note links
    clean_sentinels=True,       # convert 29999 measurement sentinels -> NaN
    load_error_labels=True,     # 800,035 audited studies (15 err_* flags)
    max_error_severity=2,
)`,
    },
    {
      key: "georgia_ecg",
      label: "Georgia",
      title: "datasets/georgia_ecg/dataset.py — CinC 2020 SNOMED-CT & Quality Filter",
      code: `from datasets.georgia_ecg import GeorgiaECGDataset

ds = GeorgiaECGDataset(
    "datasets/georgia_ecg/data",
    load_error_labels=True,     # 10,344 records (18 err_* flags + CinC 2020 scored mapping)
    max_error_severity=2,       # drops 49 severe errors incl. 10 missing/corrupt files
)
sample = ds[0]
# sample["snomed_codes"], sample["label_names"], sample["error_labels"]`,
    },
    {
      key: "chapman_shaoxing",
      label: "Chapman",
      title: "datasets/chapman_shaoxing/dataset.py — Recursive Nested RECORDS Loader",
      code: `from datasets.chapman_shaoxing import ChapmanShaoxingDataset

# Automatically expands all 452 nested WFDBRecords/*/*/RECORDS into 45,053 ECGs
ds = ChapmanShaoxingDataset(
    "datasets/chapman_shaoxing/data",
    load_error_labels=True,     # 10 err_* flags across 45,053 records
    max_error_severity=2,       # drops 318 missing/corrupt files + 1 non-standard fs
)`,
    },
    {
      key: "code15",
      label: "CODE-15%",
      title: "datasets/code15/dataset.py — Partial HDF5 Guard & Patient Splits",
      code: `from datasets.code15 import CODE15Dataset

ds = CODE15Dataset(
    "datasets/code15/data",
    only_available_parts=True,  # filter exams.csv to on-disk exams_part*.hdf5 (prevents KeyError)
    load_error_labels=True,     # 345,779 exams (12 err_* flags)
    max_error_severity=2,
)`,
    },
    {
      key: "heedb",
      label: "HEEDB v5.0",
      title: "datasets/heedb/dataset.py — MGH/EUH Sites, 12SL Overreads & ICD-9/10",
      code: `from datasets.heedb import HEEDBDataset

# Requires BDSP credentialed AWS S3 sync first:
# BDSP_S3_URI="s3://<bucket>/ECG" ./datasets/heedb/download.sh
train_ds = HEEDBDataset.from_patient_split("datasets/heedb/data", split="train", target_fs=500)
ds = HEEDBDataset(
    "datasets/heedb/data",
    sites=("I0001", "I0006"),   # MGH (.mat) and Emory (.dat)
    label_source="physician",   # "physician" | "v24" | "software" | "all"
    load_icd_codes=True,        # attaches patient-level ICD-9 / ICD-10 lists
    target_fs=500,              # harmonize mixed 250 Hz / 500 Hz signals
    load_error_labels=True,     # 14 err_* flags from datasets/heedb/quality/error_labels.csv.gz
    max_error_severity=2,
)`,
    },
    {
      key: "cli",
      label: "CLI",
      title: "Download, Audit & Build Combined Corpus",
      code: `# 1. Download all raw datasets & verify PyTorch loaders
./download_all.sh
.venv/bin/python verify_datasets.py

# 2. Regenerate per-record error-label catalogs (datasets/<dataset>/quality/)
.venv/bin/python datasets/ptbxl/quality/generate_error_labels.py
.venv/bin/python datasets/mimic_iv_ecg/quality/generate_error_labels.py
.venv/bin/python datasets/georgia_ecg/quality/generate_error_labels.py
.venv/bin/python datasets/chapman_shaoxing/quality/generate_error_labels.py
.venv/bin/python datasets/code15/quality/generate_error_labels.py
.venv/bin/python datasets/heedb/quality/generate_error_labels.py  # after BDSP sync

# 3. Build unified 547,452-ECG cleaned corpus & run post-build QA
.venv/bin/python datasets/combined/build_combined.py --workers 24
.venv/bin/python datasets/combined/quality/generate_error_labels.py`,
    },
  ];

  // ── State ───────────────────────────────────────────────────────────────
  const slides = Array.from(document.querySelectorAll(".slide-unit"));
  const totalSlides = slides.length;
  let currentSlide = 1;
  let deckMode = false;
  let selectedDatasetKey = "ptbxl";
  let selectedLabelsKey = "ptbxl";
  let selectedLabelsGroupIdx = 0;
  let qualityMode = "pct"; // "pct" | "count"
  let activeNbFilter = "all";
  let nbSearchQuery = "";
  let activeCodeKey = "combined";

  // ── DOM References ──────────────────────────────────────────────────────
  const primaryNav = document.getElementById("primaryNav");
  const dockDots = document.getElementById("dockDots");
  const slideCounter = document.getElementById("slideCounter");
  const btnDocMode = document.getElementById("btnDocMode");
  const btnDeckMode = document.getElementById("btnDeckMode");
  const btnFullscreen = document.getElementById("btnFullscreen");
  const btnMobileMenu = document.getElementById("btnMobileMenu");
  const toastEl = document.getElementById("toast");
  const tooltipEl = document.getElementById("chartTooltip");

  const fmtInt = (n) => Number(n).toLocaleString("en-US");
  const escHtml = (s) =>
    String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1900);
  }

  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.style.display = "block";
    const x = Math.min(evt.clientX + 12, window.innerWidth - 260);
    const y = Math.min(evt.clientY + 12, window.innerHeight - 100);
    tooltipEl.style.left = x + "px";
    tooltipEl.style.top = y + "px";
  }

  function hideTooltip() {
    tooltipEl.style.display = "none";
  }

  // ── SVG Helpers (Light Editorial Palette) ───────────────────────────────
  function buildSvgPath(arr, x0, y0, w, h, yMin, yMax) {
    const n = arr.length;
    const span = yMax - yMin || 1;
    let d = "";
    for (let i = 0; i < n; i++) {
      const x = x0 + (i / (n - 1)) * w;
      const y = y0 + h - ((arr[i] - yMin) / span) * h;
      d += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1);
    }
    return d;
  }

  function renderEcgGrid(svgEl, w, h, padL, padR, padT, padB, yMin, yMax, durationS) {
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const ns = "http://www.w3.org/2000/svg";
    const g = document.createElementNS(ns, "g");

    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", padL);
    rect.setAttribute("y", padT);
    rect.setAttribute("width", plotW);
    rect.setAttribute("height", plotH);
    rect.setAttribute("fill", "#ffffff");
    rect.setAttribute("stroke", "#d0d0d0");
    g.appendChild(rect);

    const steps = Math.round(durationS / 0.5);
    for (let i = 0; i <= steps; i++) {
      const x = padL + (i / steps) * plotW;
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", x);
      line.setAttribute("x2", x);
      line.setAttribute("y1", padT);
      line.setAttribute("y2", padT + plotH);
      line.setAttribute("stroke", i % 2 === 0 ? "#e2e2e2" : "#efefef");
      line.setAttribute("stroke-dasharray", i % 2 === 0 ? "none" : "3,3");
      g.appendChild(line);

      if (i % 2 === 0 || i === steps) {
        const txt = document.createElementNS(ns, "text");
        txt.setAttribute("x", x);
        txt.setAttribute("y", padT + plotH + 14);
        txt.setAttribute("text-anchor", "middle");
        txt.setAttribute("fill", "#767676");
        txt.setAttribute("font-size", "10");
        txt.setAttribute("font-family", "JetBrains Mono, monospace");
        txt.textContent = (i * 0.5).toFixed(1) + "s";
        g.appendChild(txt);
      }
    }

    if (yMin < 0 && yMax > 0) {
      const zeroY = padT + plotH - ((0 - yMin) / (yMax - yMin)) * plotH;
      const zLine = document.createElementNS(ns, "line");
      zLine.setAttribute("x1", padL);
      zLine.setAttribute("x2", padL + plotW);
      zLine.setAttribute("y1", zeroY);
      zLine.setAttribute("y2", zeroY);
      zLine.setAttribute("stroke", "#cccccc");
      zLine.setAttribute("stroke-dasharray", "4,4");
      g.appendChild(zLine);
    }

    [yMax, 0, yMin].forEach((val) => {
      if (val < yMin || val > yMax) return;
      const y = padT + plotH - ((val - yMin) / (yMax - yMin)) * plotH;
      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("x", padL - 6);
      txt.setAttribute("y", y + 3);
      txt.setAttribute("text-anchor", "end");
      txt.setAttribute("fill", "#767676");
      txt.setAttribute("font-size", "10");
      txt.setAttribute("font-family", "JetBrains Mono, monospace");
      txt.textContent = val.toFixed(1);
      g.appendChild(txt);
    });

    svgEl.appendChild(g);
    return { plotW, plotH };
  }

  // ── Slide 1: Hero Waveform ──────────────────────────────────────────────
  function renderHeroWaveform() {
    const svg = document.getElementById("heroWaveformSvg");
    const ptb = DATA.datasets.find((d) => d.key === "ptbxl");
    if (!svg || !ptb) return;
    svg.innerHTML = "";

    const w = 820, h = 190, padL = 38, padR = 12, padT = 10, padB = 22;
    const minV = Math.min(...ptb.waveform);
    const maxV = Math.max(...ptb.waveform);
    const pad = (maxV - minV) * 0.15;
    const yMin = minV - pad, yMax = maxV + pad;

    const { plotW, plotH } = renderEcgGrid(svg, w, h, padL, padR, padT, padB, yMin, yMax, 3.0);
    const d = buildSvgPath(ptb.waveform, padL, padT, plotW, plotH, yMin, yMax);

    const ns = "http://www.w3.org/2000/svg";
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#b83b2a");
    path.setAttribute("stroke-width", "1.9");
    path.setAttribute("stroke-linejoin", "round");
    path.setAttribute("class", "hero-trace-line");
    svg.appendChild(path);

    if (ptb.sample) {
      document.getElementById("heroTraceMeta").textContent =
        `PTB-XL · ecg_id=${ptb.sample.recordId} · ${ptb.sample.origFs} Hz`;
    }
  }

  // ── Slide 2: Benchmark Explorer ─────────────────────────────────────────
  function renderBenchmarkExplorer() {
    const selector = document.getElementById("datasetSelector");
    const sourceDatasets = DATA.datasets.filter((d) => d.key !== "combined");
    selector.innerHTML = sourceDatasets
      .map(
        (d) =>
          `<button class="view-seg-btn ${d.key === selectedDatasetKey ? "is-active" : ""}" data-ds="${d.key}" type="button">${escHtml(d.shortName)}</button>`
      )
      .join("");

    selector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedDatasetKey = btn.dataset.ds;
        renderBenchmarkExplorer();
      });
    });

    const d = sourceDatasets.find((x) => x.key === selectedDatasetKey) || sourceDatasets[0];
    const cleanPct = d.tiers ? ((100 * d.tiers.clean) / d.records).toFixed(1) + "% <code>0_clean</code>" : "Credentialed BDSP Access";

    const top5Codes = (d.labelsData && d.labelsData.groups[0] ? d.labelsData.groups[0].items.slice(0, 5) : [])
      .map((it) => `<code>${escHtml(it.code === "#" ? it.name : it.code.startsWith("#") ? it.name.split(" ")[0] : it.code)}</code>`)
      .join(", ");

    document.getElementById("datasetDetailsCard").innerHTML = `
      <div class="skills-table">
        <div class="skills-row"><span class="skills-label">Dataset</span><span class="skills-value"><strong>${escHtml(d.name)}</strong> (${cleanPct})</span></div>
        <div class="skills-row"><span class="skills-label">Origin &amp; Mains</span><span class="skills-value">${escHtml(d.region)} · ${escHtml(d.mainsHz)} Hz</span></div>
        <div class="skills-row"><span class="skills-label">Records / Patients</span><span class="skills-value"><code>${fmtInt(d.records)}</code> / <code>${fmtInt(d.patients)}</code></span></div>
        <div class="skills-row"><span class="skills-label">Signal Spec</span><span class="skills-value"><code>${escHtml(d.fs)}</code> · ${escHtml(d.duration)} · 12 leads</span></div>
        <div class="skills-row"><span class="skills-label">Quality Catalog</span><span class="skills-value">${d.flags} flags · ${d.notebooksCount} notebooks (<code>${escHtml(d.notebookRange)}</code>)</span></div>
        <div class="skills-row"><span class="skills-label">Taxonomy</span><span class="skills-value">${escHtml(d.taxonomy)}</span></div>
        <div class="skills-row"><span class="skills-label">Top Labels</span><span class="skills-value">${top5Codes || "—"} <button class="label-inline-btn" id="btnJumpLabels" type="button">Inspect all labels →</button></span></div>
        <div class="skills-row"><span class="skills-label">PyTorch Class</span><span class="skills-value"><code>${escHtml(d.loaderClass)}</code></span></div>
        <div class="skills-row"><span class="skills-label">Error File</span><span class="skills-value"><code>${escHtml(d.qualityFile)}</code></span></div>
      </div>
    `;

    const jumpBtn = document.getElementById("btnJumpLabels");
    if (jumpBtn) {
      jumpBtn.addEventListener("click", () => {
        selectedLabelsKey = d.key;
        selectedLabelsGroupIdx = 0;
        renderLabelsSection();
        goToSlide(3);
      });
    }

    const svg = document.getElementById("dsWaveformSvg");
    const credBox = document.getElementById("dsCredentialedBox");
    if (!d.waveform || d.credentialed) {
      svg.innerHTML = "";
      svg.style.display = "none";
      credBox.style.display = "block";
      credBox.innerHTML = `
        <strong style="color:var(--ink);">Credentialed Access Resource (Not Locally Synced)</strong>
        <p style="margin:0.35rem 0 0.5rem;">
          <strong>HEEDB v5.0</strong> requires CITI training and a signed BDSP Data Use Agreement (DUA) before AWS S3 waveforms can be downloaded. No synthetic waveform is displayed.
        </p>
        <div style="font-family:var(--font-mono);font-size:0.76rem;color:var(--ink);">
          BDSP_S3_URI="s3://&lt;assigned-bucket&gt;/ECG" ./datasets/heedb/download.sh
        </div>
        <div style="margin-top:0.55rem;">
          <a href="${escHtml(d.portalUrl || "https://bdsp.io/content/heedb/5.0/")}" target="_blank" rel="noopener noreferrer">Open BDSP HEEDB v5.0 Portal ↗</a>
          ${d.doi ? ` · DOI: <code>${escHtml(d.doi)}</code>` : ""}
        </div>
      `;
      document.getElementById("dsWaveTitle").textContent = `${d.name} — Credentialed BDSP AWS S3 Dataset`;
      document.getElementById("dsWaveBadge").textContent = `${d.fs} · Dual Site`;
      document.getElementById("dsHighlightNote").textContent = `Audit Highlight: ${d.highlight}`;
      return;
    }

    credBox.style.display = "none";
    svg.style.display = "block";
    svg.innerHTML = "";
    const w = 640, h = 230, padL = 40, padR = 12, padT = 12, padB = 24;
    const minV = Math.min(...d.waveform);
    const maxV = Math.max(...d.waveform);
    const pad = (maxV - minV) * 0.14;
    const yMin = minV - pad, yMax = maxV + pad;
    const { plotW, plotH } = renderEcgGrid(svg, w, h, padL, padR, padT, padB, yMin, yMax, 3.0);

    const ns = "http://www.w3.org/2000/svg";
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", buildSvgPath(d.waveform, padL, padT, plotW, plotH, yMin, yMax));
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "#b83b2a");
    path.setAttribute("stroke-width", "1.9");
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);

    const recMeta = d.sample ? `Record ${d.sample.recordId}${d.sample.labels ? " · " + d.sample.labels : ""}` : d.name;
    document.getElementById("dsWaveTitle").textContent = `Lead II Cleaned Sample (0–3 s) — ${recMeta}`;
    document.getElementById("dsWaveBadge").textContent = `orig ${d.fs} → 500 Hz`;
    document.getElementById("dsHighlightNote").textContent = `Audit Highlight: ${d.highlight}`;
  }

  // ── Slide 3: Diagnostic Labels & Taxonomies ─────────────────────────────
  function renderLabelsSection() {
    const sourceDatasets = DATA.datasets.filter((d) => d.key !== "combined" && d.labelsData);
    const dsSelector = document.getElementById("labelsDatasetSelector");
    dsSelector.innerHTML = sourceDatasets
      .map(
        (d) =>
          `<button class="view-seg-btn ${d.key === selectedLabelsKey ? "is-active" : ""}" data-lds="${d.key}" type="button">${escHtml(d.shortName)}</button>`
      )
      .join("");

    dsSelector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedLabelsKey = btn.dataset.lds;
        selectedLabelsGroupIdx = 0;
        renderLabelsSection();
      });
    });

    const d = sourceDatasets.find((x) => x.key === selectedLabelsKey) || sourceDatasets[0];
    const ld = d.labelsData;
    const groups = ld.groups || [];
    if (selectedLabelsGroupIdx >= groups.length) selectedLabelsGroupIdx = 0;

    document.getElementById("labelsSummary").innerHTML =
      `<strong>${escHtml(d.name)}:</strong> ${escHtml(ld.totalSummary)}`;

    const grpSelector = document.getElementById("labelsGroupSelector");
    if (groups.length > 1) {
      grpSelector.style.display = "inline-flex";
      grpSelector.innerHTML = groups
        .map(
          (g, idx) =>
            `<button class="view-seg-btn ${idx === selectedLabelsGroupIdx ? "is-active" : ""}" data-lgrp="${idx}" type="button">${escHtml(g.name)}</button>`
        )
        .join("");
      grpSelector.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedLabelsGroupIdx = Number(btn.dataset.lgrp);
          renderLabelsSection();
        });
      });
    } else {
      grpSelector.style.display = "none";
      grpSelector.innerHTML = "";
    }

    const activeGroup = groups[selectedLabelsGroupIdx] || { name: "", items: [] };
    const maxCount = Math.max(1, ...activeGroup.items.map((it) => it.count || 0));

    document.getElementById("labelsContent").innerHTML = `
      <div class="label-table-wrap">
        <table class="label-table">
          <thead>
            <tr>
              <th>Code / Rank</th>
              <th>Clinical Condition / Statement</th>
              <th class="label-bar-cell">Relative Share</th>
              <th class="num">Records</th>
              <th class="num">% of Cohort</th>
            </tr>
          </thead>
          <tbody>
            ${activeGroup.items
              .map((it) => {
                const hasCnt = it.count !== null && it.count !== undefined;
                const wPct = hasCnt ? ((100 * it.count) / maxCount).toFixed(1) : "0";
                const snomedHtml = it.snomed ? `<span class="label-snomed">[${escHtml(it.snomed)}]</span>` : "";
                const barCell = hasCnt
                  ? `<div class="bar-track"><div class="bar-fill" style="width:${Math.max(1.5, Number(wPct))}%;background:var(--accent);"></div></div>`
                  : `<span style="color:var(--muted);font-size:0.76rem;">Credentialed schema</span>`;
                return `<tr>
                  <td><span class="label-code">${escHtml(it.code)}</span></td>
                  <td>${escHtml(it.name)}${snomedHtml}</td>
                  <td class="label-bar-cell">${barCell}</td>
                  <td class="num">${hasCnt ? fmtInt(it.count) : "—"}</td>
                  <td class="num">${it.pct !== null && it.pct !== undefined ? Number(it.pct).toFixed(1) + "%" : "—"}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      <p class="footnote" style="margin-bottom:0;">${escHtml(ld.multiLabelNote)}</p>
    `;
  }

  // ── Slide 4: Cross-Dataset Quality Chart & Table ────────────────────────
  function renderQualitySection() {
    const svg = document.getElementById("qualityChartSvg");
    svg.innerHTML = "";
    const ns = "http://www.w3.org/2000/svg";

    const w = 880, h = 245, padL = 138, padR = 82, padT = 12, padB = 18;
    const plotW = w - padL - padR;
    const rowH = 24;
    const rowGap = 12;

    const auditedDatasets = DATA.datasets.filter((d) => d.tiers != null);
    const maxRecs = Math.max(...auditedDatasets.map((d) => d.records));
    const tierDefs = [
      { key: "clean", name: "0_clean", color: "#2f6f5e" },
      { key: "minor", name: "1_minor_warning", color: "#c98a2e" },
      { key: "moderate", name: "2_moderate_anomaly", color: "#c45a4b" },
      { key: "severe", name: "3_severe_error", color: "#9e2a2b" },
    ];

    auditedDatasets.forEach((d, idx) => {
      const y = padT + idx * (rowH + rowGap);

      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", padL - 10);
      lbl.setAttribute("y", y + rowH / 2 + 4);
      lbl.setAttribute("text-anchor", "end");
      lbl.setAttribute("fill", d.key === "combined" ? "#b83b2a" : "#222222");
      lbl.setAttribute("font-size", "12.5");
      lbl.setAttribute("font-weight", "700");
      lbl.textContent = d.shortName;
      svg.appendChild(lbl);

      let curX = padL;
      const denom = qualityMode === "pct" ? d.records : maxRecs;

      tierDefs.forEach((t) => {
        const val = d.tiers[t.key];
        const segW = Math.max(val > 0 ? 2 : 0, (val / denom) * plotW);
        if (segW <= 0) return;

        const rect = document.createElementNS(ns, "rect");
        rect.setAttribute("x", curX);
        rect.setAttribute("y", y);
        rect.setAttribute("width", segW);
        rect.setAttribute("height", rowH);
        rect.setAttribute("fill", t.color);
        rect.setAttribute("rx", 2);
        rect.style.cursor = "pointer";

        const pct = ((100 * val) / d.records).toFixed(1);
        rect.addEventListener("mousemove", (e) => {
          showTooltip(
            e,
            `<strong>${escHtml(d.name)}</strong><br/><code>${t.name}</code>: <strong>${fmtInt(val)}</strong> (${pct}%)`
          );
        });
        rect.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(rect);

        if (segW > 42) {
          const txt = document.createElementNS(ns, "text");
          txt.setAttribute("x", curX + segW / 2);
          txt.setAttribute("y", y + rowH / 2 + 4);
          txt.setAttribute("text-anchor", "middle");
          txt.setAttribute("fill", "#ffffff");
          txt.setAttribute("font-size", "10.5");
          txt.setAttribute("font-weight", "600");
          txt.setAttribute("font-family", "JetBrains Mono, monospace");
          txt.style.pointerEvents = "none";
          txt.textContent = qualityMode === "pct" ? `${pct}%` : fmtInt(val);
          svg.appendChild(txt);
        }

        curX += segW;
      });

      const endTxt = document.createElementNS(ns, "text");
      endTxt.setAttribute("x", curX + 8);
      endTxt.setAttribute("y", y + rowH / 2 + 4);
      endTxt.setAttribute("fill", "#767676");
      endTxt.setAttribute("font-size", "11");
      endTxt.setAttribute("font-family", "JetBrains Mono, monospace");
      endTxt.textContent = fmtInt(d.records);
      svg.appendChild(endTxt);
    });

    const table = document.getElementById("auditTable");
    table.innerHTML = `
      <thead>
        <tr>
          <th>Dataset</th>
          <th>Audited</th>
          <th>Flags</th>
          <th>0_clean</th>
          <th>1_minor_warning</th>
          <th>2_moderate_anomaly</th>
          <th>3_severe_error</th>
          <th>Notebooks</th>
        </tr>
      </thead>
      <tbody>
        ${DATA.datasets
          .map((d) => {
            if (!d.tiers) {
              return `<tr>
                <td>${escHtml(d.name)}</td>
                <td><code>${fmtInt(d.records)}</code> refs</td>
                <td>${d.flags}</td>
                <td colspan="4" style="text-align:center;color:var(--muted);font-style:italic;">Credentialed access (BDSP DUA required — run QA after AWS S3 sync)</td>
                <td>${d.notebooksCount} (${escHtml(d.notebookRange)})</td>
              </tr>`;
            }
            const p = (v) => ((100 * v) / d.records).toFixed(1) + "%";
            return `<tr class="${d.key === "combined" ? "is-combined" : ""}">
              <td>${escHtml(d.name)}</td>
              <td><code>${fmtInt(d.records)}</code></td>
              <td>${d.flags}</td>
              <td style="color:var(--tier-clean)">${fmtInt(d.tiers.clean)} (${p(d.tiers.clean)})</td>
              <td style="color:var(--tier-minor)">${fmtInt(d.tiers.minor)} (${p(d.tiers.minor)})${d.key === "combined" ? "**" : ""}</td>
              <td style="color:var(--tier-mod)">${fmtInt(d.tiers.moderate)} (${p(d.tiers.moderate)})</td>
              <td style="color:var(--tier-sev)">${fmtInt(d.tiers.severe)} (${p(d.tiers.severe)})${d.key === "code15" ? "*" : ""}</td>
              <td>${d.notebooksCount} (${escHtml(d.notebookRange)})</td>
            </tr>`;
          })
          .join("")}
      </tbody>
    `;
  }

  // ── Slide 5: Before vs After Preprocessing SVG ──────────────────────────
  function renderBeforeAfter() {
    const svg = document.getElementById("beforeAfterSvg");
    const ba = DATA.beforeAfter;
    if (!svg || !ba) return;
    svg.innerHTML = "";

    const showRaw = document.getElementById("chkRaw").checked;
    const showClean = document.getElementById("chkClean").checked;
    const showDiff = document.getElementById("chkDiff").checked;

    document.getElementById("baTitle").textContent =
      `Real ${ba.source} (exam_id=${ba.examId} · ${ba.origFs} Hz Raw → ${ba.targetFs} Hz Cleaned)`;

    const w = 640, h = 230, padL = 40, padR = 12, padT = 10, padB = 24;
    const allPts = [...ba.raw, ...ba.cleaned];
    const minV = Math.min(...allPts);
    const maxV = Math.max(...allPts);
    const pad = (maxV - minV) * 0.14;
    const yMin = minV - pad, yMax = maxV + pad;

    const { plotW, plotH } = renderEcgGrid(svg, w, h, padL, padR, padT, padB, yMin, yMax, ba.durationS);
    const ns = "http://www.w3.org/2000/svg";

    const addTrace = (arr, color, width, dash) => {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", buildSvgPath(arr, padL, padT, plotW, plotH, yMin, yMax));
      p.setAttribute("fill", "none");
      p.setAttribute("stroke", color);
      p.setAttribute("stroke-width", width);
      if (dash) p.setAttribute("stroke-dasharray", dash);
      svg.appendChild(p);
    };

    if (showRaw) addTrace(ba.raw, "#999999", "1.6", "none");
    if (showClean) addTrace(ba.cleaned, "#b83b2a", "2.0", "none");
    if (showDiff) addTrace(ba.diff, "#2f6f5e", "1.3", "4,2");
  }

  // ── Slide 6: Combined Corpus Bars ───────────────────────────────────────
  function renderCombinedSlide() {
    const container = document.getElementById("combinedSourceBars");
    const stats = DATA.combined.perDatasetStats;
    const total = DATA.combined.totalRecords;
    const colors = {
      mimic_iv_ecg: "#b83b2a",
      code15: "#2f6f5e",
      chapman_shaoxing: "#555555",
      ptbxl: "#c98a2e",
      georgia_ecg: "#767676",
    };
    const labels = {
      mimic_iv_ecg: "MIMIC-IV-ECG",
      code15: "CODE-15%",
      chapman_shaoxing: "Chapman-Shaoxing",
      ptbxl: "PTB-XL",
      georgia_ecg: "Georgia ECG",
    };

    const sortedKeys = Object.keys(stats).sort((a, b) => stats[b].kept - stats[a].kept);
    container.innerHTML = sortedKeys
      .map((k) => {
        const kept = stats[k].kept;
        const pct = ((100 * kept) / total).toFixed(1);
        return `<div class="source-bar-row">
          <div><strong>${labels[k]}</strong> <span style="color:var(--muted);font-size:0.78rem;">(${pct}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, Number(pct))}%;background:${colors[k]};"></div></div>
          <div style="text-align:right;font-family:var(--font-mono);font-size:0.84rem;">${fmtInt(kept)}</div>
        </div>`;
      })
      .join("");

    const sp = DATA.combined.splits;
    const pTr = ((100 * sp.train) / total).toFixed(1);
    const pVa = ((100 * sp.val) / total).toFixed(1);
    const pTe = ((100 * sp.test) / total).toFixed(1);
    document.getElementById("splitBar").innerHTML = `
      <div style="width:${pTr}%;background:#222222;" title="Train ${pTr}%"></div>
      <div style="width:${pVa}%;background:#2f6f5e;" title="Val ${pVa}%"></div>
      <div style="width:${pTe}%;background:#b83b2a;" title="Test ${pTe}%"></div>
    `;
  }

  // ── Slide 7: Notebooks Gallery ──────────────────────────────────────────
  function renderNotebooks() {
    const filterWrap = document.getElementById("nbFilters");
    const counts = { all: DATA.notebooks.length };
    DATA.notebooks.forEach((n) => {
      counts[n.dataset] = (counts[n.dataset] || 0) + 1;
    });

    const filterDefs = [
      ["all", "All"],
      ["ptbxl", "PTB-XL"],
      ["mimic_iv_ecg", "MIMIC-IV"],
      ["georgia_ecg", "Georgia"],
      ["chapman_shaoxing", "Chapman"],
      ["code15", "CODE-15%"],
      ["heedb", "HEEDB v5.0"],
      ["combined", "Combined"],
    ];

    filterWrap.innerHTML = filterDefs
      .map(
        ([k, name]) =>
          `<button class="view-seg-btn ${activeNbFilter === k ? "is-active" : ""}" data-nbf="${k}" type="button">${name} (${counts[k] || 0})</button>`
      )
      .join("");

    filterWrap.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeNbFilter = btn.dataset.nbf;
        renderNotebooks();
      });
    });

    const q = nbSearchQuery.trim().toLowerCase();
    const visible = DATA.notebooks.filter((nb) => {
      if (activeNbFilter !== "all" && nb.dataset !== activeNbFilter) return false;
      if (!q) return true;
      return (
        nb.filename.toLowerCase().includes(q) ||
        nb.focus.toLowerCase().includes(q) ||
        nb.dataset.toLowerCase().includes(q)
      );
    });

    const dsLabel = {
      ptbxl: "PTB-XL",
      mimic_iv_ecg: "MIMIC-IV",
      georgia_ecg: "Georgia",
      chapman_shaoxing: "Chapman",
      code15: "CODE-15%",
      heedb: "HEEDB v5.0",
      combined: "Combined",
    };

    const grid = document.getElementById("nbGrid");
    if (visible.length === 0) {
      grid.innerHTML = `<p style="color:var(--muted);">No notebooks match "<code>${escHtml(q)}</code>".</p>`;
      return;
    }

    grid.innerHTML = visible
      .map(
        (nb) => `
      <div class="pub-row">
        <span class="pub-ds-tag">${dsLabel[nb.dataset] || nb.dataset}</span>
        <div>
          <a class="pub-title-link" href="${escHtml(nb.url)}" target="_blank" rel="noopener noreferrer">${escHtml(nb.filename)}</a>
          <div class="pub-focus-line">${escHtml(nb.focus)}</div>
        </div>
        <a class="pub-venue-right" href="${escHtml(nb.url)}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      </div>`
      )
      .join("");
  }

  // ── Slide 8: API Snippets ───────────────────────────────────────────────
  function renderCodeTabs() {
    const tabs = document.getElementById("codeTabs");
    tabs.innerHTML = CODE_SNIPPETS.map(
      (s) =>
        `<button class="view-seg-btn ${s.key === activeCodeKey ? "is-active" : ""}" data-code="${s.key}" type="button">${escHtml(s.label)}</button>`
    ).join("");

    tabs.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCodeKey = btn.dataset.code;
        renderCodeTabs();
      });
    });

    const cur = CODE_SNIPPETS.find((s) => s.key === activeCodeKey) || CODE_SNIPPETS[0];
    document.getElementById("codeFilename").textContent = cur.title;
    document.getElementById("codeContent").textContent = cur.code;
  }

  // ── Navigation & Modes ──────────────────────────────────────────────────
  function initNavigation() {
    primaryNav.innerHTML = slides
      .map((s) => {
        const idx = Number(s.dataset.slide);
        return `<a class="nav-link" href="#slide-${idx}" data-slide="${idx}">${escHtml(s.dataset.label)}</a>`;
      })
      .join("");

    dockDots.innerHTML = slides
      .map((s) => {
        const idx = Number(s.dataset.slide);
        return `<button class="dock-dot" data-slide="${idx}" type="button" aria-label="Go to slide ${idx}"></button>`;
      })
      .join("");

    primaryNav.querySelectorAll("a").forEach((a) =>
      a.addEventListener("click", (e) => {
        e.preventDefault();
        primaryNav.classList.remove("is-open");
        btnMobileMenu.setAttribute("aria-expanded", "false");
        goToSlide(Number(a.dataset.slide));
      })
    );
    dockDots.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => goToSlide(Number(b.dataset.slide)))
    );
    document.querySelectorAll("[data-jump]").forEach((el) =>
      el.addEventListener("click", (e) => {
        e.preventDefault();
        goToSlide(Number(el.dataset.jump));
      })
    );

    if ("IntersectionObserver" in window) {
      const obs = new IntersectionObserver(
        (entries) => {
          if (deckMode) return;
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              setActiveSlideUI(Number(entry.target.dataset.slide));
            }
          });
        },
        { threshold: 0.45 }
      );
      slides.forEach((s) => obs.observe(s));
    }
  }

  function setActiveSlideUI(idx) {
    currentSlide = Math.max(1, Math.min(totalSlides, idx));
    slides.forEach((s) => s.classList.toggle("is-current", Number(s.dataset.slide) === currentSlide));
    primaryNav.querySelectorAll("a").forEach((a) =>
      a.classList.toggle("target-current", Number(a.dataset.slide) === currentSlide)
    );
    dockDots.querySelectorAll("button").forEach((b) =>
      b.classList.toggle("active", Number(b.dataset.slide) === currentSlide)
    );
    slideCounter.textContent = `${String(currentSlide).padStart(2, "0")} / ${String(totalSlides).padStart(2, "0")}`;
  }

  function goToSlide(idx) {
    const target = Math.max(1, Math.min(totalSlides, idx));
    setActiveSlideUI(target);
    if (!deckMode) {
      slides[target - 1].scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      slides[target - 1].scrollTop = 0;
    }
  }

  function toggleDeckMode(forceState) {
    deckMode = typeof forceState === "boolean" ? forceState : !deckMode;
    document.documentElement.classList.toggle("deck-mode", deckMode);
    btnDeckMode.classList.toggle("is-active", deckMode);
    btnDocMode.classList.toggle("is-active", !deckMode);
    setActiveSlideUI(currentSlide);
    showToast(deckMode ? "Slides mode enabled (← → to navigate)" : "Document scroll mode");
  }

  // ── Event Bindings ──────────────────────────────────────────────────────
  btnMobileMenu.addEventListener("click", () => {
    const open = primaryNav.classList.toggle("is-open");
    btnMobileMenu.setAttribute("aria-expanded", String(open));
  });

  btnDocMode.addEventListener("click", () => toggleDeckMode(false));
  btnDeckMode.addEventListener("click", () => toggleDeckMode(true));

  document.getElementById("btnPrev").addEventListener("click", () => goToSlide(currentSlide - 1));
  document.getElementById("btnNext").addEventListener("click", () => goToSlide(currentSlide + 1));
  document.getElementById("btnStartPres").addEventListener("click", () => {
    toggleDeckMode(true);
    goToSlide(1);
  });
  document.getElementById("btnBackTop").addEventListener("click", (e) => {
    e.preventDefault();
    goToSlide(1);
  });
  document.getElementById("brandLink").addEventListener("click", (e) => {
    e.preventDefault();
    goToSlide(1);
  });

  btnFullscreen.addEventListener("click", () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.();
    }
  });

  document.getElementById("btnModePct").addEventListener("click", (e) => {
    qualityMode = "pct";
    e.target.classList.add("is-active");
    document.getElementById("btnModeCount").classList.remove("is-active");
    renderQualitySection();
  });
  document.getElementById("btnModeCount").addEventListener("click", (e) => {
    qualityMode = "count";
    e.target.classList.add("is-active");
    document.getElementById("btnModePct").classList.remove("is-active");
    renderQualitySection();
  });

  ["chkRaw", "chkClean", "chkDiff"].forEach((id) =>
    document.getElementById(id).addEventListener("change", renderBeforeAfter)
  );
  document.getElementById("nbSearch").addEventListener("input", (e) => {
    nbSearchQuery = e.target.value;
    renderNotebooks();
  });

  document.getElementById("btnCopyCode").addEventListener("click", () => {
    const cur = CODE_SNIPPETS.find((s) => s.key === activeCodeKey) || CODE_SNIPPETS[0];
    navigator.clipboard?.writeText(cur.code).then(() => showToast("Code snippet copied"));
  });
  document.getElementById("btnCopyBib").addEventListener("click", () => {
    const bib = document.getElementById("bibBlock").textContent;
    navigator.clipboard?.writeText(bib).then(() => showToast("BibTeX copied"));
  });

  document.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    const k = e.key;
    if (k === "ArrowRight" || k === "PageDown" || (k === " " && deckMode)) {
      e.preventDefault();
      goToSlide(currentSlide + 1);
    } else if (k === "ArrowLeft" || k === "PageUp") {
      e.preventDefault();
      goToSlide(currentSlide - 1);
    } else if (k.toLowerCase() === "p") {
      toggleDeckMode();
    } else if (k.toLowerCase() === "f") {
      btnFullscreen.click();
    } else if (k >= "1" && k <= "9") {
      goToSlide(Number(k));
    } else if (k === "0") {
      goToSlide(10);
    }
  });

  // ── Bootstrap ───────────────────────────────────────────────────────────
  initNavigation();
  renderHeroWaveform();
  renderBenchmarkExplorer();
  renderLabelsSection();
  renderQualitySection();
  renderBeforeAfter();
  renderCombinedSlide();
  renderNotebooks();
  renderCodeTabs();
  setActiveSlideUI(1);
})();
