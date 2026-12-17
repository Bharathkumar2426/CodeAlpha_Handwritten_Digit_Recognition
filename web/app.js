(() => {
  "use strict";

  const state = {
    inputTab: "draw",
    strokeWidth: 20,
    isDrawing: false,
    strokes: [],
    currentStroke: null,
    autoPredictTimer: null,
    uploadedFile: null,
    polarity: "auto",
    history: [],
    benchmarksLoaded: false,
  };

  // DOM References
  const navTabs = document.querySelectorAll(".nav-tab");
  const viewPanels = document.querySelectorAll(".view-panel");
  const modelStatusDot = document.getElementById("modelStatusDot");
  const modelStatusText = document.getElementById("modelStatusText");

  const inputTabBtns = document.querySelectorAll("[data-input-tab]");
  const paneDraw = document.getElementById("pane-draw");
  const paneUpload = document.getElementById("pane-upload");
  const inputHint = document.getElementById("inputHint");

  const canvas = document.getElementById("drawCanvas");
  const ctx = canvas.getContext("2d");
  const canvasGridOverlay = document.getElementById("canvasGridOverlay");
  const toggleGridBtn = document.getElementById("toggleGridBtn");
  const strokeBtns = document.querySelectorAll("[data-stroke]");
  const undoBtn = document.getElementById("undoBtn");
  const clearBtn = document.getElementById("clearBtn");
  const autoPredictToggle = document.getElementById("autoPredictToggle");
  const classifyCanvasBtn = document.getElementById("classifyCanvasBtn");
  const sampleDigitsContainer = document.getElementById("sampleDigits");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const browseFileBtn = document.getElementById("browseFileBtn");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const dropzonePreview = document.getElementById("dropzonePreview");
  const uploadedThumb = document.getElementById("uploadedThumb");
  const uploadFilename = document.getElementById("uploadFilename");
  const removeFileBtn = document.getElementById("removeFileBtn");
  const polarityBtns = document.querySelectorAll("[data-polarity]");
  const classifyUploadBtn = document.getElementById("classifyUploadBtn");

  const predictedDigitEl = document.getElementById("predictedDigit");
  const confidenceBadgeEl = document.getElementById("confidenceBadge");
  const predictionNoteEl = document.getElementById("predictionNote");
  const latencyBadgeEl = document.getElementById("latencyBadge");
  const tensorPreviewImg = document.getElementById("tensorPreviewImg");
  const tensorPlaceholder = document.getElementById("tensorPlaceholder");
  const errorBanner = document.getElementById("errorBanner");
  const probsList = document.getElementById("probsList");

  const historyBody = document.getElementById("historyBody");
  const exportCsvBtn = document.getElementById("exportCsvBtn");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  // Initialize probability bars for digits 0-9
  function initProbabilityBars() {
    probsList.innerHTML = "";
    for (let digit = 0; digit <= 9; digit += 1) {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.dataset.digit = String(digit);
      row.innerHTML = `
        <span class="prob-label">${digit}</span>
        <div class="prob-track"><div class="prob-fill"></div></div>
        <span class="prob-value">0.0%</span>
      `;
      probsList.appendChild(row);
    }
  }

  // Initialize sample digit buttons 0-9
  function initSampleButtons() {
    for (let digit = 0; digit <= 9; digit += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-pill";
      btn.textContent = String(digit);
      btn.title = `Draw sample ${digit}`;
      btn.addEventListener("click", () => renderSampleDigit(digit));
      sampleDigitsContainer.appendChild(btn);
    }
  }

  // View switching
  function switchView(viewName) {
    navTabs.forEach((tab) => {
      tab.classList.toggle("is-active", tab.dataset.view === viewName);
    });
    viewPanels.forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === `view-${viewName}`);
    });
    if (viewName === "benchmarks" && !state.benchmarksLoaded) {
      loadBenchmarks();
    }
  }

  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });

  document.querySelectorAll("[data-view-link]").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      switchView(link.dataset.viewLink);
    });
  });

  // Input mode switching
  inputTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.inputTab;
      state.inputTab = tab;
      inputTabBtns.forEach((b) => {
        const active = b.dataset.inputTab === tab;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      paneDraw.classList.toggle("is-active", tab === "draw");
      paneUpload.classList.toggle("is-active", tab === "upload");
      inputHint.textContent = tab === "draw" ? "Pointer / Touch" : "PNG, JPG, WEBP";
      hideError();
    });
  });

  // Canvas Setup & Drawing
  function resetCanvasBackground() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  function redrawCanvas() {
    resetCanvasBackground();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#111110";

    for (const stroke of state.strokes) {
      if (!stroke.points.length) continue;
      ctx.lineWidth = stroke.width;
      ctx.beginPath();
      if (stroke.points.length === 1) {
        const p = stroke.points[0];
        ctx.arc(p.x, p.y, stroke.width / 2, 0, Math.PI * 2);
        ctx.fillStyle = "#111110";
        ctx.fill();
      } else {
        ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
        for (let i = 1; i < stroke.points.length - 1; i += 1) {
          const midX = (stroke.points[i].x + stroke.points[i + 1].x) / 2;
          const midY = (stroke.points[i].y + stroke.points[i + 1].y) / 2;
          ctx.quadraticCurveTo(stroke.points[i].x, stroke.points[i].y, midX, midY);
        }
        const last = stroke.points[stroke.points.length - 1];
        ctx.lineTo(last.x, last.y);
        ctx.stroke();
      }
    }
    undoBtn.disabled = state.strokes.length === 0;
  }

  function getCanvasCoords(event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  function startDrawing(event) {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    if (state.autoPredictTimer) {
      clearTimeout(state.autoPredictTimer);
      state.autoPredictTimer = null;
    }
    state.isDrawing = true;
    const pt = getCanvasCoords(event);
    state.currentStroke = { width: state.strokeWidth, points: [pt] };
    state.strokes.push(state.currentStroke);
    redrawCanvas();
  }

  function continueDrawing(event) {
    if (!state.isDrawing || !state.currentStroke) return;
    const pt = getCanvasCoords(event);
    state.currentStroke.points.push(pt);
    redrawCanvas();
  }

  function endDrawing() {
    if (!state.isDrawing) return;
    state.isDrawing = false;
    state.currentStroke = null;
    if (autoPredictToggle.checked && state.strokes.length > 0) {
      state.autoPredictTimer = setTimeout(() => {
        classifyCanvas("Draw Pad");
      }, 280);
    }
  }

  canvas.addEventListener("pointerdown", startDrawing);
  canvas.addEventListener("pointermove", continueDrawing);
  canvas.addEventListener("pointerup", endDrawing);
  canvas.addEventListener("pointercancel", endDrawing);

  strokeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.strokeWidth = Number(btn.dataset.stroke);
      strokeBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  toggleGridBtn.addEventListener("click", () => {
    const visible = canvasGridOverlay.classList.toggle("is-visible");
    toggleGridBtn.setAttribute("aria-pressed", String(visible));
  });

  undoBtn.addEventListener("click", () => {
    if (state.strokes.length === 0) return;
    state.strokes.pop();
    redrawCanvas();
    if (state.strokes.length === 0) {
      resetPredictionDisplay();
    } else if (autoPredictToggle.checked) {
      classifyCanvas("Draw Pad");
    }
  });

  clearBtn.addEventListener("click", () => {
    if (state.autoPredictTimer) {
      clearTimeout(state.autoPredictTimer);
      state.autoPredictTimer = null;
    }
    state.strokes = [];
    redrawCanvas();
    resetPredictionDisplay();
  });

  classifyCanvasBtn.addEventListener("click", () => classifyCanvas("Draw Pad"));

  // Sample presets drawn using stroke paths so users can edit or undo them
  function renderSampleDigit(digit) {
    const templates = {
      0: [[{x:160,y:65},{x:115,y:85},{x:100,y:160},{x:115,y:235},{x:160,y:255},{x:205,y:235},{x:220,y:160},{x:205,y:85},{x:160,y:65}]],
      1: [[{x:135,y:95},{x:165,y:65},{x:165,y:255}]],
      2: [[{x:110,y:100},{x:145,y:65},{x:195,y:75},{x:205,y:120},{x:155,y:185},{x:105,y:245},{x:215,y:245}]],
      3: [[{x:110,y:80},{x:165,y:65},{x:205,y:95},{x:185,y:140},{x:140,y:152},{x:190,y:165},{x:210,y:215},{x:165,y:250},{x:110,y:235}]],
      4: [[{x:180,y:65},{x:105,y:185},{x:215,y:185}], [{x:185,y:65},{x:185,y:255}]],
      5: [[{x:205,y:70},{x:120,y:70},{x:115,y:145},{x:170,y:142},{x:208,y:180},{x:195,y:235},{x:140,y:250},{x:108,y:232}]],
      6: [[{x:190,y:68},{x:135,y:105},{x:110,y:185},{x:125,y:240},{x:175,y:250},{x:208,y:210},{x:190,y:165},{x:135,y:168},{x:112,y:195}]],
      7: [[{x:105,y:72},{x:212,y:72},{x:142,y:252}]],
      8: [[{x:160,y:150},{x:118,y:115},{x:130,y:70},{x:190,y:70},{x:202,y:115},{x:160,y:150},{x:112,y:195},{x:122,y:245},{x:198,y:245},{x:208,y:195},{x:160,y:150}]],
      9: [[{x:200,y:125},{x:175,y:162},{x:125,y:158},{x:108,y:110},{x:135,y:68},{x:190,y:72},{x:208,y:125},{x:185,y:252}]],
    };

    state.strokes = (templates[digit] || []).map((pts) => ({
      width: 20,
      points: pts,
    }));
    redrawCanvas();
    classifyCanvas(`Sample ${digit}`);
  }

  // Upload Handling
  function setUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Please select a valid image file (PNG, JPG, WEBP, or BMP).");
      return;
    }
    hideError();
    state.uploadedFile = file;
    uploadFilename.textContent = file.name;
    const reader = new FileReader();
    reader.onload = (e) => {
      uploadedThumb.src = e.target.result;
      dropzoneEmpty.classList.add("is-hidden");
      dropzonePreview.classList.remove("is-hidden");
      classifyUploadBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function clearUploadedFile() {
    state.uploadedFile = null;
    fileInput.value = "";
    uploadedThumb.removeAttribute("src");
    dropzonePreview.classList.add("is-hidden");
    dropzoneEmpty.classList.remove("is-hidden");
    classifyUploadBtn.disabled = true;
  }

  browseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener("click", (e) => {
    if (e.target === removeFileBtn) return;
    if (!state.uploadedFile) fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setUploadedFile(fileInput.files[0]);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setUploadedFile(e.dataTransfer.files[0]);
    }
  });

  removeFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearUploadedFile();
    resetPredictionDisplay();
  });

  document.addEventListener("paste", (e) => {
    if (state.inputTab !== "upload") return;
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) setUploadedFile(file);
        break;
      }
    }
  });

  polarityBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.polarity = btn.dataset.polarity;
      polarityBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  classifyUploadBtn.addEventListener("click", classifyUploadedImage);

  // API Requests
  async function classifyCanvas(sourceLabel) {
    if (state.strokes.length === 0) {
      showError("Draw a digit on the pad before classifying.");
      return;
    }
    hideError();
    latencyBadgeEl.textContent = "Classifying...";
    const imageData = canvas.toDataURL("image/png");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_data: imageData, mode: "light_bg" }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Classification failed.");
      }
      renderPrediction(data, sourceLabel);
    } catch (err) {
      showError(err.message);
      latencyBadgeEl.textContent = "Error";
    }
  }

  async function classifyUploadedImage() {
    if (!state.uploadedFile) return;
    hideError();
    latencyBadgeEl.textContent = "Classifying...";

    const formData = new FormData();
    formData.append("file", state.uploadedFile);
    formData.append("mode", state.polarity);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Classification failed.");
      }
      renderPrediction(data, state.uploadedFile.name);
    } catch (err) {
      showError(err.message);
      latencyBadgeEl.textContent = "Error";
    }
  }

  function renderPrediction(data, sourceLabel) {
    predictedDigitEl.textContent = String(data.predicted_digit);
    latencyBadgeEl.textContent = `${data.inference_ms.toFixed(1)} ms`;

    confidenceBadgeEl.textContent = `${data.confidence.toFixed(2)}% confidence`;
    confidenceBadgeEl.classList.remove("is-high", "is-low");
    if (data.confidence >= 80) {
      confidenceBadgeEl.classList.add("is-high");
      predictionNoteEl.textContent = "High-confidence match against MNIST features.";
    } else if (data.confidence >= 60) {
      confidenceBadgeEl.classList.add("is-low");
      predictionNoteEl.textContent = "Moderate confidence. Check the 28×28 preview for stroke clarity.";
    } else {
      confidenceBadgeEl.classList.add("is-low");
      predictionNoteEl.textContent = "Ambiguous input. Try thicker strokes or cleaner contrast.";
    }

    if (data.preview_data_url) {
      tensorPreviewImg.src = data.preview_data_url;
      tensorPreviewImg.classList.remove("is-hidden");
      tensorPlaceholder.classList.add("is-hidden");
    }

    const probs = data.probabilities || [];
    probsList.querySelectorAll(".prob-row").forEach((row) => {
      const idx = Number(row.dataset.digit);
      const val = probs[idx] ?? 0;
      const isWinner = idx === data.predicted_digit;
      row.classList.toggle("is-winner", isWinner);
      row.querySelector(".prob-fill").style.width = `${Math.max(0, Math.min(100, val))}%`;
      row.querySelector(".prob-value").textContent = `${val.toFixed(1)}%`;
    });

    recordHistory({
      time: new Date().toLocaleTimeString([], { hour12: false }),
      source: sourceLabel,
      digit: data.predicted_digit,
      confidence: data.confidence.toFixed(2),
      latency: data.inference_ms.toFixed(1),
    });
  }

  function resetPredictionDisplay() {
    hideError();
    predictedDigitEl.textContent = "—";
    latencyBadgeEl.textContent = "Idle";
    confidenceBadgeEl.textContent = "Waiting for input";
    confidenceBadgeEl.classList.remove("is-high", "is-low");
    predictionNoteEl.textContent = "Draw or upload a digit to inspect class probabilities.";
    tensorPreviewImg.classList.add("is-hidden");
    tensorPreviewImg.removeAttribute("src");
    tensorPlaceholder.classList.remove("is-hidden");

    probsList.querySelectorAll(".prob-row").forEach((row) => {
      row.classList.remove("is-winner");
      row.querySelector(".prob-fill").style.width = "0%";
      row.querySelector(".prob-value").textContent = "0.0%";
    });
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("is-hidden");
  }

  function hideError() {
    errorBanner.classList.add("is-hidden");
    errorBanner.textContent = "";
  }

  // History Table
  function recordHistory(entry) {
    state.history.unshift(entry);
    if (state.history.length > 25) {
      state.history.pop();
    }
    renderHistory();
  }

  function renderHistory() {
    if (state.history.length === 0) {
      historyBody.innerHTML = '<p class="empty-state">No classifications recorded in this session yet.</p>';
      exportCsvBtn.disabled = true;
      clearHistoryBtn.disabled = true;
      return;
    }

    exportCsvBtn.disabled = false;
    clearHistoryBtn.disabled = false;

    const rowsHtml = state.history
      .map(
        (item) => `
          <tr>
            <td class="mono">${item.time}</td>
            <td>${escapeHtml(item.source)}</td>
            <td class="mono"><strong>${item.digit}</strong></td>
            <td class="mono">${item.confidence}%</td>
            <td class="mono">${item.latency} ms</td>
          </tr>
        `
      )
      .join("");

    historyBody.innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Source</th>
              <th>Digit</th>
              <th>Confidence</th>
              <th>Latency</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
  }

  function escapeHtml(text) {
    return String(text)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  exportCsvBtn.addEventListener("click", () => {
    if (!state.history.length) return;
    const header = "Time,Source,Digit,Confidence(%),Latency(ms)\n";
    const body = state.history
      .map((r) => `"${r.time}","${r.source.replaceAll('"', '""')}",${r.digit},${r.confidence},${r.latency}`)
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "digit_classifications.csv";
    link.click();
    URL.revokeObjectURL(url);
  });

  // Health & Benchmarks Loading
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (res.ok && data.model_available) {
        modelStatusDot.classList.add("is-ready");
        modelStatusText.textContent = "CNN Ready · 99.13%";
      } else {
        modelStatusDot.classList.add("is-error");
        modelStatusText.textContent = "Model missing";
      }
    } catch {
      modelStatusDot.classList.add("is-error");
      modelStatusText.textContent = "Server offline";
    }
  }

  async function loadBenchmarks() {
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) return;
      const data = await res.json();
      state.benchmarksLoaded = true;

      document.getElementById("kpiAccuracy").textContent = `${data.test_accuracy_pct.toFixed(2)}%`;
      document.getElementById("kpiLoss").textContent = data.test_loss.toFixed(4);
      document.getElementById("kpiF1").textContent = data.classification_report["macro avg"]["f1-score"].toFixed(4);
      document.getElementById("kpiSamples").textContent = data.test_samples.toLocaleString();

      const tbody = document.querySelector("#classMetricsTable tbody");
      tbody.innerHTML = "";
      for (let d = 0; d <= 9; d += 1) {
        const cls = data.classification_report[String(d)];
        if (!cls) continue;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="mono"><strong>${d}</strong></td>
          <td class="mono">${(cls.precision * 100).toFixed(2)}%</td>
          <td class="mono">${(cls.recall * 100).toFixed(2)}%</td>
          <td class="mono">${(cls["f1-score"] * 100).toFixed(2)}%</td>
          <td class="mono">${Math.round(cls.support)}</td>
        `;
        tbody.appendChild(tr);
      }
    } catch {
      // Keep default placeholders if metrics fail to load
    }
  }

  // Bootstrap
  initProbabilityBars();
  initSampleButtons();
  resetCanvasBackground();
  checkHealth();
})();
