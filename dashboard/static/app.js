const state = {
  jobId: null,
  job: null,
  selectedStrategyId: null,
  pollHandle: null,
  pollMs: 1200,
};

const form = document.getElementById("job-form");
const stopButton = document.getElementById("stop-job");
const leaderboardBody = document.getElementById("leaderboard-body");
const chartCanvas = document.getElementById("chart");
const tabs = [...document.querySelectorAll(".tab")];

tabs.forEach((button) => {
  button.addEventListener("click", () => {
    const tab = button.dataset.tab;
    tabs.forEach((item) => item.classList.toggle("active", item === button));
    document.getElementById("tab-chart").classList.toggle("active", tab === "chart");
    document.getElementById("tab-execution").classList.toggle("active", tab === "execution");
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = {
    symbol: String(document.getElementById("symbol").value || "XAUUSD").trim().toUpperCase(),
    timeframe: String(document.getElementById("timeframe").value || "30m").trim().toLowerCase(),
    max_cycles: null,
  };
  const response = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await response.json();
  if (!response.ok) {
    window.alert(body.detail || body.error || "Failed to start job");
    return;
  }
  state.jobId = body.job_id;
  state.selectedStrategyId = null;
  await refreshNow();
  ensurePolling();
});

stopButton.addEventListener("click", async () => {
  if (!state.jobId) {
    return;
  }
  await fetch(`/api/jobs/${state.jobId}/stop`, { method: "POST" });
  await refreshNow();
});

async function bootstrap() {
  await refreshNow();
  ensurePolling();
}

function ensurePolling() {
  if (state.pollHandle) {
    window.clearInterval(state.pollHandle);
  }
  state.pollHandle = window.setInterval(() => {
    refreshNow().catch(() => undefined);
  }, state.pollMs);
}

async function refreshNow() {
  const jobsRes = await fetch("/api/jobs");
  const jobsBody = await jobsRes.json();
  const jobs = jobsBody.jobs || [];
  if (!state.jobId && jobs.length) {
    state.jobId = jobs[0].job_id;
  }
  if (!state.jobId) {
    renderEmpty();
    return;
  }
  const jobRes = await fetch(`/api/jobs/${state.jobId}`);
  if (!jobRes.ok) {
    renderEmpty();
    return;
  }
  state.job = await jobRes.json();
  renderJob();
  await syncDetail();
}

async function syncDetail() {
  const rows = getLeaderboardRows();
  if (!rows.length) {
    renderDetail(null);
    return;
  }
  if (!state.selectedStrategyId || !rows.some((row) => row.strategy_id === state.selectedStrategyId)) {
    state.selectedStrategyId = rows[0].strategy_id;
  }
  const response = await fetch(`/api/jobs/${state.jobId}/strategies/${state.selectedStrategyId}`);
  if (!response.ok) {
    renderDetail(null);
    return;
  }
  const detail = await response.json();
  renderDetail(detail);
}

function renderEmpty() {
  setText("status", "idle");
  setText("job-id", "n/a");
  setText("cycle", "0");
  setText("generated", "0");
  setText("best-pnl", "0.00%");
  setText("improvements", "0");
  setText("progress-label", "0%");
  setText("progress-runs", "0/0");
  document.getElementById("progress-bar").style.width = "0%";
  document.getElementById("log-stream").innerHTML = "<div class='log-line'>No active job.</div>";
  leaderboardBody.innerHTML = "<tr><td colspan='10'>No data</td></tr>";
  renderDetail(null);
}

function renderJob() {
  const job = state.job;
  const latestCycle = getLatestCycle(job);
  const best = getBestPnl(job);
  const improvements = Number((latestCycle && latestCycle.leaderboard_change_count) || 0);
  const generated = Number((latestCycle && latestCycle.candidates_generated) || 0);
  const progress = Math.max(0, Math.min(1, Number(job.cycle_progress || 0)));
  const completed = Number(job.cycle_completed_runs || 0);
  const total = Number(job.cycle_total_runs || 0);

  setText("status", String(job.status || "idle"));
  setText("job-id", String(job.job_id || "n/a"));
  setText("cycle", String(job.cycle_index || 0));
  setText("generated", String(generated));
  setText("best-pnl", `${formatNum(best, 2)}%`);
  setText("improvements", String(improvements));
  setText("progress-label", `${formatNum(progress * 100, 1)}%`);
  setText("progress-runs", `${completed}/${total}`);
  document.getElementById("progress-bar").style.width = `${progress * 100}%`;

  const logs = [...(job.messages || [])].slice(-140).reverse();
  const html = logs.map((line, idx) => `<div class="log-line ${idx === 0 ? "latest" : ""}">${escapeHtml(line)}</div>`).join("");
  document.getElementById("log-stream").innerHTML = html || "<div class='log-line'>No logs.</div>";

  renderLeaderboard();
}

function renderLeaderboard() {
  const rows = getLeaderboardRows();
  setText("leaderboard-meta", `Top ${Math.min(rows.length, 50)} | sorted by Net % PnL`);
  if (!rows.length) {
    leaderboardBody.innerHTML = "<tr><td colspan='10'>No strategies yet.</td></tr>";
    return;
  }
  leaderboardBody.innerHTML = rows
    .map((row, idx) => {
      const selected = row.strategy_id === state.selectedStrategyId ? "selected" : "";
      return `<tr class="${selected}" data-id="${escapeHtml(row.strategy_id)}">
        <td>${idx + 1}</td>
        <td>${escapeHtml(row.strategy_id)}</td>
        <td>${escapeHtml(row.family || "-")}</td>
        <td>${escapeHtml(row.template_name || "-")}</td>
        <td>${escapeHtml(row.source_type || "-")}</td>
        <td>${formatNum(row.net_profit, 2)}%</td>
        <td>${Number(row.total_trades || 0)}</td>
        <td>${formatNum(row.profit_factor, 2)}</td>
        <td>${formatNum(row.win_rate, 1)}%</td>
        <td>${formatNum(row.max_drawdown, 2)}%</td>
      </tr>`;
    })
    .join("");

  leaderboardBody.querySelectorAll("tr[data-id]").forEach((row) => {
    row.addEventListener("click", async () => {
      state.selectedStrategyId = row.dataset.id;
      renderLeaderboard();
      await syncDetail();
    });
  });
}

function renderDetail(detail) {
  if (!detail) {
    setText("detail-title", "Select a strategy");
    setText("detail-subtitle", "Chart + execution detail");
    setText("rules", "No detail available.");
    setText("params", "-");
    setText("metrics", "-");
    document.getElementById("trades").innerHTML = "<tr><td colspan='7'>No trades</td></tr>";
    drawChart([], []);
    return;
  }

  setText("detail-title", detail.strategy_id);
  setText("detail-subtitle", `${detail.family} | ${detail.template_name}`);
  const rules = (detail.diagnostics && detail.diagnostics.rule_explanation) || {};
  setText("rules", JSON.stringify(rules, null, 2));
  setText("params", JSON.stringify(detail.params || {}, null, 2));
  setText("metrics", JSON.stringify(detail.summary || {}, null, 2));

  const trades = detail.trades || [];
  document.getElementById("trades").innerHTML =
    trades.length === 0
      ? "<tr><td colspan='7'>No trades</td></tr>"
      : trades
          .slice(-200)
          .map(
            (trade) => `<tr>
              <td>${escapeHtml(trade.trade_id || "-")}</td>
              <td>${escapeHtml(trade.side || "-")}</td>
              <td>${formatTs(trade.entry_ts)}</td>
              <td>${formatTs(trade.exit_ts)}</td>
              <td>${formatNum(trade.net_pnl, 2)}</td>
              <td>${formatNum(trade.return_pct, 2)}%</td>
              <td>${escapeHtml(trade.exit_reason || "-")}</td>
            </tr>`,
          )
          .join("");
  drawChart(detail.bars || [], trades);
}

function drawChart(bars, trades) {
  const ctx = chartCanvas.getContext("2d");
  const width = chartCanvas.width;
  const height = chartCanvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#10231b";
  ctx.fillRect(0, 0, width, height);
  if (!bars.length) {
    return;
  }

  const lows = bars.map((b) => Number(b.low));
  const highs = bars.map((b) => Number(b.high));
  const minPrice = Math.min(...lows);
  const maxPrice = Math.max(...highs);
  const priceRange = Math.max(1e-9, maxPrice - minPrice);
  const candleW = Math.max(2, Math.floor(width / bars.length));

  for (let i = 0; i < bars.length; i += 1) {
    const bar = bars[i];
    const x = i * candleW + Math.floor(candleW / 2);
    const yHigh = height - ((bar.high - minPrice) / priceRange) * height;
    const yLow = height - ((bar.low - minPrice) / priceRange) * height;
    const yOpen = height - ((bar.open - minPrice) / priceRange) * height;
    const yClose = height - ((bar.close - minPrice) / priceRange) * height;
    const up = bar.close >= bar.open;
    ctx.strokeStyle = up ? "#57d49d" : "#ff6f7f";
    ctx.fillStyle = up ? "#57d49d" : "#ff6f7f";
    ctx.beginPath();
    ctx.moveTo(x, yHigh);
    ctx.lineTo(x, yLow);
    ctx.stroke();
    const bodyTop = Math.min(yOpen, yClose);
    const bodyHeight = Math.max(1, Math.abs(yClose - yOpen));
    ctx.fillRect(x - Math.floor(candleW * 0.3), bodyTop, Math.max(1, Math.floor(candleW * 0.6)), bodyHeight);
  }

  const byExit = new Map(trades.map((trade) => [String(trade.exit_ts), trade]));
  bars.forEach((bar, index) => {
    const trade = byExit.get(String(bar.timestamp));
    if (!trade) return;
    const x = index * candleW + Math.floor(candleW / 2);
    const y = height - ((bar.close - minPrice) / priceRange) * height;
    ctx.fillStyle = trade.net_pnl >= 0 ? "#9cf6bc" : "#ff9faf";
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  });
}

function getLeaderboardRows() {
  const rows = ((state.job && state.job.leaderboard) || []).slice();
  return rows.sort((a, b) => Number(b.net_profit || 0) - Number(a.net_profit || 0)).slice(0, 50);
}

function getLatestCycle(job) {
  const history = (job && job.cycle_history) || [];
  if (!history.length) return null;
  return history[history.length - 1];
}

function getBestPnl(job) {
  const rows = (job && job.leaderboard) || [];
  if (!rows.length) return 0;
  return Number(rows[0].net_profit || 0);
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = String(value ?? "");
}

function formatNum(value, decimals = 2) {
  const n = Number(value || 0);
  return Number.isFinite(n) ? n.toFixed(decimals) : "0.00";
}

function formatTs(value) {
  if (!value) return "-";
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? String(value) : d.toLocaleString();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

bootstrap().catch(() => renderEmpty());
