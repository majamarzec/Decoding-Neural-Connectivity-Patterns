import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import deep_models.config as c
from extract_features.lib import heatmap_bands, load_eeg_memmap, load_s00_conn_memmap


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>KeplerMapper Interactive Inspector</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; height: 100vh; overflow: hidden; background: #f5f6f8; }
    #left-pane { width: 46%; height: 100%; border-right: 1px solid #d0d7de; background: #fff; display: flex; flex-direction: column; }
    #graph-div { flex: 1; width: 100%; }
    #right-pane { width: 54%; height: 100%; overflow-y: auto; padding: 16px 20px; }
    .card { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 14px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 8px; }
    button { padding: 6px 12px; border: 1px solid #afb8c1; border-radius: 4px; background: #f6f8fa; cursor: pointer; font-weight: 600; }
    button:hover { background: #eaeef2; }
    select { padding: 4px 8px; border: 1px solid #afb8c1; border-radius: 4px; background: #fff; font-size: 13px; }
    input[type=range] { flex: 1; min-width: 160px; }
    .meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 13px; margin-top: 8px; background: #f6f8fa; padding: 8px; border-radius: 4px; }
    img.plot-img { width: 100%; height: auto; border: 1px solid #eee; border-radius: 4px; margin-top: 6px; }
    h3 { margin: 0 0 8px 0; font-size: 16px; }
    .hint { color: #57606a; font-size: 13px; padding: 8px 14px; border-bottom: 1px solid #eee; background: #f6f8fa; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  </style>
</head>
<body>
  <div id="left-pane">
    <div class="hint">
      <label style="font-weight:600; color:#24292f;">Jump to node:
        <select id="node-select" style="max-width: 260px;"></select>
      </label>
      <span>or click a node (Left/Right arrow keys scroll windows)</span>
    </div>
    <div id="graph-div"></div>
  </div>
  <div id="right-pane">
    <div class="card" id="node-header">
      <h3 id="node-title">Select a node on the left</h3>
      <div id="node-summary" style="font-size: 13px; color: #57606a;">No node selected yet.</div>
      <div class="controls" id="nav-controls" style="display:none;">
        <button id="prev-btn">&larr; Prev</button>
        <input type="range" id="win-slider" min="0" max="0" value="0" />
        <button id="next-btn">Next &rarr;</button>
        <span id="win-counter" style="font-size: 13px; font-weight: 600;">0 / 0</span>
      </div>
      <div class="meta-grid" id="win-meta" style="display:none;"></div>
    </div>
    <div class="card" id="plots-card" style="display:none;">
      <h3>Band-Aggregated ffDTF Connectivity (Single Window)</h3>
      <img id="ffdtf-img" class="plot-img" />
      <h3 style="margin-top: 14px;">Raw EEG Time Series (17 Channels)</h3>
      <img id="eeg-img" class="plot-img" />
    </div>
  </div>

<script>
let graphData = null;
let currentNodeId = null;
let currentMembers = [];
let currentIdx = 0;

async function init() {
  const res = await fetch('/api/graph');
  graphData = await res.json();

  const sortedNodes = [...graphData.nodes].sort((a, b) => b.mean_color - a.mean_color);
  const nodeSel = document.getElementById('node-select');
  for (const n of sortedNodes) {
    const opt = document.createElement('option');
    opt.value = n.id;
    opt.textContent = `${n.id} (n=${n.size}, P=${n.mean_color.toFixed(2)}, y=${n.mean_label.toFixed(2)})`;
    nodeSel.appendChild(opt);
  }
  nodeSel.onchange = (e) => selectNode(e.target.value);

  const edgeX = [], edgeY = [];
  for (const e of graphData.edges) {
    edgeX.push(e.x0, e.x1, null);
    edgeY.push(e.y0, e.y1, null);
  }

  const edgeTrace = {
    x: edgeX, y: edgeY,
    mode: 'lines',
    line: { color: 'rgba(80,80,80,0.35)', width: 1.2 },
    hoverinfo: 'none',
    showlegend: false
  };

  const bgTrace = {
    x: graphData.bg_x, y: graphData.bg_y,
    mode: 'markers',
    marker: { color: 'rgba(180,180,180,0.25)', size: 3 },
    hoverinfo: 'none',
    showlegend: false
  };

  const nodeTrace = {
    x: graphData.nodes.map(n => n.x),
    y: graphData.nodes.map(n => n.y),
    text: graphData.nodes.map(n =>
      `<b>${n.id}</b><br>Windows: ${n.size}<br>Unique exams: ${n.unique_exams}<br>Mean ${graphData.color_label}: ${n.mean_color.toFixed(3)}<br>Mean true label: ${n.mean_label.toFixed(3)}`
    ),
    customdata: graphData.nodes.map(n => n.id),
    mode: 'markers',
    hoverinfo: 'text',
    marker: {
      size: graphData.nodes.map(n => Math.min(42, 10 + 2.2 * Math.sqrt(n.size))),
      color: graphData.nodes.map(n => n.mean_color),
      colorscale: 'RdBu',
      reversescale: false,
      cmin: 0, cmax: 1,
      colorbar: { title: graphData.color_label, thickness: 14 },
      line: { color: '#111', width: 1.2 }
    },
    showlegend: false
  };

  const selectedTrace = {
    x: [],
    y: [],
    mode: 'markers',
    hoverinfo: 'none',
    showlegend: false,
    marker: {
      size: 36,
      color: 'rgba(255, 215, 0, 0.35)',
      line: { color: '#ff9800', width: 3.5 }
    }
  };

  const layout = {
    title: { text: graphData.title, font: { size: 15 } },
    xaxis: { title: 'UMAP 1', zeroline: false },
    yaxis: { title: 'UMAP 2', zeroline: false },
    hovermode: 'closest',
    margin: { l: 50, r: 20, t: 45, b: 45 }
  };

  const gd = document.getElementById('graph-div');
  Plotly.newPlot(gd, [bgTrace, edgeTrace, nodeTrace, selectedTrace], layout, { responsive: true });

  gd.on('plotly_click', (data) => {
    const pt = data.points.find(p => p.customdata !== undefined);
    if (pt) selectNode(pt.customdata);
  });

  if (sortedNodes.length > 0) {
    selectNode(sortedNodes[0].id);
  }
}

async function selectNode(nodeId) {
  currentNodeId = nodeId;
  document.getElementById('node-select').value = nodeId;
  const node = graphData.nodes.find(n => n.id === nodeId);

  const nodeRadius = Math.min(42, 10 + 2.2 * Math.sqrt(node.size));
  Plotly.restyle('graph-div', {
    x: [[node.x]],
    y: [[node.y]],
    'marker.size': [[nodeRadius + 16]]
  }, [3]);

  document.getElementById('node-title').textContent = `Node: ${nodeId}`;
  document.getElementById('node-summary').textContent =
    `Total windows: ${node.size} | Unique exams: ${node.unique_exams} | Mean ${graphData.color_label}: ${node.mean_color.toFixed(3)} | Mean true exam label: ${node.mean_label.toFixed(3)}`;

  const res = await fetch(`/api/node?id=${encodeURIComponent(nodeId)}`);
  const payload = await res.json();
  currentMembers = payload.members;
  currentIdx = 0;

  const slider = document.getElementById('win-slider');
  slider.max = Math.max(0, currentMembers.length - 1);
  slider.value = 0;

  document.getElementById('nav-controls').style.display = 'flex';
  document.getElementById('win-meta').style.display = 'grid';
  document.getElementById('plots-card').style.display = 'block';

  await loadWindow(0);
}

async function loadWindow(idx) {
  if (!currentMembers.length) return;
  currentIdx = Math.max(0, Math.min(currentMembers.length - 1, idx));
  document.getElementById('win-slider').value = currentIdx;
  document.getElementById('win-counter').textContent = `${currentIdx + 1} / ${currentMembers.length}`;

  const m = currentMembers[currentIdx];
  document.getElementById('win-meta').innerHTML = `
    <div><b>flat_idx:</b> ${m.flat_idx}</div>
    <div><b>s00_exam_idx:</b> ${m.s00_exam_idx}</div>
    <div><b>global_exam_idx:</b> ${m.global_exam_idx}</div>
    <div><b>window_idx:</b> ${m.window_idx}</div>
    <div><b>True exam label:</b> ${m.label}</div>
    <div><b>Probe P(class 1):</b> ${m.probe_prob.toFixed(3)}</div>
  `;

  const res = await fetch(`/api/window?flat_idx=${m.flat_idx}`);
  const imgs = await res.json();
  document.getElementById('ffdtf-img').src = `data:image/png;base64,${imgs.ffdtf_b64}`;
  document.getElementById('eeg-img').src = `data:image/png;base64,${imgs.eeg_b64}`;
}

document.getElementById('prev-btn').onclick = () => loadWindow(currentIdx - 1);
document.getElementById('next-btn').onclick = () => loadWindow(currentIdx + 1);
document.getElementById('win-slider').oninput = (e) => loadWindow(parseInt(e.target.value, 10));

document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft') loadWindow(currentIdx - 1);
  if (e.key === 'ArrowRight') loadWindow(currentIdx + 1);
});

init();
</script>
</body>
</html>
"""


def fig_to_b64(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    fig.clear()
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    buf.close()
    return data


def render_window_plots(s00_mm, eeg_mm, s00_e, glob_e, w_id, eeg_scale=50e-6):
    # 1. Single-window ffDTF heatmap via extract_features.lib.heatmap_bands
    win_conn = np.asarray(s00_mm[s00_e, w_id])  # (C, C, n_bands)
    fig_hm = heatmap_bands(win_conn, cmap="viridis", conn_name="ffDTF")
    ffdtf_b64 = fig_to_b64(fig_hm, dpi=110)

    # 2. Raw EEG trace for that exact window (matching plot_one_window 50 uV scaling)
    raw_win = np.asarray(eeg_mm[glob_e, w_id])  # (C, T)
    t = np.arange(raw_win.shape[1]) / c.Fs
    offsets = np.arange(len(c.channels))[::-1] * (2.0 * eeg_scale)

    fig_eeg = Figure(figsize=(8.5, 4.2))
    ax = fig_eeg.subplots()
    ax.plot(t, raw_win.T + offsets, linewidth=0.55, color="black")
    ax.set_yticks(offsets)
    ax.set_yticklabels(c.channels, fontsize=7)
    ax.set_ylim(-2.0 * eeg_scale, offsets[0] + 2.0 * eeg_scale)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_title(f"Raw EEG: global_exam={glob_e}, win={w_id} (scale={eeg_scale * 1e6:.0f} µV)", fontsize=9)
    fig_eeg.tight_layout()
    eeg_b64 = fig_to_b64(fig_eeg, dpi=110)

    return ffdtf_b64, eeg_b64


def main():
    parser = argparse.ArgumentParser(description="Interactive on-demand KeplerMapper viewer")
    parser.add_argument("--eval-dir", type=str, required=True, help="Path to eval directory (e.g., runs/cvae/.../eval)")
    parser.add_argument("--rep", type=str, default="vae_trained_mu", help="Representation name")
    parser.add_argument("--port", type=int, default=8050, help="Local port to bind")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    viewer_pt = eval_dir / "kepler_mapper" / f"kmapper_{args.rep}_viewer.pt"
    lookup_csv = eval_dir / "val_window_lookup.csv"

    data = torch.load(viewer_pt, map_location="cpu", weights_only=False)
    lookup_df = pd.read_csv(lookup_csv)
    s00_mm, _, _ = load_s00_conn_memmap()
    eeg_mm = load_eeg_memmap()

    projected = np.asarray(data["projected"])
    color_values = np.asarray(data["color_values"])
    labels = lookup_df["label"].to_numpy()
    s00_exams = lookup_df["s00_exam_idx"].to_numpy()
    global_exams = lookup_df["global_exam_idx"].to_numpy()
    win_ids = lookup_df["window_idx"].to_numpy()

    nodes_meta = []
    node_centers = {}
    for nid, member_idx in data["nodes"].items():
        idx = np.asarray(member_idx, dtype=int)
        center = projected[idx].mean(axis=0)
        node_centers[nid] = center
        nodes_meta.append({
            "id": str(nid),
            "x": float(center[0]),
            "y": float(center[1]),
            "size": int(len(idx)),
            "unique_exams": int(len(np.unique(s00_exams[idx]))),
            "mean_color": float(color_values[idx].mean()),
            "mean_label": float(labels[idx].mean()),
        })

    edges = []
    for src, targets in data["links"].items():
        p1 = node_centers[src]
        for dst in targets:
            p2 = node_centers[dst]
            edges.append({"x0": float(p1[0]), "y0": float(p1[1]), "x1": float(p2[0]), "y1": float(p2[1])})

    graph_payload = json.dumps({
        "title": data.get("title", f"KeplerMapper: {args.rep}"),
        "color_label": data.get("color_label", "Instance probe P(class 1)"),
        "bg_x": projected[:, 0].round(4).tolist(),
        "bg_y": projected[:, 1].round(4).tolist(),
        "nodes": nodes_meta,
        "edges": edges,
    }).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # silence per-request terminal spam

        def _send_json(self, raw_bytes):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw_bytes)))
            self.end_headers()
            self.wfile.write(raw_bytes)

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            elif parsed.path == "/api/graph":
                self._send_json(graph_payload)

            elif parsed.path == "/api/node":
                nid = qs.get("id", [""])[0]
                member_idx = np.asarray(data["nodes"][nid], dtype=int)
                # Sort by probe probability descending so highest-confidence windows appear first
                order = np.argsort(-color_values[member_idx])
                member_idx = member_idx[order]
                members = [
                    {
                        "flat_idx": int(i),
                        "s00_exam_idx": int(s00_exams[i]),
                        "global_exam_idx": int(global_exams[i]),
                        "window_idx": int(win_ids[i]),
                        "label": int(labels[i]),
                        "probe_prob": float(color_values[i]),
                    }
                    for i in member_idx
                ]
                self._send_json(json.dumps({"members": members}).encode("utf-8"))

            elif parsed.path == "/api/window":
                flat_idx = int(qs.get("flat_idx", ["0"])[0])
                ffdtf_b64, eeg_b64 = render_window_plots(
                    s00_mm, eeg_mm,
                    int(s00_exams[flat_idx]),
                    int(global_exams[flat_idx]),
                    int(win_ids[flat_idx]),
                )
                self._send_json(json.dumps({"ffdtf_b64": ffdtf_b64, "eeg_b64": eeg_b64}).encode("utf-8"))

            else:
                self.send_error(404)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[INFO] Interactive KeplerMapper viewer running at http://127.0.0.1:{args.port}", flush=True)
    print(f"[INFO] From your local machine, forward port via: ssh -L {args.port}:127.0.0.1:{args.port} mmarzec@gabor", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

# python view_kmapper.py --eval-dir runs/vae/split7_run1_epochs600/eval --port 8050