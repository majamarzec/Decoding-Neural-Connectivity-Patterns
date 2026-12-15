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
from sklearn.manifold import TSNE
import torch
import umap

import deep_models.config as c
from extract_features.lib import heatmap_bands, load_eeg_memmap, load_s00_conn_memmap


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Latent Space & Neurophysiology Inspector</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: flex; height: 100vh; overflow: hidden; background: #f5f6f8; }
    #left-pane { width: 48%; height: 100%; border-right: 1px solid #d0d7de; background: #fff; display: flex; flex-direction: column; }
    .toolbar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; padding: 10px 14px; border-bottom: 1px solid #d0d7de; background: #f6f8fa; font-size: 13px; }
    .toolbar label { font-weight: 600; display: flex; align-items: center; gap: 5px; }
    select { padding: 4px 8px; border: 1px solid #afb8c1; border-radius: 4px; background: #fff; font-size: 13px; }
    #graph-div { flex: 1; width: 100%; }
    #right-pane { width: 52%; height: 100%; overflow-y: auto; padding: 16px 20px; }
    .card { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 14px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 8px; }
    button { padding: 6px 12px; border: 1px solid #afb8c1; border-radius: 4px; background: #f6f8fa; cursor: pointer; font-weight: 600; }
    button:hover { background: #eaeef2; }
    input[type=range] { flex: 1; min-width: 160px; }
    .meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 13px; margin-top: 8px; background: #f6f8fa; padding: 8px; border-radius: 4px; }
    img.plot-img { width: 100%; height: auto; border: 1px solid #eee; border-radius: 4px; margin-top: 6px; }
    h3 { margin: 0 0 8px 0; font-size: 16px; }
  </style>
</head>
<body>
  <div id="left-pane">
    <div class="toolbar">
      <label>View:
        <select id="method-select">
          <option value="kmapper">KeplerMapper</option>
          <option value="tsne">t-SNE (2D)</option>
          <option value="umap">UMAP (2D)</option>
        </select>
      </label>
      <label>Rep:
        <select id="rep-select"></select>
      </label>
      <label>Color:
        <select id="color-select">
          <option value="prob">Probe P(class 1)</option>
          <option value="label">True exam label (0/1)</option>
        </select>
      </label>
    </div>
    <div id="graph-div"></div>
  </div>

  <div id="right-pane">
    <div class="card" id="node-header">
      <h3 id="node-title">Click any point or node on the left</h3>
      <div id="node-summary" style="font-size: 13px; color: #57606a;">Use Left/Right arrow keys to scroll through windows.</div>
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
let metaInfo = null;
let currentMembers = [];
let currentIdx = 0;

async function init() {
  const res = await fetch('/api/meta');
  metaInfo = await res.json();

  const repSel = document.getElementById('rep-select');
  for (const r of metaInfo.reps) {
    const opt = document.createElement('option');
    opt.value = r;
    opt.textContent = r;
    if (r === 'vae_trained_mu') opt.selected = true;
    repSel.appendChild(opt);
  }

  document.getElementById('method-select').onchange = renderPlot;
  document.getElementById('rep-select').onchange = renderPlot;
  document.getElementById('color-select').onchange = renderPlot;

  await renderPlot();
}

async function renderPlot() {
  const method = document.getElementById('method-select').value;
  const rep = document.getElementById('rep-select').value;
  const colorMode = document.getElementById('color-select').value;

  const res = await fetch(`/api/view?method=${method}&rep=${encodeURIComponent(rep)}&color=${colorMode}`);
  const data = await res.json();

  const gd = document.getElementById('graph-div');
  const colorbarTitle = colorMode === 'prob' ? 'Probe P(class 1)' : 'True label';
  const colorscale = colorMode === 'prob' ? 'RdBu' : [[0, '#3b4cc0'], [1, '#b40426']];

  if (data.mode === 'kmapper') {
    if (!data.available) {
      Plotly.newPlot(gd, [], { title: `KeplerMapper saved only for vae_trained_mu. Switch View to t-SNE or UMAP.` });
      return;
    }

    const edgeX = [], edgeY = [];
    for (const e of data.edges) {
      edgeX.push(e.x0, e.x1, null);
      edgeY.push(e.y0, e.y1, null);
    }

    const bgTrace = {
      x: data.bg_x, y: data.bg_y,
      mode: 'markers',
      marker: { color: 'rgba(180,180,180,0.25)', size: 3 },
      hoverinfo: 'none', showlegend: false
    };
    const edgeTrace = {
      x: edgeX, y: edgeY,
      mode: 'lines',
      line: { color: 'rgba(80,80,80,0.35)', width: 1.2 },
      hoverinfo: 'none', showlegend: false
    };
    const nodeTrace = {
      x: data.nodes.map(n => n.x),
      y: data.nodes.map(n => n.y),
      text: data.nodes.map(n =>
        `<b>${n.id}</b><br>Windows: ${n.size}<br>Unique exams: ${n.unique_exams}<br>Mean ${colorbarTitle}: ${n.color.toFixed(3)}`
      ),
      customdata: data.nodes.map(n => ({ type: 'node', id: n.id, rep: rep })),
      mode: 'markers',
      hoverinfo: 'text',
      marker: {
        size: data.nodes.map(n => Math.min(42, 10 + 2.2 * Math.sqrt(n.size))),
        color: data.nodes.map(n => n.color),
        colorscale: colorscale,
        reversescale: false,
        cmin: 0, cmax: 1,
        colorbar: { title: colorbarTitle, thickness: 14 },
        line: { color: '#111', width: 1.2 }
      },
      showlegend: false
    };

    Plotly.newPlot(gd, [bgTrace, edgeTrace, nodeTrace], {
      title: `KeplerMapper: ${rep}`,
      xaxis: { title: 'UMAP 1', zeroline: false },
      yaxis: { title: 'UMAP 2', zeroline: false },
      hovermode: 'closest',
      margin: { l: 50, r: 20, t: 45, b: 45 }
    }, { responsive: true });

  } else {
    const scatterTrace = {
      x: data.x,
      y: data.y,
      text: data.hover,
      customdata: data.flat_idx.map(idx => ({ type: 'point', flat_idx: idx, rep: rep })),
      mode: 'markers',
      type: 'scattergl',
      hoverinfo: 'text',
      marker: {
        size: 5,
        opacity: 0.8,
        color: data.color,
        colorscale: colorscale,
        reversescale: false,
        cmin: 0, cmax: 1,
        colorbar: { title: colorbarTitle, thickness: 14 }
      }
    };

    Plotly.newPlot(gd, [scatterTrace], {
      title: `${method.toUpperCase()}: ${rep} (click any window point)`,
      xaxis: { title: `${method.toUpperCase()} 1`, zeroline: false },
      yaxis: { title: `${method.toUpperCase()} 2`, zeroline: false },
      hovermode: 'closest',
      margin: { l: 50, r: 20, t: 45, b: 45 }
    }, { responsive: true });
  }

  gd.on('plotly_click', async (ev) => {
    const pt = ev.points.find(p => p.customdata !== undefined);
    if (!pt) return;
    const info = pt.customdata;
    if (info.type === 'node') {
      await selectNode(info.id, info.rep);
    } else if (info.type === 'point') {
      await selectExamFromPoint(info.flat_idx, info.rep);
    }
  });
}

async function selectNode(nodeId, rep) {
  const res = await fetch(`/api/node?id=${encodeURIComponent(nodeId)}&rep=${encodeURIComponent(rep)}`);
  const payload = await res.json();
  currentMembers = payload.members;

  document.getElementById('node-title').textContent = `KeplerMapper Node: ${nodeId}`;
  document.getElementById('node-summary').textContent =
    `Total windows in node: ${currentMembers.length} (sorted by Probe P(class 1) descending)`;

  setupSlider(0);
  await loadWindow(0);
}

async function selectExamFromPoint(flatIdx, rep) {
  const res = await fetch(`/api/exam_windows?flat_idx=${flatIdx}&rep=${encodeURIComponent(rep)}`);
  const payload = await res.json();
  currentMembers = payload.members;

  document.getElementById('node-title').textContent =
    `Exam s00_idx=${payload.s00_exam_idx} (global_idx=${payload.global_exam_idx}, true label=${payload.exam_label})`;
  document.getElementById('node-summary').textContent =
    `Showing all ${currentMembers.length} windows of this exam (scroll with slider or Left/Right keys)`;

  setupSlider(payload.start_pos);
  await loadWindow(payload.start_pos);
}

function setupSlider(startPos) {
  const slider = document.getElementById('win-slider');
  slider.max = Math.max(0, currentMembers.length - 1);
  slider.value = startPos;
  document.getElementById('nav-controls').style.display = 'flex';
  document.getElementById('win-meta').style.display = 'grid';
  document.getElementById('plots-card').style.display = 'block';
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


def fig_to_b64(fig, dpi=110):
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


def load_or_build_inspector_data(eval_dir: Path, seed: int = 0):
    cache_path = eval_dir / "embeddings_inspector.pt"
    if cache_path.exists():
        print(f"[INFO] Loading cached 2D projections from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)["reps"]

    print("[INFO] Computing t-SNE & UMAP projections from mil_artifacts.pt (one-time cache)...", flush=True)
    artifacts = torch.load(eval_dir / "mil_artifacts.pt", map_location="cpu", weights_only=False)
    reps_data = {}
    for rep, art in artifacts.items():
        X_val = np.asarray(art["X_val"], dtype=np.float32)
        print(f"  [INFO] Projecting {rep} (shape={X_val.shape})...", flush=True)
        tsne_2d = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=seed).fit_transform(X_val)
        umap_2d = umap.UMAP(n_components=2, metric="cosine", random_state=seed).fit_transform(X_val)

        model = art["model"].cpu().eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_val))
            probs = (
                torch.softmax(logits, dim=-1)[:, 1].numpy()
                if logits.ndim == 2 and logits.shape[-1] == 2
                else torch.sigmoid(logits).squeeze(-1).numpy()
            )
        reps_data[rep] = {"tsne": tsne_2d, "umap": umap_2d, "probe_probs": probs}

    torch.save({"reps": reps_data}, cache_path)
    print(f"[INFO] Saved 2D projections cache to {cache_path}", flush=True)
    return reps_data


def main():
    parser = argparse.ArgumentParser(description="Interactive KeplerMapper / t-SNE / UMAP inspector")
    parser.add_argument("--eval-dir", type=str, required=True, help="Path to eval directory (e.g., runs/vae/.../eval)")
    parser.add_argument("--port", type=int, default=8050, help="Local port to bind")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    lookup_df = pd.read_csv(eval_dir / "val_window_lookup.csv")
    s00_mm, _, _ = load_s00_conn_memmap()
    eeg_mm = load_eeg_memmap()

    reps_data = load_or_build_inspector_data(eval_dir, seed=args.seed)
    rep_names = list(reps_data.keys())

    # Load any available KeplerMapper viewer files (e.g. kmapper_vae_trained_mu_viewer.pt)
    km_data = {}
    km_dir = eval_dir / "kepler_mapper"
    for r in rep_names:
        vp = km_dir / f"kmapper_{r}_viewer.pt"
        if vp.exists():
            km_data[r] = torch.load(vp, map_location="cpu", weights_only=False)

    labels = lookup_df["label"].to_numpy()
    s00_exams = lookup_df["s00_exam_idx"].to_numpy()
    global_exams = lookup_df["global_exam_idx"].to_numpy()
    win_ids = lookup_df["window_idx"].to_numpy()
    flat_indices = np.arange(len(labels))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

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

            elif parsed.path == "/api/meta":
                self._send_json({"reps": rep_names})

            elif parsed.path == "/api/view":
                method = qs.get("method", ["kmapper"])[0]
                rep = qs.get("rep", [rep_names[0]])[0]
                color_mode = qs.get("color", ["prob"])[0]

                c_vals = reps_data[rep]["probe_probs"] if color_mode == "prob" else labels.astype(float)

                if method == "kmapper":
                    if rep not in km_data:
                        self._send_json({"mode": "kmapper", "available": False})
                        return
                    kd = km_data[rep]
                    proj = np.asarray(kd["projected"])
                    nodes_meta, centers = [], {}
                    for nid, member_idx in kd["nodes"].items():
                        idx = np.asarray(member_idx, dtype=int)
                        center = proj[idx].mean(axis=0)
                        centers[nid] = center
                        nodes_meta.append({
                            "id": str(nid),
                            "x": float(center[0]),
                            "y": float(center[1]),
                            "size": int(len(idx)),
                            "unique_exams": int(len(np.unique(s00_exams[idx]))),
                            "color": float(c_vals[idx].mean()),
                        })
                    edges = []
                    for src, targets in kd["links"].items():
                        p1 = centers[src]
                        for dst in targets:
                            p2 = centers[dst]
                            edges.append({"x0": float(p1[0]), "y0": float(p1[1]), "x1": float(p2[0]), "y1": float(p2[1])})

                    self._send_json({
                        "mode": "kmapper",
                        "available": True,
                        "bg_x": proj[:, 0].round(4).tolist(),
                        "bg_y": proj[:, 1].round(4).tolist(),
                        "nodes": nodes_meta,
                        "edges": edges,
                    })
                else:
                    coords = np.asarray(reps_data[rep][method])
                    probs = reps_data[rep]["probe_probs"]
                    hover = [
                        f"s00_exam={s00_exams[i]} | win={win_ids[i]}<br>True label={labels[i]} | P(class 1)={probs[i]:.3f}"
                        for i in range(len(labels))
                    ]
                    self._send_json({
                        "mode": method,
                        "x": coords[:, 0].round(4).tolist(),
                        "y": coords[:, 1].round(4).tolist(),
                        "color": c_vals.round(4).tolist(),
                        "hover": hover,
                        "flat_idx": flat_indices.tolist(),
                    })

            elif parsed.path == "/api/node":
                nid = qs.get("id", [""])[0]
                rep = qs.get("rep", [rep_names[0]])[0]
                probs = reps_data[rep]["probe_probs"]
                member_idx = np.asarray(km_data[rep]["nodes"][nid], dtype=int)
                member_idx = member_idx[np.argsort(-probs[member_idx])]
                members = [
                    {
                        "flat_idx": int(i),
                        "s00_exam_idx": int(s00_exams[i]),
                        "global_exam_idx": int(global_exams[i]),
                        "window_idx": int(win_ids[i]),
                        "label": int(labels[i]),
                        "probe_prob": float(probs[i]),
                    }
                    for i in member_idx
                ]
                self._send_json({"members": members})

            elif parsed.path == "/api/exam_windows":
                flat_idx = int(qs.get("flat_idx", ["0"])[0])
                rep = qs.get("rep", [rep_names[0]])[0]
                probs = reps_data[rep]["probe_probs"]
                target_exam = int(s00_exams[flat_idx])
                exam_mask = np.where(s00_exams == target_exam)[0]
                start_pos = int(np.where(exam_mask == flat_idx)[0][0])
                members = [
                    {
                        "flat_idx": int(i),
                        "s00_exam_idx": int(s00_exams[i]),
                        "global_exam_idx": int(global_exams[i]),
                        "window_idx": int(win_ids[i]),
                        "label": int(labels[i]),
                        "probe_prob": float(probs[i]),
                    }
                    for i in exam_mask
                ]
                self._send_json({
                    "s00_exam_idx": target_exam,
                    "global_exam_idx": int(global_exams[flat_idx]),
                    "exam_label": int(labels[flat_idx]),
                    "start_pos": start_pos,
                    "members": members,
                })

            elif parsed.path == "/api/window":
                flat_idx = int(qs.get("flat_idx", ["0"])[0])
                ffdtf_b64, eeg_b64 = render_window_plots(
                    s00_mm, eeg_mm,
                    int(s00_exams[flat_idx]),
                    int(global_exams[flat_idx]),
                    int(win_ids[flat_idx]),
                )
                self._send_json({"ffdtf_b64": ffdtf_b64, "eeg_b64": eeg_b64})

            else:
                self.send_error(404)

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[INFO] Interactive Embedding & Neurophysiology Inspector running at http://127.0.0.1:{args.port}", flush=True)
    print(f"[INFO] Forward port from your local computer via: ssh -L {args.port}:127.0.0.1:{args.port} mmarzec@gabor", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

#python -m view_embeddings --eval-dir runs/vae/split7_run1_epochs600/eval --port 8050