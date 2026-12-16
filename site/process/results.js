// Quick analysis of a completed CampusFlow run, read entirely in the browser.
(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const MAX_GAP = 0.5;          // seconds; same rule the case pages use for paths and heatmaps
  const GRID_X = 96, GRID_Y = 54;
  const MOMENT_MERGE = 2;       // seconds; co-occupancy episodes closer than this are one moment
  const BIN = 10;               // seconds per activity bin
  const CLASSES = ['pedestrian', 'vehicle'];
  const COLOR = { pedestrian: '#2f9e44', vehicle: '#1c7ed6' };
  const RGB = { pedestrian: [47, 158, 68], vehicle: [28, 126, 214] };
  const LABEL = { pedestrian: 'Pedestrians', vehicle: 'Vehicles' };
  const view = { mode: 'paths', show: { pedestrian: true, vehicle: true } };
  let run = null;

  const esc = text => String(text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clock = seconds => { const s = Math.max(0, Math.round(seconds)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
  const status = text => { el('run-status').textContent = text; };

  function index(files) {
    // Map each file's name to the copy nearest the top of the chosen folder.
    const found = {};
    for (const file of files) {
      const parts = (file.webkitRelativePath || file.name).split('/');
      const name = parts[parts.length - 1];
      if (!found[name] || parts.length < found[name].depth) found[name] = { file, depth: parts.length };
    }
    return Object.fromEntries(Object.entries(found).map(([name, item]) => [name, item.file]));
  }

  function csv(text) {
    const [head, ...rows] = text.trim().split(/\r?\n/);
    const keys = head.split(',');
    return rows.filter(Boolean).map(row => Object.fromEntries(row.split(',').map((value, i) => [keys[i], value])));
  }

  async function sceneFrame(file, reference) {
    // One frame from a run video, used behind the paths and heatmap.
    const video = document.createElement('video');
    video.muted = true; video.preload = 'auto'; video.src = URL.createObjectURL(file);
    try {
      await new Promise((resolve, reject) => { video.onloadeddata = resolve; video.onerror = reject; });
      const target = Math.min(Math.max(reference || 0, 0), Math.max(0, video.duration - 0.1));
      await new Promise(resolve => { video.onseeked = resolve; video.currentTime = target; });
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth; canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      return canvas;
    } catch (_) {
      return null;
    } finally {
      URL.revokeObjectURL(video.src);
    }
  }

  function analyze(data, events, geometry) {
    const width = data.frame?.width || 1920, height = data.frame?.height || 1080;
    const paths = { pedestrian: [], vehicle: [] };
    const heat = { pedestrian: new Uint32Array(GRID_X * GRID_Y), vehicle: new Uint32Array(GRID_X * GRID_Y) };
    const tracks = { pedestrian: 0, vehicle: 0 };
    const cellW = width / GRID_X, cellH = height / GRID_Y, step = Math.min(cellW, cellH) / 3;
    for (const track of data.tracks || []) {
      const kind = track.class_name;
      if (!paths[kind]) continue;
      const points = (track.points || []).filter(p => p.observed);
      if (!points.length) continue;
      tracks[kind] += 1;
      const cells = new Set();
      const mark = (x, y) => {
        const cx = Math.floor(x / cellW), cy = Math.floor(y / cellH);
        if (cx >= 0 && cy >= 0 && cx < GRID_X && cy < GRID_Y) cells.add(cy * GRID_X + cx);
      };
      let line = [[points[0].x, points[0].y]];
      mark(points[0].x, points[0].y);
      for (let i = 1; i < points.length; i += 1) {
        const a = points[i - 1], b = points[i];
        if (b.timestamp_seconds - a.timestamp_seconds > MAX_GAP) {
          if (line.length > 1) paths[kind].push(line);
          line = [[b.x, b.y]]; mark(b.x, b.y); continue;
        }
        line.push([b.x, b.y]);
        const n = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / step));
        for (let k = 1; k <= n; k += 1) mark(a.x + (b.x - a.x) * k / n, a.y + (b.y - a.y) * k / n);
      }
      if (line.length > 1) paths[kind].push(line);
      for (const cell of cells) heat[kind][cell] += 1;
    }

    const perSecond = data.frame_activity_by_source_second || [];
    const bins = [];
    for (const row of perSecond) {
      const at = Math.floor(row.second / BIN);
      bins[at] ||= { start: at * BIN, frames: 0, pedestrian: 0, vehicle: 0 };
      bins[at].frames += row.frames || 0; bins[at].pedestrian += row.pedestrian || 0; bins[at].vehicle += row.vehicle || 0;
    }
    const activity = bins.filter(Boolean).map(b => ({ start: b.start, pedestrian: b.frames ? b.pedestrian / b.frames : 0, vehicle: b.frames ? b.vehicle / b.frames : 0 }));
    const duration = data.summary?.duration_seconds || (perSecond.length ? perSecond[perSecond.length - 1].second + 1 : 0);

    // Report vehicle and pedestrian gates only. Entry/exit lines are skipped, and a
    // gate is counted for its own class: its class restriction if it has one,
    // otherwise its name ("vehicle", "crosswalk", "pedestrian"), otherwise the
    // class that crossed it most.
    const lines = {};
    for (const gate of data.scene?.gates || data.scene?.lines || []) {
      const name = String(gate.name || gate.label || gate.id);
      if (/\b(enter|entry|exit|entrance)\b/i.test(name)) continue;
      const restricted = (gate.classes || gate.class_restriction || []).filter(c => CLASSES.includes(c));
      const counted = restricted.length ? restricted
        : /vehicle|car|road/i.test(name) ? ['vehicle']
        : /crosswalk|crossing|pedestrian|walk/i.test(name) ? ['pedestrian'] : null;
      lines[String(gate.id)] = { name, counted, pedestrian: { positive: 0, negative: 0 }, vehicle: { positive: 0, negative: 0 } };
    }
    for (const event of events || []) {
      const line = lines[event.line_id];
      // Current runs write negative_to_positive / positive_to_negative; older runs wrote positive / negative.
      const direction = { negative_to_positive: 'positive', positive_to_negative: 'negative' }[event.direction] || event.direction;
      if (line && (!line.counted || line.counted.includes(event.class_name)) && direction in (line[event.class_name] || {})) line[event.class_name][direction] += 1;
    }
    for (const line of Object.values(lines)) {
      if (line.counted) continue;
      const [p, v] = CLASSES.map(kind => line[kind].positive + line[kind].negative);
      line.counted = p === v ? CLASSES : [p > v ? 'pedestrian' : 'vehicle'];
    }

    const intersections = (geometry?.intersection_cooccupancy || []).map(area => {
      const moments = [];
      for (const episode of area.episodes || []) {
        const last = moments[moments.length - 1];
        if (last && episode.start_seconds - last.end <= MOMENT_MERGE) last.end = episode.end_seconds;
        else moments.push({ start: episode.start_seconds, end: episode.end_seconds });
      }
      return { name: area.area_name, fraction: area.cooccupancy_fraction, frames: area.cooccupancy_frames, moments };
    });

    return { width, height, paths, heat, tracks, activity, duration, lines: Object.values(lines), hasEvents: events !== null,
      intersections, crosswalk: geometry?.marked_crosswalk_use?.available ? geometry.marked_crosswalk_use : null,
      fps: data.pipeline_sample_fps || 10 };
  }

  function drawMap() {
    const canvas = el('run-map');
    if (!canvas || !run) return;
    const g = canvas.getContext('2d');
    g.clearRect(0, 0, canvas.width, canvas.height);
    if (run.frame) {
      g.filter = 'grayscale(0.5)'; g.globalAlpha = 0.6; g.drawImage(run.frame, 0, 0, canvas.width, canvas.height);
      g.filter = 'none'; g.globalAlpha = 1;
    } else {
      g.fillStyle = '#1d2b26'; g.fillRect(0, 0, canvas.width, canvas.height);
    }
    const scale = canvas.width / 1920;
    for (const kind of CLASSES) {
      if (!view.show[kind]) continue;
      if (view.mode === 'paths') {
        g.strokeStyle = COLOR[kind]; g.globalAlpha = kind === 'vehicle' ? 0.5 : 0.28; g.lineWidth = 2 * scale; g.lineJoin = 'round';
        for (const line of run.paths[kind]) {
          g.beginPath(); g.moveTo(line[0][0], line[0][1]);
          for (let i = 1; i < line.length; i += 1) g.lineTo(line[i][0], line[i][1]);
          g.stroke();
        }
        g.globalAlpha = 1;
      } else {
        const grid = run.heat[kind], max = Math.max(1, ...grid), cw = canvas.width / GRID_X, ch = canvas.height / GRID_Y;
        const [r, gr, b] = RGB[kind];
        for (let i = 0; i < grid.length; i += 1) {
          if (!grid[i]) continue;
          g.fillStyle = `rgba(${r},${gr},${b},${(0.15 + 0.8 * Math.log1p(grid[i]) / Math.log1p(max)).toFixed(3)})`;
          g.fillRect((i % GRID_X) * cw, Math.floor(i / GRID_X) * ch, cw + 0.5, ch + 0.5);
        }
      }
    }
    el('run-map-note').textContent = view.mode === 'paths'
      ? 'Each line is one tracked pedestrian or vehicle.'
      : 'Darker cells were passed through by more trajectories. Each class is scaled separately.';
  }

  function chart(activity) {
    if (!activity.length) return '<p class="fine">No activity data in this run.</p>';
    const W = 860, H = 230, L = 40, R = 12, T = 12, B = 32;
    const end = activity[activity.length - 1].start + BIN;
    const top = Math.max(1, ...activity.map(a => Math.max(a.pedestrian, a.vehicle)));
    const x = t => L + (W - L - R) * t / end, y = v => T + (H - T - B) * (1 - v / top);
    const poly = kind => activity.map(a => `${x(a.start + BIN / 2).toFixed(1)},${y(a[kind]).toFixed(1)}`).join(' ');
    const ticks = [];
    const every = end > 1200 ? 300 : end > 300 ? 60 : 30;
    for (let t = 0; t <= end; t += every) ticks.push(`<text x="${x(t)}" y="${H - 10}" text-anchor="middle">${clock(t)}</text>`);
    const yTicks = [0, top / 2, top].map(v => `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(v < 10 && v % 1 ? 1 : 0)}</text><line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="grid"/>`).join('');
    const hits = activity.map(a => `<rect x="${x(a.start)}" y="${T}" width="${x(BIN) - x(0)}" height="${H - T - B}"><title>${clock(a.start)} to ${clock(a.start + BIN)}: ${a.pedestrian.toFixed(1)} pedestrians, ${a.vehicle.toFixed(1)} vehicles</title></rect>`).join('');
    return `<svg class="run-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pedestrians and vehicles in view over time">${yTicks}${ticks.join('')}
      <polyline points="${poly('pedestrian')}" stroke="${COLOR.pedestrian}"/><polyline points="${poly('vehicle')}" stroke="${COLOR.vehicle}"/><g class="hits">${hits}</g></svg>
      <p class="legend"><span style="--c:${COLOR.pedestrian}">Pedestrians</span><span style="--c:${COLOR.vehicle}">Vehicles</span> Average number in view, in ${BIN}-second bins. Hover for values.</p>`;
  }

  function linesTable(lines) {
    if (!lines.length) return '<p class="fine">This run has no vehicle or pedestrian gates.</p>';
    const order = l => (l.counted.length === 1 && l.counted[0] === 'vehicle' ? 0 : 1);
    const rows = [...lines].sort((a, b) => order(a) - order(b)).flatMap(l => l.counted.map(kind => {
      const d = l[kind], total = d.positive + d.negative;
      return `<tr><td>${esc(l.name)}</td><td>${LABEL[kind]}</td><td>${total} <small>(${d.negative} one way / ${d.positive} the other)</small></td></tr>`;
    })).join('');
    return `<table class="file-table"><thead><tr><th>Line</th><th>Counted</th><th>Crossings</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  function render() {
    const r = run, total = r.lines.reduce((n, l) => n + l.counted.reduce((m, k) => m + l[k].positive + l[k].negative, 0), 0);
    const tiles = [['Video analyzed', clock(r.duration)], ['Pedestrian trajectories', r.tracks.pedestrian], ['Vehicle trajectories', r.tracks.vehicle]];
    if (r.hasEvents) tiles.push(['Line crossings', total]);
    let html = `<div class="run-tiles">${tiles.map(([k, v]) => `<div><strong>${v}</strong><span>${k}</span></div>`).join('')}</div>
      <h3>Movement patterns</h3>
      <div class="map-controls"><label><input type="radio" name="run-mode" value="paths" checked> Paths</label><label><input type="radio" name="run-mode" value="heatmap"> Heatmap</label>
      <span class="sep"></span><label><input type="checkbox" data-kind="pedestrian" checked> Pedestrians</label><label><input type="checkbox" data-kind="vehicle" checked> Vehicles</label></div>
      <canvas id="run-map" class="run-map" width="${r.width}" height="${r.height}"></canvas><p id="run-map-note" class="fine"></p>
      <h3>Activity over time</h3>${chart(r.activity)}`;
    if (r.hasEvents) html += `<h3>Line crossings</h3>${linesTable(r.lines)}`;
    if (r.crosswalk) {
      const c = r.crosswalk, n = c.marked + c.outside_marked, pct = v => n ? Math.round(100 * v / n) : 0;
      html += `<h3>Crosswalk use</h3><div class="run-tiles"><div><strong>${c.marked} <small>(${pct(c.marked)}%)</small></strong><span>Crossed inside the marked crosswalk</span></div><div><strong>${c.outside_marked} <small>(${pct(c.outside_marked)}%)</small></strong><span>Crossed outside it</span></div></div>`;
    }
    if (r.intersections.length) {
      html += '<h3>Pedestrians and vehicles in the intersection together</h3>' + r.intersections.map(a => `<div class="run-tiles"><div><strong>${a.fraction == null ? 'n/a' : (100 * a.fraction).toFixed(1) + '%'}</strong><span>of the video in ${esc(a.name)} (${(a.frames / r.fps).toFixed(1)} s)</span></div><div><strong>${a.moments.length}</strong><span>separate moments</span></div></div>
        ${a.moments.length ? `<p class="fine">Moments: ${a.moments.slice(0, 40).map(m => clock(m.start)).join(', ')}${a.moments.length > 40 ? ', …' : ''}</p>` : ''}`).join('');
    }
    if (!r.hasEvents && !r.intersections.length) html += '<p class="fine">Line crossings and intersection results appear when the run used a scene file.</p>';
    el('run-analysis').innerHTML = html;
    document.querySelectorAll('[name="run-mode"]').forEach(input => input.onchange = () => { view.mode = input.value; drawMap(); });
    document.querySelectorAll('.map-controls [data-kind]').forEach(input => input.onchange = () => { view.show[input.dataset.kind] = input.checked; drawMap(); });
    drawMap();
  }

  async function load(fileList) {
    const files = index([...fileList]);
    el('run-analysis').innerHTML = '';
    if (!files['trajectories.json']) return status('Could not find trajectories.json. Choose the whole run folder, or include that file.');
    try {
      status('Reading trajectories…');
      const data = JSON.parse(await files['trajectories.json'].text());
      if (!Array.isArray(data.tracks)) throw Error('trajectories.json has no tracks.');
      const events = files['line_events.csv'] ? csv(await files['line_events.csv'].text()) : null;
      const geometry = files['geometry_summary.json'] ? JSON.parse(await files['geometry_summary.json'].text()) : null;
      const manifest = files['run_manifest.json'] ? JSON.parse(await files['run_manifest.json'].text()) : null;
      data.pipeline_sample_fps = manifest?.sample_fps;
      run = analyze(data, events, geometry);
      run.frame = null;
      const start = manifest?.source_start_seconds || data.source_start_seconds || 0;
      run.reference = (manifest?.registration_reference_seconds ?? data.registration_reference_seconds ?? start) - start;
      render();
      const background = files['registered_video.mp4'] || files['tracking_overlay.mp4'];
      if (background) await setBackground(background);
      else status('Done. This folder has no registered_video.mp4, so the map has a plain background.');
    } catch (error) {
      status(`Could not read this run: ${error.message}`);
    }
  }

  async function setBackground(file) {
    status('Loading the scene…');
    run.frame = await sceneFrame(file, run.reference || 0);
    drawMap();
    status(run.frame ? 'Done.' : `Done. ${file.name} could not be read, so the map has a plain background.`);
  }

  el('run-folder').onchange = event => load(event.target.files);
  el('run-files').onchange = event => load(event.target.files);
})();
