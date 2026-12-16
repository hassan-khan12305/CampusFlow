'use strict';
const site = new URLSearchParams(location.search).get('site') === 'prospect' ? 'prospect' : 'mccosh';
document.querySelector(`.top nav a[href="case.html?site=${site}"]`)?.setAttribute('aria-current', 'page');
const root = document.body.dataset.root || '.';
const BIN_SECONDS = 10;
const COLORS = {p: '#25835f', v: '#b8622c'};

const $ = selector => document.querySelector(selector);
const fmt = (n, digits = 1) => Number(n).toLocaleString('en-US', {maximumFractionDigits: digits});
const pct = n => n === null || n === undefined ? 'n/a' : `${Math.round(n * 100)}%`;
const elapsed = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const duration = s => `${Math.floor(s / 60)} min ${Math.floor(s % 60)} sec`;

function clockFor(recording) {
  const start = Date.parse(recording?.start_utc);
  if (!Number.isFinite(start)) return null;
  return (seconds, options = {hour: 'numeric', minute: '2-digit', second: '2-digit'}) =>
    new Intl.DateTimeFormat('en-US', {timeZone: recording.display_time_zone, ...options}).format(new Date(start + seconds * 1000));
}

function binned(timeline) {
  const bins = new Map();
  for (const row of timeline) {
    const start = Math.floor(row.second / BIN_SECONDS) * BIN_SECONDS;
    const bin = bins.get(start) || {start, frames: 0, p: 0, v: 0};
    bin.frames += row.processed_frames;
    bin.p += row.pedestrian_observations;
    bin.v += row.vehicle_observations;
    bins.set(start, bin);
  }
  return [...bins.values()].map(b => ({start: b.start, p: b.frames ? b.p / b.frames : NaN, v: b.frames ? b.v / b.frames : NaN}));
}

function chart(points, clock) {
  const width = 900, height = 260, pad = {l: 42, r: 12, t: 16, b: 30};
  const max = Math.max(1, ...points.flatMap(b => [b.p, b.v]).filter(Number.isFinite));
  const step = (width - pad.l - pad.r) / points.length;
  const x = i => pad.l + (i + .5) * step, y = v => pad.t + (height - pad.t - pad.b) * (1 - v / max);
  const path = key => {
    let drawing = false;
    return points.map((b, i) => {
      if (!Number.isFinite(b[key])) { drawing = false; return ''; }
      const command = drawing ? 'L' : 'M';
      drawing = true;
      return `${command}${x(i).toFixed(1)},${y(b[key]).toFixed(1)}`;
    }).join(' ');
  };
  const label = s => clock ? clock(s, {hour: 'numeric', minute: '2-digit'}) : elapsed(s);
  const when = s => clock ? `${clock(s)} to ${clock(s + BIN_SECONDS)}` : `${elapsed(s)} to ${elapsed(s + BIN_SECONDS)}`;
  const hover = points.map((b, i) => `<rect class="bin" x="${pad.l + i * step}" y="${pad.t}" width="${step}" height="${height - pad.t - pad.b}" fill="transparent" data-x="${x(i)}" data-when="${when(b.start)}" data-p="${Number.isFinite(b.p) ? fmt(b.p) : ''}" data-v="${Number.isFinite(b.v) ? fmt(b.v) : ''}"/>`).join('');
  const last = points.length - 1;
  return `<svg class="timeline" viewBox="0 0 ${width} ${height}" role="img" aria-label="Mean observed pedestrians and vehicles per processed frame, in ${BIN_SECONDS}-second bins">
    <g stroke="#e2e9e2">${[0, .25, .5, .75, 1].map(q => `<line x1="${pad.l}" x2="${width - pad.r}" y1="${y(max * q)}" y2="${y(max * q)}"/>`).join('')}</g>
    <g fill="#5f7067" font-size="12"><text x="2" y="${pad.t + 4}">${fmt(max)}</text><text x="2" y="${height - pad.b + 4}">0</text>
    <text x="${pad.l}" y="${height - 6}">${label(points[0].start)}</text><text x="${width / 2}" y="${height - 6}" text-anchor="middle">${label(points[Math.floor(last / 2)].start)}</text><text x="${width - pad.r}" y="${height - 6}" text-anchor="end">${label(points[last].start)}</text></g>
    <path d="${path('p')}" fill="none" stroke="${COLORS.p}" stroke-width="2.5"/><path d="${path('v')}" fill="none" stroke="${COLORS.v}" stroke-width="2.5"/><line id="chart-guide" x1="0" x2="0" y1="${pad.t}" y2="${height - pad.b}" stroke="#20352e" stroke-width="1" stroke-dasharray="3 3" visibility="hidden"/>${hover}</svg><div id="chart-tip" class="chart-tip" hidden></div>`;
}

function sceneMap(data, assets) {
  const {frame, media} = data.analysis;
  const scene = media.scene ? `<img class="scene-photo" src="${assets}/${media.scene}" alt="">` : '';
  const layers = ['paths', 'concentration'].flatMap(view => ['pedestrian', 'vehicle'].map(name => `<img data-view="${view}" data-class="${name}" src="${assets}/${name}_${view}.png" alt="">`)).join('');
  return `<div class="chart-card"><div class="map-controls">
    <fieldset><legend>Show</legend><label><input type="radio" name="view" value="paths" checked> Paths</label><label><input type="radio" name="view" value="concentration"> Heatmap</label></fieldset>
    <fieldset><legend>Layers</legend><label><input type="checkbox" id="show-pedestrian" checked> <i style="background:${COLORS.p}"></i>Pedestrians</label><label><input type="checkbox" id="show-vehicle" checked> <i style="background:${COLORS.v}"></i>Vehicles</label></fieldset></div>
    <div class="scene-map" style="aspect-ratio:${frame.width}/${frame.height}" role="img" aria-label="Pedestrian and vehicle paths drawn over an overhead frame of the scene">${scene}${layers}</div><p class="section-note" id="map-note" aria-live="polite"></p></div>`;
}

function updateMap() {
  const view = $('input[name="view"]:checked').value;
  document.querySelectorAll('.scene-map img[data-view]').forEach(img => { img.hidden = img.dataset.view !== view || !$(`#show-${img.dataset.class}`).checked; });
  $('#map-note').textContent = view === 'paths' ? '' : 'Darker cells were passed through by more trajectories, so they show which paths and crossings were used most. Each class is scaled separately.';
}

function videoPlayer(media, assets) {
  if (!media.available) return `<section class="unavailable"><strong>No video here.</strong> ${media.message}</section>`;
  // Static files cannot be protected. These attributes only remove the browser's own download controls.
  return `<section class="section"><p class="eyebrow">VIDEO</p><h2 class="section-title">Watch what the model tracked</h2><div class="chart-card"><video id="case-video" src="${assets}/${media.video}" poster="${assets}/${media.poster}" controls controlslist="nodownload noremoteplayback" disablepictureinpicture disableremoteplayback playsinline muted preload="metadata" aria-label="Overhead recording with boxes and trails drawn around tracked pedestrians and vehicles"></video><p class="section-note" id="video-time"></p><p class="section-note">${media.message}</p></div></section>`;
}

function setUpVideo(analysis, clock) {
  const video = $('#case-video');
  if (!video) return;
  video.addEventListener('contextmenu', event => event.preventDefault());
  const showTime = () => {
    // The 10 fps playback file runs slightly shorter than the source recording.
    const length = video.duration || analysis.duration_seconds;
    const seconds = analysis.source_start_seconds + video.currentTime / length * analysis.duration_seconds;
    $('#video-time').textContent = clock ? `Local time in the recording: ${clock(seconds)}` : `Recording time: ${elapsed(seconds)}`;
  };
  ['loadedmetadata', 'timeupdate', 'seeked'].forEach(name => video.addEventListener(name, showTime));
  video.addEventListener('error', () => { $('#video-time').textContent = 'The video could not be loaded. The figures below still work.'; });
  showTime();
}

function setUpChart() {
  const svg = $('.timeline'), tip = $('#chart-tip'), guide = $('#chart-guide');
  if (!svg) return;
  const hide = () => { tip.hidden = true; guide.setAttribute('visibility', 'hidden'); };
  svg.querySelectorAll('.bin').forEach(bin => bin.addEventListener('mouseenter', () => {
    const {x, when, p, v} = bin.dataset;
    tip.innerHTML = `<strong>${when}</strong>${p ? `<span><i style="background:${COLORS.p}"></i>${p} pedestrians</span><span><i style="background:${COLORS.v}"></i>${v} vehicles</span>` : '<span>Not processed</span>'}`;
    guide.setAttribute('x1', x); guide.setAttribute('x2', x); guide.setAttribute('visibility', 'visible');
    const box = svg.getBoundingClientRect(), left = x / svg.viewBox.baseVal.width * box.width;
    tip.hidden = false;
    tip.style.left = `${Math.min(Math.max(left, tip.offsetWidth / 2), box.width - tip.offsetWidth / 2)}px`;
  }));
  svg.addEventListener('mouseleave', hide);
}

const capital = text => text.charAt(0).toUpperCase() + text.slice(1);

function analysisTable(rows) {
  const order = row => (row.class_name === 'vehicle' ? 0 : 1);
  const body = [...rows].sort((a, b) => order(a) - order(b) || a.name.localeCompare(b.name) || a.image_direction.localeCompare(b.image_direction))
    .map(row => `<tr><td>${row.name}</td><td>${row.class_name === 'vehicle' ? 'Vehicles' : 'Pedestrians'}</td><td>${capital(row.image_direction)}</td><td>${row.passes}</td></tr>`).join('');
  return `<div class="table-card"><table class="line-table"><thead><tr><th>Line</th><th>Counted</th><th>Direction in video</th><th>Crossings</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

function crosswalkUse(use, frame, assets, scene) {
  if (!use.available) return '';
  const total = use.marked + use.outside_marked, share = n => total ? `${Math.round(n / total * 100)}%` : '';
  const lines = (use.study_lines || []).map(l => `<line x1="${l.points[0][0]}" y1="${l.points[0][1]}" x2="${l.points[1][0]}" y2="${l.points[1][1]}" stroke="#20352e" stroke-width="4" stroke-dasharray="14 9"/>`).join('');
  return `<h3 class="sub-title">Crossing inside and outside the marked crosswalks</h3>
    <div class="metrics two"><div class="metric"><strong style="color:#1a8f64">${use.marked} <small>(${share(use.marked)})</small></strong><span>pedestrian road crossings inside a marked crosswalk</span></div><div class="metric"><strong style="color:#c8681c">${use.outside_marked} <small>(${share(use.outside_marked)})</small></strong><span>pedestrian road crossings outside a marked crosswalk</span></div></div>
    <div class="chart-card"><p class="legend"><i style="background:#1fb57f"></i>Inside marked crosswalk <i style="background:#f08a2c"></i>Outside marked crosswalk <i style="background:#20352e"></i>Counting line</p><div class="scene-map" style="aspect-ratio:${frame.width}/${frame.height}" role="img" aria-label="Pedestrian paths in the roadway, colored by whether they were inside a marked crosswalk">${scene ? `<img class="scene-photo" src="${assets}/${scene}" alt="">` : ''}<img src="${assets}/crosswalk_paths.png" alt=""><svg viewBox="0 0 ${frame.width} ${frame.height}" aria-hidden="true">${lines}</svg></div><p class="section-note">A crossing is counted each time a pedestrian crosses the dashed line down the middle of the road. It counts as inside when that point is in a marked crosswalk.${use.uncertain ? ` ${use.uncertain} crossing${use.uncertain > 1 ? 's' : ''} right at a crosswalk edge ${use.uncertain > 1 ? 'were' : 'was'} left out.` : ''}</p></div>`;
}

function intersectionShare(metrics, fps, clock, hasVideo) {
  const areas = metrics.intersection_cooccupancy || [];
  if (!areas.length) return '';
  const label = seconds => clock ? clock(seconds) : elapsed(seconds);
  return areas.map(area => {
    // One event is often split by a frame or two without a detection; join pieces under 2 s apart.
    const moments = [];
    for (const e of area.episodes) {
      const last = moments[moments.length - 1];
      if (last && e.start_seconds - last.end_seconds <= 2) { last.end_seconds = e.end_seconds; last.duration_seconds = e.end_seconds - last.start_seconds; }
      else moments.push({...e});
    }
    const times = moments.map(e => {
      const text = `${label(e.start_seconds)} <small>${fmt(e.duration_seconds)} s</small>`;
      return hasVideo ? `<button type="button" class="moment" data-seek="${e.start_seconds}">${text}</button>` : `<span class="moment">${text}</span>`;
    }).join('');
    return `<h3 class="sub-title">Pedestrians and vehicles in the intersection together</h3><div class="metrics two">
      <div class="metric"><strong>${pct(area.cooccupancy_fraction)}</strong><span>of the recording had at least one pedestrian and one vehicle in the intersection at the same time: ${fmt(area.cooccupancy_frames / fps)} seconds in total, across ${moments.length} separate moments.</span></div>
      <div class="metric moments-card"><span class="moments-head">${hasVideo ? 'Click a time to watch it in the video above' : 'When it happened'}</span><div class="moments">${times}</div></div></div>`;
  }).join('');
}

function setUpMoments(analysis) {
  const video = $('#case-video');
  if (!video) return;
  document.querySelectorAll('[data-seek]').forEach(button => button.addEventListener('click', () => {
    // Same mapping as the time readout: the playback file is slightly shorter than the recording.
    const length = video.duration || analysis.duration_seconds;
    const offset = Math.max(0, Number(button.dataset.seek) - 2 - analysis.source_start_seconds);
    video.currentTime = offset / analysis.duration_seconds * length;
    video.scrollIntoView({behavior: 'smooth', block: 'center'});
    video.play().catch(() => {});
  }));
}

function evaluationTable(evaluation) {
  const rows = Object.entries(evaluation.metrics).map(([name, m]) => `<tr><td>${name === 'vehicle' ? 'Vehicles' : name === 'pedestrian' ? 'Pedestrians' : capital(name)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${m.tp + m.fn}</td></tr>`).join('');
  return `<div class="table-card"><table class="line-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>Labelled objects</th></tr></thead><tbody>${rows}</tbody></table></div><p class="section-note">Recall is the share of hand-labelled objects this run found; precision is the share of its boxes that matched a label.</p>`;
}

function render(data) {
  const a = data.analysis, clock = clockFor(a.recording), assets = `${root}/assets/cases/${site}`;
  const when = clock ? `${clock(a.source_start_seconds, {dateStyle: 'long'})}, ${clock(a.source_start_seconds, {hour: 'numeric', minute: '2-digit'})} to ${clock(a.source_end_seconds, {hour: 'numeric', minute: '2-digit', timeZoneName: 'short'})}` : 'Recording time unavailable';
  document.title = `${data.title} | CampusFlow`;
  $('#case').innerHTML = `
    <section class="case-head"><p class="eyebrow">PRINCETON CASE STUDY</p><h1>${data.title}</h1><p>${data.description}</p><p>${when}</p><span class="tag">${duration(a.duration_seconds)} analyzed · ${fmt(a.activity.processed_frames)} processed frames · ${a.sample_fps} fps</span></section>
    ${videoPlayer(a.media, assets)}
    <section class="metrics two"><div class="metric"><strong>${fmt(a.activity.mean_pedestrians_per_processed_frame)}</strong><span>mean observed pedestrians per processed frame</span></div><div class="metric"><strong>${fmt(a.activity.mean_vehicles_per_processed_frame)}</strong><span>mean observed vehicles per processed frame, including any that are stopped</span></div></section>
    <section class="section"><p class="eyebrow">MOVEMENT PATTERNS</p><h2 class="section-title">How did people and vehicles move?</h2>${sceneMap(data, assets)}</section>
    <section class="section"><p class="eyebrow">ACTIVITY</p><h2 class="section-title">When was the scene most active?</h2><p class="section-note">Average number of observed pedestrians and vehicles per processed frame, in ${BIN_SECONDS}-second bins. Hover over the chart to see each period.</p><div class="chart-card chart-wrap"><p class="legend"><i style="background:${COLORS.p}"></i>Pedestrians <i style="background:${COLORS.v}"></i>Vehicles</p>${chart(binned(a.timeline), clock)}</div></section>
    <section class="section"><p class="eyebrow">ANALYSIS</p><h2 class="section-title">Where did people and vehicles cross?</h2><h3 class="sub-title">Line crossings</h3>${analysisTable(a.analysis_lines)}${crosswalkUse(a.crosswalk_use, a.frame, assets, a.media.scene)}${intersectionShare(data.geometry.metrics, a.sample_fps, clock, a.media.available)}</section>
    <section class="section"><p class="eyebrow">MODEL PERFORMANCE</p><h2 class="section-title">How accurate was the model?</h2>${evaluationTable(data.evaluation)}</section>
    <section class="section limits"><p class="eyebrow">LIMITATIONS</p><ul>${data.limitations.map(item => `<li>${item}</li>`).join('')}</ul></section>`;
  document.querySelectorAll('.map-controls input').forEach(input => input.addEventListener('change', updateMap));
  updateMap();
  setUpVideo(a, clock);
  setUpChart();
  setUpMoments(a);
}

fetch(`${root}/data/cases/${site}.json`)
  .then(response => { if (!response.ok) throw Error('case data unavailable'); return response.json(); })
  .then(render)
  .catch(error => { $('#case').innerHTML = '<p class="unavailable"></p>'; $('#case p').textContent = `Could not load this case study: ${error.message}`; });
