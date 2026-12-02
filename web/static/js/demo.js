// Live demo client: examples, prompt parsing preview, voice input, image/video jobs and result rendering.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  // A browser may still hold an older copy of the page next to this newer script: reload it once from the server.
  if (!$('cancel-job') || !$('live-free')) {
    if (!sessionStorage.getItem('reloaded-for-update')) {
      sessionStorage.setItem('reloaded-for-update', '1');
      location.replace(location.pathname + '?fresh=' + Date.now());
    }
    return;
  }
  sessionStorage.removeItem('reloaded-for-update');
  const main = document.querySelector('.demo');
  const state = { mode: 'image', example: null, file: null, examples: { images: [], videos: [] }, busy: false, job: null };
  const PALETTE = (i) => `hsl(${(i * 0.61803398875 * 360) % 360} 85% 50%)`;   // same hue sequence as the overlays

  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  async function api(path, options = {}) {
    const res = await fetch(path, options);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `${res.status} ${res.statusText}`);
    return body;
  }

  // ---------------------------------------------------------------- status
  async function refreshStatus() {
    const el = $('status');
    try {
      const s = await api('/api/status');
      const where = s.gpu ? s.gpu.replace('NVIDIA GeForce ', '') : 'CPU';
      const busy = s.running || s.queue;
      el.className = 'status ' + (busy ? 'busy' : 'ok');
      $('status-text').textContent = busy ? `${where} · working` : `${where} · ready`;
    } catch (e) {
      el.className = 'status down';
      $('status-text').textContent = 'Server not reachable';
    }
  }

  // ---------------------------------------------------------------- mode + examples
  function setMode(mode) {
    state.mode = mode;
    main.dataset.mode = mode;
    document.querySelectorAll('[data-mode]').forEach((b) => {
      const on = b.dataset.mode === mode;
      b.classList.toggle('on', on);
      b.setAttribute('aria-selected', on);
    });
    $('file').accept = mode === 'image' ? 'image/*' : 'video/*';
    clearFile();
    resetResult();                                   // an image result does not belong under Video, and vice versa
    const live = mode === 'live';
    $('live').hidden = !live;
    if (live) {
      ['empty', 'output', 'progress'].forEach((id) => { $(id).hidden = true; });
      fillLiveClips();
      liveSuggestions();
      updateLiveButton();
    } else {
      stopLive();
      if ($('output').hidden && $('progress').hidden) $('empty').hidden = false;
      renderExamples();
    }
  }

  function renderExamples() {
    const list = state.mode === 'image' ? state.examples.images : state.examples.videos;
    const box = $('examples');
    if (!list.length) {
      box.innerHTML = `<p class="none">No ${state.mode} examples on this machine — upload one below.</p>`;
      selectExample(null);
      return;
    }
    box.innerHTML = list.map((ex, i) => {
      const media = state.mode === 'image'
        ? `<img src="${esc(ex.url)}" alt="" loading="lazy">`
        : `<video src="${esc(ex.url)}#t=0.5" muted preload="metadata"></video>`;
      const badge = ex.showcase ? '<em class="badge" title="Shows the self-correcting second pass">self-correction</em>' : '';
      return `<button type="button" class="example" data-i="${i}" aria-pressed="false" title="${esc(ex.showcase || ex.note || ex.file)}">${media}${badge}<span>${esc(ex.file.replace(/\.[^.]+$/, '').replace(/_/g, ' '))}</span></button>`;
    }).join('');
    box.querySelectorAll('.example').forEach((b) => b.addEventListener('click', () => {
      selectExample(list[+b.dataset.i], b);
      showInput(list[+b.dataset.i].url);
    }));
    selectExample(list[0], box.querySelector('.example'));
  }

  // A newly chosen example or upload replaces the previous result: the viewer shows the new input as
  // "Original" until Annotate is pressed. While a job runs, the progress view is left alone.
  let inputUrl = null;
  function showInput(src) {
    if (state.busy || !src) return;
    $('empty').hidden = true;
    $('output').hidden = false;
    $('output').classList.add('preview');
    $('view-toggle').hidden = true;
    $('viewer').classList.remove('pair-view');
    $('viewer').innerHTML = state.mode === 'image'
      ? `<img src="${esc(src)}" alt="Selected image">`
      : `<figure class="clip"><video src="${esc(src)}" controls muted loop playsinline></video></figure>`;
    $('meta').textContent = 'Original · write a prompt and press Annotate';
  }

  function resetResult() {
    if (state.busy) return;
    $('output').hidden = true;
    $('output').classList.remove('preview');
    $('viewer').innerHTML = '';
    if (state.mode !== 'live') $('empty').hidden = false;
  }

  function selectExample(ex, button) {
    state.example = ex;
    document.querySelectorAll('.example').forEach((b) => b.setAttribute('aria-pressed', b === button));
    $('showcase').textContent = ex && ex.showcase ? ex.showcase : '';
    $('showcase').hidden = !(ex && ex.showcase);
    if (ex && state.mode === 'video') {
      [['seconds', ex.seconds || 4], ['stride', ex.stride || 2]].forEach(([id, value]) => {
        $(id).value = value; $(id + '-out').textContent = value;
      });
      if (ex.showcase) $('selfcorrect').checked = true;
    }
    if (ex) { clearFile(); showSuggestions(ex.prompts); if (!$('prompt').value.trim() || $('prompt').dataset.auto) setPrompt(ex.prompts[0] || '', true); }
  }

  function showSuggestions(prompts) {
    $('suggest').innerHTML = (prompts || []).map((p) => `<button type="button" class="chip">${esc(p)}</button>`).join('');
    $('suggest').querySelectorAll('.chip').forEach((c) => c.addEventListener('click', () => setPrompt(c.textContent, false)));
  }

  // ---------------------------------------------------------------- upload
  function setFile(file) {
    if (!file) return;
    const want = state.mode === 'image' ? 'image/' : 'video/';
    const ext = (file.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    const known = state.mode === 'image' ? ['.jpg', '.jpeg', '.png', '.webp', '.bmp'] : ['.mp4', '.mov', '.avi', '.mkv', '.webm'];
    // Some browsers give .mkv and similar files no MIME type, so the extension also counts.
    if (!file.type.startsWith(want) && !known.includes(ext)) {
      showError(`That is not ${state.mode === 'image' ? 'an image' : 'a video'} file.`);
      return;
    }
    state.file = file;
    state.example = null;
    document.querySelectorAll('.example').forEach((b) => b.setAttribute('aria-pressed', 'false'));
    $('drop').classList.add('has-file');
    $('drop-text').textContent = `${file.name} · ${(file.size / 1048576).toFixed(1)} MB`;
    showSuggestions([]);
    if (inputUrl) URL.revokeObjectURL(inputUrl);
    inputUrl = URL.createObjectURL(file);
    showInput(inputUrl);
  }

  function clearFile() {
    state.file = null;
    $('file').value = '';
    $('drop').classList.remove('has-file');
    $('drop-text').innerHTML = 'Upload your own <span class="muted">— or drop a file here</span>';
  }

  // ---------------------------------------------------------------- prompt preview
  let parseTimer = null;
  function setPrompt(text, auto) {
    $('prompt').value = text;
    if (auto) $('prompt').dataset.auto = '1'; else delete $('prompt').dataset.auto;
    schedulePreview();
  }

  function schedulePreview() {
    clearTimeout(parseTimer);
    parseTimer = setTimeout(preview, 250);
  }

  let previewSeq = 0;
  async function preview() {
    const text = $('prompt').value.trim();
    const box = $('understood');
    const seq = ++previewSeq;                      // ignore replies that arrive after a newer request
    if (!text) { box.innerHTML = ''; return; }
    try {
      const r = await api('/api/parse', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: text }) });
      if (seq === previewSeq) box.innerHTML = renderUnderstood(r.requests);
    } catch (e) {
      if (seq === previewSeq) box.innerHTML = `<span class="err">${esc(e.message)}</span>`;
    }
  }

  function renderUnderstood(requests) {
    return requests.map((q) => {
      const t = [];
      if (q.species) t.push(`<span class="tok sp">species: ${esc(q.species)}</span><span class="tok">tracked as ${esc(q.tracked_as)}</span>`);
      else t.push(`<span class="tok obj">${esc(q.object)}</span>`);
      if (q.colors.length && !q.species) t.push(`<span class="tok">${esc(q.colors.join(q.color_mode === 'all' ? ' + ' : ' or '))}</span>`);
      t.push(`<span class="tok">${q.quantity ? 'count ' + q.quantity : 'all'}</span>`);
      if (q.selection !== 'confidence') t.push(`<span class="tok">${esc(q.selection)}</span>`);
      return `<div class="req">${t.join('')}</div>`;
    }).join('');
  }

  // ---------------------------------------------------------------- voice
  let recorder = null, chunks = [];
  async function toggleMic() {
    const mic = $('mic');
    if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
    if (!navigator.mediaDevices || !window.MediaRecorder) { showError('This browser cannot record audio.'); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        mic.classList.remove('recording');
        mic.classList.add('working');
        mic.setAttribute('aria-label', 'Transcribing…');
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
          const form = new FormData();
          form.append('audio', blob, 'prompt.' + (blob.type.includes('ogg') ? 'ogg' : 'webm'));
          const r = await api('/api/transcribe', { method: 'POST', body: form });
          setPrompt(r.text.replace(/[.!?]+$/, ''), false);
        } catch (e) {
          showError('Transcription failed: ' + e.message);
        } finally {
          mic.classList.remove('working');
          mic.setAttribute('aria-label', 'Record the prompt with your microphone');
        }
      };
      recorder.start();
      mic.classList.add('recording');
      mic.setAttribute('aria-label', 'Stop recording');
      showError('');
    } catch (e) {
      showError('Microphone not available: ' + e.message);
    }
  }

  // ---------------------------------------------------------------- run
  function showError(message) { $('form-error').textContent = message || ''; }

  function setBusy(busy) {
    state.busy = busy;
    $('run').disabled = busy;
    $('run').firstChild.textContent = busy ? 'Working… ' : 'Annotate ';
  }

  let timer = null;
  function startProgress(message, indeterminate) {
    $('empty').hidden = true;
    $('output').hidden = true;
    $('progress').hidden = false;
    $('progress').classList.toggle('indeterminate', !!indeterminate);
    $('progress-fill').style.width = '0';
    $('progress-msg').textContent = message;
    const t0 = Date.now();
    clearInterval(timer);
    timer = setInterval(() => { $('progress-time').textContent = `${Math.round((Date.now() - t0) / 1000)} s`; }, 500);
  }
  function stopProgress() { clearInterval(timer); $('progress').hidden = true; }

  async function run(event) {
    event.preventDefault();
    if (state.mode === 'live') { if (live.running) stopLive(); else startLive(); return; }   // Ctrl+Enter in live mode
    if (state.busy) return;
    const prompt = $('prompt').value.trim();
    if (!prompt) { showError('Write or speak a prompt first.'); $('prompt').focus(); return; }
    if (!state.file && !state.example) { showError(`Choose an example ${state.mode} or upload one.`); return; }
    showError('');
    const form = new FormData();
    form.append('prompt', prompt);
    if (state.file) form.append('file', state.file); else form.append('example', state.example.file);
    setBusy(true);
    try {
      if (state.mode === 'image') {
        form.append('detector', $('detector').value);
        form.append('box_threshold', $('threshold').value);
        startProgress('Detecting, segmenting and checking colours', true);
        const r = await api('/api/annotate/image', { method: 'POST', body: form });
        stopProgress();
        renderImage(r);
      } else {
        form.append('seconds', $('seconds').value);
        form.append('stride', $('stride').value);
        form.append('self_correct', $('selfcorrect').checked);
        startProgress('Waiting for the GPU', false);
        const { job } = await api('/api/annotate/video', { method: 'POST', body: form });
        state.job = job;
        $('cancel-job').hidden = false;
        const r = await poll(job);
        stopProgress();
        renderVideo(r);
      }
    } catch (e) {
      stopProgress();
      $('empty').hidden = false;
      showError(/cancelled/i.test(e.message) ? 'Cancelled. The GPU is free again.' : e.message);
    } finally {
      state.job = null;
      $('cancel-job').hidden = true;
      $('cancel-job').disabled = false;
      setBusy(false);
      refreshStatus();
    }
  }

  // Cancel: the server stops the job at its next frame (during self-correction, when that pass ends).
  function cancelJobs(id) {
    const form = new FormData();
    if (id) form.append('job', id);
    return api('/api/jobs/cancel', { method: 'POST', body: form });
  }
  $('cancel-job').addEventListener('click', async () => {
    if (!state.job) return;
    $('cancel-job').disabled = true;
    $('progress-msg').textContent = 'Cancelling…';
    try { await cancelJobs(state.job); } catch (e) { showError(e.message); }
  });
  // Closing or reloading the page cancels its own running video job, so it does not keep the GPU busy.
  window.addEventListener('pagehide', () => {
    if (!state.job) return;
    const form = new FormData();
    form.append('job', state.job);
    navigator.sendBeacon('/api/jobs/cancel', form);
  });

  // Long video jobs: tolerate a few failed status requests (Wi-Fi blip, busy server) before giving up.
  async function poll(id) {
    let failures = 0;
    for (;;) {
      let j;
      try {
        j = await api(`/api/jobs/${id}`);
        failures = 0;
      } catch (e) {
        if (++failures > 5 || /Unknown job/.test(e.message)) throw e;
        await new Promise((r) => setTimeout(r, 2000));
        continue;
      }
      $('progress-msg').textContent = j.message;
      $('progress-fill').style.width = `${Math.round(j.progress * 100)}%`;
      if (j.state === 'done') return j.result;
      if (j.state === 'failed') throw new Error(j.error || 'The job failed.');
      if (j.state === 'cancelled') throw new Error('Cancelled');
      await new Promise((r) => setTimeout(r, 1000));
    }
  }

  // ---------------------------------------------------------------- render
  function understoodBlock(rows) {
    return `<div class="understood" style="margin:0">${renderUnderstood(rows)}</div>`;
  }

  function downloads(items) {
    $('downloads').innerHTML = items.filter((d) => d.href)
      .map((d) => `<a class="btn secondary small" href="${esc(d.href)}" download>${esc(d.label)}</a>`).join('');
  }

  // Segmented view switch above the viewer: views = [[id, label], ...], draw(id) fills the viewer.
  function setViews(views, draw) {
    const box = $('view-toggle');
    box.hidden = views.length < 2;
    box.innerHTML = views.map(([id, label]) => `<button type="button" data-view="${id}">${esc(label)}</button>`).join('');
    const show = (id) => {
      draw(id);
      box.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.view === id));
    };
    box.querySelectorAll('button').forEach((b) => { b.onclick = () => show(b.dataset.view); });
    show(views[0][0]);
  }

  function renderImage(r) {
    $('output').hidden = false;
    $('output').classList.remove('preview');
    setViews([['annotated', 'Annotated'], ['input', 'Original']], (which) => {
      $('viewer').innerHTML = `<img src="${esc(which === 'input' ? r.input_url : r.image_url)}?v=${Date.now()}" alt="${which === 'input' ? 'Original image' : 'Annotated image'}">`;
    });
    $('meta').textContent = `${r.objects.length} object${r.objects.length === 1 ? '' : 's'} · ${r.seconds} s · ${r.device}`;
    $('out-understood').innerHTML = understoodBlock(r.understood);
    $('objects-title').textContent = 'Objects';
    $('objects').innerHTML = r.objects.length
      ? '<thead><tr><th>#</th><th>Label</th><th class="num">Score</th><th>Colour evidence</th></tr></thead><tbody>' +
        r.objects.map((o, i) => `<tr><td><span class="swatch" style="background:${PALETTE(i)}"></span>${o.n}</td><td>${esc(o.label)}</td><td class="num">${o.score.toFixed(2)}</td><td class="mono" style="font-size:12px">${esc(Object.entries(o.colour_evidence).map(([c, e]) => `${c}: ${e.join(', ') || '—'}`).join('; ') || '—')}</td></tr>`).join('') + '</tbody>'
      : '<tbody><tr><td class="empty-note">No matches — try the plain object name or a lower threshold.</td></tr></tbody>';
    $('log-title').textContent = 'Per request';
    $('log').innerHTML = r.requests.map((q) => `<p class="req-result"><b>${esc(q.label)}</b>: ${q.accepted_instances} found` +
      (q.rejected_category ? `, ${q.rejected_category} rejected as a different kind of object` : '') +
      (q.rejected_color ? `, ${q.rejected_color} rejected by the colour check` : '') +
      (q.quantity_shortfall ? ` (asked for ${q.requested_quantity})` : '') + '</p>').join('');
    downloads([{ href: r.zip_url, label: 'ZIP · COCO + YOLO + masks' }, { href: r.image_url, label: 'Annotated PNG' }]);
  }

  const LOG_TEXT = {
    backward: 'tracked back in time', gap_filled: 'followed through a gap', overlap_trimmed: 'mask trimmed',
    overlap_removed: 'duplicate mask removed', merge: 'IDs merged', rejected: 'not the object',
    color_rejected: 'colour not seen', species_rejected: 'other species', not_selected: 'not selected',
  };

  // The log has one entry per frame for some repairs; show each distinct repair once with a count.
  function groupLog(log) {
    const groups = new Map();
    log.forEach((e) => {
      const key = [e.type, e.track, e.merged, e.kept, e.reason].join('|');
      if (groups.has(key)) groups.get(key).n += 1; else groups.set(key, { e, n: 1 });
    });
    return [...groups.values()];
  }

  // Keep the before/after players on the same frame: the second follows the first.
  function syncPair([lead, follow]) {
    follow.controls = false;
    const align = () => { if (Math.abs(follow.currentTime - lead.currentTime) > 0.08) follow.currentTime = lead.currentTime; };
    lead.addEventListener('play', () => { align(); follow.play().catch(() => {}); });
    lead.addEventListener('pause', () => { follow.pause(); align(); });
    lead.addEventListener('seeked', align);
    lead.addEventListener('timeupdate', align);
  }

  function renderVideo(r) {
    $('output').hidden = false;
    $('output').classList.remove('preview');
    const v = Date.now();
    const player = (src, label) => `<figure class="clip"><video src="${esc(src)}?v=${v}" controls autoplay muted loop playsinline></video>` +
      (label ? `<figcaption>${label}</figcaption>` : '') + '</figure>';
    const views = r.raw_video_url
      ? [['after', 'After self-correction'], ['before', 'Before (single pass)'], ['both', 'Side by side']]
      : [['after', 'Annotated']];
    setViews(views, (which) => {
      const viewer = $('viewer');
      viewer.classList.toggle('pair-view', which === 'both');
      if (which === 'both') {
        viewer.innerHTML = player(r.raw_video_url, `Before · ${r.raw_tracks} track${r.raw_tracks === 1 ? '' : 's'}`) +
                           player(r.video_url, `After · ${r.tracks.length} track${r.tracks.length === 1 ? '' : 's'}`);
        syncPair(viewer.querySelectorAll('video'));
      } else {
        viewer.innerHTML = player(which === 'before' ? r.raw_video_url : r.video_url, '');
      }
    });
    $('meta').textContent = `${r.tracks.length} track${r.tracks.length === 1 ? '' : 's'}` +
      (r.raw_video_url ? ` (single pass: ${r.raw_tracks})` : '') + ` · ${r.processed_frames} frames · took ${Math.round(r.seconds)} s`;
    $('out-understood').innerHTML = understoodBlock(r.understood);
    $('objects-title').textContent = 'Tracks';
    $('objects').innerHTML = r.tracks.length
      ? '<thead><tr><th>ID</th><th>Label</th><th class="num">Visible in</th></tr></thead><tbody>' +
        r.tracks.map((t) => `<tr><td><span class="swatch" style="background:${PALETTE(t.id)}"></span>#${t.id}</td><td>${esc(t.label)}</td><td class="num">${t.visible_frames} / ${r.processed_frames}</td></tr>`).join('') + '</tbody>'
      : '<tbody><tr><td class="empty-note">Nothing kept for this prompt.</td></tr></tbody>';
    $('log-title').textContent = r.self_corrected ? 'Self-correction' : 'Self-correction (off)';
    const summary = Object.entries(r.correction_summary || {});
    $('log').innerHTML = !r.self_corrected ? '<p class="empty-note">Single-pass run.</p>'
      : (summary.length ? `<div class="summary-tags">${summary.map(([k, v]) => `<span class="tok">${esc(LOG_TEXT[k] || k)} × ${v}</span>`).join('')}</div>` : '<p class="empty-note">No corrections were needed.</p>') +
        (r.correction_log.length ? '<ul class="log">' + groupLog(r.correction_log).map(({ e, n }) => {
          const rm = ['rejected', 'color_rejected', 'species_rejected', 'overlap_removed'].includes(e.type);
          const who = e.track != null ? `#${e.track} ` : (e.merged != null ? `#${e.merged} → #${e.kept} ` : '');
          const times = n > 1 ? ` <span class="mono muted">(${n} frames)</span>` : '';
          return `<li><span class="kind ${rm ? 'rm' : ''}">${esc(LOG_TEXT[e.type] || e.type)}</span><span>${esc(who)}${esc(e.reason || '')}${times}</span></li>`;
        }).join('') + '</ul>' : '');
    downloads([{ href: r.zip_url, label: 'ZIP · COCO + YOLO + log' }, { href: r.video_url, label: 'Annotated MP4' }]);
  }

  // ---------------------------------------------------------------- live mode
  // The browser sends one frame at a time (the next one as soon as the answer arrives), so the frame rate adapts
  // to the GPU; outlines are drawn on a canvas over the playing video.
  const live = { running: false, source: 'camera', stream: null, last: null, prev: [], nextId: 1, ema: null, frames: 0 };
  const LIVE_COLOURS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#ffe119', '#469990'];
  const CAMERA_PROMPTS = ['pen', 'cup', 'phone', 'bottle', 'person', 'white paper'];
  const LIVE_SIDE = 640;                                   // frames are sent at most 640 px wide: faster, enough detail

  function fillLiveClips() {
    const select = $('live-clip');
    if (select.options.length || !state.examples.videos.length) return;
    select.innerHTML = state.examples.videos.map((v) => `<option value="${esc(v.url)}" data-prompt="${esc(v.prompts[0] || '')}">${esc(v.file.replace(/\.[^.]+$/, '').replace(/_/g, ' '))}</option>`).join('');
  }

  function liveSuggestions() {
    const option = $('live-clip').selectedOptions[0];
    const clip = option && state.examples.videos.find((v) => v.url === option.value);
    showSuggestions(live.source === 'camera' ? CAMERA_PROMPTS : (clip ? clip.prompts : []));
  }

  function updateLiveButton() {
    const button = $('live-btn');
    button.classList.toggle('stop', live.running);
    button.textContent = live.running ? 'Stop' : (live.source === 'camera' ? 'Start camera' : 'Start live feed');
  }

  function liveState(kind, text, canFree) {
    $('live-state').className = 'live-state ' + kind;
    $('live-state-text').textContent = text;
    $('live-free').hidden = !canFree;
  }

  async function startLive() {
    const video = $('live-video');
    showError('');
    try {
      if (live.source === 'camera') {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          throw new Error('this browser cannot open a camera here (it needs localhost or an https link)');
        }
        live.stream = await navigator.mediaDevices.getUserMedia({ audio: false,
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' } });
        video.removeAttribute('src');
        video.srcObject = live.stream;
        video.loop = false;
      } else {
        const option = $('live-clip').selectedOptions[0];
        if (!option) throw new Error('no example videos on this machine');
        video.srcObject = null;
        video.src = option.value;
        video.loop = true;
        if (!$('prompt').value.trim() && option.dataset.prompt) setPrompt(option.dataset.prompt, true);
      }
      await video.play();
    } catch (e) {
      stopLive();
      showError((live.source === 'camera' ? 'Camera not available: ' : 'Could not play the video: ') + e.message);
      return;
    }
    Object.assign(live, { running: true, last: null, prev: [], nextId: 1, ema: null, frames: 0 });
    $('stage-empty').hidden = true;
    updateLiveButton();
    liveLoop();
  }

  function stopLive() {
    live.running = false;
    if (live.stream) { live.stream.getTracks().forEach((t) => t.stop()); live.stream = null; }
    const video = $('live-video');
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    live.last = null;
    drawLive();
    $('stage-empty').hidden = false;
    $('live-objects').innerHTML = '';
    $('live-stats').textContent = '';
    liveState('', 'Stopped');
    updateLiveButton();
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function liveLoop() {
    const video = $('live-video');
    const grab = document.createElement('canvas');
    while (live.running) {
      if (video.readyState < 2 || !video.videoWidth) { await sleep(100); continue; }
      const prompt = $('prompt').value.trim();
      if (!prompt) { liveState('wait', 'Type what to look for'); live.last = null; drawLive(); await sleep(300); continue; }
      const scale = Math.min(1, LIVE_SIDE / Math.max(video.videoWidth, video.videoHeight));
      grab.width = Math.round(video.videoWidth * scale);
      grab.height = Math.round(video.videoHeight * scale);
      grab.getContext('2d').drawImage(video, 0, 0, grab.width, grab.height);
      const blob = await new Promise((r) => grab.toBlob(r, 'image/jpeg', 0.85));
      const form = new FormData();
      form.append('prompt', prompt);
      form.append('box_threshold', $('threshold').value);
      form.append('frame', blob, 'frame.jpg');
      const sent = performance.now();
      try {
        const r = await api('/api/live/frame', { method: 'POST', body: form });
        if (!live.running) break;
        const ms = performance.now() - sent;
        live.ema = live.ema == null ? ms : 0.8 * live.ema + 0.2 * ms;
        live.frames += 1;
        const frame = document.createElement('canvas');            // keep the analysed frame for "in sync" view
        frame.width = grab.width; frame.height = grab.height;
        frame.getContext('2d').drawImage(grab, 0, 0);
        live.last = { size: r.size, objects: assignIds(r.objects), frame };
        drawLive();
        liveState('on', `Live · “${prompt}”`);
        $('live-stats').textContent = `${(1000 / live.ema).toFixed(1)} fps · ${Math.round(live.ema)} ms per frame · GPU ${r.ms} ms`;
        $('live-objects').innerHTML = live.last.objects.length
          ? live.last.objects.map((o) => `<span class="tok"><span class="swatch" style="background:${o.colour}"></span>#${o.id} ${esc(o.label)} ${o.score.toFixed(2)}</span>`).join('')
          : '<span class="empty-note">Nothing matching in view.</span>';
      } catch (e) {
        if (!live.running) break;
        const busy = /busy/i.test(e.message);
        liveState('wait', busy ? 'Waiting: GPU busy with another job' : e.message, busy && !state.job);
        await sleep(busy ? 1500 : 800);
      }
    }
  }

  // Keep IDs (and colours) stable between frames. At ~1 update/s a moving object may no longer overlap its last box,
  // so pairs are scored by overlap first and otherwise by how near the centres are (relative to the object's size);
  // the best pairs are taken greedily, same label only.
  function assignIds(objects) {
    const iou = (a, b) => {
      const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
      const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      const inter = w * h;
      return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter || 1);
    };
    const near = (a, b) => {
      const d = Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2);
      return Math.max(0, 1 - d / Math.max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1));
    };
    const pairs = [];
    objects.forEach((o, i) => live.prev.forEach((p, j) => {
      if (p.label !== o.label) return;
      const overlap = iou(p.box, o.box), close = near(p.box, o.box);
      if (overlap > 0.2 || close > 0.25) pairs.push([(overlap > 0.2 ? 1 + overlap : close) - 0.1 * p.missed, i, j]);
    }));
    pairs.sort((a, b) => b[0] - a[0]);
    const ids = new Array(objects.length).fill(null), used = new Set();
    pairs.forEach(([, i, j]) => { if (ids[i] == null && !used.has(j)) { ids[i] = live.prev[j].id; used.add(j); } });
    const colourOf = new Map(live.prev.map((p) => [p.id, p.colour]));
    const out = objects.map((o, i) => {
      if (ids[i] != null) return { ...o, id: ids[i], colour: colourOf.get(ids[i]) };
      // A new ID takes a colour that no remembered object is using, so neighbours never look alike.
      const taken = new Set([...live.prev.map((p) => p.colour)]);
      const colour = LIVE_COLOURS.find((c) => !taken.has(c)) || LIVE_COLOURS[live.nextId % LIVE_COLOURS.length];
      live.prev.push({ id: live.nextId, label: o.label, box: o.box, missed: 99, colour });   // reserve the colour
      return { ...o, id: live.nextId++, colour };
    });
    // Objects missed in this frame are remembered for a few more updates, so a short miss keeps the old ID.
    const kept = live.prev.filter((p, j) => !used.has(j) && p.missed < 3).map((p) => ({ ...p, missed: p.missed + 1 }));
    live.prev = out.map((o) => ({ id: o.id, label: o.label, box: o.box, missed: 0, colour: o.colour })).concat(kept);
    return out;
  }

  // Draw the latest outlines over the video, mapped through the same "contain" fit as the <video> element.
  function drawLive() {
    const canvas = $('live-canvas'), video = $('live-video');
    const box = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(box.width * dpr);
    canvas.height = Math.round(box.height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!live.last || !video.videoWidth) return;
    const fit = Math.min(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
    const ox = (canvas.width - video.videoWidth * fit) / 2, oy = (canvas.height - video.videoHeight * fit) / 2;
    const k = fit * video.videoWidth / live.last.size[0];          // frame pixels -> canvas pixels
    if ($('live-sync').checked && live.last.frame) {               // cover the video with the frame that was analysed
      ctx.fillStyle = '#0b0d0f';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(live.last.frame, ox, oy, video.videoWidth * fit, video.videoHeight * fit);
    }
    ctx.lineJoin = 'round';
    ctx.font = `${Math.round(12 * dpr)}px "IBM Plex Mono", monospace`;
    live.last.objects.forEach((o) => {
      const colour = o.colour;
      ctx.fillStyle = colour; ctx.strokeStyle = colour; ctx.lineWidth = 2 * dpr;
      o.polygons.forEach((poly) => {
        ctx.beginPath();
        poly.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, ox + x * k, oy + y * k));
        ctx.closePath();
        ctx.globalAlpha = 0.35; ctx.fill();
        ctx.globalAlpha = 1; ctx.stroke();
      });
      const text = `#${o.id} ${o.label} ${o.score.toFixed(2)}`;
      const x = ox + o.box[0] * k, y = Math.max(oy + o.box[1] * k, 16 * dpr);
      const w = ctx.measureText(text).width + 8 * dpr;
      ctx.fillRect(x, y - 16 * dpr, w, 16 * dpr);
      ctx.fillStyle = '#fff';
      ctx.fillText(text, x + 4 * dpr, y - 4 * dpr);
    });
  }

  // ---------------------------------------------------------------- wire up
  $('live-btn').addEventListener('click', () => (live.running ? stopLive() : startLive()));
  // A job left running by a closed or reloaded page (or another browser) can be stopped from live mode.
  $('live-free').addEventListener('click', async () => {
    $('live-free').hidden = true;
    try { await cancelJobs(); } catch (e) { showError(e.message); }
    $('live-state-text').textContent = 'Stopping the other job…';
  });
  document.querySelectorAll('#live-source button').forEach((b) => b.addEventListener('click', () => {
    if (live.running) stopLive();
    live.source = b.dataset.source;
    document.querySelectorAll('#live-source button').forEach((x) => x.classList.toggle('on', x === b));
    $('live-clip').hidden = live.source !== 'clip';
    $('live-sync').checked = live.source === 'clip';    // clips move fast; a camera on a desk looks better smooth
    liveSuggestions();
    updateLiveButton();
  }));
  $('live-sync').addEventListener('change', drawLive);
  $('live-clip').addEventListener('change', () => {
    const option = $('live-clip').selectedOptions[0];
    if (option && option.dataset.prompt) setPrompt(option.dataset.prompt, true);
    liveSuggestions();
    if (live.running && live.source === 'clip') { stopLive(); startLive(); }
  });
  if ('ResizeObserver' in window) new ResizeObserver(() => drawLive()).observe($('stage'));
  document.addEventListener('visibilitychange', () => { if (document.hidden && live.running) stopLive(); });
  document.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('file').addEventListener('change', (e) => setFile(e.target.files[0]));
  const drop = $('drop');
  ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => setFile(e.dataTransfer.files[0]));
  $('prompt').addEventListener('input', () => { delete $('prompt').dataset.auto; schedulePreview(); });
  $('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) $('form').requestSubmit(); });
  $('mic').addEventListener('click', toggleMic);
  $('form').addEventListener('submit', run);
  [['threshold', 'threshold-out'], ['seconds', 'seconds-out'], ['stride', 'stride-out']].forEach(([i, o]) => {
    $(i).addEventListener('input', () => { $(o).textContent = $(i).value; });
  });

  main.dataset.mode = 'image';
  api('/api/examples').then((ex) => { state.examples = ex; renderExamples(); }).catch(() => renderExamples());
  refreshStatus();
  setInterval(refreshStatus, 5000);
})();
