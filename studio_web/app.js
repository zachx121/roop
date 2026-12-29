/* ==========================================================================
   Roop Studio — Frontend Controller (Zero-Framework ES6)
   ========================================================================== */

(() => {
  'use strict';

  // ── Application State ───────────────────────────────────────────────────
  const state = {
    activeTab: 'workspace',
    openPopover: null, // 'queue' | 'telemetry' | null

    status: null,
    telemetry: null,
    autoStop: null, // { stopAtMs, totalSec, stopAtStr }
    queue: { active_count: 0, running_count: 0, pending_count: 0, done_count: 0, jobs: [] },

    // Left sidebar character config
    heads: [],
    selectedHead: null,      // { category, rel_path, name, url, thumb_url }
    extraHeads: [],          // [{ category, rel_path, name, url, thumb_url }]
    outputFolders: ['.'],

    // Workspace staging & stage viewer
    staging: [],             // [{ id, category, rel_path, name, kind, ext, size_bytes, url, thumb_url, instantHit }]
    selectedStagingId: null,
    stageMode: 'welcome',    // 'welcome' | 'staging' | 'job'
    stageJobId: null,
    trackedJobIds: new Set(),
    notifiedJobStates: new Map(),
    stageLogVisible: false,

    // Asset library state
    assets: {
      category: 'outputs',
      folder: 'all',
      query: '',
      folders: ['.'],
      items: [],
      selectedRels: new Set(),
      activeRel: null,
      loadedOnce: false,
      groupByHead: true,
      collapsedHeads: new Set(),
    },

    // Drag reorder & job detail portal state
    draggedJobId: null,
    pinnedDetailJobId: null,
    hoveredDetailJobId: null,
    detailHideTimer: null,
    uploading: false,
    prevQueueActiveCount: null,
    notifyEnabled: false,

    // AI Creation (Wan 2.2 + Qwen-Image + Qwen-Edit + Wan Animate) state
    wan: {
      online: false,
      health: null,
      mode: 'i2v', // 'i2v' | 't2i' | 'edit' | 'animate'
      animateTask: 'character_swap', // 'character_swap' | 'outfit_tryon'
      startFrame: null, // { filename, url }
      endFrame: null,   // { filename, url }
      editImages: [null, null, null], // [{ filename, url } | null, ...]
      editPreset: null,
      animateImage: null,     // { filename, url }
      animateSideImage: null, // { filename, url } (outfit_tryon optional)
      animateBackImage: null, // { filename, url } (outfit_tryon optional)
      animateVideo: null,     // { filename, url }
      loras: [],        // all installed loras from /api/wan/loras
      mountedLoras: [], // [{ name, strength, target, pair_name }]
      activeJobId: null,
      activeBatchIdx: 0,
      inspectData: null,
      submitting: false,
    },
  };

  // ── DOM Shortcuts ───────────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // ── Formatting Helpers ──────────────────────────────────────────────────
  function escHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatBytes(bytes) {
    const b = Number(bytes || 0);
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MB`;
    return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function kindLabel(kind) {
    if (kind === 'video') return '视频';
    if (kind === 'image') return '图片';
    if (kind === 'archive') return '压缩包';
    if (kind === 'wan_i2v') return 'Wan 视频';
    if (kind === 'wan_flf2v') return 'Wan 首尾帧';
    if (kind === 'wan_animate') return '动作迁移';
    if (kind === 'scail2_animate') return 'SCAIL-2 动作';
    if (kind === 'minimax_h3') return 'MiniMax-H3';
    if (kind === 'qwen_t2i') return 'Qwen 生图';
    if (kind === 'qwen_edit') return 'Qwen 编辑';
    if (kind === 'lora_download') return 'LoRA 下载';
    return '文件';
  }

  // ── Restrained Bottom-Right Toast System ────────────────────────────────
  const TOAST_ICONS = {
    info: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    success: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    warning: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    error: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
  };

  function showToast(message, type = 'info', title = '', durationMs = null) {
    const container = $('#toast-container');
    if (!container) return;

    while (container.children.length >= 4) {
      container.firstElementChild.remove();
    }

    const defaultTitles = { info: '提示', success: '已完成', warning: '请注意', error: '操作未完成' };
    const ms = durationMs ?? (type === 'error' ? 5200 : 3600);

    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.innerHTML = `
      <span class="toast-icon" aria-hidden="true">${TOAST_ICONS[type] || TOAST_ICONS.info}</span>
      <div class="toast-body">
        <div class="toast-title">${escHtml(title || defaultTitles[type] || '提示')}</div>
        <div class="toast-msg">${escHtml(message)}</div>
      </div>
      <button type="button" class="toast-close" aria-label="关闭通知">✕</button>
    `;

    let timer = null;
    const dismiss = () => {
      if (el.classList.contains('leaving')) return;
      clearTimeout(timer);
      el.classList.add('leaving');
      setTimeout(() => el.remove(), 190);
    };

    el.querySelector('.toast-close').addEventListener('click', dismiss);
    el.addEventListener('mouseenter', () => clearTimeout(timer));
    el.addEventListener('mouseleave', () => { timer = setTimeout(dismiss, 1800); });
    container.appendChild(el);
    timer = setTimeout(dismiss, ms);
  }

  // ── Clean Lightweight Modal ─────────────────────────────────────────────
  let modalOnConfirm = null;

  function openModal({ title, bodyHtml, confirmText = '确认', danger = false, onConfirm }) {
    $('#modal-title').textContent = title;
    $('#modal-body').innerHTML = bodyHtml;
    const btnConfirm = $('#modal-confirm');
    btnConfirm.textContent = confirmText;
    btnConfirm.className = danger ? 'btn-ghost-danger btn-sm' : 'btn-primary btn-sm';
    modalOnConfirm = onConfirm;
    $('#modal-backdrop').classList.remove('hidden');
    const firstInput = $('#modal-body input, #modal-body select');
    if (firstInput) {
      setTimeout(() => { firstInput.focus(); if (firstInput.select) firstInput.select(); }, 20);
    }
  }

  function closeModal() {
    $('#modal-backdrop').classList.add('hidden');
    modalOnConfirm = null;
  }

  // ── API Client ──────────────────────────────────────────────────────────
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (HTTP ${resp.status})`);
    }
    return data;
  }

  // ── Browser-Side SHA-256 Instant Hash + Streaming XHR Upload ────────────
  async function computeSha256Hex(file) {
    if (!window.crypto || !window.crypto.subtle || file.size > 512 * 1024 * 1024) {
      return '';
    }
    try {
      const buf = await file.arrayBuffer();
      const digest = await window.crypto.subtle.digest('SHA-256', buf);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
    } catch (_) {
      return '';
    }
  }

  const UPLOAD_RING_R = 17;
  const UPLOAD_RING_C = 2 * Math.PI * UPLOAD_RING_R;

  function formatTransferPair(loaded, total) {
    if (!total || total <= 0) return '上传中...';
    if (total < 1024 * 1024) {
      return `${Math.round(loaded / 1024)} / ${Math.max(1, Math.round(total / 1024))} KB`;
    }
    return `${(loaded / (1024 * 1024)).toFixed(1)} / ${(total / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showSlotUploadProgress(containerEl, pct, subText = '上传中...', isProcessing = false) {
    if (!containerEl) return;
    let overlay = containerEl.querySelector(':scope > .slot-upload-overlay');
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.className = 'slot-upload-overlay';
      overlay.innerHTML = `
        <div class="slot-upload-ring-wrap">
          <svg class="slot-upload-svg" viewBox="0 0 42 42" aria-hidden="true">
            <circle class="slot-upload-track" cx="21" cy="21" r="${UPLOAD_RING_R}"></circle>
            <circle class="slot-upload-arc" cx="21" cy="21" r="${UPLOAD_RING_R}" stroke-dasharray="${UPLOAD_RING_C.toFixed(2)}" stroke-dashoffset="${UPLOAD_RING_C.toFixed(2)}"></circle>
          </svg>
          <span class="slot-upload-pct">0%</span>
        </div>
        <span class="slot-upload-sub"></span>
      `;
      overlay.addEventListener('click', (e) => e.stopPropagation());
      containerEl.appendChild(overlay);
    }
    overlay.classList.remove('is-hiding');
    overlay.classList.toggle('is-processing', !!isProcessing);
    const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    const arc = overlay.querySelector('.slot-upload-arc');
    if (arc) {
      const displayPct = isProcessing ? 76 : clamped;
      const offset = UPLOAD_RING_C * (1 - displayPct / 100);
      arc.style.strokeDashoffset = offset.toFixed(2);
    }
    const pctEl = overlay.querySelector('.slot-upload-pct');
    if (pctEl) pctEl.textContent = `${clamped}%`;
    const subEl = overlay.querySelector('.slot-upload-sub');
    if (subEl) subEl.textContent = subText;
  }

  function hideSlotUploadProgress(containerEl) {
    if (!containerEl) return;
    const overlay = containerEl.querySelector(':scope > .slot-upload-overlay');
    if (!overlay) return;
    overlay.classList.add('is-hiding');
    setTimeout(() => {
      if (overlay.classList.contains('is-hiding')) overlay.remove();
    }, 170);
  }

  function uploadFileWithProgress(file, category, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const qs = new URLSearchParams({
        category,
        subfolder: '.',
        filename: file.name,
      });
      xhr.open('POST', `/api/upload?${qs.toString()}`);
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));

      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          const pct = Math.min(99, Math.round((evt.loaded / evt.total) * 100));
          onProgress(pct, evt.loaded, evt.total, false);
        }
      };
      xhr.upload.onload = () => {
        if (onProgress) onProgress(99, file.size, file.size, true);
      };
      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText || '{}');
          if (xhr.status >= 200 && xhr.status < 300 && data.ok) {
            resolve(data);
          } else {
            reject(new Error(data.error || `上传失败 (HTTP ${xhr.status})`));
          }
        } catch (err) {
          reject(new Error(`解析响应失败: ${err.message}`));
        }
      };
      xhr.onerror = () => reject(new Error('网络连接中断，上传失败'));
      xhr.send(file);
    });
  }

  function setUploadBanner(visible, text = '', pct = null, isHit = false) {
    const banner = $('#upload-banner');
    const txtEl = $('#upload-banner-text');
    const pctEl = $('#upload-banner-pct');
    const track = $('#upload-progress-track');
    const fill = $('#upload-progress-fill');
    if (!visible) {
      banner.classList.add('hidden');
      return;
    }
    banner.classList.remove('hidden');
    banner.classList.toggle('hit', !!isHit);
    txtEl.textContent = text;
    if (pct === null) {
      pctEl.textContent = '';
      track.classList.add('hidden');
    } else {
      pctEl.textContent = `${pct}%`;
      track.classList.remove('hidden');
      fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    }
  }

  async function ingestFiles(fileList, category = 'inputs', { showBanner = false, dedupCategories = null } = {}) {
    const files = Array.from(fileList || []);
    if (!files.length) return { items: [], hitCount: 0, uploadCount: 0, savedBytes: 0 };

    if (showBanner) {
      setUploadBanner(true, `🔍 正在本地计算 ${files.length} 个文件的 SHA-256 指纹...`, null, false);
    }

    const metas = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      if (showBanner && files.length > 1) {
        setUploadBanner(true, `🔍 本地校验指纹 (${i + 1}/${files.length})：${f.name}`, null, false);
      }
      const sha256 = await computeSha256Hex(f);
      metas.push({ name: f.name, size: f.size, sha256 });
    }

    let checkResults = [];
    if (metas.some((m) => m.sha256)) {
      try {
        const res = await apiJson('/api/check-hashes', {
          method: 'POST',
          body: JSON.stringify({ items: metas, categories: dedupCategories }),
        });
        checkResults = res.results || [];
      } catch (_) {
        checkResults = [];
      }
    }

    const resolved = [];
    let hitCount = 0;
    let uploadCount = 0;
    let savedBytes = 0;

    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const match = checkResults[i];
      if (match && match.hit) {
        hitCount++;
        savedBytes += f.size;
        resolved.push({
          ...match,
          instantHit: true,
        });
        continue;
      }

      uploadCount++;
      const mainDz = showBanner ? $('#dropzone') : null;
      if (showBanner) {
        setUploadBanner(true, `⬆️ 正在上传 (${uploadCount})：${f.name}`, 0, false);
        showSlotUploadProgress(mainDz, 0, `上传中 0 / ${formatBytes(f.size)}`, false);
      }
      let uploaded;
      try {
        uploaded = await uploadFileWithProgress(f, category, (pct, loaded, total, isProcessing) => {
          if (showBanner) {
            setUploadBanner(
              true,
              isProcessing ? `💾 正在保存：${f.name}` : `⬆️ 正在上传：${f.name} (${formatBytes(f.size)})`,
              pct,
              false
            );
            showSlotUploadProgress(
              mainDz,
              pct,
              isProcessing ? '保存中...' : `上传中 ${formatTransferPair(loaded, total)}`,
              isProcessing
            );
          }
        });
      } finally {
        if (mainDz) hideSlotUploadProgress(mainDz);
      }
      if (uploaded.deduplicated) {
        hitCount++;
        savedBytes += f.size;
      }
      resolved.push({
        ...uploaded,
        instantHit: !!uploaded.deduplicated,
      });
    }

    return { items: resolved, hitCount, uploadCount, savedBytes };
  }

  // ── 0ms Floating Popovers ───────────────────────────────────────────────
  function setOpenPopover(name) {
    state.openPopover = (state.openPopover === name) ? null : name;
    const isQueue = state.openPopover === 'queue';
    const isTel = state.openPopover === 'telemetry';

    $('#popover-queue').classList.toggle('open', isQueue);
    $('#popover-queue').setAttribute('aria-hidden', String(!isQueue));
    $('#pill-queue').classList.toggle('open', isQueue);
    $('#pill-queue').setAttribute('aria-expanded', String(isQueue));

    $('#popover-telemetry').classList.toggle('open', isTel);
    $('#popover-telemetry').setAttribute('aria-hidden', String(!isTel));
    $('#pill-telemetry').classList.toggle('open', isTel);
    $('#pill-telemetry').setAttribute('aria-expanded', String(isTel));

    if (!isQueue) {
      hideJobDetailCard(true);
    }
  }

  // ── Navigation Tabs ─────────────────────────────────────────────────────
  function switchTab(tab) {
    state.activeTab = tab;
    $$('.nav-tab').forEach((btn) => {
      const on = btn.dataset.tab === tab;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', String(on));
    });
    $('#view-workspace').classList.toggle('active', tab === 'workspace');
    $('#view-create')?.classList.toggle('active', tab === 'create');
    $('#view-assets').classList.toggle('active', tab === 'assets');

    if (tab === 'assets') {
      loadAssets();
    } else if (tab === 'create') {
      loadWanHealth(true);
    }
  }

  // ── Render: Sidebar Character & Settings ────────────────────────────────
  function renderHeads() {
    const sel = $('#head-select');
    if (!state.heads.length) {
      sel.innerHTML = '<option value="">暂无已保存人物，请点击上方上传</option>';
    } else {
      sel.innerHTML = state.heads
        .map((h) => {
          const label = h.is_norm
            ? `🧬 ${h.rel_path} (${h.norm_count || 2}图平均)`
            : h.rel_path;
          return `<option value="${escHtml(h.rel_path)}">${escHtml(label)}</option>`;
        })
        .join('');
    }

    if (!state.selectedHead && state.heads.length) {
      state.selectedHead = state.heads[0];
    }

    if (state.selectedHead && state.selectedHead.category === 'heads') {
      sel.value = state.selectedHead.rel_path;
    }

    const box = $('#head-dropzone');
    const img = $('#head-preview-img');
    const empty = $('#head-empty-state');
    if (state.selectedHead) {
      box.classList.add('has-image');
      img.src = state.selectedHead.thumb_url || state.selectedHead.url;
      img.classList.remove('hidden');
      empty.classList.add('hidden');
    } else {
      box.classList.remove('has-image');
      img.classList.add('hidden');
      empty.classList.remove('hidden');
    }

    renderExtraHeads();
  }

  function defaultNormAssetName() {
    const raw = (state.selectedHead?.name || 'AI').replace(/\.[^.]+$/, '');
    const clean = raw.replace(/_norm_\d{8}$/i, '');
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    const ymd = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}`;
    return `${clean}_norm_${ymd}`;
  }

  function renderExtraHeads() {
    const list = $('#extra-heads-list');
    const badge = $('#multi-head-badge');
    const normRow = $('#save-norm-row');
    const normInput = $('#save-norm-name');
    const total = (state.selectedHead ? 1 : 0) + state.extraHeads.length;
    if (total > 1) {
      badge.textContent = `融合 ${total} 图`;
      badge.className = 'badge badge-emerald';
    } else if (state.selectedHead?.is_norm) {
      badge.textContent = `已融合 ${state.selectedHead.norm_count || 2} 图`;
      badge.className = 'badge badge-emerald';
    } else {
      badge.textContent = '单图';
      badge.className = 'badge badge-indigo';
    }

    if (normRow) {
      const canSave = total >= 2;
      normRow.classList.toggle('hidden', !canSave);
      if (canSave && normInput && !normInput.value.trim()) {
        normInput.value = defaultNormAssetName();
      }
    }

    // Populate "pick from heads library" dropdown excluding already selected main/extra heads
    const picker = $('#extra-head-picker');
    if (picker) {
      const used = new Set();
      if (state.selectedHead) used.add(`${state.selectedHead.category}:${state.selectedHead.rel_path}`);
      state.extraHeads.forEach((h) => used.add(`${h.category}:${h.rel_path}`));
      const candidates = state.heads.filter((h) => !h.is_norm && !used.has(`${h.category}:${h.rel_path}`));
      picker.innerHTML = '<option value="">+ 从人物库 (heads/) 选择参考图...</option>' + candidates
        .map((h) => `<option value="${escHtml(h.rel_path)}">${escHtml(h.rel_path)}</option>`)
        .join('');
      picker.value = '';
    }

    if (!state.extraHeads.length) {
      list.innerHTML = '';
      return;
    }

    list.innerHTML = state.extraHeads
      .map((item, idx) => `
        <div class="extra-head-chip">
          <img src="${escHtml(item.thumb_url || item.url)}" alt="${escHtml(item.name)}" />
          <span title="${escHtml(item.name)}">${escHtml(item.name)}</span>
          <button type="button" class="toast-close" data-remove-extra="${idx}" aria-label="移除参考图">✕</button>
        </div>
      `)
      .join('');
  }

  function renderOutputFolders(selected = null) {
    const sel = $('#output-folder-select');
    const prev = selected ?? sel.value ?? '.';
    const folders = state.outputFolders.length ? state.outputFolders : ['.'];
    sel.innerHTML = folders
      .map((f) => `<option value="${escHtml(f)}">${f === '.' ? '. (默认按人物建目录 outputs/<人物名>/)' : escHtml(f)}</option>`)
      .join('');
    sel.value = folders.includes(prev) ? prev : '.';
  }

  function updateAdvSummary() {
    const threads = $('#opt-threads').value;
    const sim = $('#opt-face-sim').value || '0.95';
    $('#opt-threads-val').textContent = threads;
    $('#adv-summary-badge').textContent = `${threads} 线程 · ${sim}`;
  }

  // ── Render: Staging List ────────────────────────────────────────────────
  function renderStaging() {
    const list = $('#staging-list');
    const count = state.staging.length;
    $('#staging-count').textContent = String(count);
    $('#btn-clear-staging').classList.toggle('hidden', count === 0);
    $('#btn-enqueue-label').textContent = count > 0
      ? `开始换脸 · 加入处理队列 (${count})`
      : '开始换脸 · 加入处理队列';

    if (!count) {
      list.innerHTML = `
        <div class="staging-empty">
          <div class="staging-empty-chips">
            <span>JPG / PNG / WEBP</span>
            <span>MP4 / MOV / MKV</span>
            <span>⚡ 秒传复用</span>
          </div>
          <p class="staging-empty-title">暂无待处理素材</p>
          <p class="staging-empty-sub">拖入单图、单视频或批量混合文件，已有云端素材 0 秒跳过上传。</p>
        </div>
      `;
      return;
    }

    list.innerHTML = state.staging
      .map((item) => {
        const isSel = item.id === state.selectedStagingId;
        const thumbHtml = item.kind === 'image'
          ? `<img src="${escHtml(item.thumb_url || item.url)}" alt="${escHtml(item.name)}" />`
          : `<span>${escHtml(item.ext || 'VID')}</span>`;
        const hitBadge = item.instantHit
          ? '<span class="badge badge-emerald">⚡ 秒传</span>'
          : '';
        return `
          <div class="staging-item ${isSel ? 'selected' : ''}" data-staging-id="${escHtml(item.id)}">
            <div class="st-thumb">${thumbHtml}</div>
            <div class="st-info">
              <div class="st-name" title="${escHtml(item.name)}">${escHtml(item.name)}</div>
              <div class="st-meta">
                <span>${kindLabel(item.kind)}</span>
                <span>·</span>
                <span class="tabular">${formatBytes(item.size_bytes)}</span>
                ${hitBadge}
              </div>
            </div>
            <button type="button" class="toast-close" data-remove-staging="${escHtml(item.id)}" aria-label="移除">✕</button>
          </div>
        `;
      })
      .join('');
  }

  function addItemsToStaging(items) {
    let firstAdded = null;
    for (const it of items) {
      const uid = `${it.category}:${it.rel_path}:${Date.now()}:${Math.random().toString(36).slice(2, 6)}`;
      const entry = {
        id: uid,
        category: it.category,
        rel_path: it.rel_path,
        name: it.name,
        kind: it.kind,
        ext: it.ext,
        size_bytes: it.size_bytes,
        url: it.url,
        thumb_url: it.thumb_url,
        instantHit: !!it.instantHit,
      };
      state.staging.push(entry);
      if (!firstAdded) firstAdded = entry;
    }
    if (firstAdded) {
      state.selectedStagingId = firstAdded.id;
      state.stageMode = 'staging';
      renderStage();
    }
    renderStaging();
  }

  // ── Render: Right Preview Stage & Recent Strip ──────────────────────────
  function setStageMedia(kind, url) {
    const img = $('#stage-img');
    const vid = $('#stage-video');
    if (kind === 'video') {
      img.classList.add('hidden');
      if (vid.dataset.src !== url) {
        vid.dataset.src = url;
        vid.src = url;
      }
      vid.classList.remove('hidden');
    } else {
      vid.pause();
      vid.classList.add('hidden');
      img.src = url;
      img.classList.remove('hidden');
    }
  }

  function renderStage() {
    const welcome = $('#stage-welcome');
    const running = $('#stage-running');
    const img = $('#stage-img');
    const vid = $('#stage-video');
    const tag = $('#stage-tag');
    const title = $('#stage-title');
    const btnLog = $('#btn-stage-log');
    const btnCancel = $('#btn-stage-cancel');
    const btnDl = $('#btn-stage-download');
    const logBox = $('#stage-log-box');

    const hideAllContent = () => {
      welcome.classList.add('hidden');
      running.classList.add('hidden');
      img.classList.add('hidden');
      vid.classList.add('hidden');
      tag.classList.add('hidden');
      btnLog.classList.add('hidden');
      btnCancel.classList.add('hidden');
      btnDl.classList.add('hidden');
      logBox.classList.add('hidden');
    };

    // Priority 1: explicit staging item preview
    if (state.stageMode === 'staging') {
      const stItem = state.staging.find((x) => x.id === state.selectedStagingId);
      if (stItem) {
        hideAllContent();
        tag.textContent = '原素材';
        tag.className = 'stage-tag source';
        title.textContent = stItem.name;
        setStageMedia(stItem.kind, stItem.url);
        return;
      }
      state.stageMode = 'welcome';
    }

    // Priority 2: explicit or active job preview
    let job = null;
    if (state.stageMode === 'job' && state.stageJobId) {
      job = state.queue.jobs.find((j) => j.id === state.stageJobId) || null;
    }
    if (!job) {
      job = state.queue.jobs.find((j) => j.status === 'running')
        || state.queue.jobs.find((j) => j.status === 'done' && j.output_url)
        || null;
    }

    if (job) {
      hideAllContent();
      state.stageJobId = job.id;
      if (job.status === 'running' || job.status === 'pending') {
        tag.textContent = job.status === 'running' ? '处理中' : '排队中';
        tag.className = 'stage-tag running';
        title.textContent = `${job.id} · ${job.filename}`;
        btnCancel.classList.remove('hidden');
        btnCancel.dataset.jobId = job.id;
        running.classList.remove('hidden');
        $('#stage-run-id').textContent = `${job.id} · ${job.head_label}`;
        $('#stage-run-pct').textContent = `${Math.round(job.pct || 0)}%`;
        $('#stage-run-file').textContent = job.filename;
        $('#stage-run-bar').style.width = `${Math.min(100, Math.max(2, job.pct || 0))}%`;
        $('#stage-run-meta').textContent = `${job.progress || '等待调度'} · 已耗时 ${job.elapsed || '-'}`;
        return;
      }

      if (job.status === 'done' && job.output_url) {
        tag.textContent = '已生成成品';
        tag.className = 'stage-tag done';
        title.textContent = `${job.id} · ${job.output_rel || job.filename}`;
        btnDl.href = job.download_url;
        btnDl.classList.remove('hidden');
        if (job.log_tail) {
          btnLog.classList.remove('hidden');
          logBox.textContent = job.log_tail;
          logBox.classList.toggle('hidden', !state.stageLogVisible);
        }
        setStageMedia(job.kind, job.output_url);
        return;
      }
    }

    // Priority 3: Idle Welcome Stage
    hideAllContent();
    title.textContent = '实时预览舞台';
    welcome.classList.remove('hidden');
    if (state.status) {
      const eng = state.status.provider === 'cuda'
        ? `⚡ CUDA GPU · ${state.status.encoder} 就绪`
        : `⚡ CPU 引擎 · ${state.status.encoder} 就绪`;
      $('#stage-engine-badge').textContent = eng;
    }
  }

  function renderRecentStrip() {
    const wrap = $('#recent-jobs-list');
    const jobs = (state.queue.jobs || []).slice(0, 3);
    if (!jobs.length) {
      wrap.innerHTML = '<div class="recent-empty">提交任务后，此处实时呈现最新处理进度与成品直链</div>';
      return;
    }
    wrap.innerHTML = jobs
      .map((j) => {
        const badgeMap = {
          running: `<span class="badge badge-indigo tabular">${Math.round(j.pct)}%</span>`,
          pending: '<span class="badge badge-amber">排队中</span>',
          done: '<span class="badge badge-emerald">已完成</span>',
          failed: '<span class="badge badge-rose">失败</span>',
          cancelled: '<span class="badge badge-neutral">已取消</span>',
        };
        return `
          <div class="recent-card ${j.status === 'running' ? 'running' : ''}" data-preview-job="${escHtml(j.id)}">
            <div class="rc-top">
              <span class="rc-name" title="${escHtml(j.filename)}">${escHtml(j.id)} ${escHtml(j.filename)}</span>
              ${badgeMap[j.status] || ''}
            </div>
            <div class="rc-sub">
              <span class="truncate">${escHtml(j.head_label)}</span>
              <span class="tabular">${escHtml(j.elapsed)}</span>
            </div>
          </div>
        `;
      })
      .join('');
  }

  // ── Render: Queue Pill, Floating Popover & Job Detail Card Portal ───────
  const Q_INFO_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9.5"/><line x1="12" y1="8" x2="12" y2="12.5"/><circle cx="12" cy="16" r="0.9" fill="currentColor" stroke="none"/></svg>';

  function shortJobId(id) {
    const s = String(id || '');
    if (!s || s.startsWith('#') || s.length <= 10) return s;
    return s.slice(0, 8);
  }

  function buildQueueMetaPrefix(j) {
    const kLbl = kindLabel(j.kind);
    const hLbl = String(j.head_label || '').trim();
    if (!hLbl || hLbl.toLowerCase() === kLbl.toLowerCase()) {
      return `<span>${escHtml(kLbl)}</span>`;
    }
    return `<span>${escHtml(kLbl)}</span><span>·</span><span>${escHtml(hLbl)}</span>`;
  }

  function renderJobInfoBtn(j) {
    const isActive = state.pinnedDetailJobId === j.id || state.hoveredDetailJobId === j.id;
    return `<button type="button" class="q-info-btn ${isActive ? 'active' : ''}" data-q-info="${escHtml(j.id)}" aria-label="查看任务详情" aria-expanded="${isActive ? 'true' : 'false'}">${Q_INFO_SVG}</button>`;
  }

  function renderJobDetailHtml(j) {
    const d = (j.detail && typeof j.detail === 'object') ? j.detail : null;
    const summary = (d && d.summary) || j.summary || `${j.engine || kindLabel(j.kind)} · ${j.filename}`;
    const inputs = (d && Array.isArray(d.inputs)) ? d.inputs.filter((x) => x && x.value) : [];
    const params = (d && d.params) ? String(d.params).trim() : '';
    const prompt = (d && d.prompt) ? String(d.prompt).trim() : '';

    let bodyHtml = '';
    if (inputs.length) {
      bodyHtml += inputs.map((inp) => `
        <div class="jdc-row">
          <span class="jdc-label">${escHtml(inp.label || '输入')}</span>
          <span class="jdc-val">${escHtml(inp.value)}</span>
        </div>
      `).join('');
    } else {
      bodyHtml += `
        <div class="jdc-row">
          <span class="jdc-label">引擎</span>
          <span class="jdc-val">${escHtml(j.engine || kindLabel(j.kind))}</span>
        </div>
        <div class="jdc-row">
          <span class="jdc-label">文件</span>
          <span class="jdc-val">${escHtml(j.filename)}</span>
        </div>
      `;
    }
    if (params) {
      bodyHtml += `<div class="jdc-params">${escHtml(params)}</div>`;
    }
    if (prompt) {
      bodyHtml += `<div class="jdc-prompt" title="${escHtml(prompt)}">${escHtml(prompt)}</div>`;
    }

    return `
      <div class="jdc-head">
        <div class="jdc-summary">${escHtml(summary)}</div>
        <span class="jdc-id" title="${escHtml(j.id)}">${escHtml(shortJobId(j.id))}</span>
      </div>
      <div class="jdc-body">${bodyHtml}</div>
    `;
  }

  function positionJobDetailCard(anchorEl) {
    const card = $('#job-detail-card');
    if (!card || !anchorEl) return;
    const rect = anchorEl.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const cw = card.offsetWidth || 340;
    const ch = card.offsetHeight || 120;
    const margin = 12;

    let left = rect.left - cw + rect.width + 18;
    if (left < margin) left = Math.min(vw - cw - margin, Math.max(margin, rect.left - 24));
    if (left + cw > vw - margin) left = vw - cw - margin;

    let top = rect.bottom + 8;
    if (top + ch > vh - margin) {
      const above = rect.top - ch - 8;
      top = above >= margin ? above : Math.max(margin, vh - ch - margin);
    }

    card.style.left = `${Math.round(left)}px`;
    card.style.top = `${Math.round(top)}px`;
  }

  function showJobDetailCard(jobId, anchorEl, pin = false) {
    const card = $('#job-detail-card');
    const job = (state.queue.jobs || []).find((x) => x.id === jobId);
    if (!card || !job || !anchorEl) return;
    clearTimeout(state.detailHideTimer);
    if (pin) {
      state.pinnedDetailJobId = jobId;
    } else {
      state.hoveredDetailJobId = jobId;
    }
    card.innerHTML = renderJobDetailHtml(job);
    card.dataset.jobId = jobId;
    card.classList.remove('hidden');
    positionJobDetailCard(anchorEl);
    $$('.q-info-btn').forEach((b) => {
      const on = b.dataset.qInfo === jobId;
      b.classList.toggle('active', on);
      b.setAttribute('aria-expanded', on ? 'true' : 'false');
    });
  }

  function hideJobDetailCard(force = false) {
    clearTimeout(state.detailHideTimer);
    if (!force && state.pinnedDetailJobId) return;
    state.hoveredDetailJobId = null;
    if (force) state.pinnedDetailJobId = null;
    const card = $('#job-detail-card');
    if (card) {
      card.classList.add('hidden');
      delete card.dataset.jobId;
    }
    $$('.q-info-btn').forEach((b) => {
      b.classList.remove('active');
      b.setAttribute('aria-expanded', 'false');
    });
  }

  function renderQueue() {
    const q = state.queue;
    const active = q.active_count || 0;
    const done = q.done_count || 0;

    $('#queue-pulse').classList.toggle('hidden', (q.running_count || 0) === 0);
    $('#pill-queue-label').textContent = active > 0
      ? `📋 执行中 (${active})`
      : (done > 0 ? `📋 执行中 (0) · 完成 ${done}` : '📋 执行中 (0)');

    $('#queue-popover-summary').textContent =
      `处理中 ${q.running_count || 0} · 排队 ${q.pending_count || 0} · 24h完成 ${done}`;
    $('#btn-queue-zip').classList.toggle('hidden', done === 0);

    const list = $('#queue-popover-list');
    if (!q.jobs || !q.jobs.length) {
      list.innerHTML = '<div class="empty-inline">当前没有执行中或 24 小时内完成的任务</div>';
      hideJobDetailCard(true);
      renderRecentStrip();
      renderStage();
      return;
    }

    const localPendingJobs = q.jobs.filter((j) => j.status === 'pending' && j.source !== 'wan');

    list.innerHTML = q.jobs
      .map((j) => {
        const sid = shortJobId(j.id);
        const infoBtn = renderJobInfoBtn(j);
        const metaPrefix = buildQueueMetaPrefix(j);
        if (j.status === 'running') {
          const pct = Math.min(100, Math.max(0, j.pct || 0));
          return `
            <div class="q-item running" data-job-id="${escHtml(j.id)}">
              <div class="q-left">
                <div class="q-info">
                  <div class="q-title-row">
                    <span class="q-id" title="${escHtml(j.id)}">${escHtml(sid)}</span>
                    <span class="q-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                    ${infoBtn}
                    <span class="badge badge-indigo">处理中</span>
                  </div>
                  <div class="q-meta">
                    ${metaPrefix}<span>·</span>
                    <span class="tabular">已耗时 ${escHtml(j.elapsed)}</span>
                  </div>
                  <div class="q-prog-line" title="${escHtml(j.progress || '')}">${pct.toFixed(0)}%${j.progress ? ` · ${escHtml(j.progress)}` : ''}</div>
                  <div class="progress-track"><div class="progress-fill" style="width:${pct.toFixed(1)}%"></div></div>
                </div>
              </div>
              <div class="q-actions">
                <button type="button" class="btn-ghost-danger btn-xs" data-q-action="cancel" data-job-id="${escHtml(j.id)}">
                  <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><rect x="4" y="4" width="16" height="16" rx="2"/></svg>
                  <span>中止</span>
                </button>
              </div>
            </div>
          `;
        }

        if (j.status === 'pending') {
          const isWan = j.source === 'wan';
          if (isWan) {
            return `
              <div class="q-item pending" data-job-id="${escHtml(j.id)}">
                <div class="q-left">
                  <div class="q-info">
                    <div class="q-title-row">
                      <span class="q-id" title="${escHtml(j.id)}">${escHtml(sid)}</span>
                      <span class="q-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                      ${infoBtn}
                      <span class="badge badge-amber">排队中</span>
                    </div>
                    <div class="q-meta">
                      ${metaPrefix}<span>·</span>
                      <span>等待执行</span>
                    </div>
                  </div>
                </div>
                <div class="q-actions">
                  <button type="button" class="btn-ghost-danger btn-xs" data-q-action="cancel" data-job-id="${escHtml(j.id)}" title="取消">✕</button>
                </div>
              </div>
            `;
          }
          const idx = localPendingJobs.findIndex((p) => p.id === j.id);
          const isFirst = idx === 0;
          const isLast = idx === localPendingJobs.length - 1;
          return `
            <div class="q-item pending" draggable="true" data-job-id="${escHtml(j.id)}">
              <div class="q-left">
                <span class="q-handle" title="按住拖拽调整排队顺序">⋮⋮</span>
                <div class="q-info">
                  <div class="q-title-row">
                    <span class="q-id" title="${escHtml(j.id)}">${escHtml(sid)}</span>
                    <span class="q-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                    ${infoBtn}
                    <span class="badge badge-amber">排队中</span>
                  </div>
                  <div class="q-meta">
                    ${metaPrefix}<span>·</span>
                    <span>支持拖拽改序</span>
                  </div>
                </div>
              </div>
              <div class="q-actions">
                <button type="button" class="btn-ghost btn-xs" data-q-action="up" data-job-id="${escHtml(j.id)}" ${isFirst ? 'disabled' : ''} title="上移">↑</button>
                <button type="button" class="btn-ghost btn-xs" data-q-action="down" data-job-id="${escHtml(j.id)}" ${isLast ? 'disabled' : ''} title="下移">↓</button>
                <button type="button" class="btn-ghost-danger btn-xs" data-q-action="cancel" data-job-id="${escHtml(j.id)}" title="取消">✕</button>
              </div>
            </div>
          `;
        }

        if (j.status === 'done') {
          const actionsHtml = j.download_url
            ? `
                <button type="button" class="btn-ghost btn-xs" data-preview-job="${escHtml(j.id)}">预览</button>
                <a class="btn-emerald btn-xs" href="${escHtml(j.download_url)}" download>
                  <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                  <span>下载</span>
                </a>
              `
            : '<span class="badge badge-neutral">文件已移动或暂不可用</span>';
          return `
            <div class="q-item done" data-job-id="${escHtml(j.id)}">
              <div class="q-left">
                <div class="q-info">
                  <div class="q-title-row">
                    <span class="q-id" title="${escHtml(j.id)}">${escHtml(sid)}</span>
                    <span class="q-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                    ${infoBtn}
                    <span class="badge badge-emerald">已完成</span>
                  </div>
                  <div class="q-meta">
                    ${metaPrefix}<span>·</span>
                    <span class="tabular">耗时 ${escHtml(j.elapsed)}</span>
                  </div>
                </div>
              </div>
              <div class="q-actions">
                ${actionsHtml}
              </div>
            </div>
          `;
        }

        const isFail = j.status === 'failed';
        const isCancelled = j.status === 'cancelled';
        const badgeCls = isFail ? 'badge-rose' : 'badge-neutral';
        const badgeTxt = isFail ? '未完成' : (isCancelled ? '已取消' : escHtml(j.status || '已结束'));
        return `
          <div class="q-item ended" data-job-id="${escHtml(j.id)}">
            <div class="q-left">
              <div class="q-info">
                <div class="q-title-row">
                  <span class="q-id" title="${escHtml(j.id)}">${escHtml(sid)}</span>
                  <span class="q-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                  ${infoBtn}
                  <span class="badge ${badgeCls}">${badgeTxt}</span>
                </div>
                <div class="q-meta">
                  <span class="truncate" title="${escHtml(j.progress)}">${escHtml(j.progress)}</span>
                  <span>·</span>
                  <span class="tabular">${escHtml(j.elapsed)}</span>
                </div>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    renderRecentStrip();
    renderStage();
    renderWanStage();
  }

  // ── Render: Auto-Shutdown Circular Countdown Ring ───────────────────────
  const RING_CIRCUMFERENCE = 2 * Math.PI * 7.5; // ~47.12

  function formatDurationHMS(totalSec) {
    const s = Math.max(0, Math.floor(totalSec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return h > 0 ? `${h}h ${pad(m)}m ${pad(sec)}s` : `${pad(m)}m ${pad(sec)}s`;
  }

  function renderAutoStopRing() {
    const wrap = $('#autostop-ring-wrap');
    if (!wrap) return;
    if (!state.autoStop) {
      wrap.classList.add('hidden');
      $('#telemetry-autostop-panel')?.classList.add('hidden');
      return;
    }
    const { stopAtMs, totalSec, stopAtStr } = state.autoStop;
    const remSec = Math.max(0, (stopAtMs - Date.now()) / 1000);
    const ratio = totalSec > 0 ? Math.min(1, Math.max(0, remSec / totalSec)) : 0;

    wrap.classList.remove('hidden');
    wrap.classList.toggle('danger', remSec <= 600);
    wrap.classList.toggle('warn', remSec > 600 && remSec <= 1800);

    const fg = $('#autostop-ring-fg');
    if (fg) {
      fg.style.strokeDasharray = RING_CIRCUMFERENCE.toFixed(2);
      fg.style.strokeDashoffset = (RING_CIRCUMFERENCE * (1 - ratio)).toFixed(2);
    }
    const remEl = $('#autostop-tt-rem');
    if (remEl) remEl.textContent = remSec > 0 ? formatDurationHMS(remSec) : '即将释放';
    const atEl = $('#autostop-tt-at');
    if (atEl) atEl.textContent = stopAtStr ? `预计 ${stopAtStr}` : '自动关机已启用';

    const panel = $('#telemetry-autostop-panel');
    if (panel) {
      panel.classList.remove('hidden');
      const metaEl = $('#autostop-panel-meta');
      if (metaEl) {
        const shortAt = stopAtStr ? stopAtStr.replace(/^\d{4}-\d{2}-\d{2}\s*/, '') : '';
        metaEl.textContent = remSec > 0
          ? `剩余 ${formatDurationHMS(remSec)}${shortAt ? ` · 预计 ${shortAt}` : ''}`
          : '即将释放实例';
      }
    }
  }

  async function adjustAutoStop(payload) {
    try {
      const res = await apiJson('/api/auto-stop', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      if (res.auto_stop && typeof res.auto_stop.remaining_seconds === 'number') {
        state.autoStop = {
          stopAtMs: Date.now() + res.auto_stop.remaining_seconds * 1000,
          totalSec: res.auto_stop.total_seconds || 10800,
          stopAtStr: res.auto_stop.stop_at_str || '',
        };
        renderAutoStopRing();
        const inp = $('#autostop-input');
        if (inp && payload.value !== undefined) inp.value = '';
        showToast(
          `新关机时间：${res.auto_stop.stop_at_str || formatDurationHMS(res.auto_stop.remaining_seconds)}`,
          'success',
          '自动关机已更新'
        );
      }
    } catch (err) {
      showToast(err.message, 'error', '调整关机时间失败');
    }
  }

  // ── Render: Telemetry Pill & 30-Min Dual-Line SVG Chart ─────────────────
  function renderTelemetry() {
    const t = state.telemetry;
    if (!t || !t.latest) return;
    if (t.auto_stop && typeof t.auto_stop.remaining_seconds === 'number') {
      state.autoStop = {
        stopAtMs: Date.now() + t.auto_stop.remaining_seconds * 1000,
        totalSec: t.auto_stop.total_seconds || 10800,
        stopAtStr: t.auto_stop.stop_at_str || '',
      };
      renderAutoStopRing();
    } else if (t.auto_stop === null) {
      state.autoStop = null;
      renderAutoStopRing();
    }
    const latest = t.latest;
    const gpuStr = latest.gpu !== null && latest.gpu !== undefined ? `${Math.round(latest.gpu)}%` : 'N/A';
    const cpuStr = `${Math.round(latest.cpu || 0)}%`;

    $('#pill-telemetry-label').textContent = `⚡ GPU ${gpuStr} · CPU ${cpuStr}`;
    $('#telemetry-subtitle').textContent = `过去 30 分钟实时采样 · ${t.gpu_name || t.provider.toUpperCase()}`;
    $('#telemetry-encoder-badge').textContent = t.encoder || 'libx264';

    $('#kpi-gpu-cur').textContent = gpuStr;
    $('#kpi-gpu-peak').textContent = t.gpu_peak !== null && t.gpu_peak !== undefined ? `峰值 ${Math.round(t.gpu_peak)}%` : '无独立 GPU';
    $('#kpi-vram').textContent = latest.vram_total > 0 ? `${latest.vram_used.toFixed(1)} / ${latest.vram_total.toFixed(0)} GB` : 'N/A';
    $('#kpi-gpu-name').textContent = t.gpu_name || t.provider.toUpperCase();
    $('#kpi-cpu-cur').textContent = cpuStr;
    $('#kpi-cpu-peak').textContent = `峰值 ${Math.round(t.cpu_peak || 0)}%`;
    $('#kpi-engine').textContent = (t.provider || 'cpu').toUpperCase();

    // Draw crisp SVG chart
    const samples = t.samples || [];
    const w = 540;
    const h = 152;
    const padL = 34;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const windowSec = t.window_seconds || 1800;
    const nowTs = latest.ts || Date.now() / 1000;
    const startTs = nowTs - windowSec;

    const toXY = (ts, pct) => {
      const xr = Math.min(Math.max((ts - startTs) / windowSec, 0), 1);
      const yr = Math.min(Math.max((pct || 0) / 100, 0), 1);
      return [padL + xr * plotW, padT + (1 - yr) * plotH];
    };

    const buildSeries = (key) => {
      let pts = samples
        .filter((s) => s[key] !== null && s[key] !== undefined)
        .map((s) => toXY(s.ts, s[key]));
      if (!pts.length) return { line: '', area: '' };
      if (pts.length === 1) {
        pts = [[Math.max(padL, pts[0][0] - 8), pts[0][1]], pts[0]];
      }
      const line = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
      const baseY = (padT + plotH).toFixed(1);
      const area = `${line} L${pts[pts.length - 1][0].toFixed(1)},${baseY} L${pts[0][0].toFixed(1)},${baseY} Z`;
      return { line, area };
    };

    const gpuSeries = buildSeries('gpu');
    const cpuSeries = buildSeries('cpu');

    const gridLines = [0, 25, 50, 75, 100]
      .map((pct) => {
        const y = (padT + (1 - pct / 100) * plotH).toFixed(1);
        return `
          <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>
          <text x="${padL - 6}" y="${Number(y) + 3}" text-anchor="end" font-size="10" fill="#94a3b8">${pct}%</text>
        `;
      })
      .join('');

    const timeLabels = [[30, '-30m'], [20, '-20m'], [10, '-10m'], [0, '现在']]
      .map(([mins, lbl]) => {
        const x = (padL + (1 - mins / 30) * plotW).toFixed(1);
        const anchor = mins === 30 ? 'start' : (mins === 0 ? 'end' : 'middle');
        return `<text x="${x}" y="${h - 5}" text-anchor="${anchor}" font-size="10" fill="#94a3b8">${lbl}</text>`;
      })
      .join('');

    $('#telemetry-svg-wrap').innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" style="display:block;">
        <defs>
          <linearGradient id="grad-gpu" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#10b981" stop-opacity="0.22"/>
            <stop offset="100%" stop-color="#10b981" stop-opacity="0.01"/>
          </linearGradient>
          <linearGradient id="grad-cpu" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#6366f1" stop-opacity="0.16"/>
            <stop offset="100%" stop-color="#6366f1" stop-opacity="0.01"/>
          </linearGradient>
        </defs>
        ${gridLines}
        ${cpuSeries.area ? `<path d="${cpuSeries.area}" fill="url(#grad-cpu)"/>` : ''}
        ${cpuSeries.line ? `<path d="${cpuSeries.line}" fill="none" stroke="#6366f1" stroke-width="1.8" stroke-linejoin="round"/>` : ''}
        ${gpuSeries.area ? `<path d="${gpuSeries.area}" fill="url(#grad-gpu)"/>` : ''}
        ${gpuSeries.line ? `<path d="${gpuSeries.line}" fill="none" stroke="#10b981" stroke-width="2.1" stroke-linejoin="round"/>` : ''}
        ${timeLabels}
      </svg>
    `;
  }

  // ── Render: Asset Library ───────────────────────────────────────────────
  function renderAssets() {
    const a = state.assets;
    $$('#asset-cat-tabs .seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.cat === a.category);
    });

    const folderSel = $('#asset-folder-filter');
    const folderOpts = ['all', ...a.folders];
    folderSel.innerHTML = folderOpts
      .map((f) => `<option value="${escHtml(f)}">${f === 'all' ? '全部文件夹' : (f === '.' ? '. (根目录)' : escHtml(f))}</option>`)
      .join('');
    folderSel.value = folderOpts.includes(a.folder) ? a.folder : 'all';

    const moveDest = $('#asset-batch-move-dest');
    moveDest.innerHTML = a.folders
      .map((f) => `<option value="${escHtml(f)}">${f === '.' ? '. (根目录)' : escHtml(f)}</option>`)
      .join('');

    const totalBytes = a.items.reduce((acc, it) => acc + (it.size_bytes || 0), 0);
    $('#asset-stat-text').textContent = `共 ${a.items.length} 项 · ${formatBytes(totalBytes)}`;

    // Batch selection bar
    const selCnt = a.selectedRels.size;
    $('#asset-batch-bar').classList.toggle('hidden', selCnt === 0);
    $('#asset-selected-count').textContent = String(selCnt);

    const grid = $('#asset-grid');
    const empty = $('#assets-empty');
    if (!a.items.length) {
      grid.innerHTML = '';
      empty.classList.remove('hidden');
      a.activeRel = null;
      renderAssetInspector();
      return;
    }

    empty.classList.add('hidden');
    if (!a.activeRel || !a.items.some((x) => x.rel_path === a.activeRel)) {
      const firstMedia = a.items.find((x) => x.kind === 'image' || x.kind === 'video');
      a.activeRel = (firstMedia || a.items[0]).rel_path;
    }

    const grpToggle = $('#btn-asset-group-toggle');
    if (grpToggle) {
      grpToggle.classList.toggle('hidden', a.category !== 'outputs');
      grpToggle.classList.toggle('active', !!a.groupByHead);
    }

    const renderAssetCard = (it) => {
      const isActive = it.rel_path === a.activeRel;
      const isChecked = a.selectedRels.has(it.rel_path);
      let mediaHtml = '';
      if (it.kind === 'image') {
        mediaHtml = `<img loading="lazy" src="${escHtml(it.thumb_url || it.url)}" alt="${escHtml(it.name)}" />`;
      } else if (it.kind === 'video') {
        mediaHtml = `
          <video preload="metadata" muted playsinline src="${escHtml(it.url)}#t=0.1"></video>
          <span class="play-badge" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
          </span>
        `;
      } else {
        mediaHtml = '<span style="color:#94a3b8;font-weight:700;font-size:13px;">ZIP</span>';
      }

      const extTag = it.is_norm ? `NORM·${it.norm_count || 2}` : (it.ext || 'FILE');
      return `
        <div class="asset-card ${isActive ? 'active' : ''} ${isChecked ? 'selected' : ''}" data-asset-rel="${escHtml(it.rel_path)}">
          <div class="asset-thumb">
            <input type="checkbox" class="asset-check" data-check-rel="${escHtml(it.rel_path)}" ${isChecked ? 'checked' : ''} aria-label="选择 ${escHtml(it.name)}" />
            <span class="asset-ext">${escHtml(extTag)}</span>
            ${mediaHtml}
          </div>
          <div class="asset-info">
            <div class="asset-name" title="${escHtml(it.name)}">${escHtml(it.name)}</div>
            <div class="asset-meta">
              <span class="truncate">${it.folder === '.' ? '根目录' : escHtml(it.folder)}</span>
              <span class="tabular">${formatBytes(it.size_bytes)}</span>
            </div>
          </div>
        </div>
      `;
    };

    if (a.category === 'outputs' && a.groupByHead) {
      grid.classList.add('grouped');
      const groupsMap = new Map();
      for (const it of a.items) {
        const key = (it.source_head || '').trim() || '__unassigned__';
        if (!groupsMap.has(key)) {
          groupsMap.set(key, {
            key,
            label: key === '__unassigned__' ? '其他 / 未标记人物' : key,
            thumb: it.source_head_thumb || null,
            items: [],
            bytes: 0,
            latestMtime: 0,
          });
        }
        const g = groupsMap.get(key);
        g.items.push(it);
        g.bytes += Number(it.size_bytes || 0);
        if ((it.mtime || 0) > g.latestMtime) g.latestMtime = it.mtime || 0;
        if (!g.thumb && it.source_head_thumb) g.thumb = it.source_head_thumb;
      }

      const groups = Array.from(groupsMap.values()).sort((x, y) => {
        if (x.key === '__unassigned__') return 1;
        if (y.key === '__unassigned__') return -1;
        return y.latestMtime - x.latestMtime;
      });

      grid.innerHTML = groups.map((g) => {
        const isCollapsed = a.collapsedHeads.has(g.key);
        const allSelected = g.items.length > 0 && g.items.every((it) => a.selectedRels.has(it.rel_path));
        const avatarHtml = g.thumb
          ? `<img class="asset-group-avatar" src="${escHtml(g.thumb)}" alt="${escHtml(g.label)}" />`
          : `<span class="asset-group-avatar-fallback">${escHtml(g.key === '__unassigned__' ? '?' : g.label.slice(0, 1).toUpperCase())}</span>`;
        return `
          <section class="asset-group ${isCollapsed ? 'collapsed' : ''}" data-head-group="${escHtml(g.key)}">
            <div class="asset-group-head" data-toggle-head-group="${escHtml(g.key)}">
              <div class="asset-group-left">
                <span class="asset-group-caret" aria-hidden="true">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
                </span>
                ${avatarHtml}
                <span class="asset-group-title" title="${escHtml(g.label)}">${escHtml(g.label)}</span>
                <span class="badge badge-neutral tabular">${g.items.length} 项</span>
                <span class="asset-group-stat tabular">${formatBytes(g.bytes)}</span>
              </div>
              <div class="asset-group-actions">
                <button type="button" class="link-btn" data-select-head-group="${escHtml(g.key)}">${allSelected ? '取消全选' : '全选本组'}</button>
              </div>
            </div>
            <div class="asset-group-body">
              ${g.items.map(renderAssetCard).join('')}
            </div>
          </section>
        `;
      }).join('');
    } else {
      grid.classList.remove('grouped');
      grid.innerHTML = a.items.map(renderAssetCard).join('');
    }

    renderAssetInspector();
  }

  function renderAssetInspector() {
    const a = state.assets;
    const item = a.items.find((x) => x.rel_path === a.activeRel) || null;
    const placeholder = $('#insp-placeholder');
    const img = $('#insp-img');
    const vid = $('#insp-video');
    const meta = $('#insp-meta');
    const badge = $('#insp-ext-badge');

    if (!item) {
      placeholder.classList.remove('hidden');
      img.classList.add('hidden');
      vid.pause();
      vid.classList.add('hidden');
      meta.classList.add('hidden');
      badge.classList.add('hidden');
      return;
    }

    placeholder.classList.add('hidden');
    meta.classList.remove('hidden');
    badge.classList.remove('hidden');
    badge.textContent = item.ext || kindLabel(item.kind);

    if (item.kind === 'video') {
      img.classList.add('hidden');
      if (vid.dataset.src !== item.url) {
        vid.dataset.src = item.url;
        vid.src = item.url;
      }
      vid.classList.remove('hidden');
    } else if (item.kind === 'image') {
      vid.pause();
      vid.classList.add('hidden');
      img.src = item.url;
      img.classList.remove('hidden');
    } else {
      vid.pause();
      vid.classList.add('hidden');
      img.classList.add('hidden');
      placeholder.textContent = `压缩包文件：${item.name}`;
      placeholder.classList.remove('hidden');
    }

    $('#insp-name').textContent = item.name;
    const srcHeadEl = $('#insp-source-head');
    if (srcHeadEl) {
      if (item.is_norm) {
        const simTxt = typeof item.avg_similarity === 'number' ? ` · 相似度 ${item.avg_similarity.toFixed(3)}` : '';
        srcHeadEl.textContent = `融合向量 (${item.norm_count || 2}图${simTxt})`;
      } else if (item.source_head) {
        srcHeadEl.textContent = item.source_count > 1
          ? `${item.source_head} (平均${item.source_count}图)`
          : item.source_head;
      } else {
        srcHeadEl.textContent = '-';
      }
    }
    $('#insp-folder').textContent = item.folder === '.' ? '根目录' : item.folder;
    $('#insp-size').textContent = formatBytes(item.size_bytes);
    $('#insp-mtime').textContent = item.mtime_str;
    $('#insp-rel').textContent = item.rel_path;
    $('#insp-rel').title = item.rel_path;
    $('#btn-insp-download').href = item.download_url;

    const btnLoad = $('#btn-insp-load');
    const btnAddExtra = $('#btn-insp-add-extra');
    if (item.kind === 'archive') {
      btnLoad.classList.add('hidden');
      btnAddExtra?.classList.add('hidden');
    } else {
      btnLoad.classList.remove('hidden');
      btnLoad.textContent = a.category === 'heads'
        ? '⚡ 设为当前 AI 人物头像'
        : '⚡ 载入到工作台';
      if (btnAddExtra) {
        const showExtra = a.category === 'heads' && item.kind === 'image' && !item.is_norm;
        btnAddExtra.classList.toggle('hidden', !showExtra);
      }
      const wanRow = $('#insp-wan-actions');
      if (wanRow) {
        const showWan = state.wan.online && item.kind === 'image';
        wanRow.classList.toggle('hidden', !showWan);
      }
    }
  }

  // ── Data Fetching & Polling ─────────────────────────────────────────────
  async function loadStatus() {
    try {
      const data = await apiJson('/api/status');
      state.status = data;
      state.heads = data.heads || [];
      state.outputFolders = data.output_folders || ['.'];

      if (state.selectedHead && state.selectedHead.category === 'heads') {
        const still = state.heads.find((h) => h.rel_path === state.selectedHead.rel_path);
        if (!still) state.selectedHead = state.heads[0] || null;
      }

      const c = data.counts || {};
      const totalAssets = (c.outputs || 0) + (c.inputs || 0) + (c.heads || 0);
      $('#nav-assets-count').textContent = String(totalAssets);
      $('#cnt-outputs').textContent = String(c.outputs || 0);
      $('#cnt-inputs').textContent = String(c.inputs || 0);
      $('#cnt-heads').textContent = String(c.heads || 0);

      renderHeads();
      renderOutputFolders();
      renderStage();
    } catch (err) {
      console.warn('loadStatus failed:', err);
    }
  }

  function sendQueueAllDoneNotification(queueData) {
    if (!state.notifyEnabled) return;
    if (typeof window.Notification === 'undefined' || Notification.permission !== 'granted') return;
    const doneCnt = queueData.done_count || 0;
    const failedCnt = (queueData.jobs || []).filter((j) => j.status === 'failed').length;
    const body = failedCnt > 0
      ? `队列已全部结束：24h 内完成 ${doneCnt} 个，未完成 ${failedCnt} 个。点击查看结果。`
      : `全部任务已执行完成（24h 内共完成 ${doneCnt} 个）。点击回到工作台查看产物。`;
    try {
      const n = new Notification('Roop Studio · 全部任务已完成', {
        body,
        tag: 'roop-studio-queue-done',
      });
      n.onclick = () => {
        window.focus();
        n.close();
      };
    } catch (_) {
      // ignore Notification constructor errors
    }
  }

  async function loadQueue() {
    try {
      const data = await apiJson('/api/queue');
      // Notify user cleanly when a tracked job finishes or fails
      let anyFinished = false;
      for (const j of data.jobs || []) {
        const prev = state.notifiedJobStates.get(j.id);
        if (prev && prev !== j.status) {
          if (j.status === 'done') {
            showToast(`${j.filename} 换脸完成（耗时 ${j.elapsed}）`, 'success', `任务 ${j.id} 已完成`);
            anyFinished = true;
            if (state.stageJobId === j.id || state.stageMode !== 'staging') {
              state.stageMode = 'job';
              state.stageJobId = j.id;
            }
          } else if (j.status === 'failed') {
            showToast(`${j.filename}：${j.progress}`, 'error', `任务 ${j.id} 未完成`);
          }
        }
        state.notifiedJobStates.set(j.id, j.status);
      }

      const activeNow = (data.running_count || 0) + (data.pending_count || 0);
      if (state.prevQueueActiveCount !== null && state.prevQueueActiveCount > 0 && activeNow === 0) {
        sendQueueAllDoneNotification(data);
      }
      state.prevQueueActiveCount = activeNow;

      const anyLoraDone = (data.jobs || []).some(
        (j) => j.kind === 'lora_download' && j.status === 'done' && state.notifiedJobStates.get(j.id) !== 'done'
      );
      state.queue = data;
      renderQueue();
      if (anyFinished) {
        loadStatus();
        if (state.activeTab === 'assets') loadAssets();
      }
      if (anyLoraDone && state.wan.online) {
        loadWanLoras();
      }
    } catch (_) {
      // ignore transient poll error
    }
  }

  async function loadTelemetry() {
    try {
      const data = await apiJson('/api/telemetry');
      state.telemetry = data;
      renderTelemetry();
    } catch (_) {
      // ignore transient poll error
    }
  }

  async function loadAssets() {
    const a = state.assets;
    try {
      const qs = new URLSearchParams({
        category: a.category,
        folder: a.folder,
        q: a.query,
      });
      const data = await apiJson(`/api/assets?${qs.toString()}`);
      a.folders = data.folders || ['.'];
      a.items = data.items || [];
      a.loadedOnce = true;
      // Prune selections no longer visible
      const valid = new Set(a.items.map((x) => x.rel_path));
      for (const r of Array.from(a.selectedRels)) {
        if (!valid.has(r)) a.selectedRels.delete(r);
      }
      renderAssets();
    } catch (err) {
      showToast(err.message, 'error', '加载资产失败');
    }
  }

  // ── Core User Actions ───────────────────────────────────────────────────
  async function handleMainUpload(fileList) {
    if (!fileList || !fileList.length || state.uploading) return;
    state.uploading = true;
    try {
      const { items, hitCount, uploadCount, savedBytes } = await ingestFiles(fileList, 'inputs', {
        showBanner: true,
        dedupCategories: ['inputs', 'outputs', 'heads'],
      });
      if (!items.length) {
        setUploadBanner(false);
        return;
      }

      const savedStr = formatBytes(savedBytes);
      if (hitCount > 0 && uploadCount === 0) {
        setUploadBanner(true, `⚡ 秒传命中 ${hitCount} 个文件（省去 ${savedStr} 上传）`, null, true);
        showToast(`已直接复用云端文件，省去 ${savedStr} 网络传输`, 'success', `⚡ 秒传命中 (${hitCount})`);
      } else if (hitCount > 0) {
        setUploadBanner(true, `⚡ 秒传 ${hitCount} 个（省去 ${savedStr}）+ 新上传 ${uploadCount} 个`, null, true);
        showToast(`秒传 ${hitCount} 个，新上传 ${uploadCount} 个并写入索引`, 'success', '上传完成');
      } else {
        setUploadBanner(true, `✅ 已上传 ${uploadCount} 个文件并实时写入 SQLite 索引`, null, true);
        showToast(`已上传 ${uploadCount} 个素材`, 'success', '上传完成');
      }

      loadStatus();

      if ($('#opt-auto-enqueue').checked) {
        await submitEnqueue(items);
      } else {
        addItemsToStaging(items);
      }
      setTimeout(() => setUploadBanner(false), 4500);
    } catch (err) {
      setUploadBanner(false);
      showToast(err.message, 'error', '上传失败');
    } finally {
      state.uploading = false;
    }
  }

  async function handleHeadUpload(fileList) {
    if (!fileList || !fileList.length) return;
    try {
      const { items, hitCount, savedBytes } = await ingestFiles([fileList[0]], 'heads', {
        showBanner: false,
        dedupCategories: ['heads'],
      });
      if (!items.length) return;
      state.selectedHead = items[0];
      await loadStatus();
      renderHeads();
      if (hitCount > 0) {
        showToast(`复用已有头像 ${items[0].name}（省去 ${formatBytes(savedBytes)}）`, 'success', '⚡ 头像秒传命中');
      } else {
        showToast(`已载入并归档头像：${items[0].name}`, 'success', '人物头像已更新');
      }
    } catch (err) {
      showToast(err.message, 'error', '头像上传失败');
    }
  }

  async function handleExtraHeadsUpload(fileList) {
    if (!fileList || !fileList.length) return;
    try {
      const { items, hitCount, savedBytes } = await ingestFiles(fileList, 'heads', {
        showBanner: false,
        dedupCategories: ['heads'],
      });
      for (const it of items) {
        const dupMain = state.selectedHead && state.selectedHead.rel_path === it.rel_path && state.selectedHead.category === it.category;
        const dupExtra = state.extraHeads.some((x) => x.rel_path === it.rel_path && x.category === it.category);
        if (!dupMain && !dupExtra) {
          state.extraHeads.push(it);
        }
      }
      renderExtraHeads();
      loadStatus();
      const suffix = hitCount > 0 ? `（其中 ${hitCount} 张秒传省去 ${formatBytes(savedBytes)}）` : '';
      showToast(`已添加 ${items.length} 张平均脸参考图${suffix}`, 'success', '多图平均脸已更新');
    } catch (err) {
      showToast(err.message, 'error', '参考图上传失败');
    }
  }

  async function submitEnqueue(overrideTargets = null) {
    const targets = overrideTargets || state.staging;
    if (!state.selectedHead) {
      showToast('请先在左侧选择或上传一张 AI 人物头像', 'warning', '尚未选定人物');
      return;
    }
    if (!targets.length) {
      showToast('请先拖入至少一张图片或一段视频素材', 'warning', '尚未添加目标素材');
      return;
    }

    const headSources = [
      { category: state.selectedHead.category, rel_path: state.selectedHead.rel_path },
      ...state.extraHeads.map((h) => ({ category: h.category, rel_path: h.rel_path })),
    ];

    const payload = {
      head_sources: headSources,
      targets: targets.map((t) => ({ category: t.category, rel_path: t.rel_path })),
      output_folder: $('#output-folder-select').value || '.',
      use_enhancer: $('#opt-enhancer').checked,
      use_many_faces: $('#opt-many-faces').checked,
      keep_fps: $('#opt-keep-fps').checked,
      skip_nonswap_frame: $('#opt-skip-nonswap').checked,
      face_sim_dist: parseFloat($('#opt-face-sim').value) || 0.95,
      threads: parseInt($('#opt-threads').value, 10) || 4,
    };

    try {
      const res = await apiJson('/api/queue/enqueue', {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      if (!overrideTargets) {
        state.staging = [];
        state.selectedStagingId = null;
        renderStaging();
      }
      if (res.job_ids && res.job_ids.length) {
        res.job_ids.forEach((id) => state.trackedJobIds.add(id));
        state.stageMode = 'job';
        state.stageJobId = res.job_ids[0];
      }
      if (res.queue) {
        state.queue = res.queue;
        state.prevQueueActiveCount = (res.queue.running_count || 0) + (res.queue.pending_count || 0);
        for (const j of res.queue.jobs || []) {
          state.notifiedJobStates.set(j.id, j.status);
        }
        renderQueue();
      }
      showToast(
        `已加入全局队列 (${res.added} 个任务)，可随时继续上传追加新文件`,
        'success',
        '任务已入队'
      );
    } catch (err) {
      showToast(err.message, 'error', '入队失败');
    }
  }

  async function queueAction(action, jobId = '', extra = {}) {
    try {
      let endpoint = '';
      let body = {};
      if (action === 'cancel') {
        endpoint = '/api/queue/cancel';
        body = { job_id: jobId };
      } else if (action === 'up' || action === 'down') {
        endpoint = '/api/queue/move';
        body = { job_id: jobId, direction: action };
      } else if (action === 'reorder') {
        endpoint = '/api/queue/reorder';
        body = { src_id: jobId, dst_id: extra.dst_id };
      } else if (action === 'cancel_all') {
        endpoint = '/api/queue/cancel-pending';
      } else if (action === 'clear_finished') {
        endpoint = '/api/queue/clear-finished';
      }
      const res = await apiJson(endpoint, { method: 'POST', body: JSON.stringify(body) });
      if (res.queue) {
        state.queue = res.queue;
        renderQueue();
      }
      if (action === 'cancel' && res.message) showToast(res.message, 'info', '任务队列');
      if (action === 'cancel_all') showToast(res.cancelled ? `已取消 ${res.cancelled} 个排队任务` : '当前无排队任务', 'info');
      if (action === 'clear_finished') showToast(res.cleared ? `已清理 ${res.cleared} 条历史记录` : '没有可清理的已结束记录', 'info');
    } catch (err) {
      showToast(err.message, 'error', '队列操作失败');
    }
  }

  // ── Event Binding ───────────────────────────────────────────────────────
  function bindEvents() {
    // Prevent browser opening dropped files outside dropzones
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());

    // Topbar Tabs
    $$('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    // 0ms Popover Triggers
    $('#pill-queue').addEventListener('click', (e) => {
      e.stopPropagation();
      setOpenPopover('queue');
    });
    $('#pill-telemetry').addEventListener('click', (e) => {
      e.stopPropagation();
      setOpenPopover('telemetry');
    });

    // Auto-shutdown timer controls inside telemetry popover
    const stepAutoStopInput = (deltaH) => {
      const inp = $('#autostop-input');
      if (!inp) return;
      const raw = inp.value.trim().toLowerCase().replace(/[h小时]+$/g, '');
      let baseH = parseFloat(raw);
      if (Number.isNaN(baseH)) {
        const remSec = state.autoStop ? Math.max(0, (state.autoStop.stopAtMs - Date.now()) / 1000) : 0;
        baseH = remSec / 3600;
      }
      const nextH = Math.max(0.1, Math.min(24, Math.round((baseH + deltaH) * 10) / 10));
      inp.value = String(nextH);
      inp.focus();
    };
    $('#btn-autostop-plus')?.addEventListener('click', () => stepAutoStopInput(0.5));
    $('#btn-autostop-minus')?.addEventListener('click', () => stepAutoStopInput(-0.5));
    const applyAutoStopInput = () => {
      const val = ($('#autostop-input')?.value || '').trim();
      if (!val) {
        showToast('请先点击 +/- 或输入小时数（如 1.5）', 'warning', '请输入时间');
        return;
      }
      adjustAutoStop({ value: val });
    };
    $('#btn-autostop-apply')?.addEventListener('click', applyAutoStopInput);
    $('#autostop-input')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        applyAutoStopInput();
      }
    });

    // Close popovers & pinned job detail card on outside click or Escape
    document.addEventListener('click', (e) => {
      if (state.pinnedDetailJobId && !e.target.closest('#job-detail-card') && !e.target.closest('.q-info-btn')) {
        hideJobDetailCard(true);
      }
      if (!state.openPopover) return;
      if (e.target.closest('#popover-queue') || e.target.closest('#popover-telemetry') || e.target.closest('#job-detail-card')) return;
      if (e.target.closest('#pill-queue') || e.target.closest('#pill-telemetry')) return;
      setOpenPopover(null);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (state.pinnedDetailJobId) hideJobDetailCard(true);
        else if (!$('#lora-modal-backdrop')?.classList.contains('hidden')) closeLoraModal();
        else if (!$('#modal-backdrop').classList.contains('hidden')) closeModal();
        else if (state.openPopover) setOpenPopover(null);
      }
    });

    // Queue job info button: 0ms hover + click-to-pin detail portal
    const qListEl = $('#queue-popover-list');
    const detailCardEl = $('#job-detail-card');
    qListEl?.addEventListener('mouseover', (e) => {
      const btn = e.target.closest('.q-info-btn');
      if (!btn || state.pinnedDetailJobId) return;
      showJobDetailCard(btn.dataset.qInfo, btn, false);
    });
    qListEl?.addEventListener('mouseout', (e) => {
      const btn = e.target.closest('.q-info-btn');
      if (!btn || state.pinnedDetailJobId) return;
      const to = e.relatedTarget;
      if (to && (btn.contains(to) || detailCardEl?.contains(to))) return;
      clearTimeout(state.detailHideTimer);
      state.detailHideTimer = setTimeout(() => hideJobDetailCard(false), 120);
    });
    qListEl?.addEventListener('click', (e) => {
      const btn = e.target.closest('.q-info-btn');
      if (!btn) return;
      e.stopPropagation();
      const jid = btn.dataset.qInfo;
      if (state.pinnedDetailJobId === jid) {
        hideJobDetailCard(true);
      } else {
        showJobDetailCard(jid, btn, true);
      }
    });
    detailCardEl?.addEventListener('mouseenter', () => clearTimeout(state.detailHideTimer));
    detailCardEl?.addEventListener('mouseleave', () => {
      if (!state.pinnedDetailJobId) {
        clearTimeout(state.detailHideTimer);
        state.detailHideTimer = setTimeout(() => hideJobDetailCard(false), 120);
      }
    });
    qListEl?.addEventListener('scroll', () => {
      const activeId = state.pinnedDetailJobId || state.hoveredDetailJobId;
      if (!activeId) return;
      const btn = qListEl.querySelector(`.q-info-btn[data-q-info="${CSS.escape(activeId)}"]`);
      if (btn) positionJobDetailCard(btn);
    });

    // Modal controls
    $('#modal-close').addEventListener('click', closeModal);
    $('#modal-cancel').addEventListener('click', closeModal);
    $('#modal-backdrop').addEventListener('click', (e) => {
      if (e.target === $('#modal-backdrop')) closeModal();
    });
    $('#modal-confirm').addEventListener('click', async () => {
      if (!modalOnConfirm) return closeModal();
      const fn = modalOnConfirm;
      const keep = await fn();
      if (keep !== false) closeModal();
    });

    // Sidebar: Head dropzone & library
    const headDz = $('#head-dropzone');
    const headInp = $('#head-file-input');
    headDz.addEventListener('click', () => headInp.click());
    headInp.addEventListener('change', () => {
      handleHeadUpload(headInp.files);
      headInp.value = '';
    });
    headDz.addEventListener('dragover', (e) => { e.preventDefault(); headDz.classList.add('drag-over'); });
    headDz.addEventListener('dragleave', () => headDz.classList.remove('drag-over'));
    headDz.addEventListener('drop', (e) => {
      e.preventDefault();
      headDz.classList.remove('drag-over');
      if (e.dataTransfer?.files?.length) handleHeadUpload(e.dataTransfer.files);
    });

    $('#head-select').addEventListener('change', (e) => {
      const found = state.heads.find((h) => h.rel_path === e.target.value);
      if (found) {
        state.selectedHead = found;
        renderHeads();
      }
    });

    $('#btn-refresh-heads').addEventListener('click', async () => {
      await loadStatus();
      showToast(`人物库已同步（共 ${state.heads.length} 位人物）`, 'info', '已刷新');
    });

    $('#btn-toggle-save-head').addEventListener('click', () => {
      const row = $('#save-head-row');
      row.classList.toggle('hidden');
      if (!row.classList.contains('hidden')) {
        $('#save-head-name').focus();
      }
    });

    $('#btn-save-head-confirm').addEventListener('click', async () => {
      if (!state.selectedHead) {
        showToast('请先上传或选择一个人物头像', 'warning');
        return;
      }
      const name = $('#save-head-name').value.trim();
      try {
        const res = await apiJson('/api/heads/save', {
          method: 'POST',
          body: JSON.stringify({
            category: state.selectedHead.category,
            rel_path: state.selectedHead.rel_path,
            name,
          }),
        });
        state.heads = res.heads || state.heads;
        state.selectedHead = res.head;
        $('#save-head-name').value = '';
        $('#save-head-row').classList.add('hidden');
        renderHeads();
        loadStatus();
        showToast(`已保存到人物库：${res.head.name}`, 'success');
      } catch (err) {
        showToast(err.message, 'error', '保存失败');
      }
    });

    // Multi-head Norm Embedding (click + drag-and-drop on entire accordion)
    $('#btn-add-extra-heads').addEventListener('click', () => $('#extra-heads-input').click());
    $('#extra-heads-input').addEventListener('change', (e) => {
      handleExtraHeadsUpload(e.target.files);
      e.target.value = '';
    });
    $('#extra-head-picker')?.addEventListener('change', (e) => {
      const rel = e.target.value;
      if (!rel) return;
      const found = state.heads.find((h) => h.rel_path === rel);
      e.target.value = '';
      if (!found) return;
      const dupMain = state.selectedHead && state.selectedHead.rel_path === found.rel_path && state.selectedHead.category === found.category;
      const dupExtra = state.extraHeads.some((x) => x.rel_path === found.rel_path && x.category === found.category);
      if (!dupMain && !dupExtra) {
        state.extraHeads.push(found);
        renderExtraHeads();
        showToast(`已从人物库添加参考图：${found.name}`, 'success', '多图平均脸已更新');
      }
    });
    const multiAcc = $('#acc-multi-head');
    if (multiAcc) {
      multiAcc.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.stopPropagation();
        multiAcc.classList.add('drag-over');
        if (!multiAcc.open) multiAcc.open = true;
      });
      multiAcc.addEventListener('dragleave', (e) => {
        if (!multiAcc.contains(e.relatedTarget)) {
          multiAcc.classList.remove('drag-over');
        }
      });
      multiAcc.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        multiAcc.classList.remove('drag-over');
        if (e.dataTransfer?.files?.length) {
          handleExtraHeadsUpload(e.dataTransfer.files);
        }
      });
    }
    $('#extra-heads-list').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-remove-extra]');
      if (!btn) return;
      const idx = parseInt(btn.dataset.removeExtra, 10);
      if (!Number.isNaN(idx)) {
        state.extraHeads.splice(idx, 1);
        renderExtraHeads();
      }
    });

    $('#btn-save-norm-head')?.addEventListener('click', async () => {
      if (!state.selectedHead || !state.extraHeads.length) {
        showToast('请先选定主头像并添加至少 1 张附加参考图', 'warning', '参考图不足');
        return;
      }
      const btn = $('#btn-save-norm-head');
      const nameInput = $('#save-norm-name');
      const assetName = (nameInput?.value || '').trim() || defaultNormAssetName();
      const sources = [
        { category: state.selectedHead.category, rel_path: state.selectedHead.rel_path },
        ...state.extraHeads.map((h) => ({ category: h.category, rel_path: h.rel_path })),
      ];
      btn.disabled = true;
      const oldLabel = btn.textContent;
      btn.textContent = '计算中...';
      try {
        const res = await apiJson('/api/heads/save-norm', {
          method: 'POST',
          body: JSON.stringify({ sources, name: assetName }),
        });
        state.heads = res.heads || state.heads;
        state.selectedHead = res.head;
        state.extraHeads = [];
        if (nameInput) nameInput.value = '';
        renderHeads();
        loadStatus();
        const sims = res.head?.similarities || [];
        const meanCos = res.head?.avg_similarity;
        const lowOnes = sims.filter((s) => s.cosine < 0.65).map((s) => `${s.name}(${s.cosine.toFixed(2)})`);
        const msg = lowOnes.length
          ? `已保存 ${res.head.name}（均值 ${meanCos?.toFixed(3)}），注意偏低参考图：${lowOnes.join(', ')}`
          : `已保存 ${res.head.name}（${res.head.norm_count} 图融合，平均余弦相似度 ${meanCos?.toFixed(3)}），已自动设为当前人物`;
        showToast(msg, lowOnes.length ? 'warning' : 'success', '平均脸资产已生成', 6000);
      } catch (err) {
        showToast(err.message, 'error', '保存平均脸失败');
      } finally {
        btn.disabled = false;
        btn.textContent = oldLabel;
      }
    });

    // New output folder modal
    $('#btn-new-output-folder').addEventListener('click', () => {
      openModal({
        title: '新建输出归档文件夹',
        bodyHtml: '<label class="field-label">文件夹名称（创建于 outputs/ 下）</label><input type="text" id="m-folder-name" class="text-input" placeholder="如：武打CG_第一镜" />',
        confirmText: '创建文件夹',
        onConfirm: async () => {
          const name = ($('#m-folder-name')?.value || '').trim();
          if (!name) { showToast('请输入文件夹名称', 'warning'); return false; }
          try {
            const res = await apiJson('/api/assets/folder', {
              method: 'POST',
              body: JSON.stringify({ category: 'outputs', name }),
            });
            await loadStatus();
            renderOutputFolders(res.folder);
            showToast(`已创建输出目录：${res.folder}`, 'success');
          } catch (err) {
            showToast(err.message, 'error');
            return false;
          }
        },
      });
    });

    // Advanced params live summary
    $('#opt-threads').addEventListener('input', updateAdvSummary);
    $('#opt-face-sim').addEventListener('input', updateAdvSummary);

    // Main Unified Dropzone
    const mainDz = $('#main-dropzone');
    const mainInp = $('#main-file-input');
    mainDz.addEventListener('click', () => mainInp.click());
    mainInp.addEventListener('change', () => {
      handleMainUpload(mainInp.files);
      mainInp.value = '';
    });
    mainDz.addEventListener('dragover', (e) => { e.preventDefault(); mainDz.classList.add('drag-over'); });
    mainDz.addEventListener('dragleave', () => mainDz.classList.remove('drag-over'));
    mainDz.addEventListener('drop', (e) => {
      e.preventDefault();
      mainDz.classList.remove('drag-over');
      if (e.dataTransfer?.files?.length) handleMainUpload(e.dataTransfer.files);
    });

    // Staging interactions
    $('#staging-list').addEventListener('click', (e) => {
      const rmBtn = e.target.closest('[data-remove-staging]');
      if (rmBtn) {
        e.stopPropagation();
        const id = rmBtn.dataset.removeStaging;
        state.staging = state.staging.filter((x) => x.id !== id);
        if (state.selectedStagingId === id) {
          state.selectedStagingId = state.staging[0]?.id || null;
          if (!state.selectedStagingId) state.stageMode = 'welcome';
        }
        renderStaging();
        renderStage();
        return;
      }
      const row = e.target.closest('[data-staging-id]');
      if (row) {
        state.selectedStagingId = row.dataset.stagingId;
        state.stageMode = 'staging';
        renderStaging();
        renderStage();
      }
    });

    $('#btn-clear-staging').addEventListener('click', () => {
      state.staging = [];
      state.selectedStagingId = null;
      if (state.stageMode === 'staging') state.stageMode = 'welcome';
      renderStaging();
      renderStage();
    });

    $('#btn-pick-from-assets').addEventListener('click', () => {
      state.assets.category = 'inputs';
      state.assets.folder = 'all';
      switchTab('assets');
    });

    $('#btn-enqueue-submit').addEventListener('click', () => submitEnqueue());

    // Stage actions
    $('#btn-stage-log').addEventListener('click', () => {
      state.stageLogVisible = !state.stageLogVisible;
      renderStage();
    });
    $('#btn-stage-cancel').addEventListener('click', () => {
      const jid = $('#btn-stage-cancel').dataset.jobId;
      if (jid) queueAction('cancel', jid);
    });
    $('#btn-open-queue-from-stage').addEventListener('click', (e) => {
      e.stopPropagation();
      setOpenPopover('queue');
    });
    $('#recent-jobs-list').addEventListener('click', (e) => {
      const card = e.target.closest('[data-preview-job]');
      if (!card) return;
      state.stageMode = 'job';
      state.stageJobId = card.dataset.previewJob;
      state.stageLogVisible = false;
      renderStage();
    });

    // Queue Popover actions & HTML5 Drag-and-Drop Reorder
    const notifyChk = $('#opt-queue-notify');
    if (notifyChk) {
      const savedPref = localStorage.getItem('roop_queue_notify') === '1';
      if (savedPref && typeof window.Notification !== 'undefined' && Notification.permission === 'granted') {
        state.notifyEnabled = true;
        notifyChk.checked = true;
      }
      notifyChk.addEventListener('change', async () => {
        if (!notifyChk.checked) {
          state.notifyEnabled = false;
          localStorage.setItem('roop_queue_notify', '0');
          return;
        }
        if (typeof window.Notification === 'undefined') {
          notifyChk.checked = false;
          showToast('当前浏览器不支持系统通知', 'warning', '通知不可用');
          return;
        }
        let perm = Notification.permission;
        if (perm === 'default') {
          try {
            perm = await Notification.requestPermission();
          } catch (_) {
            perm = 'denied';
          }
        }
        if (perm === 'granted') {
          state.notifyEnabled = true;
          localStorage.setItem('roop_queue_notify', '1');
          showToast('队列全部执行完成后将通过浏览器发送通知', 'success', '已开启完成通知');
        } else {
          state.notifyEnabled = false;
          notifyChk.checked = false;
          localStorage.setItem('roop_queue_notify', '0');
          showToast('浏览器未授予通知权限，请在地址栏左侧网站设置中允许通知', 'warning', '通知权限被拒绝');
        }
      });
    }

    $('#btn-queue-clear').addEventListener('click', () => queueAction('clear_finished'));
    $('#btn-queue-cancel-all').addEventListener('click', () => queueAction('cancel_all'));
    $('#btn-queue-zip').addEventListener('click', async () => {
      try {
        const res = await apiJson('/api/queue/pack-zip', { method: 'POST', body: '{}' });
        showToast(`已打包 ${res.count} 个成品，开始下载 ${res.name}`, 'success', '打包完成');
        const a = document.createElement('a');
        a.href = res.download_url;
        a.download = res.name;
        document.body.appendChild(a);
        a.click();
        a.remove();
        loadStatus();
      } catch (err) {
        showToast(err.message, 'warning', '打包提示');
      }
    });

    const qList = $('#queue-popover-list');
    qList.addEventListener('click', (e) => {
      const previewBtn = e.target.closest('[data-preview-job]');
      if (previewBtn) {
        const jid = previewBtn.dataset.previewJob;
        const job = (state.queue.jobs || []).find((x) => x.id === jid);
        if (job && job.source === 'wan') {
          state.wan.activeJobId = jid;
          state.wan.activeBatchIdx = 0;
          switchTab('create');
          renderWanStage();
          setOpenPopover(null);
          return;
        }
        state.stageMode = 'job';
        state.stageJobId = jid;
        state.stageLogVisible = false;
        switchTab('workspace');
        renderStage();
        setOpenPopover(null);
        return;
      }
      const actBtn = e.target.closest('[data-q-action]');
      if (actBtn) {
        queueAction(actBtn.dataset.qAction, actBtn.dataset.jobId);
      }
    });

    qList.addEventListener('dragstart', (e) => {
      const item = e.target.closest('.q-item.pending[draggable="true"]');
      if (!item) return;
      state.draggedJobId = item.dataset.jobId;
      item.classList.add('dragging');
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', state.draggedJobId);
    });
    qList.addEventListener('dragend', () => {
      state.draggedJobId = null;
      qList.querySelectorAll('.q-item').forEach((el) => el.classList.remove('dragging', 'drag-over'));
    });
    qList.addEventListener('dragover', (e) => {
      const item = e.target.closest('.q-item.pending[draggable="true"]');
      if (!item || !state.draggedJobId || item.dataset.jobId === state.draggedJobId) return;
      e.preventDefault();
      qList.querySelectorAll('.q-item.drag-over').forEach((el) => el.classList.remove('drag-over'));
      item.classList.add('drag-over');
    });
    qList.addEventListener('dragleave', (e) => {
      const item = e.target.closest('.q-item.pending[draggable="true"]');
      if (item) item.classList.remove('drag-over');
    });
    qList.addEventListener('drop', (e) => {
      const item = e.target.closest('.q-item.pending[draggable="true"]');
      if (!item || !state.draggedJobId) return;
      e.preventDefault();
      const targetId = item.dataset.jobId;
      const srcId = state.draggedJobId;
      state.draggedJobId = null;
      item.classList.remove('drag-over');
      if (targetId && targetId !== srcId) {
        queueAction('reorder', srcId, { dst_id: targetId });
      }
    });

    // ── Asset Library Events ──────────────────────────────────────────────
    $('#asset-cat-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      state.assets.category = btn.dataset.cat;
      state.assets.folder = 'all';
      state.assets.selectedRels.clear();
      state.assets.activeRel = null;
      loadAssets();
    });

    $('#asset-folder-filter').addEventListener('change', (e) => {
      state.assets.folder = e.target.value;
      state.assets.selectedRels.clear();
      loadAssets();
    });

    let searchTimer = null;
    $('#asset-search').addEventListener('input', (e) => {
      state.assets.query = e.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadAssets, 180);
    });

    $('#btn-asset-refresh').addEventListener('click', () => {
      loadStatus();
      loadAssets();
      showToast('资产列表已刷新', 'info');
    });

    $('#btn-asset-new-folder').addEventListener('click', () => {
      openModal({
        title: `新建文件夹 (${state.assets.category})`,
        bodyHtml: '<label class="field-label">文件夹名称</label><input type="text" id="m-asset-folder" class="text-input" placeholder="如：特写镜头" />',
        confirmText: '新建',
        onConfirm: async () => {
          const name = ($('#m-asset-folder')?.value || '').trim();
          if (!name) { showToast('请输入文件夹名称', 'warning'); return false; }
          try {
            const res = await apiJson('/api/assets/folder', {
              method: 'POST',
              body: JSON.stringify({ category: state.assets.category, name }),
            });
            state.assets.folder = res.folder;
            await loadAssets();
            loadStatus();
            showToast(`已新建文件夹：${res.folder}`, 'success');
          } catch (err) {
            showToast(err.message, 'error');
            return false;
          }
        },
      });
    });

    $('#btn-asset-group-toggle')?.addEventListener('click', () => {
      state.assets.groupByHead = !state.assets.groupByHead;
      renderAssets();
    });

    $('#asset-grid').addEventListener('click', (e) => {
      const selGrpBtn = e.target.closest('[data-select-head-group]');
      if (selGrpBtn) {
        e.stopPropagation();
        const key = selGrpBtn.dataset.selectHeadGroup;
        const grpItems = state.assets.items.filter(
          (it) => ((it.source_head || '').trim() || '__unassigned__') === key
        );
        const allSel = grpItems.length > 0 && grpItems.every((it) => state.assets.selectedRels.has(it.rel_path));
        for (const it of grpItems) {
          if (allSel) state.assets.selectedRels.delete(it.rel_path);
          else state.assets.selectedRels.add(it.rel_path);
        }
        renderAssets();
        return;
      }
      const toggleGrp = e.target.closest('[data-toggle-head-group]');
      if (toggleGrp) {
        const key = toggleGrp.dataset.toggleHeadGroup;
        const sec = toggleGrp.closest('.asset-group');
        if (state.assets.collapsedHeads.has(key)) {
          state.assets.collapsedHeads.delete(key);
          sec?.classList.remove('collapsed');
        } else {
          state.assets.collapsedHeads.add(key);
          sec?.classList.add('collapsed');
        }
        return;
      }
      const chk = e.target.closest('.asset-check');
      if (chk) {
        e.stopPropagation();
        const rel = chk.dataset.checkRel;
        if (chk.checked) state.assets.selectedRels.add(rel);
        else state.assets.selectedRels.delete(rel);
        chk.closest('.asset-card')?.classList.toggle('selected', chk.checked);
        $('#asset-batch-bar').classList.toggle('hidden', state.assets.selectedRels.size === 0);
        $('#asset-selected-count').textContent = String(state.assets.selectedRels.size);
        return;
      }
      if (suppressAssetClick) {
        suppressAssetClick = false;
        return;
      }
      const card = e.target.closest('.asset-card');
      if (card) {
        state.assets.activeRel = card.dataset.assetRel;
        $$('#asset-grid .asset-card').forEach((c) => c.classList.toggle('active', c === card));
        renderAssetInspector();
      }
    });

    // Marquee / Rubber-band Toggle (XOR) Selection on Asset Gallery
    let suppressAssetClick = false;
    const gridWrap = $('#asset-grid-wrap');
    let marquee = null;

    const syncAssetSelectionDom = () => {
      const sel = state.assets.selectedRels;
      $$('#asset-grid .asset-card').forEach((card) => {
        const rel = card.dataset.assetRel;
        const on = sel.has(rel);
        card.classList.toggle('selected', on);
        const chk = card.querySelector('.asset-check');
        if (chk) chk.checked = on;
      });
      $('#asset-batch-bar').classList.toggle('hidden', sel.size === 0);
      $('#asset-selected-count').textContent = String(sel.size);
      // Sync per-group "全选本组 / 取消全选" button labels
      $$('#asset-grid [data-select-head-group]').forEach((btn) => {
        const key = btn.dataset.selectHeadGroup;
        const grpItems = state.assets.items.filter(
          (it) => ((it.source_head || '').trim() || '__unassigned__') === key
        );
        const allSel = grpItems.length > 0 && grpItems.every((it) => sel.has(it.rel_path));
        btn.textContent = allSel ? '取消全选' : '全选本组';
      });
    };

    gridWrap?.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      if (e.target.closest('button, input, select, a, .asset-group-head')) return;
      marquee = {
        startX: e.clientX,
        startY: e.clientY,
        active: false,
        boxEl: null,
        baseSelected: new Set(state.assets.selectedRels),
      };
    });

    window.addEventListener('mousemove', (e) => {
      if (!marquee) return;
      const dx = e.clientX - marquee.startX;
      const dy = e.clientY - marquee.startY;
      if (!marquee.active) {
        if (Math.hypot(dx, dy) < 6) return;
        marquee.active = true;
        gridWrap.classList.add('marquee-active');
        const box = document.createElement('div');
        box.className = 'marquee-box';
        document.body.appendChild(box);
        marquee.boxEl = box;
      }

      const left = Math.min(marquee.startX, e.clientX);
      const top = Math.min(marquee.startY, e.clientY);
      const width = Math.abs(dx);
      const height = Math.abs(dy);
      const right = left + width;
      const bottom = top + height;

      marquee.boxEl.style.left = `${left}px`;
      marquee.boxEl.style.top = `${top}px`;
      marquee.boxEl.style.width = `${width}px`;
      marquee.boxEl.style.height = `${height}px`;

      // Toggle (XOR) mode: only flip items inside box; keep outside items untouched
      const nextSel = new Set(marquee.baseSelected);
      $$('#asset-grid .asset-card').forEach((card) => {
        const rect = card.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;
        const hits = !(rect.right < left || rect.left > right || rect.bottom < top || rect.top > bottom);
        if (hits) {
          const rel = card.dataset.assetRel;
          if (marquee.baseSelected.has(rel)) nextSel.delete(rel);
          else nextSel.add(rel);
        }
      });
      state.assets.selectedRels = nextSel;
      syncAssetSelectionDom();
    });

    window.addEventListener('mouseup', () => {
      if (!marquee) return;
      const wasActive = marquee.active;
      if (marquee.boxEl) marquee.boxEl.remove();
      gridWrap.classList.remove('marquee-active');
      marquee = null;
      if (wasActive) {
        suppressAssetClick = true;
        setTimeout(() => { suppressAssetClick = false; }, 0);
      }
    });

    $('#btn-asset-batch-download')?.addEventListener('click', async () => {
      const rels = Array.from(state.assets.selectedRels);
      if (!rels.length) return;
      const btn = $('#btn-asset-batch-download');
      btn.disabled = true;
      try {
        const res = await apiJson('/api/assets/pack-zip', {
          method: 'POST',
          body: JSON.stringify({ category: state.assets.category, rel_paths: rels }),
        });
        const a = document.createElement('a');
        a.href = res.download_url;
        a.download = res.name || '';
        document.body.appendChild(a);
        a.click();
        a.remove();
        showToast(
          res.single ? `开始下载：${res.name}` : `已打包 ${res.count} 个文件，开始下载 ${res.name}`,
          'success',
          '批量下载'
        );
      } catch (err) {
        showToast(err.message, 'error', '下载失败');
      } finally {
        btn.disabled = false;
      }
    });

    $('#btn-asset-select-all').addEventListener('click', () => {
      state.assets.items.forEach((it) => state.assets.selectedRels.add(it.rel_path));
      renderAssets();
    });
    $('#btn-asset-clear-sel').addEventListener('click', () => {
      state.assets.selectedRels.clear();
      renderAssets();
    });

    $('#btn-asset-batch-move').addEventListener('click', async () => {
      const rels = Array.from(state.assets.selectedRels);
      const dest = $('#asset-batch-move-dest').value || '.';
      if (!rels.length) return;
      try {
        const res = await apiJson('/api/assets/move', {
          method: 'POST',
          body: JSON.stringify({ category: state.assets.category, rel_paths: rels, dest_folder: dest }),
        });
        state.assets.selectedRels.clear();
        await loadAssets();
        loadStatus();
        showToast(`已移动 ${res.moved} 个文件到 ${dest}`, 'success');
      } catch (err) {
        showToast(err.message, 'error', '移动失败');
      }
    });

    $('#btn-asset-batch-delete').addEventListener('click', () => {
      const rels = Array.from(state.assets.selectedRels);
      if (!rels.length) return;
      openModal({
        title: '确认删除选中文件',
        bodyHtml: `<p>确定永久删除选中的 <strong>${rels.length}</strong> 个文件吗？此操作将同步清理 SQLite 索引且不可撤销。</p>`,
        confirmText: `确认删除 (${rels.length})`,
        danger: true,
        onConfirm: async () => {
          try {
            const res = await apiJson('/api/assets/delete', {
              method: 'POST',
              body: JSON.stringify({ category: state.assets.category, rel_paths: rels }),
            });
            state.assets.selectedRels.clear();
            await loadAssets();
            loadStatus();
            showToast(`已删除 ${res.deleted} 个文件`, 'success');
          } catch (err) {
            showToast(err.message, 'error', '删除失败');
            return false;
          }
        },
      });
    });

    // Inspector Actions
    $('#btn-insp-load').addEventListener('click', () => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item) return;
      if (state.assets.category === 'heads' && item.kind === 'image') {
        state.selectedHead = item;
        renderHeads();
        switchTab('workspace');
        showToast(`已切换当前 AI 人物头像：${item.name}`, 'success');
      } else if (item.kind === 'image' || item.kind === 'video') {
        addItemsToStaging([{ ...item, instantHit: false }]);
        switchTab('workspace');
        showToast(`已载入「${item.name}」到工作台`, 'success');
      }
    });

    $('#btn-insp-add-extra')?.addEventListener('click', () => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item || state.assets.category !== 'heads' || item.kind !== 'image') return;
      const dupMain = state.selectedHead && state.selectedHead.rel_path === item.rel_path && state.selectedHead.category === item.category;
      const dupExtra = state.extraHeads.some((x) => x.rel_path === item.rel_path && x.category === item.category);
      if (dupMain) {
        showToast('该图片已是当前主头像，无需重复添加', 'info');
        return;
      }
      if (!dupExtra) {
        state.extraHeads.push(item);
      }
      const acc = $('#acc-multi-head');
      if (acc) acc.open = true;
      renderExtraHeads();
      switchTab('workspace');
      showToast(`已将「${item.name}」加入多图平均脸参考图`, 'success', '多图平均脸已更新');
    });

    $('#btn-insp-rename').addEventListener('click', () => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item) return;
      openModal({
        title: '重命名文件',
        bodyHtml: `<label class="field-label">新文件名</label><input type="text" id="m-rename-val" class="text-input" value="${escHtml(item.name)}" />`,
        confirmText: '保存名称',
        onConfirm: async () => {
          const newName = ($('#m-rename-val')?.value || '').trim();
          if (!newName) { showToast('请输入新文件名', 'warning'); return false; }
          try {
            const res = await apiJson('/api/assets/rename', {
              method: 'POST',
              body: JSON.stringify({ category: state.assets.category, rel_path: item.rel_path, new_name: newName }),
            });
            state.assets.activeRel = res.rel_path;
            await loadAssets();
            loadStatus();
            showToast(`已重命名为：${newName}`, 'success');
          } catch (err) {
            showToast(err.message, 'error', '重命名失败');
            return false;
          }
        },
      });
    });

    $('#btn-insp-move').addEventListener('click', () => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item) return;
      const opts = state.assets.folders
        .map((f) => `<option value="${escHtml(f)}" ${f === item.folder ? 'selected' : ''}>${f === '.' ? '. (根目录)' : escHtml(f)}</option>`)
        .join('');
      openModal({
        title: '移动文件到文件夹',
        bodyHtml: `<label class="field-label">目标文件夹</label><select id="m-move-dest" class="select-input">${opts}</select>`,
        confirmText: '确认移动',
        onConfirm: async () => {
          const dest = $('#m-move-dest')?.value || '.';
          try {
            await apiJson('/api/assets/move', {
              method: 'POST',
              body: JSON.stringify({ category: state.assets.category, rel_paths: [item.rel_path], dest_folder: dest }),
            });
            await loadAssets();
            loadStatus();
            showToast(`已移动到 ${dest}`, 'success');
          } catch (err) {
            showToast(err.message, 'error', '移动失败');
            return false;
          }
        },
      });
    });

    $('#btn-insp-delete').addEventListener('click', () => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item) return;
      openModal({
        title: '确认删除文件',
        bodyHtml: `<p>确定永久删除 <strong>${escHtml(item.name)}</strong> 吗？</p>`,
        confirmText: '确认删除',
        danger: true,
        onConfirm: async () => {
          try {
            await apiJson('/api/assets/delete', {
              method: 'POST',
              body: JSON.stringify({ category: state.assets.category, rel_paths: [item.rel_path] }),
            });
            state.assets.activeRel = null;
            await loadAssets();
            loadStatus();
            showToast(`已删除 ${item.name}`, 'success');
          } catch (err) {
            showToast(err.message, 'error', '删除失败');
            return false;
          }
        },
      });
    });

    // Asset Inspector -> Push image to Wan start/end frame
    const pushInspectorToWanFrame = async (slot) => {
      const item = state.assets.items.find((x) => x.rel_path === state.assets.activeRel);
      if (!item || item.kind !== 'image') return;
      try {
        const res = await apiJson('/api/wan-bridge/push', {
          method: 'POST',
          body: JSON.stringify({ category: state.assets.category, rel_path: item.rel_path }),
        });
        const frameObj = {
          filename: res.filename || res.name || item.name,
          url: res.url || item.url,
        };
        if (slot === 'start') state.wan.startFrame = frameObj;
        else state.wan.endFrame = frameObj;
        setWanMode('i2v');
        renderWanFrames();
        switchTab('create');
        showToast(`已将「${item.name}」设为 Wan ${slot === 'start' ? '首帧' : '尾帧'}`, 'success');
      } catch (err) {
        showToast(err.message, 'error', '推送到 Wan 失败');
      }
    };
    $('#btn-insp-wan-start')?.addEventListener('click', () => pushInspectorToWanFrame('start'));
    $('#btn-insp-wan-end')?.addEventListener('click', () => pushInspectorToWanFrame('end'));

    bindWanEvents();
  }

  // ── AI Creation (Wan 2.2 + Qwen-Image + Qwen-Edit) Controller ───────────
  const WAN_I2V_PRESETS = [
    { val: '480x832', label: '480×832 (竖屏 9:16 极速)' },
    { val: '832x480', label: '832×480 (横屏 16:9 极速)' },
    { val: '720x1280', label: '720×1280 (高清竖屏)' },
    { val: '1280x720', label: '1280×720 (高清横屏)' },
  ];
  const QWEN_T2I_PRESETS = [
    { val: '832x1216', label: '832×1216 (人像竖图 2:3)' },
    { val: '1024x1024', label: '1024×1024 (正方 1:1)' },
    { val: '1216x832', label: '1216×832 (横图 3:2)' },
    { val: '768x1344', label: '768×1344 (竖屏 9:16)' },
  ];
  const QWEN_EDIT_PRESETS = [
    { val: '896x1152', label: '896×1152 (人像竖图 3:4 推荐)' },
    { val: '1024x1024', label: '1024×1024 (正方 1:1)' },
    { val: '1152x896', label: '1152×896 (横图 4:3)' },
    { val: '832x1216', label: '832×1216 (人像 2:3)' },
  ];
  const BFS_FACE_LORA = 'bfs_face_v1_qwen_image_edit_2509.safetensors';
  const BFS_HEAD_LORA = 'bfs_head_v4_qwen_image_edit_2509.safetensors';
  const EDIT_QUICK_PRESETS = {
    turnaround: {
      label: '制服背/侧视图',
      prompt: 'Generate a clean full-body back and side turnaround view of the character in image 1, preserving the exact same uniform, outfit details, hairstyle, body proportions, and neutral studio lighting, photorealistic, sharp focus',
      slotLabels: ['图 1 (主体)', '图 2 (参考)', '图 3 (辅助)'],
      slotHints: ['主体 / 人物', '服装 / 细节', '辅助参考'],
      loraName: null,
      loraKeyword: null,
      orderHint: '',
    },
    outfit: {
      label: '人物换装融合',
      prompt: 'Dress the character from image 1 in the exact outfit, fabric texture, and accessories shown in image 2, keeping the character face, hairstyle, pose, and natural lighting consistent, photorealistic',
      slotLabels: ['图 1 (人物)', '图 2 (服装)', '图 3 (辅助)'],
      slotHints: ['人物主体', '目标服装', '辅助参考'],
      loraName: null,
      loraKeyword: null,
      orderHint: '',
    },
    bfs_face: {
      label: 'BFS 仅换五官',
      prompt: 'face swap face from Image 1 to Image 2. swap only the face, match the skin tone, and keep the exact head size, hairstyle, pose, uniform, and lighting of Image 2 unchanged.',
      slotLabels: ['图 1 (人脸)', '图 2 (身体)', '图 3 (辅助)'],
      slotHints: ['人脸参考图', '身体目标图', '辅助参考'],
      loraName: BFS_FACE_LORA,
      loraKeyword: 'bfs_face',
      conflictKeyword: 'bfs_head',
      orderHint: '图 1 = 人脸参考，图 2 = 身体目标（保留原发型与头身比）',
    },
    bfs_head: {
      label: 'BFS 整头替换',
      prompt: 'head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, and nose structure of Picture 2. copy the eye direction, head rotation, and micro-expressions from Picture 1.',
      slotLabels: ['图 1 (身体)', '图 2 (人脸)', '图 3 (辅助)'],
      slotHints: ['身体目标图', '人脸参考图', '辅助参考'],
      loraName: BFS_HEAD_LORA,
      loraKeyword: 'bfs_head',
      conflictKeyword: 'bfs_face',
      orderHint: '图 1 = 身体目标，图 2 = 人脸参考（连同发型整头替换）',
    },
  };
  const MINIMAX_H3_RES_PRESETS = [
    { val: '576x1024', label: '576×1024 (竖屏推荐)' },
    { val: '768x1344', label: '768×1344 (HD 竖屏)' },
    { val: '1024x576', label: '1024×576 (横屏 16:9)' },
    { val: '768x768', label: '768×768 (正方 1:1)' },
  ];
  const I2V_LENGTH_OPTIONS = [
    { val: '49', label: '49 帧 (~3 秒)' },
    { val: '81', label: '81 帧 (~5 秒)', selected: true },
    { val: '113', label: '113 帧 (~7 秒)' },
  ];

  function setAnimateTask(task) {
    state.wan.animateTask = task === 'outfit_tryon' ? 'outfit_tryon' : 'character_swap';
    $$('#wan-animate-task-tabs .eng-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.animTask === state.wan.animateTask);
    });
    if (state.wan.mode === 'animate') {
      setWanMode('animate');
    }
  }

  function updateWanAdvBadge() {
    const steps = $('#wan-steps')?.value || '4';
    const cfg = $('#wan-cfg')?.value || '1.0';
    const el = $('#wan-adv-badge');
    if (el) el.textContent = `${steps} 步 · CFG ${cfg}`;
    updateWanEtaPreview();
  }

  function formatEtaDurationZh(sec) {
    const s = Math.max(1, Math.round(Number(sec) || 1));
    if (s < 60) return `${s} 秒`;
    const mins = s / 60;
    if (mins < 10) {
      const m = Math.floor(s / 60);
      const rem = s % 60;
      return rem < 10 ? `${m} 分钟` : `${m} 分 ${rem} 秒`;
    }
    return `${mins.toFixed(1)} 分钟`;
  }

  function shortGpuTierLabel(tier) {
    const t = String(tier || '').trim();
    if (!t || t === '未知 GPU') return '';
    if (t.startsWith('G4')) return 'G4';
    return t;
  }

  function updateWanEtaPreview() {
    const h3Pill = $('#wan-h3-eta-pill');
    const submitPill = $('#wan-submit-eta-pill');
    if (!h3Pill && !submitPill) return;

    const mode = state.wan.mode;
    const cal = state.wan.health?.eta_calibration || {};
    const gpuFactor = typeof cal.gpu_factor === 'number' && cal.gpu_factor > 0
      ? cal.gpu_factor
      : (typeof state.wan.health?.gpu_factor === 'number' && state.wan.health.gpu_factor > 0 ? state.wan.health.gpu_factor : 1.5);
    const gpuTier = cal.gpu_tier || state.wan.health?.gpu_tier || '';
    const shortTier = shortGpuTierLabel(gpuTier);
    const calKinds = cal.calibrated_kinds || {};
    const sampleCounts = cal.sample_counts || {};

    const [wStr, hStr] = ($('#wan-res-preset')?.value || '576x1024').split('x');
    const w = Math.max(64, parseInt(wStr, 10) || 576);
    const h = Math.max(64, parseInt(hStr, 10) || 1024);
    const useLightning = !!$('#wan-opt-lightning')?.checked;
    const stepsInput = parseInt($('#wan-steps')?.value || '0', 10);

    if (mode === 'animate') {
      submitPill?.classList.add('hidden');
      if (!h3Pill) return;
      h3Pill.classList.remove('hidden');

      const rawDurStr = ($('#wan-duration-sec')?.value ?? '').trim();
      const parsedDur = rawDurStr === '' ? 0 : parseFloat(rawDurStr);
      const isFullVideo = Number.isNaN(parsedDur) || parsedDur <= 0;
      const rawLen = isFullVideo ? 124 : Math.max(22, Math.min(362, Math.round(parsedDur * 24)));
      const snapped = 5 + Math.ceil((rawLen - 5) / 17) * 17;

      let windows = 1;
      let effW = 1.0;
      let effSeq = snapped * 2.0;
      if (snapped > 158) {
        windows = 1 + Math.ceil((snapped - 124) / 85);
        effW = Math.max(2.0, (snapped - 39) / 85);
        effSeq = 124.0 + snapped;
      }

      const pxRatio = Math.max(0.25, (w * h) / (576 * 1024));
      const tokRatio = pxRatio * (effSeq / 146);
      const steps = stepsInput > 0 ? stepsInput : (useLightning ? 8 : 20);
      const rawSec = 36 * effW * (0.65 * tokRatio + 0.35 * tokRatio * tokRatio) * (steps / 8) * gpuFactor
        + (10 + 0.14 * snapped * pxRatio) * (0.6 + 0.4 * gpuFactor);
      const calMult = typeof calKinds.minimax_h3 === 'number' ? calKinds.minimax_h3 : 1.0;
      const calibrated = (sampleCounts.minimax_h3 || 0) >= 1;
      const estSec = Math.max(3, rawSec * calMult);
      const durText = formatEtaDurationZh(estSec);

      let text = '';
      let cls = 'eta-pill is-info';
      const suffixTag = calibrated ? '已校准' : shortTier;
      const suffix = suffixTag ? `（${suffixTag}）` : '';

      if (isFullVideo) {
        text = `⏱ 预计约 ${durText} · 按原视频时长${suffix}`;
        cls = pxRatio >= 1.5 ? 'eta-pill is-warn' : 'eta-pill';
      } else if (snapped > 158) {
        text = `⏱ 预计约 ${durText} · ${windows} 窗滑窗（>6.5s 非线性增时）`;
        cls = 'eta-pill is-warn';
      } else {
        const winLabel = snapped >= 156 ? '单窗上限' : '单窗';
        if (pxRatio >= 1.5) {
          text = `⏱ 预计约 ${durText} · ${winLabel} HD${suffix}`;
          cls = 'eta-pill is-warn';
        } else {
          text = `⏱ 预计约 ${durText} · ${winLabel}${suffix}`;
          cls = 'eta-pill is-info';
        }
      }
      h3Pill.className = cls;
      h3Pill.textContent = text;
      h3Pill.title = `${text} · 对齐 ${snapped} 帧 (${(snapped / 24).toFixed(1)}s)`;
      return;
    }

    h3Pill?.classList.add('hidden');
    if (!submitPill) return;
    submitPill.classList.remove('hidden');

    let estSec = 10;
    let extraNote = '';
    let isWarn = false;
    let normKind = 'wan_i2v';

    if (mode === 'i2v') {
      normKind = 'wan_i2v';
      const length = Math.max(17, parseInt($('#wan-length')?.value || '81', 10) || 81);
      const steps = stepsInput > 0 ? stepsInput : (useLightning ? 4 : 20);
      const pxRatio = Math.max(0.25, (w * h) / (832 * 480));
      const lenRatio = Math.pow(length / 81, 1.35);
      const cfgMult = useLightning ? 1.0 : 1.85;
      const rawSec = 22 * (0.6 * pxRatio + 0.4 * pxRatio * pxRatio) * lenRatio * (steps / 4) * cfgMult * gpuFactor
        + 9 * (0.6 + 0.4 * gpuFactor);
      const calMult = typeof calKinds.wan_i2v === 'number' ? calKinds.wan_i2v : 1.0;
      estSec = Math.max(3, rawSec * calMult);
      if (!useLightning) {
        extraNote = ' · 无加速耗时约增 8×';
        isWarn = true;
      } else {
        extraNote = ` · ${length} 帧`;
      }
    } else if (mode === 'edit') {
      normKind = 'qwen_edit';
      const steps = stepsInput > 0 ? stepsInput : (useLightning ? 4 : 20);
      const pxRatio = Math.max(0.25, (w * h) / (896 * 1152));
      let passes = 1;
      if ($('#wan-opt-auto-face-lock')?.checked) passes += 1;
      if ($('#wan-opt-preserve-makeup')?.checked) passes += 1;
      const cfgMult = useLightning ? 1.0 : 1.8;
      const rawSec = 9 * pxRatio * (steps / 4) * cfgMult * passes * gpuFactor
        + (4 + 1.5 * passes) * (0.6 + 0.4 * gpuFactor);
      const calMult = typeof calKinds.qwen_edit === 'number' ? calKinds.qwen_edit : 1.0;
      estSec = Math.max(3, rawSec * calMult);
      if (passes > 1) extraNote = ` · ${passes} 阶段串联`;
      if (!useLightning) isWarn = true;
    } else {
      normKind = 'qwen_t2i';
      const steps = stepsInput > 0 ? stepsInput : (useLightning ? 4 : 20);
      const pxRatio = Math.max(0.25, (w * h) / (896 * 1152));
      const batch = Math.max(1, parseInt($('#wan-batch-size')?.value || '1', 10) || 1);
      const cfgMult = useLightning ? 1.0 : 1.8;
      const rawSec = 8 * pxRatio * (steps / 4) * cfgMult * batch * gpuFactor
        + 4 * (0.6 + 0.4 * gpuFactor);
      const calMult = typeof calKinds.qwen_t2i === 'number' ? calKinds.qwen_t2i : 1.0;
      estSec = Math.max(3, rawSec * calMult);
      if (batch > 1) extraNote = ` · ${batch} 张`;
      if (!useLightning) isWarn = true;
    }

    const calibrated = (sampleCounts[normKind] || 0) >= 1;
    const suffixTag = calibrated ? '已校准' : shortTier;
    const suffix = suffixTag ? `（${suffixTag}）` : '';
    const text = `⏱ 预计约 ${formatEtaDurationZh(estSec)}${extraNote}${suffix}`;
    submitPill.className = `eta-pill eta-pill-submit${isWarn ? ' is-warn' : ''}`;
    submitPill.textContent = text;
    submitPill.title = text;
  }

  function setWanMode(mode) {
    state.wan.mode = ['i2v', 't2i', 'edit', 'animate'].includes(mode) ? mode : 'i2v';
    $$('#wan-mode-tabs .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.wanMode === state.wan.mode));
    const isI2V = state.wan.mode === 'i2v';
    const isT2I = state.wan.mode === 't2i';
    const isEdit = state.wan.mode === 'edit';
    const isAnimate = state.wan.mode === 'animate';
    const isOutfit = isAnimate && state.wan.animateTask === 'outfit_tryon';
    const isCharSwap = isAnimate && !isOutfit;

    $('#wan-frames-section')?.classList.toggle('hidden', !isI2V);
    $('#wan-edit-section')?.classList.toggle('hidden', !isEdit);
    $('#wan-animate-section')?.classList.toggle('hidden', !isAnimate);
    $('#wan-animate-outfit-extra')?.classList.toggle('hidden', !isOutfit);
    $('#wan-main-prompt-wrap')?.classList.toggle('hidden', isAnimate);
    $('#wan-animate-prompt-acc')?.classList.toggle('hidden', !isAnimate);
    $('#wan-length-row')?.classList.toggle('hidden', !isI2V);
    $('#wan-duration-row')?.classList.toggle('hidden', !isAnimate);
    $('#wan-duration-hint')?.classList.toggle('hidden', !isAnimate);
    $('#wan-batch-row')?.classList.toggle('hidden', !isT2I);
    $('#wan-lightning-row')?.classList.remove('hidden');
    $('#wan-charswap-lora-row')?.classList.toggle('hidden', !isCharSwap);
    $('#wan-edit-toggles-pair')?.classList.toggle('hidden', !isEdit);
    $('#wan-keep-audio-row')?.classList.toggle('hidden', !isAnimate);
    $('#wan-res-preset')?.closest('.param-grid-2')?.classList.toggle('single-col', isEdit);
    syncMakeupPromptAccVisibility();

    if (isAnimate) {
      const imgLbl = $('#wan-animate-img-label');
      if (imgLbl) {
        imgLbl.innerHTML = isOutfit
          ? '服装正面 <em class="req-star">*</em>'
          : '人物参考图 <em class="req-star">*</em>';
      }
      const imgHint = $('#wan-animate-img-hint');
      if (imgHint) {
        imgHint.textContent = isOutfit ? '点击或拖入正面服装' : '点击或拖入人物照';
      }
      const animTip = $('#wan-animate-tip');
      if (animTip) {
        animTip.textContent = isOutfit
          ? '建议裁去模特头与腿，仅留目标服装（支持 1～3 张多视角）。'
          : '全身动作请配全身人物照，MiniMax-H3 24fps 全模态驱动。';
      }
    }

    const lenLbl = $('#wan-length-label');
    if (lenLbl) {
      lenLbl.textContent = '视频帧数 (16fps)';
    }
    const lenSel = $('#wan-length');
    if (lenSel && isI2V) {
      lenSel.innerHTML = I2V_LENGTH_OPTIONS.map((o) => `<option value="${o.val}" ${o.selected ? 'selected' : ''}>${o.label}</option>`).join('');
    }

    const resSel = $('#wan-res-preset');
    if (resSel) {
      const presets = isAnimate
        ? MINIMAX_H3_RES_PRESETS
        : (isI2V ? WAN_I2V_PRESETS : (isEdit ? QWEN_EDIT_PRESETS : QWEN_T2I_PRESETS));
      resSel.innerHTML = presets.map((p) => `<option value="${p.val}">${p.label}</option>`).join('');
    }
    const promptEl = $('#wan-prompt');
    if (promptEl) {
      promptEl.placeholder = '描述主体动作、镜头运动、光影氛围（英文效果更佳）...';
    }
    const genLbl = $('#btn-wan-generate-label');
    if (genLbl) {
      genLbl.textContent = isI2V
        ? '✨ 开始生成视频 (Wan 2.2)'
        : (isOutfit
          ? '👗 开始只换装 (MiniMax-H3)'
          : (isCharSwap
            ? '💃 开始整体换人 (MiniMax-H3)'
            : (isEdit ? '🎨 开始多图换装 / 视图 (Qwen-Edit)' : '✨ 开始文生图 (Qwen-Image)')));
    }
    const lightTitle = $('#wan-lightning-title');
    if (lightTitle) {
      lightTitle.textContent = isAnimate ? '8 步极速 Turbo' : '4 步极速加速 (Lightning)';
    }
    const lightDesc = $('#wan-lightning-desc');
    if (lightDesc) {
      lightDesc.textContent = isAnimate
        ? '开：8 步极速 · 关：24 步完整采样'
        : (isEdit
          ? '开：4 步极速 (~11s) · 关：20 步高保真'
          : '自动挂载内置加速 LoRA，速度提升 5×');
    }
    const fastOn = !!$('#wan-opt-lightning')?.checked;
    if ($('#wan-steps')) {
      $('#wan-steps').value = fastOn ? (isAnimate ? '8' : '4') : (isAnimate ? '24' : '20');
    }
    if ($('#wan-cfg')) {
      $('#wan-cfg').value = fastOn ? '1.0' : '3.5';
    }
    const shiftEl = $('#wan-shift');
    if (shiftEl) {
      shiftEl.value = isAnimate ? '6.0' : (isI2V ? '5.0' : '3.0');
    }
    const hint = $('#lora-modal-target-hint');
    if (hint) {
      hint.textContent = isI2V
        ? '当前目标引擎：Wan 2.2 I2V-A14B'
        : (isAnimate
          ? '当前目标引擎：MiniMax-H3 Ref2VA'
          : (isEdit ? '当前目标引擎：Qwen-Image-Edit-2509' : '当前目标引擎：Qwen-Image T2I'));
    }
    updateWanAdvBadge();
    renderWanPackReadiness();
    renderWanLoraStack();
  }

  function syncMakeupPromptAccVisibility() {
    const acc = $('#wan-makeup-prompt-acc');
    if (!acc) return;
    const show = state.wan.mode === 'edit' && !!$('#wan-opt-preserve-makeup')?.checked;
    acc.classList.toggle('hidden', !show);
    if (!show) acc.open = false;
  }

  function updatePromptAccBadge(inputSel, badgeSel, defaultText) {
    const val = ($(inputSel)?.value || '').trim();
    const badge = $(badgeSel);
    if (!badge) return;
    if (val) {
      badge.textContent = '已填';
      badge.className = 'badge badge-indigo';
    } else {
      badge.textContent = defaultText;
      badge.className = 'badge badge-neutral';
    }
  }

  function modeToPackId(mode) {
    if (mode === 'i2v') return 'wan22_i2v';
    if (mode === 'edit') return 'qwen_image_edit';
    if (mode === 'animate') return 'minimax_h3';
    return 'qwen_image';
  }

  function isPackReady(packId) {
    const mr = state.wan.health?.models_ready;
    if (!mr || typeof mr !== 'object') return true;
    if (packId === 'qwen_image_edit') {
      if (typeof mr.qwen_image_edit === 'boolean') return mr.qwen_image_edit;
      if (typeof mr.qwen_edit === 'boolean') return mr.qwen_edit;
      return true;
    }
    if (typeof mr[packId] === 'boolean') return mr[packId];
    return true;
  }

  function renderWanPackReadiness() {
    const online = !!state.wan.online;
    const dotMap = {
      i2v: ['#wan-dot-i2v', 'wan22_i2v'],
      t2i: ['#wan-dot-t2i', 'qwen_image'],
      edit: ['#wan-dot-edit', 'qwen_image_edit'],
      animate: ['#wan-dot-animate', 'minimax_h3'],
    };
    for (const [, [sel, pack]] of Object.entries(dotMap)) {
      const dot = $(sel);
      if (dot) dot.classList.toggle('hidden', !online || isPackReady(pack));
    }

    const notice = $('#wan-pack-notice');
    if (!notice) return;
    const curPack = modeToPackId(state.wan.mode);
    const missing = online && !isPackReady(curPack);
    notice.classList.toggle('hidden', !missing);
    if (missing) {
      const nameMap = {
        wan22_i2v: 'Wan 2.2 视频底模未预载 · 点生成自动补拉',
        qwen_image: 'Qwen 文生图底模未预载 · 点生成自动补拉',
        qwen_image_edit: 'Qwen-Edit 底模未预载 · 点生成自动补拉',
        minimax_h3: 'MiniMax-H3 底模未预载 (~39GB) · 点生成自动补拉',
      };
      const txt = $('#wan-pack-notice-text');
      if (txt) txt.textContent = nameMap[curPack] || '底模未预载 · 点生成自动补拉';
    }
  }

  function setSlotFilenameBar(sel, filename) {
    const el = $(sel);
    if (!el) return;
    const name = (filename || '').trim();
    if (name) {
      el.dataset.fullname = name;
      el.title = name;
      el.innerHTML = `<span class="slot-fname-text">${escHtml(name)}</span>`;
      el.classList.remove('hidden');
    } else {
      delete el.dataset.fullname;
      el.removeAttribute('title');
      el.innerHTML = '';
      el.classList.add('hidden');
    }
  }

  function renderWanAnimateSlots() {
    const bindImgSlot = (item, dzSel, imgSel, emptySel, clrSel, fnameSel) => {
      const dz = $(dzSel);
      const img = $(imgSel);
      const empty = $(emptySel);
      const clr = $(clrSel);
      if (!dz) return;
      if (item && item.url) {
        dz.classList.add('has-image');
        img.src = item.url;
        img.classList.remove('hidden');
        empty.classList.add('hidden');
        clr?.classList.remove('hidden');
        setSlotFilenameBar(fnameSel, item.filename || item.name || '');
      } else {
        dz.classList.remove('has-image');
        img.classList.add('hidden');
        empty.classList.remove('hidden');
        clr?.classList.add('hidden');
        setSlotFilenameBar(fnameSel, '');
      }
    };
    bindImgSlot(state.wan.animateImage, '#wan-animate-img-dz', '#wan-animate-img-preview', '#wan-animate-img-empty', '#btn-clear-animate-img', '#wan-animate-img-fname');
    bindImgSlot(state.wan.animateSideImage, '#wan-animate-side-dz', '#wan-animate-side-preview', '#wan-animate-side-empty', '#btn-clear-animate-side', '#wan-animate-side-fname');
    bindImgSlot(state.wan.animateBackImage, '#wan-animate-back-dz', '#wan-animate-back-preview', '#wan-animate-back-empty', '#btn-clear-animate-back', '#wan-animate-back-fname');

    const vidItem = state.wan.animateVideo;
    const vidDz = $('#wan-animate-vid-dz');
    const vidEl = $('#wan-animate-vid-preview');
    const vidEmpty = $('#wan-animate-vid-empty');
    const vidClr = $('#btn-clear-animate-vid');
    if (vidDz) {
      if (vidItem && vidItem.url) {
        vidDz.classList.add('has-image');
        if (vidEl.dataset.src !== vidItem.url) {
          vidEl.dataset.src = vidItem.url;
          vidEl.src = vidItem.url;
          vidEl.load();
        }
        vidEl.classList.remove('hidden');
        vidEmpty.classList.add('hidden');
        vidClr?.classList.remove('hidden');
        setSlotFilenameBar('#wan-animate-vid-fname', vidItem.filename || vidItem.name || '');
      } else {
        vidDz.classList.remove('has-image');
        vidEl.pause();
        delete vidEl.dataset.src;
        vidEl.removeAttribute('src');
        vidEl.classList.add('hidden');
        vidEmpty.classList.remove('hidden');
        vidClr?.classList.add('hidden');
        setSlotFilenameBar('#wan-animate-vid-fname', '');
      }
    }
  }

  function renderWanEditSlots() {
    for (let i = 0; i < 3; i++) {
      const idx = i + 1;
      const item = state.wan.editImages[i];
      const dz = $(`#wan-edit-dz-${idx}`);
      const img = $(`#wan-edit-img-${idx}`);
      const empty = $(`#wan-edit-empty-${idx}`);
      const clr = $(`#btn-clear-edit-${idx}`);
      if (!dz) continue;
      if (item && item.url) {
        dz.classList.add('has-image');
        img.src = item.url;
        img.classList.remove('hidden');
        empty.classList.add('hidden');
        clr?.classList.remove('hidden');
        setSlotFilenameBar(`#wan-edit-fname-${idx}`, item.filename || item.name || '');
      } else {
        dz.classList.remove('has-image');
        img.classList.add('hidden');
        empty.classList.remove('hidden');
        clr?.classList.add('hidden');
        setSlotFilenameBar(`#wan-edit-fname-${idx}`, '');
      }
    }
  }

  function renderWanFrames() {
    const bindSlot = (frame, dzSel, imgSel, emptySel, clrSel, fnameSel) => {
      const dz = $(dzSel);
      const img = $(imgSel);
      const empty = $(emptySel);
      const clr = $(clrSel);
      if (!dz) return;
      if (frame && frame.url) {
        dz.classList.add('has-image');
        img.src = frame.url;
        img.classList.remove('hidden');
        empty.classList.add('hidden');
        clr?.classList.remove('hidden');
        setSlotFilenameBar(fnameSel, frame.filename || frame.name || '');
      } else {
        dz.classList.remove('has-image');
        img.classList.add('hidden');
        empty.classList.remove('hidden');
        clr?.classList.add('hidden');
        setSlotFilenameBar(fnameSel, '');
      }
    };
    bindSlot(state.wan.startFrame, '#wan-start-dz', '#wan-start-img', '#wan-start-empty', '#btn-clear-start-frame', '#wan-start-fname');
    bindSlot(state.wan.endFrame, '#wan-end-dz', '#wan-end-img', '#wan-end-empty', '#btn-clear-end-frame', '#wan-end-fname');
  }

  function renderWanLoraSelect() {
    const sel = $('#wan-lora-select');
    if (!sel) return;
    const customLoras = (state.wan.loras || []).filter((l) => !l.builtin);
    if (!customLoras.length) {
      sel.innerHTML = '<option value="">暂无自定义 LoRA（点击右上角粘贴链接添加）</option>';
      return;
    }
    sel.innerHTML = '<option value="">选择已安装的 LoRA...</option>' + customLoras
      .map((l) => {
        const roleTag = l.role && l.role !== 'single' ? ` [${l.role}]` : '';
        const pairTag = l.pair_name ? ' (含高低噪配对)' : '';
        return `<option value="${escHtml(l.name)}">${escHtml(l.name)}${roleTag}${pairTag}</option>`;
      })
      .join('');
  }

  function renderWanLoraStack() {
    const wrap = $('#wan-lora-stack');
    if (!wrap) return;
    if (!state.wan.mountedLoras.length) {
      wrap.innerHTML = '';
      return;
    }
    const isI2V = state.wan.mode === 'i2v';
    wrap.innerHTML = state.wan.mountedLoras.map((l, idx) => `
      <div class="lora-stack-item" data-lora-idx="${idx}">
        <div class="lora-item-top">
          <span class="lora-item-name" title="${escHtml(l.name)}">${escHtml(l.name)}</span>
          <button type="button" class="toast-close" data-remove-lora="${idx}" aria-label="卸载 LoRA">✕</button>
        </div>
        <div class="lora-item-controls">
          <input type="range" min="0" max="2" step="0.05" value="${l.strength}" data-lora-str="${idx}" />
          <span class="lora-strength-val tabular">${Number(l.strength).toFixed(2)}</span>
          ${isI2V ? `
            <select class="select-input select-sm" style="width:74px;height:24px;font-size:11px;padding:0 6px;" data-lora-target="${idx}">
              <option value="both" ${l.target === 'both' ? 'selected' : ''}>双噪</option>
              <option value="high" ${l.target === 'high' ? 'selected' : ''}>高噪</option>
              <option value="low" ${l.target === 'low' ? 'selected' : ''}>低噪</option>
            </select>
          ` : ''}
        </div>
      </div>
    `).join('');
  }

  async function loadWanHealth(alsoLoadLoras = false) {
    try {
      const resp = await fetch('/api/wan/health');
      const data = await resp.json().catch(() => ({ ok: false, offline: true }));
      const online = !!(data && data.ok && data.online);
      state.wan.online = online;
      state.wan.health = data;

      const dot = $('#nav-wan-dot');
      if (dot) {
        dot.classList.toggle('online', online);
        dot.classList.toggle('offline', !online);
      }
      const badge = $('#wan-status-badge');
      if (badge) {
        if (online) {
          badge.textContent = `● 在线 · ${data.gpu_name || 'ComfyUI Ready'}`;
          badge.className = 'badge badge-emerald';
        } else {
          badge.textContent = '○ 引擎离线';
          badge.className = 'badge badge-neutral';
        }
      }
      $('#wan-offline-banner')?.classList.toggle('hidden', online);

      const proBtn = $('#btn-comfy-pro');
      if (proBtn) {
        const pubUrl = (data && data.comfy_public_url) ? String(data.comfy_public_url).trim() : '';
        if (online && pubUrl) {
          proBtn.href = pubUrl;
          proBtn.classList.remove('disabled');
          proBtn.setAttribute('aria-disabled', 'false');
          proBtn.title = '在新标签页打开原生 ComfyUI 节点画布';
        } else {
          proBtn.href = '#';
          proBtn.classList.add('disabled');
          proBtn.setAttribute('aria-disabled', 'true');
          proBtn.title = '等待 ComfyUI 专业模式地址就绪';
        }
      }

      if (online && (alsoLoadLoras || !state.wan.loras.length)) {
        await loadWanLoras();
      }
      renderWanPackReadiness();
      updateWanEtaPreview();
      renderAssetInspector();
    } catch (_) {
      state.wan.online = false;
      renderWanPackReadiness();
      updateWanEtaPreview();
    }
  }

  async function loadWanLoras() {
    try {
      const resp = await fetch('/api/wan/loras');
      const data = await resp.json().catch(() => ({}));
      if (data && data.ok && Array.isArray(data.items)) {
        state.wan.loras = data.items;
        renderWanLoraSelect();
      }
    } catch (_) {
      // ignore
    }
  }

  function getWanSlotDropzone(slot) {
    if (slot === 'start') return $('#wan-start-dz');
    if (slot === 'end') return $('#wan-end-dz');
    if (slot === 'animate_img') return $('#wan-animate-img-dz');
    if (slot === 'animate_side') return $('#wan-animate-side-dz');
    if (slot === 'animate_back') return $('#wan-animate-back-dz');
    if (slot === 'animate_vid') return $('#wan-animate-vid-dz');
    if (typeof slot === 'number' && slot >= 0 && slot < 3) return $(`#wan-edit-dz-${slot + 1}`);
    return null;
  }

  function uploadWanFileWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/wan/upload');
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));

      xhr.upload.onprogress = (evt) => {
        if (!onProgress) return;
        if (evt.lengthComputable && evt.total > 0) {
          const pct = Math.min(99, Math.round((evt.loaded / evt.total) * 100));
          onProgress(pct, evt.loaded, evt.total, false);
        } else {
          onProgress(15, evt.loaded || 0, file.size || 0, false);
        }
      };
      xhr.upload.onload = () => {
        if (onProgress) onProgress(99, file.size, file.size, true);
      };
      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText || '{}');
          if (xhr.status >= 200 && xhr.status < 300 && data.ok) {
            resolve(data);
          } else {
            reject(new Error(data.error || `上传失败 (HTTP ${xhr.status})`));
          }
        } catch (err) {
          reject(new Error(`上传响应解析失败 (HTTP ${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error('网络连接中断，素材上传失败'));
      xhr.onabort = () => reject(new Error('上传已取消'));
      xhr.send(file);
    });
  }

  async function uploadWanFrame(file, slot) {
    if (!file) return;
    if (!state.wan.online) {
      showToast('Wan Studio 后端当前离线，请先启动 A100 Wan 后端', 'warning', '引擎离线');
      return;
    }
    const dz = getWanSlotDropzone(slot);
    const isCompactSub = dz?.classList.contains('outfit-sub-dz') && !dz.classList.contains('has-image');
    showSlotUploadProgress(dz, 0, isCompactSub ? '上传中...' : `上传中 ${formatTransferPair(0, file.size)}`, false);
    try {
      const data = await uploadWanFileWithProgress(file, (pct, loaded, total, isProcessing) => {
        const sub = isProcessing
          ? '保存中...'
          : (isCompactSub ? `${pct}%` : `上传中 ${formatTransferPair(loaded, total)}`);
        showSlotUploadProgress(dz, pct, sub, isProcessing);
      });
      const frameObj = {
        filename: data.filename || data.name || file.name,
        url: data.url,
      };
      if (slot === 'start') {
        state.wan.startFrame = frameObj;
        renderWanFrames();
        showToast(`已载入首帧：${file.name}`, 'success');
      } else if (slot === 'end') {
        state.wan.endFrame = frameObj;
        renderWanFrames();
        showToast(`已载入尾帧：${file.name}`, 'success');
      } else if (slot === 'animate_img') {
        state.wan.animateImage = frameObj;
        renderWanAnimateSlots();
        showToast(`已载入${state.wan.animateTask === 'outfit_tryon' ? '服装正面图' : '人物参考图'}：${file.name}`, 'success');
      } else if (slot === 'animate_side') {
        state.wan.animateSideImage = frameObj;
        renderWanAnimateSlots();
        showToast(`已载入服装侧面图：${file.name}`, 'success');
      } else if (slot === 'animate_back') {
        state.wan.animateBackImage = frameObj;
        renderWanAnimateSlots();
        showToast(`已载入服装背面图：${file.name}`, 'success');
      } else if (slot === 'animate_vid') {
        state.wan.animateVideo = frameObj;
        renderWanAnimateSlots();
        showToast(`已载入参考视频：${file.name}`, 'success');
      } else if (typeof slot === 'number' && slot >= 0 && slot < 3) {
        state.wan.editImages[slot] = frameObj;
        renderWanEditSlots();
        showToast(`已载入参考图 ${slot + 1}：${file.name}`, 'success');
      }
    } catch (err) {
      showToast(err.message, 'error', '参考素材上传失败');
    } finally {
      hideSlotUploadProgress(dz);
    }
  }

  async function openEditAssetPickerModal() {
    let pickCat = 'heads';
    let targetSlot = state.wan.editImages.findIndex((x) => !x);
    if (targetSlot < 0) targetSlot = 0;

    openModal({
      title: '从资产库导入编辑参考图',
      bodyHtml: `
        <div class="edit-picker-bar">
          <div class="segmented" id="edit-picker-cats">
            <button type="button" class="seg-btn active" data-pcat="heads">AI 人物库</button>
            <button type="button" class="seg-btn" data-pcat="inputs">上传素材</button>
            <button type="button" class="seg-btn" data-pcat="outputs">生成产物</button>
          </div>
          <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;">
            <span>导入到</span>
            <select id="edit-picker-slot" class="select-input select-sm" style="width:84px;">
              <option value="0" ${targetSlot === 0 ? 'selected' : ''}>图 1</option>
              <option value="1" ${targetSlot === 1 ? 'selected' : ''}>图 2</option>
              <option value="2" ${targetSlot === 2 ? 'selected' : ''}>图 3</option>
            </select>
          </label>
        </div>
        <div class="edit-picker-grid" id="edit-picker-grid">
          <div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">正在加载资产图片...</div>
        </div>
      `,
      confirmText: '关闭',
      onConfirm: () => true,
    });

    const loadPickerCat = async (cat) => {
      pickCat = cat;
      $$('#edit-picker-cats .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.pcat === cat));
      const grid = $('#edit-picker-grid');
      if (!grid) return;
      grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">加载中...</div>';
      try {
        const res = await apiJson(`/api/assets?category=${encodeURIComponent(cat)}&folder=all`);
        const imgs = (res.items || []).filter((it) => it.kind === 'image');
        if (!imgs.length) {
          grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">该分类下暂无图片资产</div>';
          return;
        }
        grid.innerHTML = imgs.slice(0, 48).map((it) => `
          <button type="button" class="edit-picker-card" data-pick-rel="${escHtml(it.rel_path)}" data-pick-name="${escHtml(it.name)}" data-pick-url="${escHtml(it.url)}">
            <img src="${escHtml(it.thumb_url || it.url)}" alt="${escHtml(it.name)}" loading="lazy" />
            <span title="${escHtml(it.name)}">${escHtml(it.name)}</span>
          </button>
        `).join('');
      } catch (err) {
        grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--rose);">${escHtml(err.message)}</div>`;
      }
    };

    $('#edit-picker-cats')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-pcat]');
      if (btn) loadPickerCat(btn.dataset.pcat);
    });

    $('#edit-picker-grid')?.addEventListener('click', async (e) => {
      const card = e.target.closest('[data-pick-rel]');
      if (!card) return;
      const slotIdx = parseInt($('#edit-picker-slot')?.value || '0', 10) || 0;
      const rel = card.dataset.pickRel;
      const name = card.dataset.pickName;
      const fallbackUrl = card.dataset.pickUrl;
      try {
        if (state.wan.online) {
          const res = await apiJson('/api/wan-bridge/push', {
            method: 'POST',
            body: JSON.stringify({ category: pickCat, rel_path: rel }),
          });
          state.wan.editImages[slotIdx] = {
            filename: res.filename || res.name || name,
            url: res.url || fallbackUrl,
          };
        } else {
          showToast('Wan 后端当前离线，仅做本地预览占位', 'warning', '引擎离线');
          state.wan.editImages[slotIdx] = { filename: name, url: fallbackUrl };
        }
        renderWanEditSlots();
        closeModal();
        showToast(`已将「${name}」导入为编辑参考图 ${slotIdx + 1}`, 'success');
      } catch (err) {
        showToast(err.message, 'error', '导入参考图失败');
      }
    });

    loadPickerCat(pickCat);
  }

  async function openAnimateAssetPickerModal() {
    let pickCat = state.wan.animateTask === 'outfit_tryon' ? 'inputs' : 'heads';
    const isOutfit = state.wan.animateTask === 'outfit_tryon';
    const defaultImgSlot = !state.wan.animateImage ? 'front' : (!state.wan.animateSideImage ? 'side' : 'back');
    openModal({
      title: isOutfit ? '从资产库导入服装图 / 参考视频' : '从资产库导入动作迁移素材',
      bodyHtml: `
        <div class="edit-picker-bar">
          <div class="segmented" id="anim-picker-cats">
            <button type="button" class="seg-btn ${pickCat === 'heads' ? 'active' : ''}" data-acat="heads">AI 人物库 (图)</button>
            <button type="button" class="seg-btn ${pickCat === 'inputs' ? 'active' : ''}" data-acat="inputs">上传素材 (图/视频)</button>
            <button type="button" class="seg-btn ${pickCat === 'outputs' ? 'active' : ''}" data-acat="outputs">生成产物 (图/视频)</button>
          </div>
          ${isOutfit ? `
            <label style="display:inline-flex;align-items:center;gap:6px;font-size:12px;">
              <span>图片导入到</span>
              <select id="anim-picker-img-slot" class="select-input select-sm" style="width:94px;">
                <option value="front" ${defaultImgSlot === 'front' ? 'selected' : ''}>服装正面</option>
                <option value="side" ${defaultImgSlot === 'side' ? 'selected' : ''}>服装侧面</option>
                <option value="back" ${defaultImgSlot === 'back' ? 'selected' : ''}>服装背面</option>
              </select>
            </label>
          ` : ''}
        </div>
        <div class="edit-picker-grid" id="anim-picker-grid">
          <div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">正在加载资产...</div>
        </div>
      `,
      confirmText: '关闭',
      onConfirm: () => true,
    });

    const loadCat = async (cat) => {
      pickCat = cat;
      $$('#anim-picker-cats .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.acat === cat));
      const grid = $('#anim-picker-grid');
      if (!grid) return;
      grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">加载中...</div>';
      try {
        const res = await apiJson(`/api/assets?category=${encodeURIComponent(cat)}&folder=all`);
        const items = (res.items || []).filter((it) => it.kind === 'image' || it.kind === 'video');
        if (!items.length) {
          grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--text-muted);">该分类下暂无图片或视频资产</div>';
          return;
        }
        grid.innerHTML = items.slice(0, 48).map((it) => `
          <button type="button" class="edit-picker-card" data-apick-rel="${escHtml(it.rel_path)}" data-apick-kind="${escHtml(it.kind)}" data-apick-name="${escHtml(it.name)}" data-apick-url="${escHtml(it.url)}">
            <img src="${escHtml(it.thumb_url || it.url)}" alt="${escHtml(it.name)}" loading="lazy" />
            <span title="${escHtml(it.name)}">${it.kind === 'video' ? '🎬 ' : ''}${escHtml(it.name)}</span>
          </button>
        `).join('');
      } catch (err) {
        grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;padding:24px;color:var(--rose);">${escHtml(err.message)}</div>`;
      }
    };

    $('#anim-picker-cats')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-acat]');
      if (btn) loadCat(btn.dataset.acat);
    });

    $('#anim-picker-grid')?.addEventListener('click', async (e) => {
      const card = e.target.closest('[data-apick-rel]');
      if (!card) return;
      const rel = card.dataset.apickRel;
      const kind = card.dataset.apickKind;
      const name = card.dataset.apickName;
      const fallbackUrl = card.dataset.apickUrl;
      try {
        let obj = { filename: name, url: fallbackUrl };
        if (state.wan.online) {
          const res = await apiJson('/api/wan-bridge/push', {
            method: 'POST',
            body: JSON.stringify({ category: pickCat, rel_path: rel }),
          });
          obj = { filename: res.filename || res.name || name, url: res.url || fallbackUrl };
        }
        if (kind === 'video') {
          state.wan.animateVideo = obj;
          showToast(`已导入参考视频：${name}`, 'success');
        } else {
          const slotSel = isOutfit ? ($('#anim-picker-img-slot')?.value || 'front') : 'front';
          if (slotSel === 'side') {
            state.wan.animateSideImage = obj;
            showToast(`已导入服装侧面图：${name}`, 'success');
          } else if (slotSel === 'back') {
            state.wan.animateBackImage = obj;
            showToast(`已导入服装背面图：${name}`, 'success');
          } else {
            state.wan.animateImage = obj;
            showToast(`已导入${isOutfit ? '服装正面图' : '人物参考图'}：${name}`, 'success');
          }
        }
        renderWanAnimateSlots();
        closeModal();
      } catch (err) {
        showToast(err.message, 'error', '导入素材失败');
      }
    });

    loadCat(pickCat);
  }

  function renderWanStage() {
    const wanJobs = (state.queue.jobs || []).filter((j) => j.source === 'wan' && j.kind !== 'lora_download');
    const recentWrap = $('#wan-recent-list');
    if (recentWrap) {
      if (!wanJobs.length) {
        recentWrap.innerHTML = '<div class="recent-empty">提交 Wan 视频或 Qwen 文生图任务后，此处实时呈现生成进度与成品</div>';
      } else {
        recentWrap.innerHTML = wanJobs.slice(0, 4).map((j) => {
          const bMap = {
            running: `<span class="badge badge-indigo tabular">${Math.round(j.pct || 0)}%</span>`,
            pending: '<span class="badge badge-amber">排队中</span>',
            done: '<span class="badge badge-emerald">已完成</span>',
            failed: '<span class="badge badge-rose">失败</span>',
            cancelled: '<span class="badge badge-neutral">已取消</span>',
          };
          return `
            <div class="recent-card ${j.status === 'running' ? 'running' : ''}" data-wan-preview-job="${escHtml(j.id)}">
              <div class="rc-top">
                <span class="rc-name" title="${escHtml(j.filename)}">${escHtml(j.filename)}</span>
                ${bMap[j.status] || ''}
              </div>
              <div class="rc-sub">
                <span>${kindLabel(j.kind)}</span>
                <span class="tabular">${escHtml(j.elapsed)}</span>
              </div>
            </div>
          `;
        }).join('');
      }
    }

    const welcome = $('#wan-stage-welcome');
    const running = $('#wan-stage-running');
    const img = $('#wan-stage-img');
    const vid = $('#wan-stage-video');
    const tag = $('#wan-stage-tag');
    const title = $('#wan-stage-title');
    const thumbs = $('#wan-batch-thumbs');
    const btnStart = $('#btn-wan-to-start');
    const btnEnd = $('#btn-wan-to-end');
    const btnRoop = $('#btn-wan-to-roop');
    const btnHead = $('#btn-wan-to-head');
    const btnDl = $('#btn-wan-stage-dl');
    if (!welcome) return;

    const hideAll = () => {
      welcome.classList.add('hidden');
      running.classList.add('hidden');
      img.classList.add('hidden');
      vid.classList.add('hidden');
      tag.classList.add('hidden');
      thumbs.classList.add('hidden');
      btnStart.classList.add('hidden');
      btnEnd.classList.add('hidden');
      btnRoop.classList.add('hidden');
      btnHead.classList.add('hidden');
      btnDl.classList.add('hidden');
    };

    let job = state.wan.activeJobId ? wanJobs.find((j) => j.id === state.wan.activeJobId) : null;
    if (!job) {
      job = wanJobs.find((j) => j.status === 'running')
        || wanJobs.find((j) => j.status === 'done' && j.output_url)
        || null;
    }
    if (!job) {
      hideAll();
      title.textContent = 'AI 创作实时舞台';
      welcome.classList.remove('hidden');
      return;
    }

    state.wan.activeJobId = job.id;
    hideAll();

    if (job.status === 'running' || job.status === 'pending') {
      tag.textContent = job.status === 'running' ? '生成中' : '排队中';
      tag.className = 'stage-tag running';
      title.textContent = `${job.engine || 'Wan'} · ${job.filename}`;
      running.classList.remove('hidden');
      $('#wan-run-id').textContent = `${job.id} · ${kindLabel(job.kind)}`;
      $('#wan-run-pct').textContent = `${Math.round(job.pct || 0)}%`;
      $('#wan-run-file').textContent = job.filename;
      $('#wan-run-bar').style.width = `${Math.min(100, Math.max(2, job.pct || 0))}%`;
      $('#wan-run-meta').textContent = `${job.progress || '等待推理'} · 已耗时 ${job.elapsed || '-'}`;
      return;
    }

    if (job.status === 'done' && job.output_url) {
      const outs = Array.isArray(job.outputs) && job.outputs.length ? job.outputs : [{ url: job.output_url, filename: job.filename }];
      const idx = Math.min(state.wan.activeBatchIdx || 0, outs.length - 1);
      const curOut = outs[idx];
      const mediaUrl = typeof curOut === 'string' ? curOut : (curOut.url || job.output_url);
      const mediaName = typeof curOut === 'string' ? job.filename : (curOut.filename || job.filename);
      const isVid = job.kind === 'wan_i2v' || job.kind === 'wan_flf2v' || job.kind === 'wan_animate' || job.kind === 'scail2_animate' || job.kind === 'minimax_h3' || /\.(mp4|webm|mov)(\?|$)/i.test(mediaUrl);

      tag.textContent = isVid ? '已生成视频' : '已生成图片';
      tag.className = 'stage-tag done';
      title.textContent = `${job.engine || 'AI'} · ${mediaName}`;
      btnDl.href = mediaUrl;
      btnDl.classList.remove('hidden');
      btnRoop.classList.remove('hidden');
      btnRoop.dataset.mediaUrl = mediaUrl;
      btnRoop.dataset.mediaName = mediaName;

      if (!isVid) {
        btnStart.classList.remove('hidden');
        btnEnd.classList.remove('hidden');
        btnHead.classList.remove('hidden');
        btnStart.dataset.mediaUrl = mediaUrl;
        btnStart.dataset.mediaName = mediaName;
        btnEnd.dataset.mediaUrl = mediaUrl;
        btnEnd.dataset.mediaName = mediaName;
        btnHead.dataset.mediaUrl = mediaUrl;
        btnHead.dataset.mediaName = mediaName;
      }

      if (isVid) {
        if (vid.dataset.src !== mediaUrl) {
          vid.dataset.src = mediaUrl;
          vid.src = mediaUrl;
        }
        vid.classList.remove('hidden');
      } else {
        vid.pause();
        img.src = mediaUrl;
        img.classList.remove('hidden');
      }

      if (!isVid && outs.length > 1) {
        thumbs.classList.remove('hidden');
        thumbs.innerHTML = outs.map((o, i) => {
          const u = typeof o === 'string' ? o : o.url;
          return `<button type="button" class="wan-batch-thumb ${i === idx ? 'active' : ''}" data-batch-idx="${i}"><img src="${escHtml(u)}" alt="图 ${i + 1}" /></button>`;
        }).join('');
      }
      return;
    }

    title.textContent = `${job.filename} (${job.status})`;
    welcome.classList.remove('hidden');
  }

  // ── Civitai / HF Smart LoRA Modal ───────────────────────────────────────
  function openLoraModal() {
    state.wan.inspectData = null;
    $('#lora-url-input').value = '';
    const savedTok = localStorage.getItem('wan_civitai_token') || '';
    const tokEl = $('#lora-civitai-token');
    if (tokEl) tokEl.value = savedTok;
    $('#lora-inspect-loading').classList.add('hidden');
    $('#lora-inspect-result').classList.add('hidden');
    $('#btn-lora-download-confirm').disabled = true;
    $('#lora-modal-backdrop').classList.remove('hidden');
    setTimeout(() => $('#lora-url-input')?.focus(), 30);
  }

  function closeLoraModal() {
    $('#lora-modal-backdrop').classList.add('hidden');
  }

  async function inspectLoraUrl() {
    const url = ($('#lora-url-input')?.value || '').trim();
    if (!url) {
      showToast('请先粘贴 Civitai 或 HuggingFace LoRA 链接', 'warning', '缺少链接');
      return;
    }
    const token = ($('#lora-civitai-token')?.value || '').trim();
    if (token) localStorage.setItem('wan_civitai_token', token);
    const targetModel = state.wan.mode === 'i2v' ? 'wan22_i2v' : 'qwen_image';

    $('#lora-inspect-loading').classList.remove('hidden');
    $('#lora-inspect-result').classList.add('hidden');
    $('#btn-lora-download-confirm').disabled = true;

    try {
      const res = await apiJson('/api/wan/lora/inspect', {
        method: 'POST',
        body: JSON.stringify({ url, target_model: targetModel, civitai_token: token }),
      });
      state.wan.inspectData = res;
      $('#lora-res-name').textContent = res.name || '未命名 LoRA';
      $('#lora-res-base').textContent = `底模：${res.base_model || '未知'} · 来源：${res.source || 'link'}`;
      $('#lora-res-reason').textContent = res.reason || '';

      const thumb = $('#lora-res-thumb');
      if (res.thumbnail) {
        thumb.src = res.thumbnail;
        thumb.classList.remove('hidden');
      } else {
        thumb.classList.add('hidden');
      }

      const compatEl = $('#lora-res-compat');
      const compatMap = {
        native: ['native', '✅ 原生兼容'],
        partial: ['partial', '⚠️ 部分兼容'],
        incompatible: ['incompatible', '❌ 不兼容'],
      };
      const [cls, txt] = compatMap[res.compat] || ['partial', '⚠️ 待确认'];
      compatEl.className = `compat-badge ${cls}`;
      compatEl.textContent = txt;

      const trigBox = $('#lora-res-triggers-box');
      const trigList = $('#lora-res-triggers');
      const triggers = res.trigger_words || [];
      if (triggers.length) {
        trigBox.classList.remove('hidden');
        trigList.innerHTML = triggers.map((t) => `<button type="button" class="trigger-chip" data-copy-trigger="${escHtml(t)}" title="点击追加到提示词">${escHtml(t)}</button>`).join('');
      } else {
        trigBox.classList.add('hidden');
      }

      const files = res.files || [];
      const filesEl = $('#lora-res-files');
      filesEl.innerHTML = files.map((f, idx) => {
        const roleBadge = f.role && f.role !== 'single'
          ? `<span class="badge ${f.role === 'high' ? 'badge-indigo' : 'badge-amber'}">${escHtml(f.role)}</span>`
          : '<span class="badge badge-neutral">single</span>';
        const instTag = f.installed ? '<span class="badge badge-emerald">已安装</span>' : '';
        return `
          <label class="lora-file-row">
            <span class="lora-file-left">
              <input type="checkbox" class="lora-file-chk" data-file-idx="${idx}" ${!f.installed && res.compat !== 'incompatible' ? 'checked' : ''} ${f.installed ? 'disabled' : ''} />
              <span class="lora-file-name" title="${escHtml(f.name)}">${escHtml(f.name)}</span>
            </span>
            <span style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
              ${roleBadge}
              ${instTag}
              <span class="tabular text-muted" style="font-size:11px;">${f.size_mb ? `${f.size_mb} MB` : ''}</span>
            </span>
          </label>
        `;
      }).join('');

      $('#lora-inspect-result').classList.remove('hidden');
      const hasDownloadable = files.some((f) => !f.installed) && res.compat !== 'incompatible';
      $('#btn-lora-download-confirm').disabled = !hasDownloadable;
    } catch (err) {
      showToast(err.message, 'error', '解析 LoRA 链接失败');
    } finally {
      $('#lora-inspect-loading').classList.add('hidden');
    }
  }

  async function downloadSelectedLoras() {
    const data = state.wan.inspectData;
    if (!data) return;
    const files = [];
    $$('.lora-file-chk:checked').forEach((chk) => {
      const idx = parseInt(chk.dataset.fileIdx, 10);
      if (data.files && data.files[idx]) files.push(data.files[idx]);
    });
    if (!files.length) {
      showToast('请至少勾选一个未安装的 LoRA 文件', 'warning');
      return;
    }
    const token = ($('#lora-civitai-token')?.value || '').trim();
    const btn = $('#btn-lora-download-confirm');
    btn.disabled = true;
    try {
      await apiJson('/api/wan/lora/download', {
        method: 'POST',
        body: JSON.stringify({
          files,
          meta: {
            base_model: data.base_model || '',
            trigger_words: data.trigger_words || [],
            source_url: data.source_url || '',
          },
          civitai_token: token,
        }),
      });
      closeLoraModal();
      showToast(`已开始后台下载 ${files.length} 个 LoRA 文件，可在右上角「执行中」查看进度`, 'success', 'LoRA 下载已启动');
      loadQueue();
    } catch (err) {
      showToast(err.message, 'error', '启动 LoRA 下载失败');
      btn.disabled = false;
    }
  }

  function bindWanEvents() {
    setWanMode('i2v');
    updateWanAdvBadge();

    $$('#wan-mode-tabs .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => setWanMode(btn.dataset.wanMode));
    });

    $$('#wan-animate-task-tabs .eng-btn').forEach((btn) => {
      btn.addEventListener('click', () => setAnimateTask(btn.dataset.animTask));
    });

    $('#btn-wan-refresh')?.addEventListener('click', async () => {
      await loadWanHealth(true);
      showToast(state.wan.online ? 'Wan 引擎与 LoRA 列表已同步' : 'Wan 后端当前未连接', state.wan.online ? 'success' : 'info');
    });

    // Start & End Frame dropzones
    const setupFrameDz = (dzSel, inpSel, slot) => {
      const dz = $(dzSel);
      const inp = $(inpSel);
      if (!dz || !inp) return;
      dz.addEventListener('click', () => inp.click());
      inp.addEventListener('change', () => {
        if (inp.files?.length) uploadWanFrame(inp.files[0], slot);
        inp.value = '';
      });
      dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag-over'); });
      dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
      dz.addEventListener('drop', (e) => {
        e.preventDefault();
        dz.classList.remove('drag-over');
        if (e.dataTransfer?.files?.length) uploadWanFrame(e.dataTransfer.files[0], slot);
      });
    };
    setupFrameDz('#wan-start-dz', '#wan-start-input', 'start');
    setupFrameDz('#wan-end-dz', '#wan-end-input', 'end');
    $('#btn-clear-start-frame')?.addEventListener('click', () => { state.wan.startFrame = null; renderWanFrames(); });
    $('#btn-clear-end-frame')?.addEventListener('click', () => { state.wan.endFrame = null; renderWanFrames(); });

    // Seek animate video preview slightly past frame 0 to avoid black first-frame thumbnails
    $('#wan-animate-vid-preview')?.addEventListener('loadedmetadata', (e) => {
      const v = e.currentTarget;
      try {
        const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 0.15;
        v.currentTime = Math.min(0.15, dur);
      } catch (_) {
        // ignore seek error
      }
    });

    // MiniMax-H3 Animate dropzones + asset picker
    setupFrameDz('#wan-animate-img-dz', '#wan-animate-img-input', 'animate_img');
    setupFrameDz('#wan-animate-side-dz', '#wan-animate-side-input', 'animate_side');
    setupFrameDz('#wan-animate-back-dz', '#wan-animate-back-input', 'animate_back');
    setupFrameDz('#wan-animate-vid-dz', '#wan-animate-vid-input', 'animate_vid');
    $('#btn-clear-animate-img')?.addEventListener('click', () => { state.wan.animateImage = null; renderWanAnimateSlots(); });
    $('#btn-clear-animate-side')?.addEventListener('click', (e) => { e.stopPropagation(); state.wan.animateSideImage = null; renderWanAnimateSlots(); });
    $('#btn-clear-animate-back')?.addEventListener('click', (e) => { e.stopPropagation(); state.wan.animateBackImage = null; renderWanAnimateSlots(); });
    $('#btn-clear-animate-vid')?.addEventListener('click', () => { state.wan.animateVideo = null; renderWanAnimateSlots(); });
    $('#btn-animate-pick-asset')?.addEventListener('click', openAnimateAssetPickerModal);

    // Qwen-Edit 3 reference image dropzones + asset picker + quick presets
    for (let i = 0; i < 3; i++) {
      const idx = i + 1;
      setupFrameDz(`#wan-edit-dz-${idx}`, `#wan-edit-input-${idx}`, i);
      $(`#btn-clear-edit-${idx}`)?.addEventListener('click', () => {
        state.wan.editImages[i] = null;
        renderWanEditSlots();
      });
    }
    $('#btn-edit-pick-asset')?.addEventListener('click', openEditAssetPickerModal);

    $('#wan-edit-presets')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-edit-preset]');
      if (!btn) return;
      const key = btn.dataset.editPreset;
      const preset = EDIT_QUICK_PRESETS[key];
      if (!preset) return;
      state.wan.editPreset = key;
      $$('#wan-edit-presets .preset-chip').forEach((b) => b.classList.toggle('active', b.dataset.editPreset === key));
      const pEl = $('#wan-prompt');
      if (pEl) pEl.value = preset.prompt;

      const faceLockChk = $('#wan-opt-auto-face-lock');
      if (faceLockChk) {
        faceLockChk.checked = (key === 'outfit');
      }
      const makeupChk = $('#wan-opt-preserve-makeup');
      if (makeupChk) {
        makeupChk.checked = (key === 'bfs_face' || key === 'outfit');
        syncMakeupPromptAccVisibility();
      }
      updateWanEtaPreview();

      // Update slot labels & hints so Image 1 / Image 2 roles are crystal clear
      if (Array.isArray(preset.slotLabels)) {
        for (let i = 0; i < 3; i++) {
          const lbl = $(`#wan-edit-label-${i + 1}`);
          if (lbl) {
            lbl.innerHTML = i === 0
              ? `${escHtml(preset.slotLabels[i])} <em class="req-star">*</em>`
              : escHtml(preset.slotLabels[i]);
          }
          const hint = $(`#wan-edit-hint-${i + 1}`);
          if (hint && preset.slotHints?.[i]) hint.textContent = preset.slotHints[i];
        }
      }

      if (preset.loraName) {
        // Keep 4-step lightning enabled for both BFS presets
        const chk = $('#wan-opt-lightning');
        if (chk) chk.checked = true;
        $('#wan-steps').value = '4';
        $('#wan-cfg').value = '1.0';
        updateWanAdvBadge();

        // Auto-remove the opposite BFS LoRA to prevent stacking face_v1 + head_v4
        if (preset.conflictKeyword) {
          state.wan.mountedLoras = state.wan.mountedLoras.filter(
            (m) => !m.name.toLowerCase().includes(preset.conflictKeyword)
          );
        }
        const matched = (state.wan.loras || []).find(
          (l) => l.name === preset.loraName || (preset.loraKeyword && l.name.toLowerCase().includes(preset.loraKeyword))
        );
        if (matched) {
          if (!state.wan.mountedLoras.some((m) => m.name === matched.name)) {
            state.wan.mountedLoras.push({ name: matched.name, strength: 1.0, target: 'both' });
          }
          renderWanLoraStack();
          showToast(`已挂载 ${matched.name}（4 步加速开）· ${preset.orderHint}`, 'success', `${preset.label}已就绪`, 5500);
        } else {
          renderWanLoraStack();
          showToast(`已切换「${preset.label}」· ${preset.orderHint}；未检测到 ${preset.loraName}`, 'warning', `${preset.label}已应用`, 5500);
        }
      } else {
        showToast(`已填充「${preset.label}」提示词预设`, 'info');
      }
    });

    // Preserve makeup & auto-face-lock toggles refresh collapsible micro-prompt + ETA
    $('#wan-opt-preserve-makeup')?.addEventListener('change', () => {
      syncMakeupPromptAccVisibility();
      updateWanEtaPreview();
    });
    $('#wan-opt-auto-face-lock')?.addEventListener('change', updateWanEtaPreview);

    // Live 0ms ETA refresh on parameter inputs
    $('#wan-duration-sec')?.addEventListener('input', updateWanEtaPreview);
    $('#wan-duration-sec')?.addEventListener('change', updateWanEtaPreview);
    $('#wan-res-preset')?.addEventListener('change', updateWanEtaPreview);
    $('#wan-length')?.addEventListener('change', updateWanEtaPreview);
    $('#wan-batch-size')?.addEventListener('change', updateWanEtaPreview);

    // Sync "已填" indicator badges on all collapsible optional prompts
    $('#wan-animate-prompt')?.addEventListener('input', () => updatePromptAccBadge('#wan-animate-prompt', '#wan-animate-prompt-badge', '可选'));
    $('#wan-neg-prompt')?.addEventListener('input', () => updatePromptAccBadge('#wan-neg-prompt', '#wan-neg-prompt-badge', '可选'));
    $('#wan-makeup-prompt')?.addEventListener('input', () => updatePromptAccBadge('#wan-makeup-prompt', '#wan-makeup-prompt-badge', '默认 3D 复刻'));

    // Lightning toggle syncs default steps & cfg
    $('#wan-opt-lightning')?.addEventListener('change', (e) => {
      const fast = e.target.checked;
      const isAnim = state.wan.mode === 'animate';
      $('#wan-steps').value = fast ? (isAnim ? '8' : '4') : (isAnim ? '24' : '20');
      $('#wan-cfg').value = fast ? '1.0' : '3.5';
      updateWanAdvBadge();
    });
    $('#wan-steps')?.addEventListener('input', updateWanAdvBadge);
    $('#wan-cfg')?.addEventListener('input', updateWanAdvBadge);

    // LoRA mount stack
    $('#btn-add-lora-row')?.addEventListener('click', () => {
      const name = $('#wan-lora-select')?.value;
      if (!name) return;
      if (state.wan.mountedLoras.some((l) => l.name === name)) {
        showToast('该 LoRA 已在挂载栈中', 'info');
        return;
      }
      const meta = (state.wan.loras || []).find((l) => l.name === name);
      const role = meta?.role && ['high', 'low'].includes(meta.role) ? meta.role : 'both';
      state.wan.mountedLoras.push({ name, strength: 0.85, target: role });
      if (meta?.pair_name && !state.wan.mountedLoras.some((l) => l.name === meta.pair_name)) {
        const pairRole = role === 'high' ? 'low' : 'high';
        state.wan.mountedLoras.push({ name: meta.pair_name, strength: 0.85, target: pairRole });
        showToast(`已自动配对挂载 ${meta.pair_name}`, 'info', '高低噪自动配对');
      }
      renderWanLoraStack();
    });

    $('#wan-lora-stack')?.addEventListener('click', (e) => {
      const rm = e.target.closest('[data-remove-lora]');
      if (!rm) return;
      const idx = parseInt(rm.dataset.removeLora, 10);
      if (!Number.isNaN(idx)) {
        state.wan.mountedLoras.splice(idx, 1);
        renderWanLoraStack();
      }
    });
    $('#wan-lora-stack')?.addEventListener('input', (e) => {
      const slider = e.target.closest('[data-lora-str]');
      if (!slider) return;
      const idx = parseInt(slider.dataset.loraStr, 10);
      if (state.wan.mountedLoras[idx]) {
        state.wan.mountedLoras[idx].strength = parseFloat(slider.value);
        const valEl = slider.parentElement.querySelector('.lora-strength-val');
        if (valEl) valEl.textContent = Number(slider.value).toFixed(2);
      }
    });
    $('#wan-lora-stack')?.addEventListener('change', (e) => {
      const sel = e.target.closest('[data-lora-target]');
      if (!sel) return;
      const idx = parseInt(sel.dataset.loraTarget, 10);
      if (state.wan.mountedLoras[idx]) state.wan.mountedLoras[idx].target = sel.value;
    });

    // Manual one-click model pack download for unpreloaded modes
    $('#btn-wan-pack-dl')?.addEventListener('click', async () => {
      if (!state.wan.online) {
        showToast('Wan Studio 后端当前离线', 'warning', '引擎离线');
        return;
      }
      const packId = modeToPackId(state.wan.mode);
      const btn = $('#btn-wan-pack-dl');
      btn.disabled = true;
      const oldText = btn.textContent;
      btn.textContent = '启动中...';
      try {
        const res = await apiJson('/api/wan/models/download-pack', {
          method: 'POST',
          body: JSON.stringify({ pack_id: packId }),
        });
        const cnt = Array.isArray(res.tasks) ? res.tasks.length : 0;
        showToast(
          res.message || (cnt ? `已在后台开始补拉底模（${cnt} 个文件），可在右上角「执行中」查看进度` : '该模式底模已在下载或已就绪'),
          'info',
          '底模后台补拉中',
          5000,
        );
        await loadQueue();
        setOpenPopover('queue');
      } catch (err) {
        showToast(err.message, 'error', '触发补拉失败');
      } finally {
        btn.disabled = false;
        btn.textContent = oldText;
      }
    });

    // Submit T2I / I2V / Edit (with auto_downloading lazy-pack support)
    $('#btn-wan-generate')?.addEventListener('click', async () => {
      if (!state.wan.online) {
        showToast('Wan Studio 后端当前离线，无法提交任务', 'warning', '引擎离线');
        return;
      }
      const prompt = (state.wan.mode === 'animate'
        ? ($('#wan-animate-prompt')?.value || '')
        : ($('#wan-prompt')?.value || '')).trim();
      if (!prompt && state.wan.mode !== 'animate') {
        showToast('请先输入画面或动作提示词', 'warning', '缺少提示词');
        return;
      }
      const [wStr, hStr] = ($('#wan-res-preset')?.value || '480x832').split('x');
      const width = parseInt(wStr, 10) || 480;
      const height = parseInt(hStr, 10) || 832;
      const common = {
        prompt,
        negative_prompt: ($('#wan-neg-prompt')?.value || '').trim(),
        width,
        height,
        use_lightning: !!$('#wan-opt-lightning')?.checked,
        steps: parseInt($('#wan-steps')?.value, 10) || 4,
        cfg: parseFloat($('#wan-cfg')?.value) || 1.0,
        shift: parseFloat($('#wan-shift')?.value) || 5.0,
        seed: parseInt($('#wan-seed')?.value, 10),
        loras: state.wan.mountedLoras.map((l) => ({ name: l.name, strength: l.strength, target: l.target })),
      };

      const btn = $('#btn-wan-generate');
      btn.disabled = true;
      try {
        let endpoint = '/api/wan/generate/t2i';
        let payload = {
          ...common,
          batch_size: parseInt($('#wan-batch-size')?.value, 10) || 1,
        };
        if (state.wan.mode === 'i2v') {
          if (!state.wan.startFrame?.filename) {
            showToast('请先上传一张首帧参考图', 'warning', '缺少首帧图');
            return;
          }
          endpoint = '/api/wan/generate/i2v';
          payload = {
            ...common,
            start_image: state.wan.startFrame.filename,
            end_image: state.wan.endFrame?.filename || null,
            length: parseInt($('#wan-length')?.value, 10) || 81,
            fps: 16,
          };
        } else if (state.wan.mode === 'animate') {
          const refImg = state.wan.animateImage?.filename;
          const drvVid = state.wan.animateVideo?.filename;
          const isOutfit = state.wan.animateTask === 'outfit_tryon';
          if (!refImg || !drvVid) {
            showToast(
              isOutfit ? '请先上传服装正面图与参考视频' : '请先上传人物参考图与参考视频',
              'warning',
              '缺少参考素材',
            );
            return;
          }
          const rawDurStr = ($('#wan-duration-sec')?.value ?? '').trim();
          let durationSec = 0;
          if (rawDurStr !== '') {
            const parsed = parseFloat(rawDurStr);
            if (!Number.isNaN(parsed) && parsed > 0) {
              durationSec = Math.min(15, parsed);
            }
          }
          const extraRefs = isOutfit
            ? [state.wan.animateSideImage?.filename, state.wan.animateBackImage?.filename].filter(Boolean)
            : [];
          endpoint = '/api/wan/generate/animate';
          payload = {
            engine: 'minimax_h3',
            mode: isOutfit ? 'outfit_tryon' : 'character_swap',
            use_charswap_lora: isOutfit ? false : !!$('#wan-opt-charswap-lora')?.checked,
            reference_image: refImg,
            extra_reference_images: extraRefs,
            driving_video: drvVid,
            prompt: common.prompt,
            width: common.width,
            height: common.height,
            duration_sec: durationSec,
            fps: 24,
            use_lightning: common.use_lightning,
            keep_audio: !!$('#wan-opt-keep-audio')?.checked,
            steps: common.steps,
            shift_video: common.shift,
            seed: common.seed,
            loras: state.wan.mountedLoras.map((l) => ({ name: l.name, strength: l.strength })),
          };
        } else if (state.wan.mode === 'edit') {
          const img1 = state.wan.editImages[0]?.filename;
          if (!img1) {
            showToast('请先上传或导入至少 1 张主参考图（图 1）', 'warning', '缺少主参考图');
            return;
          }
          const autoFaceLock = !!$('#wan-opt-auto-face-lock')?.checked;
          const preserveMakeup = !!$('#wan-opt-preserve-makeup')?.checked;
          const isHeadSwap = state.wan.editPreset === 'bfs_head'
            || state.wan.mountedLoras.some((m) => m.name.toLowerCase().includes('bfs_head'));
          endpoint = '/api/wan/generate/edit';
          payload = {
            image1: img1,
            image2: state.wan.editImages[1]?.filename || null,
            image3: state.wan.editImages[2]?.filename || null,
            prompt: common.prompt,
            negative_prompt: common.negative_prompt,
            width: common.width,
            height: common.height,
            use_lightning: common.use_lightning,
            auto_face_lock: autoFaceLock,
            preserve_makeup: preserveMakeup,
            makeup_ref_slot: isHeadSwap ? 2 : 1,
            makeup_prompt: preserveMakeup ? ($('#wan-makeup-prompt')?.value || '').trim() : '',
            steps: common.steps,
            cfg: common.cfg,
            shift: common.shift,
            seed: common.seed,
            loras: state.wan.mountedLoras.map((l) => ({ name: l.name, strength: l.strength })),
          };
        }

        const resp = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const res = await resp.json().catch(() => ({}));
        if (res && res.auto_downloading === true) {
          showToast(
            res.error || '当前模式底模尚未预载，已自动在后台开始补拉，请在右上角「执行中」查看进度',
            'info',
            '正在自动补拉底模',
            5800,
          );
          await loadQueue();
          setOpenPopover('queue');
          return;
        }
        if (!resp.ok || res.ok === false) {
          throw new Error(res.error || `请求失败 (HTTP ${resp.status})`);
        }
        if (res.job_id) {
          state.wan.activeJobId = res.job_id;
          state.wan.activeBatchIdx = 0;
        }
        showToast(`任务已提交（${res.job_id || '已入队'}），可在舞台或右上角「执行中」查看进度`, 'success', 'AI 创作已入队');
        await loadQueue();
      } catch (err) {
        showToast(err.message, 'error', '提交生成失败');
      } finally {
        btn.disabled = false;
      }
    });

    // Stage actions: batch thumbs, recent list, cross-tab transfer
    $('#wan-batch-thumbs')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-batch-idx]');
      if (!btn) return;
      state.wan.activeBatchIdx = parseInt(btn.dataset.batchIdx, 10) || 0;
      renderWanStage();
    });
    $('#wan-recent-list')?.addEventListener('click', (e) => {
      const card = e.target.closest('[data-wan-preview-job]');
      if (!card) return;
      state.wan.activeJobId = card.dataset.wanPreviewJob;
      state.wan.activeBatchIdx = 0;
      renderWanStage();
    });
    $('#btn-open-queue-from-create')?.addEventListener('click', (e) => {
      e.stopPropagation();
      setOpenPopover('queue');
    });

    // Use generated image as Wan start/end frame directly
    const useStageAsFrame = async (btnEl, slot) => {
      const mediaUrl = btnEl?.dataset.mediaUrl;
      const mediaName = btnEl?.dataset.mediaName || 'frame.png';
      if (!mediaUrl) {
        showToast('当前舞台暂无可设为参考帧的图片', 'warning', '设置参考帧失败');
        return;
      }
      let category = '';
      let relPath = '';
      const m = mediaUrl.match(/^\/api\/wan\/media\/(outputs|inputs)\/(.+)$/);
      if (m) {
        category = m[1];
        relPath = decodeURIComponent(m[2].split('?')[0]);
      } else if (mediaUrl.startsWith('/api/wan/comfy-view')) {
        try {
          const u = new URL(mediaUrl, window.location.origin);
          const fname = (u.searchParams.get('filename') || '').trim();
          const sub = (u.searchParams.get('subfolder') || '').trim().replace(/^\/+|\/+$/g, '');
          const typ = (u.searchParams.get('type') || 'output').trim().toLowerCase();
          if (fname) {
            category = (typ === 'input' || typ === 'inputs') ? 'inputs' : 'outputs';
            relPath = sub ? `${sub}/${fname}` : fname;
          }
        } catch (_) {
          // fall through to explicit error toast
        }
      }
      if (!category || !relPath) {
        showToast(`无法识别产物地址（${mediaUrl}），请先下载后手动上传`, 'error', '设置参考帧失败');
        return;
      }
      try {
        const res = await apiJson('/api/wan/use-asset', {
          method: 'POST',
          body: JSON.stringify({ category, rel_path: relPath }),
        });
        const obj = { filename: res.filename || mediaName, url: res.url || mediaUrl };
        if (slot === 'start') state.wan.startFrame = obj;
        else state.wan.endFrame = obj;
        setWanMode('i2v');
        renderWanFrames();
        showToast(`已设为 Wan ${slot === 'start' ? '首帧' : '尾帧'}`, 'success');
      } catch (err) {
        showToast(err.message, 'error', '设置参考帧失败');
      }
    };
    $('#btn-wan-to-start')?.addEventListener('click', (e) => useStageAsFrame(e.currentTarget, 'start'));
    $('#btn-wan-to-end')?.addEventListener('click', (e) => useStageAsFrame(e.currentTarget, 'end'));

    // Send Wan/Qwen output directly to Roop face-swap workbench or heads library
    const importStageToRoop = async (btnEl, targetCat) => {
      const mediaUrl = btnEl?.dataset.mediaUrl;
      const mediaName = btnEl?.dataset.mediaName || '';
      if (!mediaUrl) return;
      try {
        const res = await apiJson('/api/wan-bridge/import', {
          method: 'POST',
          body: JSON.stringify({ media_url: mediaUrl, category: targetCat, filename: mediaName }),
        });
        await loadStatus();
        if (targetCat === 'heads') {
          state.selectedHead = res;
          renderHeads();
          switchTab('workspace');
          showToast(`已设为当前 AI 人物头像：${res.name}`, 'success');
        } else {
          addItemsToStaging([{ ...res, instantHit: !!res.deduplicated }]);
          switchTab('workspace');
          showToast(`已送入换脸工作台：${res.name}`, 'success');
        }
      } catch (err) {
        showToast(err.message, 'error', '导入到换脸工作台失败');
      }
    };
    $('#btn-wan-to-roop')?.addEventListener('click', (e) => importStageToRoop(e.currentTarget, 'inputs'));
    $('#btn-wan-to-head')?.addEventListener('click', (e) => importStageToRoop(e.currentTarget, 'heads'));

    // Smart LoRA Modal events
    $('#btn-open-lora-modal')?.addEventListener('click', openLoraModal);
    $('#lora-modal-close')?.addEventListener('click', closeLoraModal);
    $('#lora-modal-cancel')?.addEventListener('click', closeLoraModal);
    $('#lora-modal-backdrop')?.addEventListener('click', (e) => {
      if (e.target === $('#lora-modal-backdrop')) closeLoraModal();
    });
    $('#btn-lora-inspect')?.addEventListener('click', inspectLoraUrl);
    $('#lora-url-input')?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); inspectLoraUrl(); }
    });
    $('#btn-lora-download-confirm')?.addEventListener('click', downloadSelectedLoras);
    $('#btn-lora-apply-triggers')?.addEventListener('click', () => {
      const trigs = state.wan.inspectData?.trigger_words || [];
      if (!trigs.length) return;
      const pEl = $('#wan-prompt');
      const cur = (pEl.value || '').trim();
      pEl.value = cur ? `${cur}, ${trigs.join(', ')}` : trigs.join(', ');
      showToast('已将触发词追加到提示词', 'success');
    });
    $('#lora-res-triggers')?.addEventListener('click', (e) => {
      const chip = e.target.closest('[data-copy-trigger]');
      if (!chip) return;
      const t = chip.dataset.copyTrigger;
      const pEl = $('#wan-prompt');
      const cur = (pEl.value || '').trim();
      pEl.value = cur ? `${cur}, ${t}` : t;
      showToast(`已追加触发词：${t}`, 'info');
    });
  }

  // ── Bootstrap ───────────────────────────────────────────────────────────
  async function init() {
    bindEvents();
    updateAdvSummary();
    const params = new URLSearchParams(window.location.search);
    const initTab = params.get('tab');
    const initWanMode = params.get('mode');
    const initTask = params.get('task');
    if (initTask && ['character_swap', 'outfit_tryon'].includes(initTask)) {
      setAnimateTask(initTask);
    }
    if (initWanMode && ['i2v', 't2i', 'edit', 'animate'].includes(initWanMode)) {
      setWanMode(initWanMode);
    }
    const initPreset = params.get('preset');
    if (initPreset && initWanMode === 'edit') {
      document.querySelector(`#wan-edit-presets [data-edit-preset="${initPreset}"]`)?.click();
    }
    if (initTab && ['workspace', 'create', 'assets'].includes(initTab)) {
      switchTab(initTab);
    }
    await Promise.all([loadStatus(), loadQueue(), loadTelemetry(), loadWanHealth(true)]);
    if (state.status) {
      $('#opt-threads').value = String(state.status.default_threads || 4);
      $('#opt-face-sim').value = String(state.status.default_face_sim_dist || 0.95);
      updateAdvSummary();
    }
    // Lightweight reactive polling
    setInterval(loadQueue, 2000);
    setInterval(loadTelemetry, 3000);
    setInterval(renderAutoStopRing, 1000);
    setInterval(() => loadWanHealth(false), 15000);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
