/* RAG Knowledge Base -- Frontend Application */

const API = '/api';
let currentSessionId = '';

// ── DOM Elements ──────────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const chatMessages = $('#chat-messages');
const chatInput = $('#chat-input');
const btnSend = $('#btn-send');
const statusText = $('#status-text');
const statusPanel = $('#status-panel');
const testPanel = $('#test-panel');
const testContent = $('#test-content');
const footerStatus = $('#footer-status');

// ── Init ──────────────────────────────────────────────────────────────

let initAttempts = 0;
const MAX_INIT_ATTEMPTS = 45;

async function init() {
  footerStatus.textContent = 'Connecting...';
  statusText.textContent = 'Waiting for server...';
  initAttempts = 0;
  await pollForReady();
}

async function pollForReady() {
  try {
    const resp = await fetch(API + '/status');
    if (!resp.ok) {
      // Server not ready yet
      initAttempts++;
      if (initAttempts < MAX_INIT_ATTEMPTS) {
        footerStatus.textContent = 'Initializing (' + initAttempts + 's)...';
        statusText.textContent = 'Model loading, please wait...';
        updateStatusLoading();
        setTimeout(pollForReady, 2000);
        return;
      }
      footerStatus.textContent = 'Server not responding';
      footerStatus.style.color = '#dc2626';
      statusText.textContent = 'Server failed to start. Check console or restart.';
      updateStatusError('Server did not start within timeout.');
      return;
    }
    const data = await resp.json();
    updateStatus(data);
    if (data.ok) {
      footerStatus.textContent = 'Ready';
      footerStatus.style.color = '#16a34a';
    } else if (data.error) {
      // Specific error
      footerStatus.textContent = 'Error';
      footerStatus.style.color = '#dc2626';
      statusText.textContent = 'Error: ' + data.error;
      updateStatusError(data.error);
    } else {
      // Still initializing
      initAttempts++;
      if (initAttempts < MAX_INIT_ATTEMPTS) {
        footerStatus.textContent = 'Initializing (' + initAttempts + 's)...';
        statusText.textContent = 'Model loading, please wait...';
        updateStatusLoading();
        setTimeout(pollForReady, 2000);
      } else {
        footerStatus.textContent = 'Timeout';
        footerStatus.style.color = '#ea580c';
        statusText.textContent = 'Server is taking too long. Try restarting.';
        updateStatusError('Initialization timeout.');
      }
    }
  } catch (e) {
    // Network error or server not running
    initAttempts++;
    if (initAttempts < MAX_INIT_ATTEMPTS) {
      footerStatus.textContent = 'Waiting (' + initAttempts + 's)...';
      statusText.textContent = 'Server not responding, retrying...';
      updateStatusLoading();
      setTimeout(pollForReady, 2000);
    } else {
      footerStatus.textContent = 'Cannot connect';
      footerStatus.style.color = '#dc2626';
      statusText.textContent = 'Server is not running. Double-click 启动.bat to start.';
      updateStatusError('Cannot connect to server.');
    }
  }
  refreshSessions();
}

function updateStatusLoading() {
  statusPanel.className = 'status-panel loading';
  $('#stat-status').textContent = 'Initializing...';
  $('#stat-chunks').textContent = '...';
  $('#stat-bm25').textContent = '...';
  $('#stat-gen').textContent = '...';
}

function updateStatusError(msg) {
  statusPanel.className = 'status-panel error';
  $('#stat-status').textContent = msg;
}

function updateStatus(data) {
  statusPanel.className = 'status-panel ' + (data.ok ? 'ready' : 'error');
  $('#stat-status').textContent = data.ok ? 'Online' : 'Error';
  $('#stat-chunks').textContent = data.chunk_count || '0';
  $('#stat-bm25').textContent = data.bm25_docs != null ? data.bm25_docs : '--';
  $('#stat-gen').textContent = data.generator_ready ? 'Ready' : (data.generator_error ? 'Error: ' + data.generator_error : 'Not ready');
  statusText.textContent = data.ok
    ? 'System ready | ' + (data.chunk_count || 0) + ' documents indexed'
    : 'System error: ' + (data.error || 'unknown');
}

// ── Chat ──────────────────────────────────────────────────────────────

btnSend.addEventListener('click', sendMessage);
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

async function sendMessage() {
  const message = chatInput.value.trim();
  if (!message) return;

  // Clear welcome message
  const welcome = chatMessages.querySelector('.welcome-message');
  if (welcome) welcome.remove();

  // Add user message
  addMessage('user', message);
  chatInput.value = '';
  chatInput.style.height = 'auto';

  // Add loading indicator
  const loadingId = 'loading-' + Date.now();
  const loadingEl = document.createElement('div');
  loadingEl.id = loadingId;
  loadingEl.className = 'chat-message assistant';
  loadingEl.innerHTML = '<div class="msg-loading"><span class="spinner"></span> Thinking...</div>';
  chatMessages.appendChild(loadingEl);
  scrollToBottom();

  btnSend.disabled = true;
  statusText.textContent = 'Processing...';

  try {
    const resp = await fetch(API + '/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: message,
        session_id: currentSessionId,
        use_agentic: false,
        use_memory: $('#setting-memory').checked,
        top_k: parseInt($('#setting-topk').value),
      }),
    });

    // Handle non-200 responses
    if (!resp.ok) {
      const errorData = await resp.json().catch(() => ({}));
      throw new Error(errorData.error || 'Server returned ' + resp.status);
    }

    const data = await resp.json();

    // Remove loading
    const loadEl = document.getElementById(loadingId);
    if (loadEl) loadEl.remove();

    if (data.ok) {
      addMessage('assistant', data.answer, {
        sources: data.sources,
        confidence: data.confidence,
        chunkCount: data.chunk_count,
        bm25Count: data.bm25_count,
        vectorCount: data.vector_count,
        elapsedMs: data.elapsed_ms,
      });
      statusText.textContent = 'OK ' + data.elapsed_ms + 'ms | ' +
        (data.chunk_count || 0) + ' chunks | ' +
        (data.confidence * 100).toFixed(0) + '% confidence';
    } else {
      addMessage('assistant', 'Error: ' + (data.error || 'Request failed'));
      statusText.textContent = 'Error: ' + (data.error || 'unknown');
    }
  } catch (e) {
    const loadEl = document.getElementById(loadingId);
    if (loadEl) loadEl.remove();
    const errorMsg = e.message || 'Unknown error';
    if (errorMsg.includes('503') || errorMsg.includes('initializing')) {
      addMessage('assistant', 'System is still initializing. Please wait a moment and try again.');
      statusText.textContent = 'System initializing...';
    } else if (errorMsg.includes('Failed to fetch') || errorMsg.includes('NetworkError')) {
      addMessage('assistant', 'Cannot reach the server. Please check if the server is running (double-click 启动.bat).');
      statusText.textContent = 'Network error - server may be down';
    } else {
      addMessage('assistant', 'Error: ' + errorMsg);
      statusText.textContent = 'Error: ' + errorMsg;
    }
  }

  btnSend.disabled = false;
  refreshSessions();
}

function addMessage(role, content, meta) {
  const div = document.createElement('div');
  div.className = 'chat-message ' + role;

  let html = '<div class="msg-content">' + formatContent(content) + '</div>';

  if (meta && meta.sources && meta.sources.length > 0) {
    html += '<div class="msg-sources"><details><summary>Sources (' +
      meta.sources.length + ' files, ' + (meta.chunkCount || 0) + ' chunks)</summary>';
    html += '<div style="font-size:0.8em;color:#888;margin:4px 0;">BM25: ' + (meta.bm25Count || 0) +
      ' | Vector: ' + (meta.vectorCount || 0) + '</div>';
    html += '<ul>';
    meta.sources.forEach(s => {
      html += '<li>' + escapeHtml(s) + '</li>';
    });
    html += '</ul></details></div>';
  }

  if (meta && meta.confidence != null) {
    const pct = (meta.confidence * 100).toFixed(0);
    const cls = pct >= 70 ? 'confidence-high' : pct >= 50 ? 'confidence-med' : 'confidence-low';
    html += '<div class="msg-meta">';
    html += '<span>' + (meta.elapsedMs || 0) + 'ms</span>';
    html += '<span class="' + cls + '">' + pct + '% confidence</span>';
    html += '<span>' + (meta.chunkCount || 0) + ' chunks</span>';
    html += '</div>';
  }

  div.innerHTML = html;
  chatMessages.appendChild(div);
  scrollToBottom();
}

function formatContent(text) {
  if (!text) return '';
  // Escape HTML
  let html = escapeHtml(text);
  // Bold **text**
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // Newlines to <br> or <p>
  html = html.replace(/\n\n+/g, '</p><p>');
  html = html.replace(/\n/g, '<br>');
  html = '<p>' + html + '</p>';
  // Clean up empty paragraphs
  html = html.replace(/<p><\/p>/g, '');
  return html;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function scrollToBottom() {
  const container = $('#chat-container');
  setTimeout(() => { container.scrollTop = container.scrollHeight; }, 50);
}

// ── Sessions ──────────────────────────────────────────────────────────

async function refreshSessions() {
  try {
    const resp = await fetch(API + '/sessions');
    const data = await resp.json();
    const select = $('#session-select');
    select.innerHTML = '<option value="">Current session</option>';
    if (data.sessions) {
      data.sessions.forEach(s => {
        const opt = document.createElement('option');
        opt.value = s.id;
        opt.textContent = s.id + ' (' + s.message_count + ' msgs)';
        select.appendChild(opt);
      });
    }
  } catch (e) { /* ignore */ }
}

$('#btn-new-session').addEventListener('click', async () => {
  chatMessages.innerHTML = '<div class="welcome-message"><h2>RAG Knowledge Base</h2><p>Ask questions about your notes and journal entries.</p></div>';
  currentSessionId = '';
  try { await fetch(API + '/sessions/new', { method: 'POST' }); } catch (e) {}
  $('#session-msg').textContent = 'New session created';
  refreshSessions();
});

$('#btn-save-session').addEventListener('click', async () => {
  const name = prompt('Session name:');
  if (!name) return;
  try {
    const resp = await fetch(API + '/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: name }),
    });
    const data = await resp.json();
    if (data.ok) {
      currentSessionId = data.session_id;
      $('#session-msg').textContent = 'Saved: ' + data.session_id;
      refreshSessions();
    }
  } catch (e) { $('#session-msg').textContent = 'Save failed'; }
});

$('#btn-load-session').addEventListener('click', async () => {
  const sid = $('#session-select').value;
  if (!sid) return;
  try {
    const resp = await fetch(API + '/sessions/' + encodeURIComponent(sid) + '/load', { method: 'POST' });
    const data = await resp.json();
    if (data.ok && data.messages) {
      chatMessages.innerHTML = '';
      data.messages.forEach(m => {
        addMessage('user', m.user);
        addMessage('assistant', m.assistant, {
          sources: m.sources,
          confidence: m.confidence,
          chunkCount: m.chunk_count,
        });
      });
      currentSessionId = sid;
      $('#session-msg').textContent = 'Loaded: ' + data.messages.length + ' messages';
    } else {
      $('#session-msg').textContent = 'Load failed: ' + (data.error || '');
    }
  } catch (e) { $('#session-msg').textContent = 'Load failed'; }
});

$('#btn-delete-session').addEventListener('click', async () => {
  const sid = $('#session-select').value;
  if (!sid) return;
  if (!confirm('Delete session "' + sid + '"?')) return;
  try {
    await fetch(API + '/sessions/' + encodeURIComponent(sid), { method: 'DELETE' });
    $('#session-msg').textContent = 'Deleted';
    refreshSessions();
  } catch (e) { $('#session-msg').textContent = 'Delete failed'; }
});

// ── Self-Test ─────────────────────────────────────────────────────────

$('#btn-run-test').addEventListener('click', async () => {
  testPanel.style.display = 'block';
  testContent.innerHTML = '<div class="msg-loading"><span class="spinner"></span> Running self-test... This may take 30-60 seconds.</div>';
  btnSend.disabled = true;
  $('#btn-run-test').disabled = true;
  statusText.textContent = 'Running self-test...';

  try {
    const resp = await fetch(API + '/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ num_questions: 8 }),
    });
    const data = await resp.json();

    if (!data.ok) {
      testContent.innerHTML = '<div style="color:#dc2626;">Test failed: ' + (data.error || 'unknown') + '</div>';
      statusText.textContent = 'Test failed';
      return;
    }

    renderTestResults(data);
    statusText.textContent = 'Test complete | Score: ' + data.final_score + '/100 | ' +
      (data.passed ? 'PASSED' : 'NOT PASSED');
  } catch (e) {
    testContent.innerHTML = '<div style="color:#dc2626;">Network error during test: ' + e.message + '</div>';
    statusText.textContent = 'Test error';
  } finally {
    btnSend.disabled = false;
    $('#btn-run-test').disabled = false;
  }
});

function renderTestResults(data) {
  let html = '';

  // Summary
  const badgeClass = data.passed ? 'pass' : 'fail';
  const badgeText = data.passed ? 'PASSED' : 'NOT PASSED';
  html += '<div class="test-summary">';
  html += '<div class="test-badge ' + badgeClass + '">' + badgeText + '</div>';
  html += '<div class="test-badge score">Score: ' + data.final_score + '/100</div>';
  html += '<div style="font-size:0.85em;color:#666;">Questions: ' + data.num_questions +
    ' | Iterations: ' + data.iterations.length + '</div>';
  html += '</div>';

  // Iteration history
  if (data.iterations.length > 1) {
    html += '<details style="margin-bottom:12px;"><summary style="cursor:pointer;font-weight:600;">Iteration History</summary>';
    html += '<table style="width:100%;font-size:0.85em;margin-top:8px;"><tr><th>Iter</th><th>Top-K</th><th>Score</th></tr>';
    data.iterations.forEach(iter => {
      html += '<tr><td>' + iter.iteration + '</td><td>' + iter.top_k + '</td><td>' + iter.avg_score + '</td></tr>';
    });
    html += '</table></details>';
  }

  // Individual results
  const finalIter = data.iterations[data.iterations.length - 1];
  const results = finalIter ? finalIter.results : data.final_results;
  if (results) {
    results.forEach(r => {
      const scoreCls = r.score >= 85 ? 'score-high' : r.score >= 70 ? 'score-mid' : 'score-low';
      html += '<div class="test-question">';
      html += '<div class="tq-header">';
      html += '<span class="tq-question">' + escapeHtml(r.question) + '</span>';
      html += '<span class="tq-score ' + scoreCls + '">' + r.score + '</span>';
      html += '</div>';
      html += '<div class="tq-metrics">';
      html += '<span>Grounding: ' + (r.grounding * 100).toFixed(0) + '%</span>';
      html += '<span>Relevance: ' + (r.relevance * 100).toFixed(0) + '%</span>';
      html += '<span>Completeness: ' + (r.completeness * 100).toFixed(0) + '%</span>';
      html += '<span>Clarity: ' + (r.clarity * 100).toFixed(0) + '%</span>';
      if (r.sources) html += '<span>Sources: ' + r.sources.length + '</span>';
      html += '</div>';
      html += '<div class="tq-answer">' + formatContent(r.answer || '') + '</div>';
      html += '</div>';
    });
  }

  testContent.innerHTML = html;
}

$('#btn-close-test').addEventListener('click', () => {
  testPanel.style.display = 'none';
});

// ── Settings ───────────────────────────────────────────────────────────

$('#setting-topk').addEventListener('input', (e) => {
  $('#topk-value').textContent = e.target.value;
});

// ── Refresh ────────────────────────────────────────────────────────────

$('#btn-refresh').addEventListener('click', async () => {
  try {
    const resp = await fetch(API + '/status');
    const data = await resp.json();
    updateStatus(data);
    refreshSessions();
  } catch (e) {
    statusText.textContent = 'Refresh failed';
  }
});

// ── Auto-resize textarea ───────────────────────────────────────────────

chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 150) + 'px';
});

// ── Start ──────────────────────────────────────────────────────────────

init();
