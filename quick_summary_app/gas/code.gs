function doGet() {
  return HtmlService.createHtmlOutputFromFile('index')
    .setTitle('QuickNote AI — 초간단 AI 요약 & 할 일 추출기')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1, viewport-fit=cover')
    .setXFrameOptionsMode(HtmlService.XFrameOptionsMode.ALLOWALL);
}

function getPythonServerUrl_() {
  const props = PropertiesService.getScriptProperties();
  let url = props.getProperty('PYTHON_SERVER_URL');
  if ((!url || !url.trim()) && typeof DEFAULT_CLOUD_RUN_URL !== 'undefined' && DEFAULT_CLOUD_RUN_URL) {
    url = DEFAULT_CLOUD_RUN_URL.trim().replace(/\/+$/, '');
    props.setProperty('PYTHON_SERVER_URL', url);
  }
  return url ? url.trim().replace(/\/+$/, '') : '';
}

function getUserEmail_(overrideEmail) {
  if (overrideEmail && String(overrideEmail).trim()) {
    return String(overrideEmail).trim().toLowerCase();
  }
  try {
    const active = Session.getActiveUser().getEmail();
    if (active) return active.trim().toLowerCase();
  } catch (e) {}
  return 'guest@quicknote.local';
}

function connectPythonServer() {
  const baseUrl = getPythonServerUrl_();
  const startedAt = Date.now();
  if (!baseUrl) {
    return {
      connected: false,
      status: 'unconfigured',
      message: 'PYTHON_SERVER_URL 스크립트 속성이 설정되지 않았습니다.',
      latencyMs: 0,
      serverBaseUrl: ''
    };
  }
  try {
    const res = UrlFetchApp.fetch(baseUrl + '/health', {
      method: 'get',
      muteHttpExceptions: true,
      followRedirects: true
    });
    const code = res.getResponseCode();
    const ok = code >= 200 && code < 300;
    return {
      connected: ok,
      status: ok ? 'connected' : 'error',
      httpStatus: code,
      message: ok ? 'Python 서버 연결됨' : '응답 코드 ' + code,
      latencyMs: Date.now() - startedAt,
      serverBaseUrl: ok ? baseUrl : '',
      userEmail: getUserEmail_()
    };
  } catch (err) {
    return {
      connected: false,
      status: 'unreachable',
      message: err && err.message ? err.message : 'Python 서버 연결 실패',
      latencyMs: Date.now() - startedAt,
      serverBaseUrl: ''
    };
  }
}

function disconnectPythonServer() {
  return {
    connected: false,
    status: 'disconnected',
    message: 'Python 서버 연결이 끊어졌습니다.',
    latencyMs: 0,
    serverBaseUrl: ''
  };
}

function callApi_(path, method, payload, userEmail) {
  const baseUrl = getPythonServerUrl_();
  if (!baseUrl) {
    return { ok: false, error: 'PYTHON_SERVER_URL이 설정되지 않았습니다.' };
  }
  const options = {
    method: method || 'get',
    contentType: 'application/json',
    muteHttpExceptions: true,
    followRedirects: true,
    headers: { 'X-User-Email': getUserEmail_(userEmail) }
  };
  if (payload !== undefined && payload !== null && method !== 'get') {
    options.payload = JSON.stringify(payload);
  }
  try {
    const res = UrlFetchApp.fetch(baseUrl + path, options);
    const code = res.getResponseCode();
    let parsed = {};
    try { parsed = JSON.parse(res.getContentText() || '{}'); } catch (e) {}
    if (code >= 200 && code < 300) {
      return { ok: true, data: parsed.data !== undefined ? parsed.data : parsed };
    }
    return { ok: false, error: parsed.detail || parsed.error || ('요청 실패 (HTTP ' + code + ')') };
  } catch (err) {
    return { ok: false, error: err && err.message ? err.message : '서버 통신 오류' };
  }
}

function listNotes(userEmail) {
  return callApi_('/api/notes', 'get', null, userEmail);
}

function summarizeText(title, text, userEmail) {
  return callApi_('/api/notes/summarize', 'post', { title: title || '', text: text || '' }, userEmail);
}

function updateNoteTodos(noteId, todos, userEmail) {
  return callApi_('/api/notes/' + encodeURIComponent(noteId) + '/todos', 'patch', { todos: todos || [] }, userEmail);
}

function deleteNote(noteId, userEmail) {
  return callApi_('/api/notes/' + encodeURIComponent(noteId), 'delete', null, userEmail);
}
