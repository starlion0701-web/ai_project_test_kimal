function doGet() {
  return HtmlService.createHtmlOutputFromFile('index')
    .setTitle('LearnFlow AI — 학습 자료 소화 및 TIL 자동 생성')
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

function setPythonServerUrl(url) {
  const cleaned = String(url || '').trim().replace(/\/+$/, '');
  if (!cleaned) {
    throw new Error('유효한 PYTHON_SERVER_URL을 입력해 주세요.');
  }
  PropertiesService.getScriptProperties().setProperty('PYTHON_SERVER_URL', cleaned);
  return { ok: true, url: cleaned };
}

function getCurrentUserEmail_(overrideEmail) {
  if (overrideEmail && String(overrideEmail).trim()) {
    return String(overrideEmail).trim().toLowerCase();
  }
  try {
    const active = Session.getActiveUser().getEmail();
    if (active) return active.trim().toLowerCase();
  } catch (e) {}
  return '';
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
      userEmail: getCurrentUserEmail_()
    };
  }

  try {
    const endpoint = baseUrl + '/health';
    const res = UrlFetchApp.fetch(endpoint, {
      method: 'get',
      muteHttpExceptions: true,
      followRedirects: true
    });
    const code = res.getResponseCode();
    const latencyMs = Date.now() - startedAt;
    let payload = {};
    try {
      payload = JSON.parse(res.getContentText() || '{}');
    } catch (parseErr) {}

    return {
      connected: code >= 200 && code < 300,
      status: code >= 200 && code < 300 ? 'connected' : 'error',
      httpStatus: code,
      message: code >= 200 && code < 300 ? 'Python 서버 연결됨' : '응답 코드 ' + code,
      latencyMs: latencyMs,
      health: payload,
      serverBaseUrl: code >= 200 && code < 300 ? baseUrl : '',
      userEmail: getCurrentUserEmail_()
    };
  } catch (err) {
    return {
      connected: false,
      status: 'unreachable',
      message: err && err.message ? err.message : 'Python 서버 연결 실패',
      latencyMs: Date.now() - startedAt,
      userEmail: getCurrentUserEmail_()
    };
  }
}

function disconnectPythonServer() {
  return {
    connected: false,
    status: 'disconnected',
    message: 'Python 서버 연결이 끊어졌습니다.',
    latencyMs: 0
  };
}

function callPythonApi_(path, method, payload, userEmail) {
  const baseUrl = getPythonServerUrl_();
  if (!baseUrl) {
    return {
      ok: false,
      httpStatus: 0,
      error: 'PYTHON_SERVER_URL 스크립트 속성이 설정되지 않았습니다.'
    };
  }

  const email = getCurrentUserEmail_(userEmail) || 'guest@learnflow.local';
  const options = {
    method: method || 'get',
    contentType: 'application/json',
    muteHttpExceptions: true,
    followRedirects: true,
    headers: {
      'X-User-Email': email,
      'X-User-Id': email
    }
  };

  if (payload !== undefined && payload !== null && method !== 'get') {
    options.payload = JSON.stringify(payload);
  }

  try {
    const res = UrlFetchApp.fetch(baseUrl + path, options);
    const code = res.getResponseCode();
    const text = res.getContentText() || '{}';
    let parsed = {};
    try {
      parsed = JSON.parse(text);
    } catch (e) {
      parsed = { raw: text };
    }

    if (code >= 200 && code < 300) {
      return {
        ok: true,
        httpStatus: code,
        data: parsed.data !== undefined ? parsed.data : parsed,
        message: parsed.message || 'success'
      };
    }

    return {
      ok: false,
      httpStatus: code,
      error: parsed.detail || parsed.error || ('요청 실패 (HTTP ' + code + ')')
    };
  } catch (err) {
    return {
      ok: false,
      httpStatus: 0,
      error: err && err.message ? err.message : 'Python 서버 통신 오류'
    };
  }
}

function getMe(userEmail) {
  return callPythonApi_('/api/me', 'get', null, userEmail);
}

function listWorkspaces(search, tag, userEmail) {
  const params = [];
  if (search) params.push('search=' + encodeURIComponent(search));
  if (tag) params.push('tag=' + encodeURIComponent(tag));
  const qs = params.length ? '?' + params.join('&') : '';
  return callPythonApi_('/api/workspaces' + qs, 'get', null, userEmail);
}

function createWorkspace(title, tags, userEmail) {
  return callPythonApi_('/api/workspaces', 'post', {
    title: title,
    tags: tags || []
  }, userEmail);
}

function getWorkspace(workspaceId, userEmail) {
  return callPythonApi_('/api/workspaces/' + encodeURIComponent(workspaceId), 'get', null, userEmail);
}

function deleteWorkspace(workspaceId, userEmail) {
  return callPythonApi_('/api/workspaces/' + encodeURIComponent(workspaceId), 'delete', null, userEmail);
}

function uploadPdfSource(workspaceId, filename, mimeType, base64Content, userEmail, pdfPassword) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/sources/pdf-base64',
    'post',
    {
      filename: filename,
      mime_type: mimeType || 'application/pdf',
      content_base64: base64Content,
      password: pdfPassword || ''
    },
    userEmail
  );
}

function addCodeSource(workspaceId, title, language, code, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/sources/code',
    'post',
    {
      title: title,
      language: language || 'python',
      code: code
    },
    userEmail
  );
}

function addUrlSource(workspaceId, url, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/sources/url',
    'post',
    { url: url },
    userEmail
  );
}

function deleteSource(workspaceId, sourceId, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/sources/' + encodeURIComponent(sourceId),
    'delete',
    null,
    userEmail
  );
}

function generateQuiz(workspaceId, numQuestions, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/quizzes/generate',
    'post',
    { num_questions: numQuestions || 5 },
    userEmail
  );
}

function submitQuiz(workspaceId, quizId, answers, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/quizzes/' + encodeURIComponent(quizId) + '/submit',
    'post',
    { answers: answers || {} },
    userEmail
  );
}

function sendChatQuestion(workspaceId, question, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/chat',
    'post',
    { question: question },
    userEmail
  );
}

function generateOutput(workspaceId, templateType, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/outputs/generate',
    'post',
    { template_type: templateType || 'til' },
    userEmail
  );
}

function saveEditedOutput(workspaceId, outputId, markdownContent, userEmail) {
  return callPythonApi_(
    '/api/workspaces/' + encodeURIComponent(workspaceId) + '/outputs/' + encodeURIComponent(outputId),
    'put',
    { markdown_content: markdownContent },
    userEmail
  );
}

function getAdminStats(userEmail) {
  return callPythonApi_('/api/admin/stats', 'get', null, userEmail);
}

function updateAdminUserLimit(targetEmail, dailyLimit, userEmail) {
  return callPythonApi_(
    '/api/admin/users/limit',
    'patch',
    { user_email: targetEmail, daily_ai_limit: Number(dailyLimit) },
    userEmail
  );
}
