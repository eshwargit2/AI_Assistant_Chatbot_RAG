const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')

async function getErrorMessage(response, fallback) {
  try {
    const data = await response.json()
    if (typeof data?.detail === 'string' && data.detail.trim()) {
      return data.detail
    }
  } catch {
    // Ignore non-JSON bodies
  }
  return fallback
}

export async function uploadPdf(sessionId, file) {
  const formData = new FormData()
  formData.append('session_id', sessionId)
  formData.append('file', file)

  let response
  try {
    response = await fetch(`${API_BASE}/api/upload`, {
      method: 'POST',
      body: formData,
    })
  } catch {
    throw new Error(
      'Unable to reach the document API. Start the backend server on port 8000.',
    )
  }

  if (!response.ok) {
    throw new Error(await getErrorMessage(response, 'Failed to index PDF.'))
  }
  return response.json()
}

export async function askQuestion(sessionIds, question) {
  let response
  try {
    response = await fetch(`${API_BASE}/api/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: sessionIds.length === 1 ? sessionIds[0] : undefined,
        session_ids: sessionIds,
        question,
      }),
    })
  } catch {
    throw new Error(
      'Unable to reach the document API. Start the backend server on port 8000.',
    )
  }

  if (!response.ok) {
    throw new Error(
      await getErrorMessage(response, 'Unable to generate an answer.'),
    )
  }
  return response.json()
}

export async function deleteSession(sessionId) {
  try {
    await fetch(`${API_BASE}/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    })
  } catch {
    // Best-effort cleanup
  }
}

