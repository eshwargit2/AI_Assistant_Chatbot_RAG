import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { askQuestion, deleteSession, uploadPdf } from '../api'
import { WorkspaceContext } from './useWorkspace'

const DOCS_KEY = 'pagewise.v2.documents'
const CONVS_KEY = 'pagewise.v2.conversations'
const ACTIVE_CONV_KEY = 'pagewise.v2.activeConversationId'
const THEME_KEY = 'pagewise.theme'
const MAX_FILE_BYTES = 20 * 1024 * 1024

function makeId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`
}

function readJson(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key)
    return raw ? JSON.parse(raw) : fallback
  } catch {
    return fallback
  }
}

function writeJson(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Ignore storage quota errors
  }
}

function newConversation(title = 'New conversation') {
  const now = Date.now()
  return { id: makeId(), title, createdAt: now, updatedAt: now, messages: [] }
}

function getInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_KEY)
    if (saved === 'dark' || saved === 'light') return saved
    if (window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
      return 'dark'
    }
  } catch {
    // Ignore
  }
  return 'light'
}

export function WorkspaceProvider({ children }) {
  const [theme, setTheme] = useState(getInitialTheme)
  const [documents, setDocuments] = useState(() => {
    const saved = readJson(DOCS_KEY, [])
    return Array.isArray(saved)
      ? saved.map((d) =>
          d.status === 'indexing' ? { ...d, status: 'pending' } : d,
        )
      : []
  })
  const [conversations, setConversations] = useState(() => {
    const saved = readJson(CONVS_KEY, [])
    return Array.isArray(saved) ? saved : []
  })
  const [activeConversationId, setActiveConversationId] = useState(() => {
    const savedId = readJson(ACTIVE_CONV_KEY, null)
    return typeof savedId === 'string' && savedId ? savedId : makeId()
  })
  const [previewUrls, setPreviewUrls] = useState({})
  const [selectedPdfId, setSelectedPdfId] = useState(null)
  const [pendingUpload, setPendingUpload] = useState(null)
  const [uploadProcess, setUploadProcess] = useState(null)
  const [pendingScopeChange, setPendingScopeChange] = useState(null)
  const [pendingDelete, setPendingDelete] = useState(null)
  const [isAsking, setIsAsking] = useState(false)
  const [notice, setNotice] = useState(null)

  const previewUrlsRef = useRef(previewUrls)
  const filesRef = useRef({})

  useEffect(() => {
    previewUrlsRef.current = previewUrls
  }, [previewUrls])

  useEffect(() => {
    return () => {
      Object.values(previewUrlsRef.current).forEach((u) => URL.revokeObjectURL(u))
    }
  }, [])

  useEffect(() => {
    const isDark = theme === 'dark'
    document.documentElement.classList.toggle('dark', isDark)
    document.documentElement.style.colorScheme = theme
    try {
      window.localStorage.setItem(THEME_KEY, theme)
    } catch {
      // Ignore
    }
  }, [theme])

  useEffect(() => writeJson(DOCS_KEY, documents), [documents])
  useEffect(() => writeJson(CONVS_KEY, conversations), [conversations])

  const activeConversation = useMemo(() => {
    const existing = conversations.find((c) => c.id === activeConversationId)
    if (existing) return existing
    return {
      id: activeConversationId || 'draft',
      title: 'New conversation',
      createdAt: null,
      updatedAt: null,
      messages: [],
      isDraft: true,
    }
  }, [conversations, activeConversationId])

  useEffect(() => {
    if (activeConversation && !activeConversation.isDraft) {
      writeJson(ACTIVE_CONV_KEY, activeConversation.id)
    }
  }, [activeConversation])

  useEffect(() => {
    function onStorage(event) {
      if (event.key === DOCS_KEY) setDocuments(readJson(DOCS_KEY, []))
      if (event.key === CONVS_KEY) {
        const next = readJson(CONVS_KEY, [])
        if (Array.isArray(next)) setConversations(next)
      }
      if (event.key === ACTIVE_CONV_KEY) {
        setActiveConversationId(readJson(ACTIVE_CONV_KEY, null))
      }
      if (event.key === THEME_KEY && (event.newValue === 'dark' || event.newValue === 'light')) {
        setTheme(event.newValue)
      }
    }
    window.addEventListener('storage', onStorage)
    return () => window.removeEventListener('storage', onStorage)
  }, [])

  const accessibleDocuments = useMemo(
    () =>
      documents.filter(
        (doc) =>
          doc.accessScope === 'all' ||
          doc.conversationId === activeConversation?.id,
      ),
    [documents, activeConversation],
  )

  const hiddenPrivateCount = useMemo(
    () =>
      documents.filter(
        (doc) =>
          doc.accessScope === 'conversation' &&
          doc.conversationId !== activeConversation?.id,
      ).length,
    [documents, activeConversation],
  )

  const selectedPdf = useMemo(() => {
    const doc =
      accessibleDocuments.find((d) => d.id === selectedPdfId) ??
      accessibleDocuments[0] ??
      null
    return doc ? { ...doc, previewUrl: previewUrls[doc.id] ?? null } : null
  }, [accessibleDocuments, selectedPdfId, previewUrls])

  const stageUpload = useCallback(
    (fileList) => {
      const existing = new Set(
        documents.map((d) => `${d.name.toLowerCase()}::${d.size}`),
      )
      const staged = []
      let invalid = 0
      let oversized = 0
      let duplicate = 0

      for (const file of Array.from(fileList ?? [])) {
        const isPdf =
          file.type === 'application/pdf' ||
          file.name.toLowerCase().endsWith('.pdf')
        if (!isPdf) {
          invalid += 1
        } else if (file.size > MAX_FILE_BYTES) {
          oversized += 1
        } else if (existing.has(`${file.name.toLowerCase()}::${file.size}`)) {
          duplicate += 1
        } else {
          existing.add(`${file.name.toLowerCase()}::${file.size}`)
          staged.push({ id: makeId(), name: file.name, size: file.size, file })
        }
      }

      const warnings = []
      if (duplicate) warnings.push(`Skipped ${duplicate} duplicate PDF(s).`)
      if (invalid) warnings.push(`Skipped ${invalid} non-PDF file(s).`)
      if (oversized) warnings.push(`Skipped ${oversized} file(s) over 20 MB.`)
      if (warnings.length) {
        setNotice({ message: warnings.join(' '), tone: 'warning' })
      }
      if (staged.length) setPendingUpload(staged)
    },
    [documents],
  )

  const confirmPendingUpload = useCallback(
    async (accessScope, targetConversationId) => {
      if (!pendingUpload?.length) return
      const items = pendingUpload
      let scopedConvId = null

      if (accessScope === 'conversation') {
        if (!targetConversationId || targetConversationId === '__new__') {
          const baseTitle =
            items[0].name.replace(/\.pdf$/i, '').trim() || 'New conversation'
          const title =
            baseTitle.length > 42
              ? `${baseTitle.slice(0, 40).trimEnd()}…`
              : baseTitle
          const created = newConversation(title)
          setConversations((prev) => [created, ...prev])
          setActiveConversationId(created.id)
          scopedConvId = created.id
        } else {
          scopedConvId = targetConversationId
          setActiveConversationId(targetConversationId)
        }
      }

      const now = Date.now()
      const nextUrls = {}
      const newDocs = items.map((item) => {
        nextUrls[item.id] = URL.createObjectURL(item.file)
        filesRef.current[item.id] = item.file
        return {
          id: item.id,
          name: item.name,
          size: item.size,
          addedAt: now,
          accessScope,
          conversationId: scopedConvId,
          status: 'indexing',
          pages: null,
          thumbnail: null,
          error: null,
        }
      })

      const totalSize = items.reduce((sum, item) => sum + item.file.size, 0)
      const displayFile =
        items.length === 1
          ? items[0].name
          : `${items[0].name} (+${items.length - 1} more)`
      const runId = makeId()

      setPreviewUrls((prev) => ({ ...prev, ...nextUrls }))
      setDocuments((prev) => [...prev, ...newDocs])
      setSelectedPdfId(newDocs[0].id)
      setPendingUpload(null)
      setUploadProcess({
        id: runId,
        phase: 'processing',
        filename: displayFile,
        size: totalSize,
        count: items.length,
        pages: null,
        title:
          items.length === 1
            ? `Processing ${items[0].name}`
            : `Processing ${items.length} PDFs`,
        detail: 'Extracting & embedding text...',
      })
      setNotice({
        message: `Indexing ${newDocs.length} PDF${newDocs.length === 1 ? '' : 's'}...`,
        tone: 'info',
      })

      const results = await Promise.allSettled(
        items.map((item) => uploadPdf(item.id, item.file)),
      )

      const outcomes = new Map()
      let ok = 0
      let firstErr = null
      results.forEach((res, i) => {
        const id = items[i].id
        if (res.status === 'fulfilled') {
          ok += 1
          outcomes.set(id, {
            status: 'ready',
            pages: res.value.pages,
            thumbnail: res.value.thumbnail ?? null,
            error: null,
          })
        } else {
          const msg =
            res.reason instanceof Error ? res.reason.message : 'Indexing failed.'
          if (!firstErr) firstErr = msg
          outcomes.set(id, { status: 'error', error: msg })
        }
      })

      setDocuments((prev) =>
        prev.map((doc) =>
          outcomes.has(doc.id) ? { ...doc, ...outcomes.get(doc.id) } : doc,
        ),
      )

      const totalPages = [...outcomes.values()].reduce(
        (sum, item) => sum + (item.pages ?? 0),
        0,
      )

      if (ok === items.length) {
        setUploadProcess({
          id: runId,
          phase: 'done',
          filename: displayFile,
          size: totalSize,
          count: items.length,
          pages: totalPages || null,
          title: ok === 1 ? `${items[0].name} ready` : `${ok} PDFs ready`,
          detail: 'Indexed and ready for chat.',
        })
        setNotice({
          message: `Indexed ${ok} PDF${ok === 1 ? '' : 's'}. Ready for questions.`,
          tone: 'success',
        })
      } else {
        setUploadProcess({
          id: runId,
          phase: 'error',
          filename: displayFile,
          size: totalSize,
          count: items.length,
          pages: totalPages || null,
          title: 'PDF processing failed',
          detail: firstErr ?? 'Failed to index uploaded PDFs.',
        })
        setNotice({
          message: firstErr ?? 'Failed to index uploaded PDFs.',
          tone: 'warning',
        })
      }
    },
    [pendingUpload],
  )

  const retryIndexDocument = useCallback(async (docId) => {
    const file = filesRef.current[docId]
    if (!file) {
      setNotice({
        message: 'Re-upload this PDF in the current session to index it.',
        tone: 'warning',
      })
      return
    }
    const retryId = makeId()
    setDocuments((prev) =>
      prev.map((d) =>
        d.id === docId ? { ...d, status: 'indexing', error: null } : d,
      ),
    )
    setUploadProcess({
      id: retryId,
      phase: 'processing',
      filename: file.name,
      size: file.size,
      count: 1,
      pages: null,
      title: `Processing ${file.name}`,
      detail: 'Extracting & embedding text...',
    })
    try {
      const data = await uploadPdf(docId, file)
      setDocuments((prev) =>
        prev.map((d) =>
          d.id === docId
            ? {
                ...d,
                status: 'ready',
                pages: data.pages,
                thumbnail: data.thumbnail ?? d.thumbnail ?? null,
                error: null,
              }
            : d,
        ),
      )
      setUploadProcess({
        id: retryId,
        phase: 'done',
        filename: file.name,
        size: file.size,
        count: 1,
        pages: data.pages,
        title: `${file.name} ready`,
        detail: `Indexed ${data.pages} pages.`,
      })
      setNotice({
        message: `Indexed "${file.name}" (${data.pages} pages).`,
        tone: 'success',
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Indexing failed.'
      setDocuments((prev) =>
        prev.map((d) =>
          d.id === docId ? { ...d, status: 'error', error: msg } : d,
        ),
      )
      setUploadProcess({
        id: retryId,
        phase: 'error',
        filename: file.name,
        size: file.size,
        count: 1,
        pages: null,
        title: 'PDF processing failed',
        detail: msg,
      })
      setNotice({ message: msg, tone: 'warning' })
    }
  }, [])

  const toggleDocumentScope = useCallback(
    (docId) => {
      const target = documents.find((d) => d.id === docId)
      if (!target) return
      const nextScope =
        target.accessScope === 'conversation' ? 'all' : 'conversation'
      setPendingScopeChange({ doc: target, nextScope })
    },
    [documents],
  )

  const confirmScopeChange = useCallback(
    (targetConversationId) => {
      if (!pendingScopeChange) return
      const { doc, nextScope } = pendingScopeChange
      setDocuments((prev) =>
        prev.map((item) => {
          if (item.id !== doc.id) return item
          return {
            ...item,
            accessScope: nextScope,
            conversationId:
              nextScope === 'conversation'
                ? targetConversationId || activeConversation?.id || null
                : null,
          }
        }),
      )
      setPendingScopeChange(null)
    },
    [pendingScopeChange, activeConversation],
  )

  const cancelScopeChange = useCallback(() => {
    setPendingScopeChange(null)
  }, [])

  const removeDocument = useCallback(
    (docId) => {
      const target = documents.find((d) => d.id === docId)
      if (!target) return
      setPendingDelete({ type: 'single', doc: target })
    },
    [documents],
  )

  const clearDocuments = useCallback(() => {
    if (!documents.length) return
    setPendingDelete({ type: 'all', count: documents.length })
  }, [documents.length])

  const confirmDeleteDocument = useCallback(() => {
    if (!pendingDelete) return

    if (pendingDelete.type === 'all') {
      documents.forEach((d) => {
        delete filesRef.current[d.id]
        deleteSession(d.id)
      })
      Object.values(previewUrlsRef.current).forEach((u) =>
        URL.revokeObjectURL(u),
      )
      setPreviewUrls({})
      setDocuments([])
      setSelectedPdfId(null)
      setPendingDelete(null)
      return
    }

    const docId = pendingDelete.doc.id
    delete filesRef.current[docId]
    deleteSession(docId)
    setPreviewUrls((prev) => {
      if (prev[docId]) URL.revokeObjectURL(prev[docId])
      const copy = { ...prev }
      delete copy[docId]
      return copy
    })
    setDocuments((prev) => prev.filter((d) => d.id !== docId))
    setPendingDelete(null)
  }, [pendingDelete, documents])

  const cancelDeleteDocument = useCallback(() => {
    setPendingDelete(null)
  }, [])

  const createConversation = useCallback(() => {
    const draftId = makeId()
    setActiveConversationId(draftId)
    setNotice(null)
    return draftId
  }, [])

  const startFreshConversation = useCallback(() => {
    if (activeConversation?.isDraft) {
      setNotice(null)
      return activeConversation.id
    }
    return createConversation()
  }, [activeConversation, createConversation])

  const deleteConversation = useCallback(
    (convId) => {
      documents.forEach((d) => {
        if (d.accessScope === 'conversation' && d.conversationId === convId) {
          delete filesRef.current[d.id]
          deleteSession(d.id)
        }
      })
      setDocuments((prev) =>
        prev.filter(
          (d) => !(d.accessScope === 'conversation' && d.conversationId === convId),
        ),
      )
      setConversations((prev) => {
        const rest = prev.filter((c) => c.id !== convId)
        if (activeConversation?.id === convId) {
          setActiveConversationId(rest[0]?.id ?? makeId())
        }
        return rest
      })
    },
    [activeConversation, documents],
  )

  const fetchAndAppendAnswer = useCallback(
    async (convId, questionText) => {
      setIsAsking(true)
      try {
        const sessionIds = accessibleDocuments.map((d) => d.id)
        let data
        try {
          data = await askQuestion(sessionIds, questionText)
        } catch (firstErr) {
          const reuploadable = accessibleDocuments.filter(
            (d) => filesRef.current[d.id],
          )
          if (
            reuploadable.length &&
            firstErr instanceof Error &&
            firstErr.message.includes('Upload and process a PDF')
          ) {
            await Promise.all(
              reuploadable.map((d) => uploadPdf(d.id, filesRef.current[d.id])),
            )
            data = await askQuestion(sessionIds, questionText)
          } else {
            throw firstErr
          }
        }

        const aiMsg = {
          id: makeId(),
          role: 'assistant',
          content: data.answer,
          citations: data.source_citations ?? [],
          createdAt: Date.now(),
        }
        setConversations((prev) =>
          prev.map((c) =>
            c.id === convId
              ? { ...c, updatedAt: Date.now(), messages: [...c.messages, aiMsg] }
              : c,
          ),
        )
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Unable to answer right now.'
        setNotice({ message: msg, tone: 'warning' })
        setConversations((prev) =>
          prev.map((c) =>
            c.id === convId
              ? {
                  ...c,
                  updatedAt: Date.now(),
                  messages: [
                    ...c.messages,
                    {
                      id: makeId(),
                      role: 'assistant',
                      content: msg,
                      isError: true,
                      createdAt: Date.now(),
                    },
                  ],
                }
              : c,
          ),
        )
      } finally {
        setIsAsking(false)
      }
    },
    [accessibleDocuments],
  )

  const sendQuestion = useCallback(
    async (text) => {
      if (isAsking) return
      setNotice(null)
      if (!accessibleDocuments.length) {
        setNotice({
          message:
            'Upload a PDF for this conversation (or share one across all chats) before asking a question.',
          tone: 'warning',
        })
        return
      }

      const convId = activeConversation?.id
      if (!convId) return
      const now = Date.now()
      const userMsg = {
        id: makeId(),
        role: 'user',
        content: text,
        createdAt: now,
      }

      setConversations((prev) => {
        const exists = prev.some((c) => c.id === convId)
        const autoTitle =
          text.length > 42 ? `${text.slice(0, 40).trimEnd()}…` : text

        if (!exists) {
          return [
            {
              id: convId,
              title: autoTitle,
              createdAt: now,
              updatedAt: now,
              messages: [userMsg],
            },
            ...prev,
          ]
        }

        return prev.map((c) => {
          if (c.id !== convId) return c
          return {
            ...c,
            title:
              c.messages.length === 0 && c.title === 'New conversation'
                ? autoTitle
                : c.title,
            updatedAt: now,
            messages: [...c.messages, userMsg],
          }
        })
      })

      await fetchAndAppendAnswer(convId, text)
    },
    [accessibleDocuments, activeConversation, isAsking, fetchAndAppendAnswer],
  )

  const editMessage = useCallback(
    async (messageId, newText) => {
      const trimmed = newText.trim()
      if (!trimmed || isAsking) return
      setNotice(null)

      if (!accessibleDocuments.length) {
        setNotice({
          message:
            'Upload a PDF for this conversation before asking a question.',
          tone: 'warning',
        })
        return
      }

      const convId = activeConversation?.id
      if (!convId || activeConversation?.isDraft) return

      const msgIndex = activeConversation.messages.findIndex(
        (m) => m.id === messageId,
      )
      if (msgIndex === -1) return

      const now = Date.now()
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c
          const updated = c.messages.slice(0, msgIndex + 1).map((m, idx) =>
            idx === msgIndex ? { ...m, content: trimmed, editedAt: now } : m,
          )
          const nextTitle =
            msgIndex === 0
              ? trimmed.length > 42
                ? `${trimmed.slice(0, 40).trimEnd()}…`
                : trimmed
              : c.title
          return {
            ...c,
            title: nextTitle,
            updatedAt: now,
            messages: updated,
          }
        }),
      )

      await fetchAndAppendAnswer(convId, trimmed)
    },
    [accessibleDocuments, activeConversation, isAsking, fetchAndAppendAnswer],
  )

  const resendMessage = useCallback(
    async (messageId) => {
      if (isAsking) return
      setNotice(null)

      if (!accessibleDocuments.length) {
        setNotice({
          message:
            'Upload a PDF for this conversation before asking a question.',
          tone: 'warning',
        })
        return
      }

      const convId = activeConversation?.id
      if (!convId || activeConversation?.isDraft) return

      const msgs = activeConversation.messages
      const idx = msgs.findIndex((m) => m.id === messageId)
      if (idx === -1) return

      let userIdx = idx
      if (msgs[idx].role !== 'user') {
        userIdx = -1
        for (let i = idx - 1; i >= 0; i -= 1) {
          if (msgs[i].role === 'user') {
            userIdx = i
            break
          }
        }
      }
      if (userIdx === -1) return

      const promptText = msgs[userIdx].content
      const now = Date.now()

      setConversations((prev) =>
        prev.map((c) =>
          c.id === convId
            ? {
                ...c,
                updatedAt: now,
                messages: c.messages.slice(0, userIdx + 1),
              }
            : c,
        ),
      )

      await fetchAndAppendAnswer(convId, promptText)
    },
    [accessibleDocuments, activeConversation, isAsking, fetchAndAppendAnswer],
  )

  const deleteMessage = useCallback(
    (messageId) => {
      const convId = activeConversation?.id
      if (!convId || activeConversation?.isDraft) return
      setConversations((prev) =>
        prev.map((c) =>
          c.id === convId
            ? {
                ...c,
                updatedAt: Date.now(),
                messages: c.messages.filter((m) => m.id !== messageId),
              }
            : c,
        ),
      )
    },
    [activeConversation],
  )

  const value = {
    theme,
    toggleTheme: () => setTheme((t) => (t === 'dark' ? 'light' : 'dark')),
    documents,
    conversations,
    activeConversation,
    activeConversationId: activeConversation?.id ?? null,
    setActiveConversationId,
    accessibleDocuments,
    hiddenPrivateCount,
    selectedPdf,
    setSelectedPdfId,
    previewUrls,
    pendingUpload,
    uploadProcess,
    dismissUploadProcess: () => setUploadProcess(null),
    pendingScopeChange,
    pendingDelete,
    isAsking,
    notice,
    dismissNotice: () => setNotice(null),
    stageUpload,
    confirmPendingUpload,
    cancelPendingUpload: () => setPendingUpload(null),
    confirmScopeChange,
    cancelScopeChange,
    confirmDeleteDocument,
    cancelDeleteDocument,
    retryIndexDocument,
    toggleDocumentScope,
    removeDocument,
    clearDocuments,
    createConversation,
    startFreshConversation,
    deleteConversation,
    sendQuestion,
    editMessage,
    resendMessage,
    deleteMessage,
  }

  return (
    <WorkspaceContext.Provider value={value}>
      {children}
    </WorkspaceContext.Provider>
  )
}
