import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import { EditorView as CMEditorView } from '@codemirror/view'
import { type DocContent, fetchDoc, saveDoc } from '../api'
import Editor from '../components/Editor'
import CommentFAB from '../components/CommentFAB'
import CommentSidebar from '../components/CommentSidebar'
import { useFileSync } from '../hooks/useFileSync'
import { useSuggestions } from '../hooks/useSuggestions'
import { useComments } from '../hooks/useComments'
import { makeSuggestionExtension } from '../extensions/suggestionDecorations'
import { makeCommentGutterExtension, setCommentLines } from '../extensions/commentGutter'

type Mode = 'edit' | 'review'

interface SelectionAnchor {
  top: number
  left: number
  lineStart: number
  lineEnd: number
}

export default function EditorView() {
  const { id } = useParams<{ id: string }>()
  const docId = id ? decodeURIComponent(id) : ''

  const [doc, setDoc] = useState<DocContent | null>(null)
  const [content, setContent] = useState('')
  const [mode, setMode] = useState<Mode>('edit')
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [syncConflict, setSyncConflict] = useState(false)
  const [selectionAnchor, setSelectionAnchor] = useState<SelectionAnchor | null>(null)
  const etag = useRef<string>('')
  const isDirty = useRef(false)
  const cmViewRef = useRef<CMEditorView | null>(null)

  useEffect(() => {
    if (!docId) return
    fetchDoc(docId)
      .then(d => {
        setDoc(d)
        setContent(d.raw_string)
        etag.current = d.etag
        isDirty.current = false
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false))
  }, [docId])

  useFileSync(docId, (newEtag: string) => {
    if (newEtag === etag.current) return
    if (!isDirty.current) {
      fetchDoc(docId).then(d => {
        setDoc(d)
        setContent(d.raw_string)
        etag.current = d.etag
        isDirty.current = false
      })
    } else {
      setSyncConflict(true)
    }
  })

  const doSave = useCallback(
    async (contentToSave: string) => {
      if (!docId || !doc) return
      setSaving(true)
      setSaveError(null)
      try {
        const result = await saveDoc(docId, contentToSave, etag.current)
        etag.current = result.etag
        isDirty.current = false
      } catch (e: unknown) {
        if (e instanceof Error && e.message === 'CONFLICT') {
          setSaveError('File modified externally. Reload to get latest version before saving.')
        } else {
          setSaveError(e instanceof Error ? e.message : 'Save failed')
        }
      } finally {
        setSaving(false)
      }
    },
    [docId, doc],
  )

  const handleSave = useCallback(() => doSave(content), [doSave, content])

  // ---------------------------------------------------------------------------
  // Suggestions (Review mode)
  // ---------------------------------------------------------------------------

  const handleContentChange = useCallback((newContent: string) => {
    setContent(newContent)
    isDirty.current = true
  }, [])

  const { suggestions, acceptSuggestion, rejectSuggestion } = useSuggestions(
    mode === 'review' ? docId : '',
    content,
    handleContentChange,
  )

  const handleAccept = useCallback(
    async (suggestionId: number) => {
      const newContent = await acceptSuggestion(suggestionId)
      await doSave(newContent)
    },
    [acceptSuggestion, doSave],
  )

  const suggestionExtension = useMemo(
    () => [makeSuggestionExtension(suggestions, content.length, handleAccept, rejectSuggestion)],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [suggestions, content.length],
  )

  // ---------------------------------------------------------------------------
  // Comments (Phase 3F)
  // ---------------------------------------------------------------------------

  const { comments, addComment, resolveComment } = useComments(docId)

  const commentGutterExtension = useMemo(() => makeCommentGutterExtension(), [])

  // Dispatch gutter line markers whenever comments change
  useEffect(() => {
    const view = cmViewRef.current
    if (!view) return
    const lines = comments
      .map(c => c.line_start)
      .filter((n): n is number => n !== null)
    view.dispatch({ effects: setCommentLines.of(lines) })
  }, [comments])

  // Selection listener — show FAB when text is selected
  const handleEditorReady = useCallback((view: CMEditorView) => {
    cmViewRef.current = view
    view.dom.addEventListener('mouseup', () => {
      const sel = view.state.selection.main
      if (sel.empty) {
        setSelectionAnchor(null)
        return
      }
      const fromCoords = view.coordsAtPos(sel.from)
      const toCoords = view.coordsAtPos(sel.to)
      if (!fromCoords || !toCoords) return
      const editorRect = view.dom.getBoundingClientRect()
      const fromLine = view.state.doc.lineAt(sel.from).number
      const toLine = view.state.doc.lineAt(sel.to).number
      setSelectionAnchor({
        top: fromCoords.top - editorRect.top - 32,
        left: (fromCoords.left + toCoords.right) / 2 - editorRect.left,
        lineStart: fromLine,
        lineEnd: toLine,
      })
    })
  }, [])

  const handleAddInlineComment = useCallback(
    async (text: string) => {
      if (!selectionAnchor) return
      const { lineStart, lineEnd } = selectionAnchor
      setSelectionAnchor(null)

      // Splice blockquote above the target line, save to disk, reload content
      const lines = content.split('\n')
      const insertIdx = lineStart - 1
      const blockquote = `> [!COMMENT]\n> ${text}`
      lines.splice(insertIdx, 0, blockquote)
      const newContent = lines.join('\n')
      setContent(newContent)
      isDirty.current = true

      await addComment(text, lineStart, lineEnd)
      await doSave(newContent)
      // Reload so content reflects saved version
      const d = await fetchDoc(docId)
      setDoc(d)
      setContent(d.raw_string)
      etag.current = d.etag
      isDirty.current = false
    },
    [selectionAnchor, content, addComment, doSave, docId],
  )

  const handleAddGeneralComment = useCallback(
    async (text: string) => {
      await addComment(text)
    },
    [addComment],
  )

  const handleScrollToLine = useCallback((lineNum: number) => {
    const view = cmViewRef.current
    if (!view) return
    const safeNum = Math.min(lineNum, view.state.doc.lines)
    const line = view.state.doc.line(safeNum)
    view.dispatch({ effects: CMEditorView.scrollIntoView(line.from, { y: 'center' }) })
  }, [])

  if (loading) return <p style={styles.msg}>Loading…</p>
  if (error) return <p style={{ ...styles.msg, color: 'red' }}>Error: {error}</p>
  if (!doc) return null

  const extraExtensions = [
    commentGutterExtension,
    ...(mode === 'review' ? suggestionExtension : []),
  ]

  return (
    <div style={styles.container}>
      <div style={styles.toolbar}>
        <a href="/" style={styles.back}>← Docs</a>
        <span style={styles.docPath}>{docId}</span>
        <div style={styles.modeToggle}>
          <button
            style={{ ...styles.modeBtn, ...(mode === 'edit' ? styles.modeBtnActive : {}) }}
            onClick={() => setMode('edit')}
          >
            Edit
          </button>
          <button
            style={{ ...styles.modeBtn, ...(mode === 'review' ? styles.modeBtnActive : {}) }}
            onClick={() => setMode('review')}
          >
            Review{' '}
            {suggestions.length > 0 && (
              <span style={styles.badge}>{suggestions.length}</span>
            )}
          </button>
        </div>
        <button
          style={styles.saveBtn}
          onClick={handleSave}
          disabled={saving || mode === 'review'}
        >
          {saving ? 'Saving…' : 'Save'}
        </button>
      </div>

      {saveError && <div style={styles.errorBanner}>{saveError}</div>}
      {syncConflict && (
        <div style={styles.warnBanner}>
          File changed on disk. Save your changes first, then{' '}
          <button
            style={styles.reloadBtn}
            onClick={() => {
              setSyncConflict(false)
              fetchDoc(docId).then(d => {
                setDoc(d)
                setContent(d.raw_string)
                etag.current = d.etag
                isDirty.current = false
              })
            }}
          >
            reload
          </button>
        </div>
      )}

      <div style={styles.editorRow}>
        <div style={styles.editorWrapper}>
          {selectionAnchor && (
            <CommentFAB
              anchorTop={selectionAnchor.top}
              anchorLeft={selectionAnchor.left}
              onSubmit={handleAddInlineComment}
              onDismiss={() => setSelectionAnchor(null)}
            />
          )}
          <Editor
            value={content}
            onChange={(val: string) => {
              isDirty.current = true
              setContent(val)
            }}
            metadataRanges={doc.metadata_ranges}
            readOnly={mode === 'review'}
            extraExtensions={extraExtensions}
            onEditorReady={handleEditorReady}
          />
        </div>
        <CommentSidebar
          comments={comments}
          onResolve={resolveComment}
          onScrollTo={handleScrollToLine}
          onAddGeneral={handleAddGeneralComment}
        />
      </div>
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: 'flex',
    flexDirection: 'column',
    height: '100vh',
    fontFamily: 'monospace',
  },
  toolbar: {
    display: 'flex',
    alignItems: 'center',
    gap: '1rem',
    padding: '0.5rem 1rem',
    borderBottom: '1px solid #e5e7eb',
    backgroundColor: '#f9fafb',
    flexShrink: 0,
  },
  back: { fontSize: '0.85rem', color: '#2563eb', textDecoration: 'none' },
  docPath: {
    flex: 1,
    fontSize: '0.8rem',
    color: '#6b7280',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  modeToggle: {
    display: 'flex',
    border: '1px solid #d1d5db',
    borderRadius: '4px',
    overflow: 'hidden',
  },
  modeBtn: {
    padding: '0.25rem 0.75rem',
    fontSize: '0.8rem',
    border: 'none',
    cursor: 'pointer',
    backgroundColor: '#fff',
    color: '#374151',
    display: 'flex',
    alignItems: 'center',
    gap: '0.25rem',
  },
  modeBtnActive: { backgroundColor: '#2563eb', color: '#fff' },
  badge: {
    background: '#dc2626',
    color: '#fff',
    borderRadius: '10px',
    padding: '0 5px',
    fontSize: '0.7rem',
    lineHeight: '1.4',
  },
  saveBtn: {
    padding: '0.25rem 0.75rem',
    fontSize: '0.8rem',
    backgroundColor: '#059669',
    color: '#fff',
    border: 'none',
    borderRadius: '4px',
    cursor: 'pointer',
  },
  errorBanner: {
    backgroundColor: '#fef2f2',
    color: '#dc2626',
    padding: '0.5rem 1rem',
    fontSize: '0.85rem',
    borderBottom: '1px solid #fecaca',
    flexShrink: 0,
  },
  warnBanner: {
    backgroundColor: '#fffbeb',
    color: '#92400e',
    padding: '0.5rem 1rem',
    fontSize: '0.85rem',
    borderBottom: '1px solid #fde68a',
    flexShrink: 0,
  },
  reloadBtn: {
    background: 'none',
    border: 'none',
    color: '#2563eb',
    cursor: 'pointer',
    textDecoration: 'underline',
    padding: 0,
    fontSize: 'inherit',
  },
  editorRow: {
    flex: 1,
    display: 'flex',
    overflow: 'hidden',
  },
  editorWrapper: {
    flex: 1,
    overflow: 'auto',
    position: 'relative',
  },
  msg: { padding: '2rem', textAlign: 'center', color: '#6b7280' },
}
