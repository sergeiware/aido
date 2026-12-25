import { useState } from 'react'
import type { FeedbackRow } from '../api'

interface Props {
  comments: FeedbackRow[]
  onResolve: (id: number) => void
  onScrollTo: (lineNum: number) => void
  onAddGeneral: (text: string) => void
}

export default function CommentSidebar({ comments, onResolve, onScrollTo, onAddGeneral }: Props) {
  const [generalText, setGeneralText] = useState('')

  const handleSubmitGeneral = () => {
    const text = generalText.trim()
    if (!text) return
    onAddGeneral(text)
    setGeneralText('')
  }

  const lined = comments.filter(c => c.line_start !== null)
  const general = comments.filter(c => c.line_start === null)

  return (
    <div style={styles.sidebar}>
      <div style={styles.header}>Comments</div>

      {lined.length === 0 && general.length === 0 && (
        <p style={styles.empty}>No active comments</p>
      )}

      {lined.map(c => (
        <div key={c.id} style={styles.card}>
          <button
            style={styles.lineBtn}
            onClick={() => c.line_start !== null && onScrollTo(c.line_start)}
          >
            Line {c.line_start}{c.line_end && c.line_end !== c.line_start ? `–${c.line_end}` : ''}
          </button>
          <p style={styles.commentText}>{c.comment}</p>
          <button style={styles.resolveBtn} onClick={() => onResolve(c.id)}>
            Resolve
          </button>
        </div>
      ))}

      {general.map(c => (
        <div key={c.id} style={{ ...styles.card, ...styles.generalCard }}>
          <span style={styles.generalLabel}>General</span>
          <p style={styles.commentText}>{c.comment}</p>
          <button style={styles.resolveBtn} onClick={() => onResolve(c.id)}>
            Resolve
          </button>
        </div>
      ))}

      <div style={styles.generalForm}>
        <div style={styles.generalFormLabel}>Add general feedback</div>
        <textarea
          style={styles.textarea}
          value={generalText}
          onChange={e => setGeneralText(e.target.value)}
          placeholder="Feedback not tied to a specific line…"
          rows={3}
        />
        <button
          style={styles.submitBtn}
          onClick={handleSubmitGeneral}
          disabled={!generalText.trim()}
        >
          Submit
        </button>
      </div>
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  sidebar: {
    width: '260px',
    flexShrink: 0,
    borderLeft: '1px solid #e5e7eb',
    display: 'flex',
    flexDirection: 'column',
    overflowY: 'auto',
    backgroundColor: '#f9fafb',
    fontSize: '0.8rem',
  },
  header: {
    padding: '0.5rem 0.75rem',
    fontWeight: 600,
    fontSize: '0.75rem',
    textTransform: 'uppercase',
    letterSpacing: '0.05em',
    color: '#6b7280',
    borderBottom: '1px solid #e5e7eb',
  },
  empty: {
    color: '#9ca3af',
    textAlign: 'center',
    padding: '1rem',
    margin: 0,
  },
  card: {
    padding: '0.5rem 0.75rem',
    borderBottom: '1px solid #e5e7eb',
  },
  generalCard: {
    backgroundColor: '#fffbeb',
  },
  lineBtn: {
    background: 'none',
    border: 'none',
    color: '#2563eb',
    cursor: 'pointer',
    padding: 0,
    fontSize: '0.75rem',
    textDecoration: 'underline',
    marginBottom: '0.25rem',
  },
  generalLabel: {
    display: 'block',
    color: '#92400e',
    fontSize: '0.7rem',
    fontWeight: 600,
    marginBottom: '0.25rem',
  },
  commentText: {
    margin: '0 0 0.25rem',
    color: '#374151',
    lineHeight: '1.4',
    wordBreak: 'break-word',
  },
  resolveBtn: {
    fontSize: '0.7rem',
    background: 'none',
    border: '1px solid #d1d5db',
    borderRadius: '3px',
    padding: '1px 6px',
    cursor: 'pointer',
    color: '#6b7280',
  },
  generalForm: {
    padding: '0.75rem',
    marginTop: 'auto',
    borderTop: '1px solid #e5e7eb',
  },
  generalFormLabel: {
    fontWeight: 600,
    marginBottom: '0.25rem',
    color: '#374151',
    fontSize: '0.75rem',
  },
  textarea: {
    width: '100%',
    fontSize: '0.8rem',
    border: '1px solid #d1d5db',
    borderRadius: '4px',
    padding: '0.25rem',
    resize: 'vertical',
    fontFamily: 'inherit',
    boxSizing: 'border-box',
  },
  submitBtn: {
    marginTop: '0.35rem',
    padding: '0.2rem 0.5rem',
    fontSize: '0.75rem',
    backgroundColor: '#2563eb',
    color: '#fff',
    border: 'none',
    borderRadius: '3px',
    cursor: 'pointer',
  },
}
