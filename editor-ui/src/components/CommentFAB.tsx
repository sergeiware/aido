import { useState } from 'react'

interface Props {
  anchorTop: number
  anchorLeft: number
  onSubmit: (text: string) => void
  onDismiss: () => void
}

export default function CommentFAB({ anchorTop, anchorLeft, onSubmit, onDismiss }: Props) {
  const [open, setOpen] = useState(false)
  const [text, setText] = useState('')

  if (!open) {
    return (
      <button
        style={{ ...styles.fab, top: anchorTop, left: anchorLeft }}
        onMouseDown={e => {
          e.preventDefault()
          setOpen(true)
        }}
        title="Add comment"
      >
        💬
      </button>
    )
  }

  return (
    <div style={{ ...styles.popover, top: anchorTop, left: anchorLeft }}>
      <textarea
        autoFocus
        style={styles.textarea}
        value={text}
        onChange={e => setText(e.target.value)}
        placeholder="Add a comment…"
        rows={3}
      />
      <div style={styles.actions}>
        <button
          style={styles.submitBtn}
          onClick={() => {
            if (text.trim()) {
              onSubmit(text.trim())
              setText('')
              setOpen(false)
            }
          }}
          disabled={!text.trim()}
        >
          Save
        </button>
        <button
          style={styles.cancelBtn}
          onClick={() => {
            setText('')
            setOpen(false)
            onDismiss()
          }}
        >
          Cancel
        </button>
      </div>
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  fab: {
    position: 'absolute',
    zIndex: 20,
    background: '#2563eb',
    color: '#fff',
    border: 'none',
    borderRadius: '50%',
    width: '28px',
    height: '28px',
    cursor: 'pointer',
    fontSize: '14px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    boxShadow: '0 2px 6px rgba(0,0,0,0.2)',
    transform: 'translateX(-50%)',
  },
  popover: {
    position: 'absolute',
    zIndex: 20,
    background: '#fff',
    border: '1px solid #d1d5db',
    borderRadius: '6px',
    padding: '0.5rem',
    boxShadow: '0 4px 12px rgba(0,0,0,0.12)',
    width: '220px',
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
  actions: {
    display: 'flex',
    gap: '0.4rem',
    marginTop: '0.35rem',
    justifyContent: 'flex-end',
  },
  submitBtn: {
    padding: '0.2rem 0.5rem',
    fontSize: '0.75rem',
    backgroundColor: '#2563eb',
    color: '#fff',
    border: 'none',
    borderRadius: '3px',
    cursor: 'pointer',
  },
  cancelBtn: {
    padding: '0.2rem 0.5rem',
    fontSize: '0.75rem',
    backgroundColor: '#fff',
    color: '#374151',
    border: '1px solid #d1d5db',
    borderRadius: '3px',
    cursor: 'pointer',
  },
}
