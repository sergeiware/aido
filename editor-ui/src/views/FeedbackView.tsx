import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { type FeedbackRow, fetchFeedback, updateFeedbackStatus } from '../api'

export default function FeedbackView() {
  const [rows, setRows] = useState<FeedbackRow[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const navigate = useNavigate()

  const load = () => {
    setLoading(true)
    fetchFeedback()
      .then(setRows)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => { load() }, [])

  const handleStatus = async (id: number, status: string) => {
    await updateFeedbackStatus(id, status)
    load()
  }

  const lineRange = (row: FeedbackRow) => {
    if (row.line_start === null) return 'general'
    if (row.line_end === null || row.line_end === row.line_start) return `line ${row.line_start}`
    return `lines ${row.line_start}–${row.line_end}`
  }

  if (loading) return <p style={styles.msg}>Loading feedback…</p>
  if (error) return <p style={{ ...styles.msg, color: 'red' }}>Error: {error}</p>

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <h1 style={styles.title}>Feedback Queue</h1>
        <a href="/" style={styles.link}>← Document List</a>
      </div>

      {rows.length === 0 ? (
        <p style={styles.msg}>No pending feedback.</p>
      ) : (
        <table style={styles.table}>
          <thead>
            <tr>
              <th style={styles.th}>Doc</th>
              <th style={styles.th}>Comment</th>
              <th style={styles.th}>Location</th>
              <th style={styles.th}>Created</th>
              <th style={styles.th}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.id} style={styles.tr}>
                <td style={styles.td}>
                  <span style={styles.path}>{row.doc_path}</span>
                </td>
                <td style={styles.td}>{row.comment ?? '—'}</td>
                <td style={styles.td}>{lineRange(row)}</td>
                <td style={styles.td}>{new Date(row.created_at).toLocaleDateString()}</td>
                <td style={styles.td}>
                  <div style={styles.actions}>
                    <button
                      style={styles.btnSecondary}
                      onClick={() => navigate(`/docs/${encodeURIComponent(row.doc_path)}`)}
                    >
                      Open
                    </button>
                    <button style={styles.btnPrimary} onClick={() => handleStatus(row.id, 'addressed')}>
                      Addressed
                    </button>
                    <button style={styles.btnDanger} onClick={() => handleStatus(row.id, 'dismissed')}>
                      Dismiss
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  container: { fontFamily: 'monospace', padding: '1.5rem', maxWidth: '1100px', margin: '0 auto' },
  header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' },
  title: { fontSize: '1.25rem', fontWeight: 'bold', margin: 0 },
  link: { fontSize: '0.85rem', color: '#2563eb' },
  table: { width: '100%', borderCollapse: 'collapse' },
  th: { textAlign: 'left', padding: '0.5rem 0.75rem', borderBottom: '2px solid #e5e7eb', fontSize: '0.8rem', color: '#6b7280' },
  tr: { borderBottom: '1px solid #f3f4f6' },
  td: { padding: '0.6rem 0.75rem', verticalAlign: 'top', fontSize: '0.85rem' },
  path: { fontSize: '0.75rem', color: '#4b5563' },
  actions: { display: 'flex', gap: '0.4rem' },
  btnPrimary: { padding: '0.2rem 0.6rem', fontSize: '0.75rem', backgroundColor: '#d1fae5', color: '#065f46', border: 'none', borderRadius: '4px', cursor: 'pointer' },
  btnDanger: { padding: '0.2rem 0.6rem', fontSize: '0.75rem', backgroundColor: '#fee2e2', color: '#991b1b', border: 'none', borderRadius: '4px', cursor: 'pointer' },
  btnSecondary: { padding: '0.2rem 0.6rem', fontSize: '0.75rem', backgroundColor: '#e0e7ff', color: '#3730a3', border: 'none', borderRadius: '4px', cursor: 'pointer' },
  msg: { padding: '2rem', textAlign: 'center', color: '#6b7280' },
}
