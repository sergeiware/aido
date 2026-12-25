import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { type DocListItem, fetchDocs } from '../api'

type DocType = 'all' | 'research' | 'design' | 'plan' | 'other'

function formatDate(ts: number): string {
  return new Date(ts * 1000).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

export default function ListView() {
  const [docs, setDocs] = useState<DocListItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [typeFilter, setTypeFilter] = useState<DocType>('all')
  const navigate = useNavigate()

  useEffect(() => {
    fetchDocs()
      .then(setDocs)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const filtered = typeFilter === 'all' ? docs : docs.filter(d => d.doc_type === typeFilter)

  if (loading) return <p style={styles.msg}>Loading documents…</p>
  if (error) return <p style={{ ...styles.msg, color: 'red' }}>Error: {error}</p>

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <h1 style={styles.title}>aido editor</h1>
        <div style={styles.filters}>
          <label style={styles.label}>Type: </label>
          <select
            value={typeFilter}
            onChange={e => setTypeFilter(e.target.value as DocType)}
            style={styles.select}
          >
            <option value="all">All</option>
            <option value="research">Research</option>
            <option value="design">Design</option>
            <option value="plan">Plan</option>
            <option value="other">Other</option>
          </select>
          <a href="/feedback" style={styles.link}>Feedback Queue</a>
        </div>
      </div>

      {filtered.length === 0 ? (
        <p style={styles.msg}>No markdown documents found.</p>
      ) : (
        <table style={styles.table}>
          <thead>
            <tr>
              <th style={styles.th}>Filename</th>
              <th style={styles.th}>Type</th>
              <th style={styles.th}>Modified</th>
              <th style={styles.th}>Feedback</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map(doc => (
              <tr
                key={doc.id}
                style={styles.tr}
                onClick={() => navigate(`/docs/${encodeURIComponent(doc.id)}`)}
              >
                <td style={styles.td}>
                  <span style={styles.filename}>{doc.filename}</span>
                  <span style={styles.path}>{doc.path}</span>
                </td>
                <td style={styles.td}>
                  <span style={{ ...styles.badge, ...badgeColor(doc.doc_type) }}>
                    {doc.doc_type}
                  </span>
                </td>
                <td style={styles.td}>{formatDate(doc.modified_at)}</td>
                <td style={styles.td}>
                  {doc.feedback_count > 0 ? (
                    <span style={styles.feedbackBadge}>{doc.feedback_count}</span>
                  ) : (
                    <span style={styles.noFeedback}>—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

function badgeColor(type: string): React.CSSProperties {
  const map: Record<string, React.CSSProperties> = {
    research: { backgroundColor: '#dbeafe', color: '#1d4ed8' },
    design: { backgroundColor: '#d1fae5', color: '#065f46' },
    plan: { backgroundColor: '#fef3c7', color: '#92400e' },
    other: { backgroundColor: '#f3f4f6', color: '#374151' },
  }
  return map[type] ?? map.other
}

const styles: Record<string, React.CSSProperties> = {
  container: { fontFamily: 'monospace', padding: '1.5rem', maxWidth: '960px', margin: '0 auto' },
  header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' },
  title: { fontSize: '1.25rem', fontWeight: 'bold', margin: 0 },
  filters: { display: 'flex', alignItems: 'center', gap: '0.75rem' },
  label: { fontSize: '0.85rem' },
  select: { fontFamily: 'monospace', fontSize: '0.85rem', padding: '0.2rem 0.4rem' },
  link: { fontSize: '0.85rem', color: '#2563eb' },
  table: { width: '100%', borderCollapse: 'collapse' },
  th: { textAlign: 'left', padding: '0.5rem 0.75rem', borderBottom: '2px solid #e5e7eb', fontSize: '0.8rem', color: '#6b7280' },
  tr: { cursor: 'pointer', borderBottom: '1px solid #f3f4f6' },
  td: { padding: '0.6rem 0.75rem', verticalAlign: 'top' },
  filename: { display: 'block', fontWeight: 500, fontSize: '0.9rem' },
  path: { display: 'block', fontSize: '0.75rem', color: '#9ca3af' },
  badge: { fontSize: '0.75rem', padding: '0.15rem 0.5rem', borderRadius: '999px', fontWeight: 500 },
  feedbackBadge: { display: 'inline-block', backgroundColor: '#fef2f2', color: '#dc2626', borderRadius: '999px', padding: '0.1rem 0.5rem', fontSize: '0.8rem', fontWeight: 600 },
  noFeedback: { color: '#9ca3af', fontSize: '0.85rem' },
  msg: { padding: '2rem', textAlign: 'center', color: '#6b7280' },
}
