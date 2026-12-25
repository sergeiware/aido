const BASE = '/api'

export interface DocListItem {
  id: string
  path: string
  filename: string
  doc_type: string
  modified_at: number
  feedback_count: number
}

export interface MetadataRange {
  name: string
  start_line: number
  end_line: number
  editable: boolean
}

export interface DocContent {
  raw_string: string
  metadata_ranges: MetadataRange[]
  etag: string
}

export interface FeedbackRow {
  id: number
  doc_path: string
  line_start: number | null
  line_end: number | null
  comment: string | null
  edited_text: string | null
  status: string
  created_at: string
  addressed_at: string | null
}

export async function fetchDocs(): Promise<DocListItem[]> {
  const res = await fetch(`${BASE}/docs`)
  if (!res.ok) throw new Error(`GET /api/docs failed: ${res.status}`)
  return res.json()
}

export async function fetchDoc(id: string): Promise<DocContent> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(id)}`)
  if (!res.ok) throw new Error(`GET /api/docs/${id} failed: ${res.status}`)
  return res.json()
}

export async function saveDoc(
  id: string,
  content: string,
  etag: string,
): Promise<{ etag: string }> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', 'If-Match': etag },
    body: JSON.stringify({ content }),
  })
  if (res.status === 409) throw new Error('CONFLICT')
  if (!res.ok) throw new Error(`PUT /api/docs/${id} failed: ${res.status}`)
  return res.json()
}

export async function fetchFeedback(): Promise<FeedbackRow[]> {
  const res = await fetch(`${BASE}/feedback`)
  if (!res.ok) throw new Error(`GET /api/feedback failed: ${res.status}`)
  return res.json()
}

export async function updateFeedbackStatus(id: number, status: string): Promise<void> {
  const res = await fetch(`${BASE}/feedback/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status }),
  })
  if (!res.ok) throw new Error(`PATCH /api/feedback/${id} failed: ${res.status}`)
}

export interface SuggestionRow {
  id: number
  doc_path: string
  original_text: string
  suggested_text: string
  char_start: number
  char_end: number
  context_before: string | null
  context_after: string | null
  status: string
  created_at: string
  resolved_at: string | null
}

export async function fetchSuggestions(docId: string): Promise<SuggestionRow[]> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(docId)}/suggestions`)
  if (!res.ok) throw new Error(`GET /api/docs/${docId}/suggestions failed: ${res.status}`)
  return res.json()
}

export async function createSuggestion(
  docId: string,
  data: {
    original_text: string
    suggested_text: string
    char_start: number
    char_end: number
    context_before?: string
    context_after?: string
  },
): Promise<{ id: number }> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(docId)}/suggestions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(`POST /api/docs/${docId}/suggestions failed: ${res.status}`)
  return res.json()
}

export async function updateSuggestionStatus(id: number, status: string): Promise<void> {
  const res = await fetch(`${BASE}/suggestions/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status }),
  })
  if (!res.ok) throw new Error(`PATCH /api/suggestions/${id} failed: ${res.status}`)
}

// ---------------------------------------------------------------------------
// Comments (Phase 3F)
// ---------------------------------------------------------------------------

export async function fetchDocComments(docId: string): Promise<FeedbackRow[]> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(docId)}/comments`)
  if (!res.ok) throw new Error(`GET /api/docs/${docId}/comments failed: ${res.status}`)
  return res.json()
}

export async function createComment(
  docId: string,
  data: { comment: string; line_start?: number; line_end?: number; edited_text?: string },
): Promise<{ id: number }> {
  const res = await fetch(`${BASE}/docs/${encodeURIComponent(docId)}/comments`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(`POST /api/docs/${docId}/comments failed: ${res.status}`)
  return res.json()
}
