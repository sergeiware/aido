import { useEffect, useRef } from 'react'

type ConflictCallback = (newEtag: string) => void

/**
 * Open an SSE connection to /api/docs/:id/events.
 * Calls onModified when the server pushes a 'modified' event.
 * The caller decides whether to reload silently or prompt for conflict resolution.
 */
export function useFileSync(docId: string, onModified: ConflictCallback): void {
  const cb = useRef(onModified)
  cb.current = onModified

  useEffect(() => {
    if (!docId) return

    const es = new EventSource(`/api/docs/${encodeURIComponent(docId)}/events`)

    es.addEventListener('modified', (e: MessageEvent) => {
      cb.current(e.data as string)
    })

    es.onerror = () => {
      // Reconnection is handled automatically by the browser's EventSource API.
      // No action needed here.
    }

    return () => {
      es.close()
    }
  }, [docId])
}
