import { useCallback, useEffect, useState } from 'react'
import {
  type SuggestionRow,
  fetchSuggestions,
  updateSuggestionStatus,
} from '../api'

export interface SuggestionHandlers {
  suggestions: SuggestionRow[]
  loading: boolean
  acceptSuggestion: (id: number) => Promise<string>
  rejectSuggestion: (id: number) => Promise<void>
}

/**
 * Manages pending suggestions for a document.
 * `acceptSuggestion` returns the updated content string so the caller can
 * update the editor value and save to disk.
 */
export function useSuggestions(
  docId: string,
  content: string,
  onContentChange: (newContent: string) => void,
): SuggestionHandlers {
  const [suggestions, setSuggestions] = useState<SuggestionRow[]>([])
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!docId) return
    setLoading(true)
    fetchSuggestions(docId)
      .then(setSuggestions)
      .catch(() => setSuggestions([]))
      .finally(() => setLoading(false))
  }, [docId])

  const acceptSuggestion = useCallback(
    async (id: number): Promise<string> => {
      const s = suggestions.find(r => r.id === id)
      if (!s) return content
      const newContent =
        content.slice(0, s.char_start) + s.suggested_text + content.slice(s.char_end)
      onContentChange(newContent)
      await updateSuggestionStatus(id, 'accepted')
      setSuggestions(prev => prev.filter(r => r.id !== id))
      return newContent
    },
    [suggestions, content, onContentChange],
  )

  const rejectSuggestion = useCallback(
    async (id: number): Promise<void> => {
      await updateSuggestionStatus(id, 'rejected')
      setSuggestions(prev => prev.filter(r => r.id !== id))
    },
    [suggestions],
  )

  return { suggestions, loading, acceptSuggestion, rejectSuggestion }
}
