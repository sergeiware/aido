import { useCallback, useEffect, useState } from 'react'
import { createComment, fetchDocComments, updateFeedbackStatus, type FeedbackRow } from '../api'

export interface CommentHandlers {
  comments: FeedbackRow[]
  addComment: (
    text: string,
    lineStart?: number,
    lineEnd?: number,
  ) => Promise<void>
  resolveComment: (id: number) => Promise<void>
  refresh: () => Promise<void>
}

export function useComments(docId: string): CommentHandlers {
  const [comments, setComments] = useState<FeedbackRow[]>([])

  const refresh = useCallback(async () => {
    if (!docId) return
    const rows = await fetchDocComments(docId)
    setComments(rows)
  }, [docId])

  useEffect(() => {
    refresh().catch(() => {})
  }, [refresh])

  const addComment = useCallback(
    async (text: string, lineStart?: number, lineEnd?: number) => {
      await createComment(docId, { comment: text, line_start: lineStart, line_end: lineEnd })
      await refresh()
    },
    [docId, refresh],
  )

  const resolveComment = useCallback(
    async (id: number) => {
      await updateFeedbackStatus(id, 'addressed')
      setComments(prev => prev.filter(c => c.id !== id))
    },
    [],
  )

  return { comments, addComment, resolveComment, refresh }
}
