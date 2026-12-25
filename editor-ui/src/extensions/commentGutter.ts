import { GutterMarker, gutter } from '@codemirror/view'
import { StateField, StateEffect, RangeSet, type Extension } from '@codemirror/state'
import type { Range } from '@codemirror/state'

// ---------------------------------------------------------------------------
// State effect + field — set of annotated line numbers (1-indexed)
// ---------------------------------------------------------------------------

export const setCommentLines = StateEffect.define<number[]>()

export const commentLinesField = StateField.define<Set<number>>({
  create(): Set<number> {
    return new Set()
  },
  update(value, tr) {
    for (const effect of tr.effects) {
      if (effect.is(setCommentLines)) {
        return new Set(effect.value)
      }
    }
    return value
  },
})

// ---------------------------------------------------------------------------
// GutterMarker DOM element
// ---------------------------------------------------------------------------

class CommentMarker extends GutterMarker {
  toDOM(): Node {
    const el = document.createElement('span')
    el.className = 'aido-comment-gutter'
    el.title = 'Has comment'
    el.textContent = '💬'
    return el
  }
}

const commentMarker = new CommentMarker()

// ---------------------------------------------------------------------------
// Exported extension factory
// ---------------------------------------------------------------------------

export function makeCommentGutterExtension(): Extension {
  return [
    commentLinesField,
    gutter({
      class: 'aido-gutter-comments',
      markers(view) {
        const lines = view.state.field(commentLinesField)
        const ranges: Range<GutterMarker>[] = []
        for (const lineNum of lines) {
          const safeNum = Math.min(lineNum, view.state.doc.lines)
          if (safeNum < 1) continue
          const line = view.state.doc.line(safeNum)
          ranges.push(commentMarker.range(line.from))
        }
        ranges.sort((a, b) => a.from - b.from)
        return ranges.length > 0 ? RangeSet.of(ranges) : RangeSet.empty
      },
    }),
  ]
}
