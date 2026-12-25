import { Decoration, type DecorationSet, EditorView, WidgetType } from '@codemirror/view'
import { StateField, type Transaction } from '@codemirror/state'
import type { Range } from '@codemirror/state'
import type { SuggestionRow } from '../api'

// ---------------------------------------------------------------------------
// Widget: inline suggested text + Accept / Reject buttons
// ---------------------------------------------------------------------------

class SuggestionWidget extends WidgetType {
  suggestion: SuggestionRow
  onAccept: (id: number) => void
  onReject: (id: number) => void

  constructor(
    suggestion: SuggestionRow,
    onAccept: (id: number) => void,
    onReject: (id: number) => void,
  ) {
    super()
    this.suggestion = suggestion
    this.onAccept = onAccept
    this.onReject = onReject
  }

  toDOM(): HTMLElement {
    const wrap = document.createElement('span')
    wrap.className = 'aido-suggestion-widget'

    const added = document.createElement('span')
    added.className = 'aido-add'
    added.textContent = this.suggestion.suggested_text
    wrap.appendChild(added)

    const acceptBtn = document.createElement('button')
    acceptBtn.className = 'aido-btn aido-btn-accept'
    acceptBtn.title = 'Accept suggestion'
    acceptBtn.textContent = '✓'
    acceptBtn.addEventListener('mousedown', e => {
      e.preventDefault()
      this.onAccept(this.suggestion.id)
    })

    const rejectBtn = document.createElement('button')
    rejectBtn.className = 'aido-btn aido-btn-reject'
    rejectBtn.title = 'Reject suggestion'
    rejectBtn.textContent = '✗'
    rejectBtn.addEventListener('mousedown', e => {
      e.preventDefault()
      this.onReject(this.suggestion.id)
    })

    wrap.appendChild(acceptBtn)
    wrap.appendChild(rejectBtn)
    return wrap
  }

  eq(other: SuggestionWidget): boolean {
    return other.suggestion.id === this.suggestion.id
  }

  ignoreEvent(): boolean {
    return false
  }
}

// ---------------------------------------------------------------------------
// Factory: creates a fresh StateField for the given suggestions.
// Called via useMemo — a new field definition is created when suggestions change,
// causing @uiw/react-codemirror to reconfigure with fresh decorations.
// ---------------------------------------------------------------------------

export function makeSuggestionExtension(
  suggestions: SuggestionRow[],
  docLength: number,
  onAccept: (id: number) => void,
  onReject: (id: number) => void,
): ReturnType<typeof StateField.define> {
  const ranges: Range<Decoration>[] = []

  for (const s of suggestions) {
    const from = Math.min(s.char_start, docLength)
    const to = Math.min(s.char_end, docLength)
    if (from >= to) continue

    // Red strikethrough on the original text
    ranges.push(Decoration.mark({ class: 'aido-del' }).range(from, to))

    // Widget after the deletion: shows suggested text + accept/reject buttons
    ranges.push(
      Decoration.widget({
        widget: new SuggestionWidget(s, onAccept, onReject),
        side: 1,
      }).range(to),
    )
  }

  // DecorationSet.of requires ranges sorted by from position
  ranges.sort((a: Range<Decoration>, b: Range<Decoration>) => a.from - b.from)
  const initialSet = ranges.length > 0 ? Decoration.set(ranges) : Decoration.none

  return StateField.define<DecorationSet>({
    create(): DecorationSet {
      return initialSet
    },
    update(deco: DecorationSet, tr: Transaction): DecorationSet {
      return deco.map(tr.changes)
    },
    provide: (f): ReturnType<typeof EditorView.decorations.from> =>
      EditorView.decorations.from(f),
  })
}
