import CodeMirror from '@uiw/react-codemirror'
import { markdown } from '@codemirror/lang-markdown'
import { EditorState, type Extension, type Transaction } from '@codemirror/state'
import { EditorView as CMEditorView } from '@codemirror/view'
import { type MetadataRange } from '../api'

interface Props {
  value: string
  onChange: (val: string) => void
  metadataRanges: MetadataRange[]
  readOnly?: boolean
  extraExtensions?: Extension[]
  onEditorReady?: (view: CMEditorView) => void
}

/**
 * Convert 1-indexed line numbers to 0-indexed character offsets in `doc`.
 * Returns [fromChar, toChar] (exclusive end).
 */
function lineRangeToOffsets(
  doc: string,
  startLine: number,
  endLine: number,
): [number, number] {
  const lines = doc.split('\n')
  let from = 0
  for (let i = 0; i < startLine - 1 && i < lines.length; i++) {
    from += lines[i].length + 1 // +1 for \n
  }
  let to = from
  for (let i = startLine - 1; i < endLine && i < lines.length; i++) {
    to += lines[i].length + 1
  }
  return [from, Math.min(to, doc.length)]
}

/**
 * Build a TransactionFilter extension that drops any transaction that
 * modifies text outside all editable ranges.
 */
function buildReadOnlyFilter(ranges: MetadataRange[], doc: string) {
  const editableOffsets = ranges
    .filter(r => r.editable)
    .map(r => lineRangeToOffsets(doc, r.start_line, r.end_line))

  return EditorState.transactionFilter.of((tr: Transaction) => {
    if (!tr.docChanged) return tr
    // Allow if every changed range falls inside at least one editable range
    let allowed = true
    tr.changes.iterChangedRanges((fromA, toA) => {
      const inside = editableOffsets.some(([from, to]) => fromA >= from && toA <= to)
      if (!inside) allowed = false
    })
    return allowed ? tr : []
  })
}

export default function Editor({
  value,
  onChange,
  metadataRanges,
  readOnly,
  extraExtensions = [],
  onEditorReady,
}: Props) {
  const extensions: Extension[] = [markdown(), ...extraExtensions]

  if (!readOnly && metadataRanges.length > 0) {
    extensions.push(buildReadOnlyFilter(metadataRanges, value))
  }

  return (
    <CodeMirror
      value={value}
      height="100%"
      extensions={extensions}
      onChange={onChange}
      readOnly={readOnly}
      theme="light"
      basicSetup={{ lineNumbers: true, foldGutter: false }}
      onCreateEditor={onEditorReady}
    />
  )
}
