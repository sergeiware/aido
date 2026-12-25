import { BrowserRouter, Route, Routes } from 'react-router-dom'
import ListView from './views/ListView'
import EditorView from './views/EditorView'
import FeedbackView from './views/FeedbackView'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ListView />} />
        <Route path="/docs/:id" element={<EditorView />} />
        <Route path="/feedback" element={<FeedbackView />} />
      </Routes>
    </BrowserRouter>
  )
}
