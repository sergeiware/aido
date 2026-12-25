import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'react', test: /node_modules\/(?:react(?:-[^/]+)?|scheduler)\// },
            { name: 'languages', test: /node_modules\/(?:@codemirror\/lang-[^/]+|@lezer\/[^/]+)\//, maxSize: 400_000 },
          ],
        },
      },
    },
  },
  server: {
    port: 5173,
  },
})
