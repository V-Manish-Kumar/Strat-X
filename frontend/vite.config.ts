import { defineConfig } from 'vite'
const backend = process.env.STRATX_PROXY_TARGET || 'http://127.0.0.1:8000'
const proxy = { '/api': { target: backend, changeOrigin: true, timeout: 180000 }, '/health': backend }
export default defineConfig({
    server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
    preview: { host: '127.0.0.1', port: 4173, proxy },
    build: {
        rollupOptions: {
            output: { manualChunks: { react: ['react', 'react-dom'], query: ['@tanstack/query-core'] } },
        },
    },
})
