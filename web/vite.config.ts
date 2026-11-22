import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { explorerData } from "./explorer-plugin";

// The Rust engines speak gRPC-Web. We proxy them under same-origin paths
// (/c4, /go9, /a, /hex, /mi) so the whole setup runs behind a single origin with no CORS. The
// frontend uses these relative paths as its engine base URLs (see App.tsx).
// Local-only: bound to localhost (not exposed publicly).
export default defineConfig({
  plugins: [react(), explorerData()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/c4": {
        target: "http://127.0.0.1:7100",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/c4/, ""),
      },
      "/go9": {
        target: "http://127.0.0.1:7101",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/go9/, ""),
      },
      "/a": {
        target: "http://127.0.0.1:7102",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/a/, ""),
      },
      "/hex": {
        target: "http://127.0.0.1:7104",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/hex/, ""),
      },
      "/mi": {
        target: `http://127.0.0.1:${process.env.VITE_ENGINE_PORT ?? "7105"}`,
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/mi/, ""),
      },
      // Saved self-play trees, node by node (`minions-engine steps-tree-serve`).
      "/treeapi": {
        target: `http://127.0.0.1:${process.env.VITE_TREE_PORT ?? "7106"}`,
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/treeapi/, ""),
      },
      // The lattice seat's searches (`minions-engine serve --lattice-net`).
      "/latapi": {
        target: `http://127.0.0.1:${process.env.VITE_LATTICE_PORT ?? "7107"}`,
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/latapi/, ""),
      },
    },
  },
});
