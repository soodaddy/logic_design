import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = __dirname;

export const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8'
};

export function createRequestHandler(rootDir = ROOT_DIR) {
  const resolvedRoot = path.resolve(rootDir);

  return async function handleDashboardRequest(req, res) {
    try {
      const rawUrl = req.url || '/';
      if (rawUrl.includes('..') || /%2e%2e/i.test(rawUrl)) {
        res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('403 Forbidden');
        return;
      }
      const reqUrl = new URL(rawUrl, `http://${req.headers?.host || 'localhost'}`);
      let pathname = decodeURIComponent(reqUrl.pathname);
      if (pathname === '/' || pathname === '') {
        pathname = '/index.html';
      }

      const safePath = path.resolve(resolvedRoot, '.' + pathname);
      if (!safePath.startsWith(resolvedRoot + path.sep) && safePath !== resolvedRoot) {
        res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('403 Forbidden');
        return;
      }

      const stat = await fs.stat(safePath);
      const targetFile = stat.isDirectory() ? path.join(safePath, 'index.html') : safePath;
      const ext = path.extname(targetFile).toLowerCase();
      const contentType = MIME_TYPES[ext] || 'application/octet-stream';
      const data = await fs.readFile(targetFile);

      res.writeHead(200, {
        'Content-Type': contentType,
        'Cache-Control': 'no-cache',
        'X-Content-Type-Options': 'nosniff'
      });
      res.end(data);
    } catch (err) {
      if (err instanceof URIError) {
        res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('400 Bad Request');
      } else if (err && (err.code === 'ENOENT' || err.code === 'ENOTDIR')) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('404 Not Found');
      } else {
        res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('500 Internal Server Error');
      }
    }
  };
}

export function createDashboardServer(rootDir = ROOT_DIR) {
  return http.createServer(createRequestHandler(rootDir));
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isDirectRun) {
  const port = Number(process.env.PORT || 4173);
  const host = process.env.HOST || '127.0.0.1';
  const server = createDashboardServer(ROOT_DIR);
  server.listen(port, host, () => {
    console.log(`[GAA Logic Dashboard] Server running at http://${host}:${port}`);
  });
}
