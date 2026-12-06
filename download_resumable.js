#!/usr/bin/env node
/**
 * 可续传分块下载器（专为 LaMa ONNX 208MB 这类大文件）。
 *
 * 特点：
 *  - 预分配目标文件，每块用 fs.write 按偏移直写，进度落盘不丢
 *  - 块级 manifest (.dl.json)，中断后重跑只补缺的块
 *  - 多镜像轮换 + 每块重试
 *
 * 用法:
 *   node download_resumable.js <url> <dest> [chunkMB] [workers]
 */
const fs = require("fs");
const path = require("path");

const MIRRORS = {
  hf: "https://hf-mirror.com",
  extra: [
    "https://hf-mirror.com",
    "https://huggingface.co",
  ],
};

const [URL_ARG, DEST, CHUNK_MB = "8", WORKERS_ARG = "4"] = process.argv.slice(2);
if (!URL_ARG || !DEST) {
  console.error("usage: node download_resumable.js <url> <dest> [chunkMB] [workers]");
  process.exit(2);
}

const CHUNK = Number(CHUNK_MB) * 1024 * 1024;
const WORKERS = Number(WORKERS_ARG);
const MANIFEST = DEST + ".dl.json";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function candidatesFor(url) {
  const out = [url];
  for (const m of MIRRORS.extra) {
    if (url.startsWith("https://hf-mirror.com")) {
      out.push(url.replace("https://hf-mirror.com", m));
    }
  }
  return [...new Set(out)];
}

let URLS = candidatesFor(URL_ARG);

async function probeSize() {
  for (const u of URLS) {
    for (let a = 0; a < 3; a++) {
      try {
        const r = await fetch(u, {
          headers: { range: "bytes=0-1023" },
          signal: AbortSignal.timeout(40000),
        });
        const cr = r.headers.get("content-range") || "";
        const m = cr.match(/\/(\d+)/);
        const len = r.headers.get("content-length");
        try { await r.body?.cancel(); } catch {}
        if (m) return Number(m[1]);
        if (r.status === 200 && len) return Number(len);
      } catch {}
      await sleep(1000 * (a + 1));
    }
  }
  return 0;
}

async function fetchChunk(start, end) {
  let lastErr;
  for (let round = 0; round < 6; round++) {
    const u = URLS[round % URLS.length];
    try {
      const r = await fetch(u, {
        headers: { range: `bytes=${start}-${end}` },
        signal: AbortSignal.timeout(120000),
      });
      if (r.status !== 206 && r.status !== 200) throw new Error("HTTP " + r.status);
      const buf = Buffer.from(await r.arrayBuffer());
      if (buf.length !== end - start + 1) throw new Error(`short ${buf.length}/${end - start + 1}`);
      return buf;
    } catch (e) {
      lastErr = e;
      await sleep(700 * (round + 1));
    }
  }
  throw lastErr || new Error("chunk failed");
}

async function main() {
  fs.mkdirSync(path.dirname(DEST), { recursive: true });

  let total = 0;
  if (fs.existsSync(MANIFEST)) {
    try {
      total = JSON.parse(fs.readFileSync(MANIFEST, "utf8")).total || 0;
    } catch {}
  }
  if (!total) {
    total = await probeSize();
    if (!total) throw new Error("cannot determine size");
  }

  const nChunks = Math.ceil(total / CHUNK);
  let done = new Set();
  if (fs.existsSync(MANIFEST)) {
    try {
      const m = JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
      if (m.total === total) done = new Set(m.done || []);
    } catch {}
  }
  const saveManifest = () => {
    fs.writeFileSync(MANIFEST, JSON.stringify({ total, chunk: CHUNK, done: [...done] }));
  };

  console.log(`total ${(total / 1048576).toFixed(1)} MB | chunk ${CHUNK_MB} MB | chunks ${nChunks} | done ${done.size} | workers ${WORKERS}`);

  // 注意：不能用 "a+" —— 追加模式下 writeSync 的 position 参数会被忽略，
// 所有块都会按完成顺序堆到文件尾部，导致内容错位（曾因此产出 2 字节偏移的坏文件）。
const fd = fs.existsSync(DEST) ? fs.openSync(DEST, "r+") : fs.openSync(DEST, "w+");
  const curSize = fs.fstatSync(fd).size;
  if (curSize !== total) {
    if (curSize > total) {
      fs.closeSync(fd);
      fs.unlinkSync(DEST);
      throw new Error(`目标文件比预期大（${curSize} > ${total}），已删除，请重跑`);
    }
    fs.writeSync(fd, Buffer.alloc(1), 0, 1, total - 1);   // r+/w+ 下定位写有效
  }

  let next = 0;
  let written = done.size;
  let failed = 0;

  await Promise.all(
    Array.from({ length: WORKERS }, async () => {
      for (;;) {
        const i = next++;
        if (i >= nChunks) return;
        if (done.has(i)) continue;
        const s = i * CHUNK;
        const e = Math.min(s + CHUNK - 1, total - 1);
        try {
          const buf = await fetchChunk(s, e);
          fs.writeSync(fd, buf, 0, buf.length, s);
          done.add(i);
          written++;
          if (written % 3 === 0 || written === nChunks) {
            saveManifest();
            console.log(`  ${written}/${nChunks} 块  ${((written * CHUNK) / 1048576).toFixed(1)} MB`);
          }
        } catch (err) {
          failed++;
          console.log(`  [块 ${i}] 失败 ${err.message}`);
        }
      }
    })
  );

  fs.closeSync(fd);
  saveManifest();

  const got = fs.statSync(DEST).size;
  if (done.size === nChunks && got === total) {
    fs.unlinkSync(MANIFEST);
    console.log(`完成 ${DEST}  ${(total / 1048576).toFixed(1)} MB`);
  } else {
    console.error(`未完成: ${done.size}/${nChunks} 块，${failed} 块失败。重跑本命令可续传。`);
    process.exit(1);
  }
}

main().catch((e) => {
  console.error("ERR", e.message);
  process.exit(1);
});