#!/usr/bin/env python3
"""Zero-dependency streaming web UI for Strata q4lite_generate on LG200."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_chat import SimpleQwenTokenizer  # noqa: E402

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Strata Qwen4-35B-A3B · LG200</title>
<style>
  :root {
    --bg: #0e1117; --panel: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
    --user: #1f3352; --bot: #161b22; --ok: #3fb950;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
  }
  header {
    padding: 12px 20px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  header .title { font-weight: 600; font-size: 15px; display: flex; align-items: center; gap: 8px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); display: inline-block; }
  .controls { display: flex; align-items: center; gap: 12px; font-size: 12px; color: var(--muted); }
  .controls input[type=number] {
    width: 68px; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 6px; font-size: 12px;
  }
  .controls button {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 12px;
  }
  .controls button:hover { border-color: var(--accent); color: var(--accent); }
  #chat {
    flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px;
    max-width: 920px; width: 100%; margin: 0 auto;
  }
  .msg {
    padding: 12px 16px; border-radius: 12px; line-height: 1.6; white-space: pre-wrap; word-break: break-word;
    font-size: 14px; border: 1px solid var(--border);
  }
  .msg.user { align-self: flex-end; background: var(--user); max-width: 80%; border-color: #2c4a76; }
  .msg.assistant { align-self: flex-start; background: var(--bot); max-width: 90%; width: fit-content; min-width: 120px; }
  .msg .meta { margin-top: 6px; font-size: 11px; color: var(--muted); }
  footer {
    border-top: 1px solid var(--border); background: var(--panel); padding: 12px 20px;
  }
  .composer {
    max-width: 920px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }
  textarea {
    flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px; font-size: 14px; resize: none; min-height: 44px; max-height: 160px;
    font-family: inherit;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  button.send {
    background: var(--accent); color: #0e1117; border: none; border-radius: 10px;
    padding: 10px 18px; font-weight: 600; cursor: pointer; font-size: 14px; height: 44px;
  }
  button.send:disabled { opacity: 0.5; cursor: not-allowed; }
  .hint { max-width: 920px; margin: 6px auto 0; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
</style>
</head>
<body>
<header>
  <div class="title"><span class="dot"></span>Strata Qwen4-35B-A3B-Compact · LG200</div>
  <div class="controls">
    <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input id="thinkToggle" type="checkbox" />思考</label>
    <label>max_tokens <input id="maxTok" type="number" min="16" max="512" value="128" /></label>
    <label>rep_pen <input id="repPen" type="number" step="0.01" min="1.0" max="1.5" value="1.05" /></label>
    <button id="clearBtn">清空对话</button>
  </div>
</header>
<div id="chat">
  <div class="msg assistant">你好！这是运行在 <b>Loongson-2K3000L + LG200</b> 上的 Strata <code>Qwen4-35B-A3B-Compact</code>（40 层 + PLE-Q4，已开启 GPU S6_K/S8_K + 分块预填充）。直接输入问题即可体验流式输出。<div class="meta">就绪 · 单并发 GPU 调度（请等待本轮生成完成再发下一条）</div></div>
</div>
<footer>
  <div class="composer">
    <textarea id="input" rows="1" placeholder="输入消息… (Enter 发送，Shift+Enter 换行)"></textarea>
    <button class="send" id="sendBtn">发送</button>
  </div>
  <div class="hint">
    <span id="status">空闲</span>
    <span>注：为保护 LG200 KCD VM，请避免在生成过程中强行重启；如需更短响应可调小 max_tokens。</span>
  </div>
</footer>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('sendBtn');
const clearBtn = document.getElementById('clearBtn');
const statusEl = document.getElementById('status');
const maxTokEl = document.getElementById('maxTok');
const repPenEl = document.getElementById('repPen');
const thinkToggle = document.getElementById('thinkToggle');

let history = [];
let busy = false;

function addMsg(role, text, meta='') {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  const body = document.createElement('div');
  body.textContent = text;
  d.appendChild(body);
  const m = document.createElement('div');
  m.className = 'meta';
  m.textContent = meta;
  if (meta) d.appendChild(m);
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return { div: d, body, meta: m };
}

clearBtn.onclick = () => {
  if (busy) return;
  history = [];
  chat.innerHTML = '';
  addMsg('assistant', '对话已清空，随时开始新话题。', '就绪');
};

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});
sendBtn.onclick = send;

async function send() {
  const text = input.value.trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;
  input.value = '';
  addMsg('user', text);
  history.push({ role: 'user', content: text });

  const bot = addMsg('assistant', '', '正在预填充…');
  bot.div.appendChild(bot.meta);
  statusEl.textContent = '生成中…';

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: history,
        max_tokens: parseInt(maxTokEl.value || '128', 10),
        rep_pen: parseFloat(repPenEl.value || '1.05'),
        enable_thinking: !!thinkToggle.checked,
      }),
    });
    if (!resp.ok) {
      const err = await resp.text();
      bot.body.textContent = '错误: ' + err;
      bot.meta.textContent = 'HTTP ' + resp.status;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let fullText = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = JSON.parse(line.slice(6));
        if (payload.type === 'meta') {
          bot.meta.textContent = `prompt=${payload.prompt_toks} tok · 等待首字…`;
        } else if (payload.type === 'tok') {
          fullText += payload.text;
          bot.body.textContent = fullText;
          bot.meta.textContent = `${payload.gen} tok · ${payload.elapsed.toFixed(1)} s · ${payload.tps.toFixed(2)} tok/s`;
          chat.scrollTop = chat.scrollHeight;
        } else if (payload.type === 'done') {
          bot.meta.textContent = `完成 · ${payload.gen} tok · ${payload.elapsed.toFixed(2)} s · ${payload.tps.toFixed(2)} tok/s (rc=${payload.rc})`;
        } else if (payload.type === 'error') {
          bot.body.textContent = '错误: ' + payload.message;
        }
      }
    }
    history.push({ role: 'assistant', content: fullText });
  } catch (e) {
    bot.body.textContent = '连接中断: ' + e;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    statusEl.textContent = '空闲';
  }
}
</script>
</body>
</html>
"""


class AppState:
    def __init__(self, args):
        self.args = args
        self.tok = SimpleQwenTokenizer(args.tokenizer)
        self.lock = threading.Lock()
        self.busy = False


def build_prompt(messages, system_default="", enable_thinking=False):
    parts = []
    has_sys = any(m.get("role") == "system" for m in messages)
    if not has_sys and system_default:
        parts.append(f"<|im_start|>system\n{system_default}<|im_end|>\n")
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "assistant" and not enable_thinking:
            parts.append(f"<|im_start|>assistant\n<think></think>{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>")
    else:
        parts.append("<|im_start|>assistant\n<think></think>")
    return "".join(parts)


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"[q4_web] {self.address_string()} {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                data = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/health":
                self._send_json({
                    "ok": True,
                    "busy": state.busy,
                    "model": os.path.basename(state.args.model),
                })
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/api/chat":
                self._send_json({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json({"error": f"bad json: {e}"}, 400)
                return

            messages = req.get("messages") or []
            max_tokens = max(1, min(int(req.get("max_tokens", 128)), 512))
            rep_pen = max(1.0, min(float(req.get("rep_pen", 1.05)), 1.5))
            enable_thinking = bool(req.get("enable_thinking", False))
            if not messages:
                self._send_json({"error": "empty messages"}, 400)
                return

            if not state.lock.acquire(blocking=False):
                self._send_json({"error": "busy: another generation is running"}, 429)
                return

            state.busy = True
            try:
                prompt_text = build_prompt(messages, state.args.system, enable_thinking=enable_thinking)
                prompt_ids = state.tok.encode(prompt_text)
                if not prompt_ids:
                    self._send_json({"error": "empty prompt ids"}, 400)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(obj):
                    msg = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()

                emit({"type": "meta", "prompt_toks": len(prompt_ids)})

                env = os.environ.copy()
                env["Q4_STREAM"] = "1"
                env.setdefault("Q4_LRU", "1024")
                env.setdefault("Q4_IOD", "4")
                env.setdefault("Q4_KV_FP16", "1")
                env.setdefault("Q4_PREFILL_B", "256")
                env.setdefault("Q4_EXP_GPU_MIN_M", "32")
                env.setdefault("Q4_ATTN_GPU", "1")
                env.setdefault("OMP_WAIT_POLICY", "ACTIVE")
                if rep_pen > 1.0:
                    env["Q4_REP_PEN"] = f"{rep_pen:.3f}"

                cmd = [
                    state.args.bin,
                    state.args.model,
                    ",".join(str(i) for i in prompt_ids),
                    str(max_tokens),
                    "40",
                    "1",
                    state.args.ple,
                ]
                t0 = time.monotonic()
                t_first = None
                n_gen = 0
                buf = b""
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
                )
                for line in proc.stdout:
                    if line.startswith("TOK "):
                        parts = line.strip().split()
                        tid = int(parts[1])
                        n_gen += 1
                        if t_first is None:
                            t_first = time.monotonic()
                        if tid in (248044, 248046):
                            break
                        buf += state.tok.decode_token_bytes(tid)
                        try:
                            text = buf.decode("utf-8")
                            buf = b""
                        except UnicodeDecodeError:
                            text = ""
                        now = time.monotonic()
                        elapsed = now - t0
                        dec_elapsed = max(now - t_first, 1e-6)
                        tps = (n_gen - 1) / dec_elapsed if n_gen > 1 else n_gen / max(elapsed, 1e-6)
                        if text:
                            try:
                                emit({"type": "tok", "text": text, "gen": n_gen, "elapsed": elapsed, "tps": tps})
                            except BrokenPipeError:
                                pass
                rc = proc.wait()
                if buf:
                    try:
                        emit({
                            "type": "tok",
                            "text": buf.decode("utf-8", errors="replace"),
                            "gen": n_gen,
                            "elapsed": time.monotonic() - t0,
                            "tps": n_gen / max(time.monotonic() - t0, 1e-6),
                        })
                    except BrokenPipeError:
                        pass
                dt = time.monotonic() - t0
                dec_dt = max(time.monotonic() - (t_first or t0), 1e-6)
                tps = (n_gen - 1) / dec_dt if n_gen > 1 else n_gen / max(dt, 1e-6)
                try:
                    emit({"type": "done", "gen": n_gen, "elapsed": dt, "tps": tps, "rc": rc})
                except BrokenPipeError:
                    pass
            except Exception as e:
                sys.stderr.write(f"[q4_web] error: {e}\n")
                sys.stderr.flush()
            finally:
                state.busy = False
                state.lock.release()

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Strata q4lite streaming web UI")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--bin", default="./q4lite_generate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--system", default="You are a helpful, concise assistant.")
    args = ap.parse_args()

    print(f"[q4_web] loading tokenizer {args.tokenizer} ...", flush=True)
    state = AppState(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[q4_web] listening on http://{args.host}:{args.port} (model={args.model})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
