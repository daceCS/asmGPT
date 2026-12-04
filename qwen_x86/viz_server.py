# Web interface for the x86-64 assembly Qwen engine: chat plus a live per-token breakdown
# (candidates, cycle timings, hidden-state norms), the model's parameters and the assembly source.
# usage: ../.venv/bin/python viz_server.py [host] [port]      (default 100.114.238.117 8002)
import json, math, os, re, struct, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from transformers import AutoTokenizer
from engine import Engine, SECTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = sys.argv[1] if len(sys.argv) > 1 else '100.114.238.117'
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8002
THREADS, CTX = 4, 4096
TURN = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-0.8B')
STOP = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}
eng = Engine(threads=THREADS, q8=True)
lock = threading.Lock()   # shortcut: one shared conversation and one generation at a time; per-user engines if multi-user
conv = {'used': 0, 'first': True}

# ---------------------------------------------------------------- static model description
def model_info():
    st = open(os.path.join(HERE, 'weights.path')).read().strip()
    with open(st, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; meta = json.loads(f.read(n))
    meta.pop('__metadata__', None)
    count = lambda shape: math.prod(shape)
    P = 'model.language_model.'
    unused = {'vision encoder (images, not used here)': 0, 'multi-token-prediction head (not used here)': 0}
    for k, v in meta.items():
        if k.startswith('model.visual.'): unused['vision encoder (images, not used here)'] += count(v['shape'])
        elif k.startswith('mtp.'): unused['multi-token-prediction head (not used here)'] += count(v['shape'])
    layers = []
    for l in range(24):
        kind = 'full attention' if l % 4 == 3 else 'linear attention'
        tensors = []
        for k, v in sorted(meta.items()):
            if k.startswith(f'{P}layers.{l}.'):
                name = k[len(f'{P}layers.{l}.'):]
                c = count(v['shape']); big = len(v['shape']) == 2
                tensors.append({'name': name, 'shape': v['shape'], 'params': c, 'dtype': v['dtype'],
                                'bf16_bytes': 2 * c, 'int8_bytes': int(c * 1.125) if big else 4 * c})
        state = (f'KV cache: 2 kv heads x 256 dims x (key + value) x 4 bytes = 4 KB per token' if l % 4 == 3 else
                 'recurrent state: 16 heads x 128 x 128 floats = 1 MB (fixed, any context length) + conv state 72 KB')
        layers.append({'index': l, 'kind': kind, 'params': sum(t['params'] for t in tensors), 'tensors': tensors, 'state': state})
    emb = count(meta[P + 'embed_tokens.weight']['shape'])
    text_total = emb + sum(L['params'] for L in layers) + count(meta[P + 'norm.weight']['shape'])
    cfg = {'hidden size': 1024, 'layers': '24 (18 linear attention + 6 full attention, pattern 3:1)',
           'vocabulary': 248320, 'MLP size': 3584, 'full attention': '8 query heads, 2 key/value heads, head dim 256, rotary on 64 dims',
           'linear attention': '16 heads, key/value dim 128, conv kernel 4 (gated delta rule)',
           'context (this engine)': CTX, 'tied embeddings': 'yes (input embedding = output layer)'}
    return {'config': cfg, 'embedding_params': emb, 'text_params': text_total, 'unused': unused, 'layers': layers,
            'bytes_per_token_int8': os.path.getsize(os.path.join(HERE, 'q8.bin')),
            'threads': THREADS}

# ---------------------------------------------------------------- assembly source and what each part does
ROUTINES = {
    'vexp': 'exp() on 8 floats at once: range reduction to 2^n and a degree-6 polynomial (cephes).',
    'vsigm': 'sigmoid(x) = 1 / (1 + exp(-x)) on 8 floats.',
    'silu_buf': 'SiLU activation x*sigmoid(x) over a buffer, in place.',
    'sigm_buf': 'sigmoid over a buffer, in place.',
    'rmsnorm': 'RMSNorm: scale a vector by 1/sqrt(mean(x^2)+eps), then by the learned per-channel gain.',
    'l2n': 'L2-normalises one 128-dim query or key head (linear attention).',
    'vadd': 'Residual connection: x += layer output.',
    'rope': 'Rotary position embedding on the first 64 of 256 dims of a query/key head.',
    'mv_range': 'Picks the kernel for the weight format; bf16 (exact mode) runs the one-token kernel once per token.',
    'mv_bf16': 'Matrix x vector with bf16 weights, 4 rows at a time (exact mode).',
    'quant16': 'Before a one-token int8 matrix: the input vector becomes int16 with one scale per 32 values, so the kernel can multiply in integers.',
    'mv_q8v': 'One token, int8 weights: int8 x int16 products summed as integers per block of 32 (vpmaddwd), then scaled. 4 rows at a time. Most of the decode time is spent here.',
    'mv_q8n': 'A batch of tokens (prompt), int8 weights: each row pair is decoded to floats once, then used for every token of the batch, 6 at a time.',
    'quant8p': 'Before the 4-bit output-layer scan: the input vector as int8, in the nibble order of the 4-bit format.',
    'mv_q4': 'Output-layer scan with the 4-bit copy of the vocabulary (vpmaddubsw on the nibbles); only picks candidates.',
    'mv_part': 'Each thread claims chunks of the job (cmpxchg on generation + next item) until none are left.',
    'parallel': 'Starts a job on the thread pool: publishes it, wakes sleeping threads (futex), does its own share, waits until every item is done.',
    'matvec': 'Starts a matrix job (all tokens of the batch) on the thread pool.',
    'worker': 'Worker thread loop: spin briefly for a new job, otherwise sleep on a futex.',
    'mlp': 'SwiGLU feed-forward: down( silu(gate(h)) * up(h) ), 1024 -> 3584 -> 1024.',
    'attn_layer': 'Full-attention layer: q/k/v projections, q/k norms, rotary, KV cache write, 8 heads, sigmoid output gate, output projection.',
    'attn_job': 'Attention for every (token, head) pair of the batch, spread over the threads.',
    'attn_head': 'One attention head: scores against every cached key, softmax, weighted sum of cached values.',
    'lin_layer': 'Linear-attention (gated delta net) layer: projections, causal conv (kernel 4), gates beta and decay, 16 heads, gated norm, output projection.',
    'delta_job': 'The 16 delta-rule heads of a layer, spread over the threads.',
    'delta_head': 'Gated delta rule for one head in one pass over the 128x128 state S: the previous token\'s update k delta^T is applied while S streams through (S = decay (S + kp dp^T)), then kv = S^T k, delta = beta (v - kv), out = S^T q + delta (k.q).',
    'stepn': 'Runs a batch of tokens through the model: embedding lookup, 24 layers, and for the last token the final norm and output layer.',
    'lm_head': 'Output layer: scan the 248,320 tokens with the 4-bit copy, keep the best 128, score those exactly with int8.',
    'topk': 'Keeps the 128 largest logits (SIMD compare against the current 128th, insertion for the few that pass).',
    'rescore': 'Exact int8 logits for the 128 candidates.',
    'sample': 'Picks the next token: greedy, or temperature + top-k 20 + top-p 0.8.',
    'sample_core': 'Top-20 among the 128 candidates (insertion into a sorted list), then the sampling itself.',
    'stats_fill': 'Stats for this web page: copies the top-20 candidates and computes logsumexp for true probabilities.',
    'read_full': 'Reads a request from the Python side (stdin).',
    'write_all': 'Sends token ids / stats to the Python side (stdout).',
    'mapfile': 'Memory-maps a weight file (open, fstat, mmap): weights are read in place, never copied.',
    '_start': 'Program entry: maps the weights, builds the pointer table, starts worker threads, calibrates the cycle counter, serves requests.',
}
SECTION_ROUTINES = [['stepn'], ['matvec', 'quant16', 'mv_q8v', 'mv_part', 'worker'], ['lin_layer', 'silu_buf', 'l2n', 'vexp'],
                    ['delta_job', 'delta_head', 'parallel'], ['lin_layer', 'rmsnorm', 'mv_q8v'], ['attn_layer', 'mv_q8v'],
                    ['attn_layer', 'attn_job', 'attn_head', 'rope', 'vexp'], ['attn_layer', 'mv_q8v'], ['mlp', 'silu_buf', 'mv_q8v'],
                    ['rmsnorm', 'vadd'], ['lm_head', 'quant8p', 'mv_q4', 'topk', 'rescore'], ['sample', 'sample_core', 'stats_fill']]

def source_info():
    lines = open(os.path.join(HERE, 'qwen.s')).read().split('\n')
    starts = []
    for i, ln in enumerate(lines):
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*):', ln)
        if m and m.group(1) in ROUTINES:
            j = i
            while j > 0 and lines[j - 1].startswith('#'): j -= 1    # include the comment block above
            starts.append((m.group(1), j))
    out = []
    for k, (name, s) in enumerate(starts):
        e = starts[k + 1][1] - 1 if k + 1 < len(starts) else len(lines) - 1
        out.append({'name': name, 'start': s + 1, 'end': e + 1, 'about': ROUTINES[name]})
    return {'source': '\n'.join(lines), 'routines': out, 'sections': SECTIONS, 'section_routines': SECTION_ROUTINES}

INFO = json.dumps({'model': model_info(), 'asm': source_info()}).encode()
PAGE = os.path.join(HERE, 'viz.html')

def show(t):  # token text with visible whitespace, for the candidate list
    s = tok.decode([t])
    return s if s.strip() else s.replace(' ', '␣').replace('\n', '↵') or '∅'

# ---------------------------------------------------------------- generation
def chat_events(msg, temp):
    text = ('' if conv['first'] else '<|im_end|>\n') + TURN.format(msg)
    ids = tok(text, add_special_tokens=False)['input_ids']
    reset = False
    if conv['used'] + len(ids) + 512 > CTX:
        eng.reset(); conv['used'] = 0; reset = True
        ids = tok(TURN.format(msg), add_special_tokens=False)['input_ids']
    conv['first'] = False
    yield {'type': 'start', 'prompt_tokens': len(ids), 'context_used': conv['used'], 'reset': reset,
           'prompt_pieces': [tok.decode([i]) for i in ids]}
    out, shown, t0, t1, n = [], '', time.time(), None, 0
    for t, s in eng.generate(ids, max_new=min(1024, CTX - conv['used'] - len(ids) - 1), temp=temp, stats=True):
        now = time.time()
        if t1 is None: t1 = now
        khz = s['tsc_khz']; lg = s['logits']; kept = s['kept']
        w = [math.exp((l - lg[0]) / temp) if temp > 0 and j < kept else 0.0 for j, l in enumerate(lg)]
        if temp <= 0: w = [1.0] + [0.0] * 19
        tw = sum(w)
        cands = [{'id': i, 'text': show(i), 'logit': l, 'p': math.exp(l - s['lse']), 'p_sample': wj / tw, 'kept': j < kept}
                 for j, (i, l, wj) in enumerate(zip(s['ids'], lg, w))]
        piece = ''
        if t not in STOP:
            out.append(t); d = tok.decode(out)
            if not d.endswith('�'): piece, shown = d[len(shown):], d
        n += 1
        yield {'type': 'token', 'id': t, 'piece': piece, 'stop': t in STOP, 'index': n - 1,
               'pos': conv['used'] + len(ids) + n - 1, 'token': show(t),
               'stats': {'candidates': cands, 'kept': kept, 'temp': temp, 'prefill_step': n == 1,
                         'us': [c / khz * 1000 for c in s['cycles']], 'xnorm': s['xnorm']}}
    t2 = time.time(); t1 = t1 or t2
    conv['used'] += len(ids) + len(out)
    yield {'type': 'done', 'tokens': len(out), 'first_token_s': t1 - t0,
           'tok_per_s': (n - 1) / (t2 - t1) if n > 1 else 0, 'context_used': conv['used']}

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == '/': self._send(200, open(PAGE, 'rb').read(), 'text/html; charset=utf-8')
        elif self.path == '/api/info': self._send(200, INFO, 'application/json')
        else: self._send(404, b'not found', 'text/plain')

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        except ValueError:
            return self._send(400, b'bad json', 'text/plain')
        if self.path == '/api/reset':
            with lock: eng.reset(); conv.update(used=0, first=True)
            return self._send(200, b'{}', 'application/json')
        if self.path != '/api/chat': return self._send(404, b'not found', 'text/plain')
        msg = str(req.get('message', '')).strip()[:4000]
        try: temp = min(max(float(req.get('temperature', 0.7)), 0.0), 2.0)
        except (TypeError, ValueError): temp = 0.7
        if not msg: return self._send(400, b'empty message', 'text/plain')
        if not lock.acquire(blocking=False): return self._send(409, b'busy: another reply is being generated', 'text/plain')
        try:
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            gen = chat_events(msg, temp)
            for ev in gen:
                try:
                    self.wfile.write(b'data: ' + json.dumps(ev).encode() + b'\n\n'); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    for _ in gen: pass   # browser left: finish the reply so the engine stays in sync
                    break
        finally:
            lock.release()

    def log_message(self, *a): pass

if __name__ == '__main__':
    print(f'serving on http://{HOST}:{PORT}', flush=True)
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
