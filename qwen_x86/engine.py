# Thin client for the qwen_x86 engine process (token ids over stdin/stdout).
import os, struct, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
END = 0xFFFFFFFF
STATS, STATS_BIT, REC_LEN = 0xFFFFFFFD, 1 << 30, 368
# cycle counter sections, in the order of the TICK indices in qwen.s
SECTIONS = ['embedding', 'lin: input projections', 'lin: conv + gates', 'lin: delta rule',
            'lin: gated norm + out proj', 'attn: q/k/v projections', 'attn: scores + softmax', 'attn: out proj',
            'mlp', 'norms + residuals', 'output layer', 'sampling']

def parse_stats(b):
    v = struct.unpack('<IIf20I20f12Q24f', b)
    return {'tsc_khz': v[0], 'kept': v[1], 'lse': v[2], 'ids': list(v[3:23]), 'logits': list(v[23:43]),
            'cycles': list(v[43:55]), 'xnorm': list(v[55:79])}

class Engine:
    def __init__(self, threads=8, layers=24, q8=True, batch_threads=None):
        # threads: one-token steps (memory bound); batch_threads: prompt batches (compute bound, default all CPUs)
        st = open(os.path.join(HERE, 'weights.path')).read().strip()
        self.p = subprocess.Popen([os.path.join(HERE, 'qwen_x86'), st, os.path.join(HERE, 'small_q8.bin' if q8 else 'small.bin'),
                                   os.path.join(HERE, 'q8.bin') if q8 else '-', str(threads), str(layers),
                                   str(batch_threads or os.cpu_count() or threads)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    def _send(self, *words): self.p.stdin.write(struct.pack(f'<{len(words)}I', *words))
    def _u32(self):
        b = self.p.stdout.read(4)
        if len(b) < 4: raise RuntimeError('engine exited')
        return struct.unpack('<I', b)[0]
    def _read(self, n):
        b = bytearray()
        while len(b) < n:
            c = self.p.stdout.read(n - len(b))
            if not c: raise RuntimeError('engine exited')
            b += c
        return bytes(b)
    def reset(self):
        self._send(0xFFFFFFFE); assert self._u32() == END
    def generate(self, ids, max_new=512, temp=0.7, stats=False):
        """Feeds ids, yields generated token ids (including a final stop token if one was produced).
        With stats=True yields (id, stats) pairs; stats is the engine's per-token record (see qwen.s)."""
        self._send(len(ids), *ids, max_new, int(round(temp * 1000)) | (STATS_BIT if stats else 0))
        rec = None
        while (t := self._u32()) != END:
            if t == STATS:
                rec = parse_stats(self._read(REC_LEN - 4)); continue
            yield (t, rec) if stats else t
    def dump(self, ids):
        self._send(len(ids), *ids, 0, END)
        x = np.frombuffer(self._read(1024 * 4), '<f4'); lg = np.frombuffer(self._read(248320 * 4), '<f4')
        assert self._u32() == END
        return x, lg
    def close(self):
        self.p.stdin.close(); self.p.wait()
