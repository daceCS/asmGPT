# Thin client for the qwen_x86 engine process (token ids over stdin/stdout).
import os, struct, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
END = 0xFFFFFFFF

class Engine:
    def __init__(self, threads=8, layers=24, q8=True):
        st = open(os.path.join(HERE, 'weights.path')).read().strip()
        self.p = subprocess.Popen([os.path.join(HERE, 'qwen_x86'), st, os.path.join(HERE, 'small_q8.bin' if q8 else 'small.bin'),
                                   os.path.join(HERE, 'q8.bin') if q8 else '-', str(threads), str(layers)],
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
    def generate(self, ids, max_new=512, temp=0.7):
        """Feeds ids, yields generated token ids (including a final stop token if one was produced)."""
        self._send(len(ids), *ids, max_new, int(round(temp * 1000)))
        while (t := self._u32()) != END: yield t
    def dump(self, ids):
        self._send(len(ids), *ids, 0, END)
        x = np.frombuffer(self._read(1024 * 4), '<f4'); lg = np.frombuffer(self._read(248320 * 4), '<f4')
        assert self._u32() == END
        return x, lg
    def close(self):
        self.p.stdin.close(); self.p.wait()
