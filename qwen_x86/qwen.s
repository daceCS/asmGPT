# ============================================================================
# qwen.s - Qwen3.5-0.8B text inference engine in x86-64 assembly (GNU as, Intel syntax)
# Linux, raw syscalls, no libc. AVX2 + FMA, multithreaded matrix-vector products.
# Weights: bf16 matrices are used in place from the mmapped safetensors file; small.bin
# (from convert.py) holds the pointer table and small fp32 tensors.
#
# usage: qwen_x86 <model.safetensors> <small.bin | small_q8.bin> <q8.bin | -> [threads=8] [layers=24]
# With q8.bin the matrices are int8 with one fp32 scale per 32 weights (convert_q8.py).
# stdin/stdout protocol (little-endian uint32):
#   request : n, ids[n], max_new, temp_milli     (temp_milli 0 = greedy, 0xFFFFFFFF = dump)
#             n = 0xFFFFFFFE resets the conversation (reply: 0xFFFFFFFF)
#   reply   : generated ids streamed one by one, then 0xFFFFFFFF.
#             dump: x (1024 f32, before final norm) + logits (248320 f32), then 0xFFFFFFFF.
# Stop tokens (<|im_end|>, <|endoftext|>) are sent but not fed into the model.
# Calling convention inside: rbx, rbp, r12-r15 are callee-saved; everything else clobbered.
# ============================================================================
        .intel_syntax noprefix
        .equ D, 1024
        .equ NV, 248320
        .equ FF, 3584
        .equ CTX, 4096
        .equ NSLOT, 8 + 24*16
        .equ NTMAX, 32
        .equ STK, 65536
        .equ LIN_STATE, 16*128*128*4      # bytes of recurrent state per linear layer
        .equ CONV_STATE, 3*6144*4
        .equ KV_LAYER, CTX*512*4          # bytes of k (or v) cache per full-attention layer
        .equ TOK_IM_END, 248046
        .equ TOK_EOT, 248044

        .section .rodata
        .balign 4
c_one:   .float 1.0
c_eps6:  .float 0.000001
c_qscale:.float 0.08838834764831845      # 1/sqrt(128)
c_ascale:.float 0.0625                   # 1/sqrt(256)
c_neg:   .float -1.0e30
c_20:    .float 20.0
c_topp:  .float 0.8
c_2m24:  .float 5.9604645e-8
c_exphi: .float 88.3762626647949
c_explo: .float -88.3762626647949
c_log2e: .float 1.44269504088896341
c_half:  .float 0.5
c_C1:    .float 0.693359375
c_C2:    .float -2.12194440e-4
c_p0:    .float 1.9875691500e-4
c_p1:    .float 1.3981999507e-3
c_p2:    .float 8.3334519073e-3
c_p3:    .float 4.1665795894e-2
c_p4:    .float 1.6666665459e-1
c_p5:    .float 5.0000001201e-1
c_i127:  .long 127
c_1000:  .float 1000.0
end_marker: .long 0xFFFFFFFF

        .section .bss
        .balign 64
slots:   .skip NSLOT*8
x:       .skip D*4
h:       .skip D*4
tmp:     .skip D*4
pqkv:    .skip 6144*4        # linear: conv'd q|k|v ; full: q+gate (4096)
pz:      .skip 2048*4
pk:      .skip 512*4
pv:      .skip 512*4
pb:      .skip 64
pa:      .skip 64
qn:      .skip 2048*4
ao:      .skip 2048*4
kvm:     .skip 128*4
mg:      .skip FF*4
mu:      .skip FF*4
ropec:   .skip 32*4
ropes:   .skip 32*4
scores:  .skip (CTX+8)*4
topv:    .skip 32*4
topi:    .skip 32*4
logits:  .skip NV*4
kcache:  .skip 6*KV_LAYER
vcache:  .skip 6*KV_LAYER
dstate:  .skip 18*LIN_STATE
cstate:  .skip 18*CONV_STATE
stacks:  .skip NTMAX*STK
ids:     .skip CTX*4
st_base: .skip 8
sm_base: .skip 8
q8_base: .skip 8
quant:   .skip 4
statbuf: .skip 256
job_x:   .skip 8
job_w:   .skip 8
job_in:  .skip 8
job_y:   .skip 8
job_rows:.skip 8
rng:     .skip 8
g_pos:   .skip 4
nthreads:.skip 4
nlayers: .skip 4
temp:    .skip 4
inv_temp:.skip 4
req_n:   .skip 4
req_max: .skip 4
req_temp:.skip 4
tokbuf:  .skip 4
fscratch:.skip 8
        .balign 64
job_gen: .skip 64            # futex word, own cache line
job_done:.skip 64
job_next:.skip 64
job_chunk:.skip 4
sleepers:.skip 64

        .macro HSUM                       # xmm0 = sum of the 8 lanes of ymm0 (clobbers xmm1)
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vhaddps xmm0, xmm0, xmm0
        vhaddps xmm0, xmm0, xmm0
        .endm

        .macro MATVEC xin, wslot, nin, nrows, yout   # wslot: memory operand holding the matrix pointer
        lea rdi, [rip+\xin]
        mov rsi, \wslot
        mov edx, \nin
        mov ecx, \nrows
        lea r8, [rip+\yout]
        call matvec
        .endm

        .macro QROW ptr, acc, row         # block of 32: ymm\acc = w*x, then ymm\row += ymm\acc * scale
        vpmovsxbd ymm12, [\ptr+rdi]
        vcvtdq2ps ymm12, ymm12
        vmulps ymm\acc, ymm12, ymm8
        vpmovsxbd ymm12, [\ptr+rdi+8]
        vcvtdq2ps ymm12, ymm12
        vfmadd231ps ymm\acc, ymm12, ymm9
        vpmovsxbd ymm12, [\ptr+rdi+16]
        vcvtdq2ps ymm12, ymm12
        vfmadd231ps ymm\acc, ymm12, ymm10
        vpmovsxbd ymm12, [\ptr+rdi+24]
        vcvtdq2ps ymm12, ymm12
        vfmadd231ps ymm\acc, ymm12, ymm11
        vbroadcastss ymm13, [rsi+\row*4]
        vfmadd231ps ymm\row, ymm\acc, ymm13
        .endm

        .text
        .globl _start

# ---------------------------------------------------------------------------- math helpers
# vexp: ymm0 = exp(ymm0) (cephes polynomial, ~1 ulp). Clobbers ymm1-ymm3.
vexp:   vbroadcastss ymm1, [rip+c_exphi]
        vminps ymm0, ymm0, ymm1
        vbroadcastss ymm1, [rip+c_explo]
        vmaxps ymm0, ymm0, ymm1
        vbroadcastss ymm1, [rip+c_log2e]
        vbroadcastss ymm2, [rip+c_half]
        vfmadd213ps ymm1, ymm0, ymm2
        vroundps ymm1, ymm1, 1
        vbroadcastss ymm2, [rip+c_C1]
        vfnmadd231ps ymm0, ymm1, ymm2
        vbroadcastss ymm2, [rip+c_C2]
        vfnmadd231ps ymm0, ymm1, ymm2
        vbroadcastss ymm2, [rip+c_p0]
        vbroadcastss ymm3, [rip+c_p1]
        vfmadd213ps ymm2, ymm0, ymm3
        vbroadcastss ymm3, [rip+c_p2]
        vfmadd213ps ymm2, ymm0, ymm3
        vbroadcastss ymm3, [rip+c_p3]
        vfmadd213ps ymm2, ymm0, ymm3
        vbroadcastss ymm3, [rip+c_p4]
        vfmadd213ps ymm2, ymm0, ymm3
        vbroadcastss ymm3, [rip+c_p5]
        vfmadd213ps ymm2, ymm0, ymm3
        vmulps ymm3, ymm0, ymm0
        vfmadd213ps ymm2, ymm3, ymm0
        vbroadcastss ymm3, [rip+c_one]
        vaddps ymm2, ymm2, ymm3
        vcvttps2dq ymm1, ymm1
        vpbroadcastd ymm3, [rip+c_i127]
        vpaddd ymm1, ymm1, ymm3
        vpslld ymm1, ymm1, 23
        vmulps ymm0, ymm2, ymm1
        ret

# vsigm: ymm0 = 1/(1+exp(-ymm0)). Clobbers ymm1-ymm4.
vsigm:  vxorps ymm4, ymm4, ymm4
        vsubps ymm0, ymm4, ymm0
        call vexp
        vbroadcastss ymm4, [rip+c_one]
        vaddps ymm0, ymm0, ymm4
        vdivps ymm0, ymm4, ymm0
        ret

# silu_buf(rdi=ptr, ecx=n): in place x*sigmoid(x)
silu_buf:
        xor eax, eax
1:      vmovups ymm5, [rdi+rax*4]
        vmovaps ymm0, ymm5
        call vsigm
        vmulps ymm0, ymm0, ymm5
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, ecx
        jb 1b
        ret

# sigm_buf(rdi=ptr, ecx=n): in place sigmoid
sigm_buf:
        xor eax, eax
1:      vmovups ymm0, [rdi+rax*4]
        call vsigm
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, ecx
        jb 1b
        ret

# rmsnorm(rdi=src, rsi=dst, rdx=gain, ecx=n): dst = src*rsqrt(mean(src^2)+1e-6)*gain
rmsnorm:
        vxorps ymm0, ymm0, ymm0
        xor eax, eax
1:      vmovups ymm1, [rdi+rax*4]
        vfmadd231ps ymm0, ymm1, ymm1
        add eax, 8
        cmp eax, ecx
        jb 1b
        HSUM
        vcvtsi2ss xmm1, xmm1, ecx
        vdivss xmm0, xmm0, xmm1
        vaddss xmm0, xmm0, [rip+c_eps6]
        vsqrtss xmm0, xmm0, xmm0
        vmovss xmm1, [rip+c_one]
        vdivss xmm0, xmm1, xmm0
        vbroadcastss ymm2, xmm0
        xor eax, eax
2:      vmulps ymm1, ymm2, [rdi+rax*4]
        vmulps ymm1, ymm1, [rdx+rax*4]
        vmovups [rsi+rax*4], ymm1
        add eax, 8
        cmp eax, ecx
        jb 2b
        ret

# l2n(rdi=ptr to 128 floats, rsi=ptr to extra scale): x *= scale/sqrt(sum(x^2)+1e-6)
l2n:    vxorps ymm0, ymm0, ymm0
        xor eax, eax
1:      vmovups ymm1, [rdi+rax*4]
        vfmadd231ps ymm0, ymm1, ymm1
        add eax, 8
        cmp eax, 128
        jb 1b
        HSUM
        vaddss xmm0, xmm0, [rip+c_eps6]
        vsqrtss xmm0, xmm0, xmm0
        vmovss xmm1, [rsi]
        vdivss xmm0, xmm1, xmm0
        vbroadcastss ymm2, xmm0
        xor eax, eax
2:      vmulps ymm1, ymm2, [rdi+rax*4]
        vmovups [rdi+rax*4], ymm1
        add eax, 8
        cmp eax, 128
        jb 2b
        ret

# vadd(rdi += rsi), ecx = n
vadd:   xor eax, eax
1:      vmovups ymm0, [rdi+rax*4]
        vaddps ymm0, ymm0, [rsi+rax*4]
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, ecx
        jb 1b
        ret

# rope(rdi = one head of 256 floats): rotate dims 0..63 with ropec/ropes (rotate_half layout)
rope:   xor eax, eax
        lea rsi, [rip+ropec]
        lea rdx, [rip+ropes]
1:      vmovups ymm0, [rdi+rax*4]            # x1
        vmovups ymm1, [rdi+rax*4+128]        # x2
        vmovups ymm2, [rsi+rax*4]            # cos
        vmovups ymm3, [rdx+rax*4]            # sin
        vmulps ymm4, ymm0, ymm2
        vfnmadd231ps ymm4, ymm1, ymm3        # x1*c - x2*s
        vmulps ymm5, ymm1, ymm2
        vfmadd231ps ymm5, ymm0, ymm3         # x2*c + x1*s
        vmovups [rdi+rax*4], ymm4
        vmovups [rdi+rax*4+128], ymm5
        add eax, 8
        cmp eax, 32
        jb 1b
        ret

# ---------------------------------------------------------------------------- matvec (bf16 weights)
# mv_range(edi=r0, esi=r1): job_y[r] = sum_i job_x[i]*W[r][i] for rows r0..r1 (multiples of 4)
mv_range:
        cmp dword ptr [rip+quant], 0
        jne mv_q8
        push rbx
        push r12
        push r13
        mov r8, [rip+job_x]
        mov r9, [rip+job_w]
        mov r10, [rip+job_in]
        mov r11, [rip+job_y]
        lea rbx, [r10*2]                     # row bytes
        mov r12d, edi
mr_row: cmp r12d, esi
        jae mr_done
        mov eax, r12d
        imul rax, rbx
        add rax, r9
        lea rcx, [rax+rbx]
        lea rdx, [rcx+rbx]
        lea r13, [rdx+rbx]
        vxorps ymm0, ymm0, ymm0
        vxorps ymm1, ymm1, ymm1
        vxorps ymm2, ymm2, ymm2
        vxorps ymm3, ymm3, ymm3
        vxorps ymm4, ymm4, ymm4
        vxorps ymm5, ymm5, ymm5
        vxorps ymm6, ymm6, ymm6
        vxorps ymm7, ymm7, ymm7
        xor edi, edi
mr_i:   vmovups ymm8, [r8+rdi*4]
        vmovups ymm9, [r8+rdi*4+32]
        vpmovzxwd ymm10, [rax+rdi*2]
        vpslld ymm10, ymm10, 16
        vfmadd231ps ymm0, ymm10, ymm8
        vpmovzxwd ymm11, [rax+rdi*2+16]
        vpslld ymm11, ymm11, 16
        vfmadd231ps ymm1, ymm11, ymm9
        vpmovzxwd ymm10, [rcx+rdi*2]
        vpslld ymm10, ymm10, 16
        vfmadd231ps ymm2, ymm10, ymm8
        vpmovzxwd ymm11, [rcx+rdi*2+16]
        vpslld ymm11, ymm11, 16
        vfmadd231ps ymm3, ymm11, ymm9
        vpmovzxwd ymm10, [rdx+rdi*2]
        vpslld ymm10, ymm10, 16
        vfmadd231ps ymm4, ymm10, ymm8
        vpmovzxwd ymm11, [rdx+rdi*2+16]
        vpslld ymm11, ymm11, 16
        vfmadd231ps ymm5, ymm11, ymm9
        vpmovzxwd ymm10, [r13+rdi*2]
        vpslld ymm10, ymm10, 16
        vfmadd231ps ymm6, ymm10, ymm8
        vpmovzxwd ymm11, [r13+rdi*2+16]
        vpslld ymm11, ymm11, 16
        vfmadd231ps ymm7, ymm11, ymm9
        add edi, 16
        cmp edi, r10d
        jb mr_i
        vaddps ymm0, ymm0, ymm1
        vaddps ymm2, ymm2, ymm3
        vaddps ymm4, ymm4, ymm5
        vaddps ymm6, ymm6, ymm7
        vhaddps ymm0, ymm0, ymm2
        vhaddps ymm4, ymm4, ymm6
        vhaddps ymm0, ymm0, ymm4
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vmovups [r11+r12*4], xmm0
        add r12d, 4
        jmp mr_row
mr_done:pop r13
        pop r12
        pop rbx
        ret

# mv_q8(edi=r0, esi=r1): int8 version of mv_range. W = int8 [rows][in], followed by the
# scales as [rows/4][in/32][4] fp32 (one scale per row per block of 32).
mv_q8:  push rbx
        push r12
        push r13
        push r14
        push r15
        mov r8, [rip+job_x]
        mov r9, [rip+job_w]
        mov r10, [rip+job_in]
        mov r11, [rip+job_y]
        mov rax, [rip+job_rows]
        imul rax, r10
        lea r14, [r9+rax]                    # scales
        mov rbx, r10
        shr rbx, 1                           # scale bytes per 4-row group = in/32*16 = in/2
        mov r15d, esi
        mov r12d, edi
mq_row: cmp r12d, r15d
        jae mq_done
        mov eax, r12d
        imul rax, r10
        add rax, r9
        lea rcx, [rax+r10]
        lea rdx, [rcx+r10]
        lea r13, [rdx+r10]
        mov esi, r12d
        shr esi, 2
        imul rsi, rbx
        add rsi, r14
        vxorps ymm0, ymm0, ymm0
        vxorps ymm1, ymm1, ymm1
        vxorps ymm2, ymm2, ymm2
        vxorps ymm3, ymm3, ymm3
        xor edi, edi
mq_b:   vmovups ymm8, [r8+rdi*4]
        vmovups ymm9, [r8+rdi*4+32]
        vmovups ymm10, [r8+rdi*4+64]
        vmovups ymm11, [r8+rdi*4+96]
        QROW rax, 4, 0
        QROW rcx, 5, 1
        QROW rdx, 6, 2
        QROW r13, 7, 3
        add rsi, 16
        add edi, 32
        cmp edi, r10d
        jb mq_b
        vhaddps ymm0, ymm0, ymm1
        vhaddps ymm2, ymm2, ymm3
        vhaddps ymm0, ymm0, ymm2
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vmovups [r11+r12*4], xmm0
        add r12d, 4
        jmp mq_row
mq_done:pop r15
        pop r14
        pop r13
        pop r12
        pop rbx
        ret

# mv_part: grab chunks of rows from the shared counter until the job is done (work stealing,
# so a descheduled thread on a busy machine does not hold everyone up)
mv_part:
        push rbx
1:      mov ebx, [rip+job_chunk]
        mov eax, ebx
        lock xadd [rip+job_next], eax        # eax = first row of our chunk
        mov rcx, [rip+job_rows]
        cmp eax, ecx
        jae 2f
        mov edi, eax
        lea esi, [rax+rbx]
        cmp esi, ecx
        cmova esi, ecx
        call mv_range
        jmp 1b
2:      pop rbx
        ret

# matvec(rdi=x f32, rsi=W bf16 [rows][in], edx=in (mult. of 16), ecx=rows (mult. of 4), r8=y f32)
matvec: mov [rip+job_x], rdi
        mov [rip+job_w], rsi
        mov [rip+job_in], rdx
        mov [rip+job_y], r8
        mov [rip+job_rows], rcx
        cmp ecx, 256
        jb mv_single
        mov eax, [rip+nthreads]
        cmp eax, 1
        je mv_single
        mov ecx, eax                         # chunk = rows / (4 * threads), multiple of 4, >= 16
        shl ecx, 2
        mov eax, [rip+job_rows]
        xor edx, edx
        div ecx
        and eax, -4
        cmp eax, 16
        jae 4f
        mov eax, 16
4:      mov [rip+job_chunk], eax
        mov dword ptr [rip+job_next], 0
        mov eax, [rip+nthreads]
        dec eax
        mov [rip+job_done], eax
        lock inc dword ptr [rip+job_gen]
        cmp dword ptr [rip+sleepers], 0
        je 1f
        mov eax, 202                         # futex(job_gen, FUTEX_WAKE_PRIVATE, INT_MAX)
        lea rdi, [rip+job_gen]
        mov esi, 129
        mov edx, 0x7fffffff
        syscall
1:      xor edi, edi
        call mv_part
2:      cmp dword ptr [rip+job_done], 0
        je 3f
        pause
        jmp 2b
3:      ret
mv_single:
        xor edi, edi
        mov esi, ecx
        jmp mv_range

# worker thread: rbx = thread id. Spins briefly for a new job, then sleeps on the futex.
worker: xor r15d, r15d                       # last job generation seen
wk_loop:mov ecx, 65536
wk_spin:mov eax, [rip+job_gen]
        cmp eax, r15d
        jne wk_go
        pause
        dec ecx
        jnz wk_spin
        lock inc dword ptr [rip+sleepers]
        mov eax, 202                         # futex(job_gen, FUTEX_WAIT_PRIVATE, r15d, NULL)
        lea rdi, [rip+job_gen]
        mov esi, 128
        mov edx, r15d
        xor r10d, r10d
        syscall
        lock dec dword ptr [rip+sleepers]
        jmp wk_loop
wk_go:  mov r15d, eax
        call mv_part
        lock dec dword ptr [rip+job_done]
        jmp wk_loop

# ---------------------------------------------------------------------------- layers
# mlp: rbp = layer slot row. h -> tmp
mlp:    MATVEC h, [rbp+2*8], D, FF, mg
        MATVEC h, [rbp+3*8], D, FF, mu
        lea rdi, [rip+mg]
        mov ecx, FF
        call silu_buf
        lea rdi, [rip+mg]
        lea rsi, [rip+mu]
        xor eax, eax
1:      vmovups ymm0, [rdi+rax*4]
        vmulps ymm0, ymm0, [rsi+rax*4]
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, FF
        jb 1b
        MATVEC mg, [rbp+4*8], FF, D, tmp
        ret

# attn_layer: rbp = slot row, r12d = pos, ebx = full-attention layer index. h -> tmp
attn_layer:
        push r13
        push r14
        MATVEC h, [rbp+5*8], D, 4096, pqkv
        MATVEC h, [rbp+6*8], D, 512, pk
        MATVEC h, [rbp+7*8], D, 512, pv
        xor r13d, r13d                       # q heads: norm + rope
1:      mov eax, r13d
        shl eax, 11
        lea rdi, [rip+pqkv]
        add rdi, rax
        mov eax, r13d
        shl eax, 10
        lea rsi, [rip+qn]
        add rsi, rax
        mov r14, rsi
        mov rdx, [rbp+9*8]
        mov ecx, 256
        call rmsnorm
        mov rdi, r14
        call rope
        inc r13d
        cmp r13d, 8
        jb 1b
        xor r13d, r13d                       # k heads: norm + rope (in place)
2:      mov eax, r13d
        shl eax, 10
        lea rdi, [rip+pk]
        add rdi, rax
        mov r14, rdi
        mov rsi, rdi
        mov rdx, [rbp+10*8]
        mov ecx, 256
        call rmsnorm
        mov rdi, r14
        call rope
        inc r13d
        cmp r13d, 2
        jb 2b
        mov eax, ebx                         # r14 = byte offset of this position in the caches
        imul rax, rax, KV_LAYER
        mov ecx, r12d
        shl rcx, 11
        add rax, rcx
        mov r14, rax
        lea rsi, [rip+pk]
        lea rdi, [rip+kcache]
        add rdi, r14
        lea rdx, [rip+pv]
        lea r8, [rip+vcache]
        add r8, r14
        xor eax, eax
3:      vmovups ymm0, [rsi+rax*4]
        vmovups [rdi+rax*4], ymm0
        vmovups ymm0, [rdx+rax*4]
        vmovups [r8+rax*4], ymm0
        add eax, 8
        cmp eax, 512
        jb 3b
        xor r13d, r13d
4:      call attn_head
        inc r13d
        cmp r13d, 8
        jb 4b
        xor r13d, r13d                       # output gate: ao *= sigmoid(gate)
5:      mov eax, r13d
        shl eax, 11
        lea rdi, [rip+pqkv+1024]
        add rdi, rax
        mov r14, rdi
        mov ecx, 256
        call sigm_buf
        mov eax, r13d
        shl eax, 10
        lea rdi, [rip+ao]
        add rdi, rax
        xor eax, eax
6:      vmovups ymm0, [rdi+rax*4]
        vmulps ymm0, ymm0, [r14+rax*4]
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, 256
        jb 6b
        inc r13d
        cmp r13d, 8
        jb 5b
        MATVEC ao, [rbp+8*8], 2048, D, tmp
        pop r14
        pop r13
        ret

# attn_head: r13d = q head, ebx = layer index, r12d = pos. Writes ao[head*256 ..]
attn_head:
        mov eax, r13d
        shl eax, 10
        lea rsi, [rip+qn]
        add rsi, rax                         # q
        mov eax, ebx
        imul rax, rax, KV_LAYER
        mov ecx, r13d
        shr ecx, 2                           # kv head = q head / 4
        shl ecx, 10
        add rax, rcx
        mov r9, rax                          # offset of kv head inside cache rows
        lea rdi, [rip+kcache]
        add rdi, r9
        lea r8, [rip+scores]
        vbroadcastss xmm12, [rip+c_neg]
        xor ecx, ecx
ah_s:   vxorps ymm0, ymm0, ymm0
        vxorps ymm1, ymm1, ymm1
        vxorps ymm2, ymm2, ymm2
        vxorps ymm3, ymm3, ymm3
        xor eax, eax
ah_d:   vmovups ymm4, [rsi+rax]
        vfmadd231ps ymm0, ymm4, [rdi+rax]
        vmovups ymm5, [rsi+rax+32]
        vfmadd231ps ymm1, ymm5, [rdi+rax+32]
        vmovups ymm4, [rsi+rax+64]
        vfmadd231ps ymm2, ymm4, [rdi+rax+64]
        vmovups ymm5, [rsi+rax+96]
        vfmadd231ps ymm3, ymm5, [rdi+rax+96]
        add eax, 128
        cmp eax, 1024
        jb ah_d
        vaddps ymm0, ymm0, ymm1
        vaddps ymm2, ymm2, ymm3
        vaddps ymm0, ymm0, ymm2
        HSUM
        vmulss xmm0, xmm0, [rip+c_ascale]
        vmovss [r8+rcx*4], xmm0
        vmaxss xmm12, xmm12, xmm0
        add rdi, 2048
        inc ecx
        cmp ecx, r12d
        jbe ah_s
        lea eax, [r12+8]                     # pad scores to a multiple of 8
        and eax, -8
        vmovss xmm3, [rip+c_neg]
ah_p:   cmp ecx, eax
        jae ah_pd
        vmovss [r8+rcx*4], xmm3
        inc ecx
        jmp ah_p
ah_pd:  mov r10d, eax                        # padded count
        vbroadcastss ymm6, xmm12
        vxorps ymm7, ymm7, ymm7
        xor ecx, ecx
ah_e:   vmovups ymm0, [r8+rcx*4]
        vsubps ymm0, ymm0, ymm6
        call vexp
        vmovups [r8+rcx*4], ymm0
        vaddps ymm7, ymm7, ymm0
        add ecx, 8
        cmp ecx, r10d
        jb ah_e
        vmovaps ymm0, ymm7
        HSUM
        vmovss xmm1, [rip+c_one]
        vdivss xmm0, xmm1, xmm0
        vbroadcastss ymm15, xmm0             # 1/sum
        mov eax, r13d
        shl eax, 10
        lea r11, [rip+ao]
        add r11, rax                         # output
        xor edx, edx                         # quarter byte offset 0,256,512,768
ah_q:   vxorps ymm0, ymm0, ymm0
        vxorps ymm1, ymm1, ymm1
        vxorps ymm2, ymm2, ymm2
        vxorps ymm3, ymm3, ymm3
        vxorps ymm4, ymm4, ymm4
        vxorps ymm5, ymm5, ymm5
        vxorps ymm6, ymm6, ymm6
        vxorps ymm7, ymm7, ymm7
        lea rdi, [rip+vcache]
        add rdi, r9
        add rdi, rdx
        xor ecx, ecx
ah_w:   vbroadcastss ymm8, [r8+rcx*4]
        vfmadd231ps ymm0, ymm8, [rdi]
        vfmadd231ps ymm1, ymm8, [rdi+32]
        vfmadd231ps ymm2, ymm8, [rdi+64]
        vfmadd231ps ymm3, ymm8, [rdi+96]
        vfmadd231ps ymm4, ymm8, [rdi+128]
        vfmadd231ps ymm5, ymm8, [rdi+160]
        vfmadd231ps ymm6, ymm8, [rdi+192]
        vfmadd231ps ymm7, ymm8, [rdi+224]
        add rdi, 2048
        inc ecx
        cmp ecx, r12d
        jbe ah_w
        .irp j,0,1,2,3,4,5,6,7
        vmulps ymm\j, ymm\j, ymm15
        vmovups [r11+rdx+\j*32], ymm\j
        .endr
        add edx, 256
        cmp edx, 1024
        jb ah_q
        ret

# lin_layer: rbp = slot row, r15d = linear layer index. h -> tmp (gated delta rule)
lin_layer:
        push r13
        push r14
        MATVEC h, [rbp+5*8], D, 6144, pqkv
        MATVEC h, [rbp+6*8], D, 2048, pz
        MATVEC h, [rbp+7*8], D, 16, pb
        MATVEC h, [rbp+8*8], D, 16, pa
        mov eax, r15d                        # causal depthwise conv (kernel 4) + silu
        imul rax, rax, CONV_STATE
        lea r14, [rip+cstate]
        add r14, rax
        mov rsi, [rbp+9*8]
        lea rdi, [rip+pqkv]
        xor eax, eax
1:      vmovups ymm1, [r14+rax*4+24576]      # s1
        vmovups ymm2, [r14+rax*4+49152]      # s2
        vmovups ymm3, [rdi+rax*4]            # x
        vmovups ymm0, [r14+rax*4]            # s0
        vmulps ymm0, ymm0, [rsi+rax*4]
        vfmadd231ps ymm0, ymm1, [rsi+rax*4+24576]
        vfmadd231ps ymm0, ymm2, [rsi+rax*4+49152]
        vfmadd231ps ymm0, ymm3, [rsi+rax*4+73728]
        vmovups [r14+rax*4], ymm1
        vmovups [r14+rax*4+24576], ymm2
        vmovups [r14+rax*4+49152], ymm3
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, 6144
        jb 1b
        lea rdi, [rip+pqkv]
        mov ecx, 6144
        call silu_buf
        lea rdi, [rip+pz]
        mov ecx, 2048
        call silu_buf
        lea rdi, [rip+pb]                    # beta = sigmoid(b)
        mov ecx, 16
        call sigm_buf
        mov r8, [rbp+11*8]                   # g = -exp(A_log) * softplus(a + dt_bias)
        xor r13d, r13d
2:      lea rax, [rip+pa]
        vmovss xmm5, [rax+r13*4]
        vaddss xmm5, xmm5, [r8+r13*4]
        vucomiss xmm5, [rip+c_20]
        ja 3f                                # softplus(t) = t for t > 20
        vbroadcastss ymm0, xmm5
        call vexp
        vmovss [rip+fscratch], xmm0
        fldln2
        fld1
        fld dword ptr [rip+fscratch]
        faddp                                # 1 + e^t in extended precision
        fyl2x                                # ln(1 + e^t)
        fstp dword ptr [rip+fscratch]
        vmovss xmm5, [rip+fscratch]
3:      mov rax, [rbp+10*8]
        vmulss xmm5, xmm5, [rax+r13*4]
        lea rax, [rip+pa]
        vmovss [rax+r13*4], xmm5
        inc r13d
        cmp r13d, 16
        jb 2b
        lea rdi, [rip+pa]                    # decay = exp(g)
        vmovups ymm0, [rdi]
        call vexp
        vmovups [rdi], ymm0
        vmovups ymm0, [rdi+32]
        call vexp
        vmovups [rdi+32], ymm0
        xor r13d, r13d                       # l2-normalise q (with 1/sqrt(128)) and k per head
4:      mov eax, r13d
        shl eax, 9
        lea rdi, [rip+pqkv]
        add rdi, rax
        mov r14, rdi
        lea rsi, [rip+c_qscale]
        call l2n
        lea rdi, [r14+8192]
        lea rsi, [rip+c_one]
        call l2n
        inc r13d
        cmp r13d, 16
        jb 4b
        xor r13d, r13d
5:      call delta_head
        inc r13d
        cmp r13d, 16
        jb 5b
        xor r13d, r13d                       # gated rmsnorm per head: norm(o)*w*silu(z)
6:      mov eax, r13d
        shl eax, 9
        lea rdi, [rip+ao]
        add rdi, rax
        mov r14, rdi
        mov rsi, rdi
        mov rdx, [rbp+12*8]
        mov ecx, 128
        call rmsnorm
        mov eax, r13d
        shl eax, 9
        lea rsi, [rip+pz]
        add rsi, rax
        xor eax, eax
7:      vmovups ymm0, [r14+rax*4]
        vmulps ymm0, ymm0, [rsi+rax*4]
        vmovups [r14+rax*4], ymm0
        add eax, 8
        cmp eax, 128
        jb 7b
        inc r13d
        cmp r13d, 16
        jb 6b
        MATVEC ao, [rbp+13*8], 2048, D, tmp
        pop r14
        pop r13
        ret

# delta_head: r13d = head, r15d = linear layer index. Recurrent state S[k][v] (128x128):
#   S *= decay; kv = S^T k; delta = (v - kv)*beta; S += k delta^T; out = S^T q
delta_head:
        mov eax, r15d
        shl eax, 4
        add eax, r13d
        imul rax, rax, 65536
        lea rsi, [rip+dstate]
        add rsi, rax                         # S
        mov eax, r13d
        shl eax, 9
        lea r9, [rip+pqkv]
        add r9, rax                          # q
        lea r10, [r9+8192]                   # k
        lea r11, [r9+16384]                  # v
        lea rax, [rip+pa]
        vbroadcastss ymm9, [rax+r13*4]       # decay
        lea r8, [rip+kvm]
        xor edx, edx                         # half: byte offset 0 / 256
dh_1:   .irp j,0,1,2,3,4,5,6,7
        vxorps ymm\j, ymm\j, ymm\j
        .endr
        lea rax, [rsi+rdx]
        xor ecx, ecx
dh_1k:  vbroadcastss ymm8, [r10+rcx*4]
        .irp j,0,1,2,3,4,5,6,7
        vmulps ymm10, ymm9, [rax+\j*32]
        vmovups [rax+\j*32], ymm10
        vfmadd231ps ymm\j, ymm10, ymm8
        .endr
        add rax, 512
        inc ecx
        cmp ecx, 128
        jb dh_1k
        .irp j,0,1,2,3,4,5,6,7
        vmovups [r8+rdx+\j*32], ymm\j
        .endr
        add edx, 256
        cmp edx, 512
        jb dh_1
        lea rax, [rip+pb]                    # delta = (v - kv) * beta, stored in kvm
        vbroadcastss ymm9, [rax+r13*4]
        xor eax, eax
dh_d:   vmovups ymm0, [r11+rax*4]
        vsubps ymm0, ymm0, [r8+rax*4]
        vmulps ymm0, ymm0, ymm9
        vmovups [r8+rax*4], ymm0
        add eax, 8
        cmp eax, 128
        jb dh_d
        mov eax, r13d
        shl eax, 9
        lea rdi, [rip+ao]
        add rdi, rax                         # out
        xor edx, edx
dh_2:   .irp j,0,1,2,3,4,5,6,7
        vxorps ymm\j, ymm\j, ymm\j
        .endr
        lea rax, [rsi+rdx]
        xor ecx, ecx
dh_2k:  vbroadcastss ymm8, [r10+rcx*4]       # k[kk]
        vbroadcastss ymm9, [r9+rcx*4]        # q[kk]
        .irp j,0,1,2,3,4,5,6,7
        vmovups ymm10, [rax+\j*32]
        vfmadd231ps ymm10, ymm8, [r8+rdx+\j*32]
        vmovups [rax+\j*32], ymm10
        vfmadd231ps ymm\j, ymm10, ymm9
        .endr
        add rax, 512
        inc ecx
        cmp ecx, 128
        jb dh_2k
        .irp j,0,1,2,3,4,5,6,7
        vmovups [rdi+rdx+\j*32], ymm\j
        .endr
        add edx, 256
        cmp edx, 512
        jb dh_2
        ret

# step(edi = token, esi = pos, edx = need_logits): run one token through the model
step:   push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        mov r12d, esi
        mov r14d, edx
        mov eax, edi                         # x = embed[token] (bf16 -> f32)
        shl rax, 11
        add rax, [rip+slots]
        lea rdi, [rip+x]
        xor ecx, ecx
1:      vpmovzxwd ymm0, [rax+rcx*2]
        vpslld ymm0, ymm0, 16
        vmovups [rdi+rcx*4], ymm0
        add ecx, 8
        cmp ecx, D
        jb 1b
        vcvtsi2ss xmm6, xmm6, r12d           # rope tables for this position
        mov rsi, [rip+slots+2*8]
        lea rdi, [rip+ropec]
        lea rdx, [rip+ropes]
        xor ecx, ecx
2:      vmulss xmm0, xmm6, [rsi+rcx*4]
        vmovss [rip+fscratch], xmm0
        fld dword ptr [rip+fscratch]
        fsincos
        fstp dword ptr [rdi+rcx*4]
        fstp dword ptr [rdx+rcx*4]
        inc ecx
        cmp ecx, 32
        jb 2b
        xor r13d, r13d                       # layer
        xor ebx, ebx                         # full-attention index
        xor r15d, r15d                       # linear-attention index
st_l:   cmp r13d, [rip+nlayers]
        jae st_end
        mov eax, r13d
        shl eax, 7
        lea rbp, [rip+slots+64]
        add rbp, rax                         # this layer's slot row
        lea rdi, [rip+x]
        lea rsi, [rip+h]
        mov rdx, [rbp]
        mov ecx, D
        call rmsnorm
        mov eax, r13d
        and eax, 3
        cmp eax, 3
        jne 3f
        call attn_layer
        inc ebx
        jmp 4f
3:      call lin_layer
        inc r15d
4:      lea rdi, [rip+x]
        lea rsi, [rip+tmp]
        mov ecx, D
        call vadd
        lea rdi, [rip+x]
        lea rsi, [rip+h]
        mov rdx, [rbp+8]
        mov ecx, D
        call rmsnorm
        call mlp
        lea rdi, [rip+x]
        lea rsi, [rip+tmp]
        mov ecx, D
        call vadd
        inc r13d
        jmp st_l
st_end: test r14d, r14d
        jz 5f
        lea rdi, [rip+x]
        lea rsi, [rip+h]
        mov rdx, [rip+slots+8]
        mov ecx, D
        call rmsnorm
        mov rsi, [rip+slots]                 # tied embeddings (int8 copy in slot 3)
        cmp dword ptr [rip+quant], 0
        je 6f
        mov rsi, [rip+slots+3*8]
6:      lea rdi, [rip+h]
        mov edx, D
        mov ecx, NV
        lea r8, [rip+logits]
        call matvec
5:      pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# ---------------------------------------------------------------------------- sampling
# sample: eax = next token (greedy if temp == 0; else temperature + top-k 20 + top-p 0.8)
sample: lea rsi, [rip+logits]
        cmp dword ptr [rip+temp], 0
        jne sp_k
        vmovss xmm1, [rsi]
        xor eax, eax
        mov ecx, 1
1:      vmovss xmm0, [rsi+rcx*4]
        vucomiss xmm0, xmm1
        jbe 2f
        vmovaps xmm1, xmm0
        mov eax, ecx
2:      inc ecx
        cmp ecx, NV
        jb 1b
        ret
sp_k:   lea rdi, [rip+topv]                  # top-20, sorted descending
        lea r8, [rip+topi]
        vmovss xmm3, [rip+c_neg]
        xor eax, eax
3:      vmovss [rdi+rax*4], xmm3
        mov dword ptr [r8+rax*4], 0
        inc eax
        cmp eax, 32
        jb 3b
        xor ecx, ecx
sp_scan:vmovss xmm0, [rsi+rcx*4]
        vucomiss xmm0, [rdi+19*4]
        jbe sp_next
        mov edx, 19                          # insertion: shift smaller entries down
sp_ins: test edx, edx
        jz sp_put
        vmovss xmm1, [rdi+rdx*4-4]
        vucomiss xmm0, xmm1
        jbe sp_put
        vmovss [rdi+rdx*4], xmm1
        mov eax, [r8+rdx*4-4]
        mov [r8+rdx*4], eax
        dec edx
        jmp sp_ins
sp_put: vmovss [rdi+rdx*4], xmm0
        mov [r8+rdx*4], ecx
sp_next:inc ecx
        cmp ecx, NV
        jb sp_scan
        vbroadcastss ymm5, [rdi]             # p = exp((v - vmax) / T) for 24 slots (pads -> 0)
        vbroadcastss ymm6, [rip+inv_temp]
        xor ecx, ecx
4:      vmovups ymm0, [rdi+rcx*4]
        vsubps ymm0, ymm0, ymm5
        vmulps ymm0, ymm0, ymm6
        call vexp
        vmovups [rdi+rcx*4], ymm0
        add ecx, 8
        cmp ecx, 24
        jb 4b
        vxorps xmm2, xmm2, xmm2              # sum of top-20
        xor ecx, ecx
5:      vaddss xmm2, xmm2, [rdi+rcx*4]
        inc ecx
        cmp ecx, 20
        jb 5b
        vmulss xmm3, xmm2, [rip+c_topp]      # keep the smallest prefix reaching top-p
        vxorps xmm4, xmm4, xmm4
        xor ecx, ecx
6:      vaddss xmm4, xmm4, [rdi+rcx*4]
        inc ecx
        vucomiss xmm4, xmm3
        jae 7f
        cmp ecx, 20
        jb 6b
7:      mov r9d, ecx                         # kept count, xmm4 = kept mass
        mov rax, [rip+rng]                   # xorshift64
        mov rdx, rax
        shl rdx, 13
        xor rax, rdx
        mov rdx, rax
        shr rdx, 7
        xor rax, rdx
        mov rdx, rax
        shl rdx, 17
        xor rax, rdx
        mov [rip+rng], rax
        shr rax, 40
        vcvtsi2ss xmm1, xmm1, eax
        vmulss xmm1, xmm1, [rip+c_2m24]
        vmulss xmm1, xmm1, xmm4              # r in [0, kept mass)
        vxorps xmm2, xmm2, xmm2
        xor ecx, ecx
8:      vaddss xmm2, xmm2, [rdi+rcx*4]
        vucomiss xmm2, xmm1
        ja 9f
        inc ecx
        lea eax, [r9-1]
        cmp ecx, eax
        jb 8b
9:      mov eax, [r8+rcx*4]
        ret

# ---------------------------------------------------------------------------- io
# read_full(rdi = buf, rsi = len): rax = 1 ok, 0 on EOF
read_full:
        push r12
        push r13
        mov r12, rdi
        mov r13, rsi
1:      test r13, r13
        jz 2f
        xor eax, eax
        xor edi, edi
        mov rsi, r12
        mov rdx, r13
        syscall
        test rax, rax
        jle 3f
        add r12, rax
        sub r13, rax
        jmp 1b
2:      mov eax, 1
        pop r13
        pop r12
        ret
3:      xor eax, eax
        pop r13
        pop r12
        ret

# write_all(rsi = buf, rdx = len)
write_all:
        push r12
        push r13
        mov r12, rsi
        mov r13, rdx
1:      test r13, r13
        jz 2f
        mov eax, 1
        mov edi, 1
        mov rsi, r12
        mov rdx, r13
        syscall
        test rax, rax
        jle die
        add r12, rax
        sub r13, rax
        jmp 1b
2:      pop r13
        pop r12
        ret

# atoi(rsi = string): eax
atoi:   xor eax, eax
1:      movzx ecx, byte ptr [rsi]
        sub ecx, '0'
        cmp ecx, 9
        ja 2f
        imul eax, eax, 10
        add eax, ecx
        inc rsi
        jmp 1b
2:      ret

# mapfile(rdi = path): rax = read-only mapping of the whole file (dies on error)
mapfile:
        push r12
        mov eax, 2                           # open(path, O_RDONLY)
        xor esi, esi
        syscall
        test rax, rax
        js die
        mov r12, rax
        mov eax, 5                           # fstat
        mov rdi, r12
        lea rsi, [rip+statbuf]
        syscall
        test rax, rax
        js die
        mov eax, 9                           # mmap(0, size, PROT_READ, MAP_PRIVATE|MAP_POPULATE, fd, 0)
        xor edi, edi
        mov rsi, [rip+statbuf+48]
        mov edx, 1
        mov r10d, 0x8002
        mov r8, r12
        xor r9d, r9d
        syscall
        cmp rax, -4096
        ja die
        pop r12
        ret

die:    mov eax, 231
        mov edi, 1
        syscall

send_end:
        lea rsi, [rip+end_marker]
        mov edx, 4
        jmp write_all

# ---------------------------------------------------------------------------- main
_start: mov r12, rsp
        cmp qword ptr [r12], 3
        jb die
        mov rdi, [r12+16]
        call mapfile
        mov [rip+st_base], rax
        mov rdi, [r12+24]
        call mapfile
        mov [rip+sm_base], rax
        cmp qword ptr [r12], 4
        jb 8f
        mov rdi, [r12+32]
        cmp byte ptr [rdi], '-'
        je 8f
        call mapfile
        mov [rip+q8_base], rax
        mov dword ptr [rip+quant], 1
8:      mov dword ptr [rip+nthreads], 8
        mov dword ptr [rip+nlayers], 24
        cmp qword ptr [r12], 5
        jb 1f
        mov rsi, [r12+40]
        call atoi
        test eax, eax
        jz 1f
        cmp eax, NTMAX
        ja 1f
        mov [rip+nthreads], eax
1:      cmp qword ptr [r12], 6
        jb 2f
        mov rsi, [r12+48]
        call atoi
        mov [rip+nlayers], eax
2:      mov rsi, [rip+sm_base]               # pointer table -> absolute addresses
        lea rdi, [rip+slots]
        xor ecx, ecx
3:      mov rax, [rsi+rcx*8]
        btr rax, 60
        jnc 9f
        add rax, [rip+q8_base]
        jmp 5f
9:      btr rax, 62
        jc 4f
        btr rax, 61
        jnc 5f
        add rax, [rip+sm_base]
        jmp 5f
4:      add rax, [rip+st_base]
5:      mov [rdi+rcx*8], rax
        inc ecx
        cmp ecx, NSLOT
        jb 3b
        mov r12d, 1                          # start worker threads
6:      cmp r12d, [rip+nthreads]
        jae 7f
        mov ebx, r12d
        mov eax, r12d
        inc eax
        imul rax, rax, STK
        lea rsi, [rip+stacks]
        add rsi, rax                         # top of this thread's stack
        mov eax, 56                          # clone(VM|FS|FILES|SIGHAND|THREAD|SYSVSEM)
        mov edi, 0x50F00
        xor edx, edx
        xor r10d, r10d
        xor r8d, r8d
        syscall
        test rax, rax
        jz worker
        js die
        inc r12d
        jmp 6b
7:      rdtsc                                # rng seed
        shl rdx, 32
        or rax, rdx
        or rax, 1
        mov [rip+rng], rax
        mov dword ptr [rip+g_pos], 0

m_loop: lea rdi, [rip+req_n]
        mov esi, 4
        call read_full
        test eax, eax
        jz m_exit
        mov eax, [rip+req_n]
        cmp eax, 0xFFFFFFFE
        jne 1f
        mov dword ptr [rip+g_pos], 0         # reset conversation state
        lea rdi, [rip+dstate]
        mov rcx, 18*LIN_STATE + 18*CONV_STATE
        xor eax, eax
        rep stosb
        call send_end
        jmp m_loop
1:      cmp eax, CTX
        ja die
        lea rdi, [rip+ids]
        mov esi, eax
        shl esi, 2
        call read_full
        test eax, eax
        jz m_exit
        lea rdi, [rip+req_max]
        mov esi, 8                           # req_max, req_temp
        call read_full
        test eax, eax
        jz m_exit
        mov eax, [rip+req_temp]              # temperature
        cmp eax, 0xFFFFFFFF
        je 2f
        mov [rip+temp], eax
        test eax, eax
        jz 2f
        vcvtsi2ss xmm0, xmm0, eax
        vmovss xmm1, [rip+c_1000]
        vdivss xmm1, xmm1, xmm0
        vmovss [rip+inv_temp], xmm1
2:      xor r13d, r13d                       # prefill
m_pre:  cmp r13d, [rip+req_n]
        jae m_gen
        mov eax, [rip+g_pos]
        cmp eax, CTX
        jae m_done
        lea rax, [rip+ids]
        mov edi, [rax+r13*4]
        mov esi, [rip+g_pos]
        mov edx, [rip+req_n]
        dec edx
        cmp r13d, edx
        sete dl
        movzx edx, dl                        # logits only for the last prompt token
        call step
        inc dword ptr [rip+g_pos]
        inc r13d
        jmp m_pre
m_gen:  cmp dword ptr [rip+req_temp], 0xFFFFFFFF
        jne 3f
        lea rsi, [rip+x]                     # dump mode
        mov edx, D*4
        call write_all
        lea rsi, [rip+logits]
        mov edx, NV*4
        call write_all
        jmp m_done
3:      xor r13d, r13d                       # generated count
4:      cmp r13d, [rip+req_max]
        jae m_done
        call sample
        mov [rip+tokbuf], eax
        mov r14d, eax
        lea rsi, [rip+tokbuf]
        mov edx, 4
        call write_all
        cmp r14d, TOK_IM_END
        je m_done
        cmp r14d, TOK_EOT
        je m_done
        mov eax, [rip+g_pos]
        cmp eax, CTX
        jae m_done
        mov edi, r14d
        mov esi, eax
        mov edx, 1
        call step
        inc dword ptr [rip+g_pos]
        inc r13d
        jmp 4b
m_done: call send_end
        jmp m_loop
m_exit: mov eax, 231
        xor edi, edi
        syscall
        .section .note.GNU-stack,"",@progbits
