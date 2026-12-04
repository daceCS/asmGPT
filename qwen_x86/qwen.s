# ============================================================================
# qwen.s - Qwen3.5-0.8B text inference engine in x86-64 assembly (GNU as, Intel syntax)
# Linux, raw syscalls, no libc. AVX2 + FMA + F16C, multithreaded.
# Weights: bf16 matrices are used in place from the mmapped safetensors file; small.bin
# (from convert.py) holds the pointer table and small fp32 tensors.
# Prompt tokens go through the model TMAX at a time: every weight matrix is read once per batch and
# applied to all its tokens (matmul), so prefill is bound by arithmetic instead of memory.
#
# usage: qwen_x86 <model.safetensors> <small.bin | small_q8.bin> <q8.bin | -> [threads=8] [layers=24] [batch_threads=threads]
# threads work on single tokens (memory bound: more threads only contend), batch_threads on batches (compute bound).
# With q8.bin the matrices are int8 with one fp16 scale per 32 weights (convert_q8.py), and the
# output layer is scanned with a 4-bit copy: the TOPK best candidates are then rescored with int8,
# so sampling sees exact int8 logits (the 4-bit top 64 held the int8 top 20 on 2509 of 2509 test positions).
# stdin/stdout protocol (little-endian uint32):
#   request : n, ids[n], max_new, temp_milli     (temp_milli 0 = greedy, 0xFFFFFFFF = dump)
#             n = 0xFFFFFFFE resets the conversation (reply: 0xFFFFFFFF)
#   reply   : generated ids streamed one by one, then 0xFFFFFFFF.
#             dump: x (1024 f32, before final norm) + logits (248320 f32), then 0xFFFFFFFF.
# Stop tokens (<|im_end|>, <|endoftext|>) are sent but not fed into the model.
# Stats mode (bit 30 of temp_milli): before each generated id the engine sends 0xFFFFFFFD and a
# record: tsc_khz, kept (top-p count), logsumexp, top-20 ids, top-20 logits, 12 cycle counters
# (u64, see TICK uses), and the hidden-state norm after each of the 24 layers.
# Calling convention inside: rbx, rbp, r12-r15 are callee-saved; everything else clobbered.
# ============================================================================
        .intel_syntax noprefix
        .equ D, 1024
        .equ NV, 248320
        .equ FF, 3584
        .equ CTX, 4096
        .equ NSLOT, 8 + 24*16
        .equ NTMAX, 32
        .equ TMAX, 32                     # tokens per batch (prefill)
        .equ TOPK, 128                    # output-layer candidates rescored exactly
        .equ STK, 65536
        .equ LIN_STATE, 16*128*128*4      # bytes of recurrent state per linear layer
        .equ CONV_STATE, 3*6144*4
        .equ KV_LAYER, CTX*512*4          # bytes of k (or v) cache per full-attention layer
        .equ DPEND, 256*4                 # per linear head: k and delta of the update not yet applied to S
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
c_absm:  .long 0x7FFFFFFF
c_32767: .float 32767.0
c_127:   .float 127.0
c_one16: .word 1
c_nib:   .byte 0x0F
        .balign 32
c_perm8: .long 0, 4, 1, 5, 2, 6, 3, 7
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
kvm:     .skip 16*128*4      # per head scratch (heads run on different threads)
ropec:   .skip 32*4
ropes:   .skip 32*4
topv:    .skip 32*4
topi:    .skip 32*4
logits:  .skip NV*4
kcache:  .skip 6*KV_LAYER
vcache:  .skip 6*KV_LAYER
dstate:  .skip 18*LIN_STATE
cstate:  .skip 18*CONV_STATE
dpend:   .skip 18*16*DPEND   # must follow dstate, cstate (cleared together on reset)
bufX:      .skip TMAX*D*4      # batched activations, [token][dim]
bufH:      .skip TMAX*D*4
bufT:      .skip TMAX*D*4
bufQKV:    .skip TMAX*6144*4
bufZ:      .skip TMAX*2048*4
bufK:      .skip TMAX*512*4
bufV:      .skip TMAX*512*4
bufB:      .skip TMAX*16*4
bufA:      .skip TMAX*16*4
bufAO:     .skip TMAX*2048*4
bufQN:     .skip TMAX*2048*4   # normed + roped q per token (attention)
tscores: .skip NTMAX*(CTX+8)*4   # attention scores, one buffer per thread
bufG:      .skip TMAX*FF*4
bufU:      .skip TMAX*FF*4
xsum:    .skip 128*4         # block sums of the lm-head input (4-bit kernel)
xs8:     .skip 128*4         # block scales of xq8
xq8:     .skip D             # lm-head input as int8 (quant8p)
xsc:     .skip 128*4         # block scales of xq16
xq16:    .skip FF*2          # one-token matmul input as int16 (quant16)
cand_i:  .skip TOPK*4        # output-layer candidates (token ids)
cand_v:  .skip TOPK*4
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
job_t:   .skip 8             # tokens in the batch
job_q:   .skip 4             # 0 bf16, 1 int8, 2 4-bit
job_fn:  .skip 8             # range function run by the pool: edi = first item, esi = end
cur_lin: .skip 4
cur_attn:.skip 4
g_T:     .skip 4             # tokens in the current batch
g_t:     .skip 4             # token being processed in a per-token loop
g_p0:    .skip 4             # position of the batch's first token
rng:     .skip 8
g_pos:   .skip 4
nthreads:.skip 4             # threads for one-token steps
nth_pf:  .skip 4             # threads for batches
nth_all: .skip 4             # threads started = max of the two
job_nth: .skip 4             # threads taking part in the current job
nlayers: .skip 4
temp:    .skip 4
inv_temp:.skip 4
req_n:   .skip 4
req_max: .skip 4
req_temp:.skip 4
tokbuf:  .skip 4
fscratch:.skip 8
tsbuf:   .skip 16
ts2:     .skip 16
last_tsc:.skip 8
stats:   .skip 4
        .balign 8
rec_mark:.skip 4             # stats record, sent as one block of REC_LEN bytes
rec_khz: .skip 4
rec_kept:.skip 4
rec_lse: .skip 4
rec_ids: .skip 80
rec_lg:  .skip 80
counters:.skip 96            # 12 x u64 cycle counters
xnorms:  .skip 96            # 24 x f32
        .equ REC_LEN, 368
        .balign 64
job_gen: .skip 64            # futex word, own cache line
job_ndone:.skip 64           # items finished in the current job
job_next:.skip 64            # (generation << 32) | next item, claimed with cmpxchg
job_chunk:.skip 4
sleepers:.skip 64            # sleeping threads that one-token jobs need (id < nthreads)
sleepers_hi:.skip 64         # sleeping batch-only threads

        .macro HSUM                       # xmm0 = sum of the 8 lanes of ymm0 (clobbers xmm1)
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vhaddps xmm0, xmm0, xmm0
        vhaddps xmm0, xmm0, xmm0
        .endm

        .macro MARK                       # start timing (clobbers rax, rdx)
        rdtsc
        shl rdx, 32
        or rax, rdx
        mov [rip+last_tsc], rax
        .endm

        .macro TICK idx                   # add cycles since the last mark to counter idx (clobbers rax, rcx, rdx)
        rdtsc
        shl rdx, 32
        or rax, rdx
        mov rcx, rax
        sub rax, [rip+last_tsc]
        add [rip+counters+\idx*8], rax
        mov [rip+last_tsc], rcx
        .endm

        .macro MATVEC xin, wslot, nin, nrows, yout   # all g_T tokens; wslot: memory operand holding the matrix pointer
        lea rdi, [rip+\xin]
        mov rsi, \wslot
        mov edx, \nin
        mov ecx, \nrows
        lea r8, [rip+\yout]
        mov r9d, [rip+g_T]
        call matvec
        .endm

        .macro COPYIN dst, src, n         # dst = row g_t of the batched buffer src (n floats per row)
        lea rdi, [rip+\dst]
        mov eax, [rip+g_t]
        imul eax, eax, \n*4
        lea rsi, [rip+\src]
        add rsi, rax
        mov ecx, \n
        call copyf
        .endm

        .macro COPYOUT src, dst, n        # row g_t of the batched buffer dst = src
        lea rsi, [rip+\src]
        mov eax, [rip+g_t]
        imul eax, eax, \n*4
        lea rdi, [rip+\dst]
        add rdi, rax
        mov ecx, \n
        call copyf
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

# ---------------------------------------------------------------------------- matmul kernels
# A job multiplies job_t token rows x[t][job_in] by W [job_rows][job_in] into y[t][job_rows].
# mv_range(edi=r0, esi=r1): rows r0..r1 (multiples of 4) for all tokens, in the job_q format.
mv_range:
        mov eax, [rip+job_q]
        cmp eax, 1
        je mv_q8n
        cmp eax, 2
        je mv_q4
        cmp eax, 3
        je mv_q8v
# bf16: the single-token kernel once per token (bf16 is the exactness reference, not the fast path)
        push r12
        push r13
        push r14
        mov r12d, edi
        mov r13d, esi
        xor r14d, r14d
1:      cmp r14, [rip+job_t]
        jae 2f
        mov rax, [rip+job_in]
        imul rax, r14
        shl rax, 2
        add rax, [rip+job_x]
        mov r8, rax
        mov rax, [rip+job_rows]
        imul rax, r14
        shl rax, 2
        add rax, [rip+job_y]
        mov r11, rax
        mov edi, r12d
        mov esi, r13d
        call mv_bf16
        inc r14d
        jmp 1b
2:      pop r14
        pop r13
        pop r12
        ret

# mv_bf16(edi=r0, esi=r1, r8=x, r11=y): one token, bf16 weights
mv_bf16:
        push rbx
        push r12
        push r13
        mov r9, [rip+job_w]
        mov r10, [rip+job_in]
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

# mv_q8n(edi=r0, esi=r1): several tokens, int8 weights [rows][in], then fp16 scales [rows/4][in/32][4].
# Rows go in pairs: the pair is decoded once (int8 * scale -> f32) into a scratch on this thread's stack,
# then the tokens go in tiles of up to 6 (q8tile<NT>), 12 accumulators, pure FMA from L1.
        .equ Q8N_LOC, 2*FF*4                 # locals after the scratch: r1, nt, tile function
mv_q8n: push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        sub rsp, Q8N_LOC+32
        mov [rsp+Q8N_LOC], esi               # r1
        mov r15, [rip+job_in]
        mov r13d, edi                        # row r
q8_row: cmp r13d, [rsp+Q8N_LOC]
        jae q8_done
        mov rax, r13
        imul rax, r15
        add rax, [rip+job_w]                 # int8 row r
        lea rcx, [rax+r15]                   # row r+1
        mov rbx, [rip+job_rows]              # scales of the pair: W + rows*in + (r/4)*(in/4) + (r%4)*2
        imul rbx, r15
        add rbx, [rip+job_w]
        mov edx, r13d
        shr edx, 2
        mov rsi, r15
        shr rsi, 2
        imul rdx, rsi
        add rbx, rdx
        mov edx, r13d
        and edx, 3
        lea rbx, [rbx+rdx*2]
        mov rdx, rsp                         # f32 row r
        lea rbp, [rsp+r15*4]                 # f32 row r+1
        xor edi, edi
1:      vpbroadcastw xmm13, word ptr [rbx]
        vcvtph2ps ymm13, xmm13
        vpbroadcastw xmm14, word ptr [rbx+2]
        vcvtph2ps ymm14, xmm14
        .irp off,0,8,16,24
        vpmovsxbd ymm0, [rax+rdi+\off]
        vcvtdq2ps ymm0, ymm0
        vmulps ymm0, ymm0, ymm13
        vmovups [rdx+rdi*4+\off*4], ymm0
        vpmovsxbd ymm1, [rcx+rdi+\off]
        vcvtdq2ps ymm1, ymm1
        vmulps ymm1, ymm1, ymm14
        vmovups [rbp+rdi*4+\off*4], ymm1
        .endr
        add rbx, 8
        add edi, 32
        cmp edi, r15d
        jb 1b
        xor r14d, r14d                       # t0
q8_tok: cmp r14, [rip+job_t]
        jae q8_next
        mov rdx, [rip+job_t]                 # nt = min(6, T - t0)
        sub rdx, r14
        cmp rdx, 6
        jbe 2f
        mov edx, 6
2:      mov [rsp+Q8N_LOC+8], rdx
        lea rdi, [rip+q8tab]
        mov rdi, [rdi+rdx*8-8]
        mov [rsp+Q8N_LOC+16], rdi
        lea rsi, [r15*4]                     # x row bytes
        mov r8, rsi
        imul r8, r14
        add r8, [rip+job_x]                  # x of tokens t0 .. t0+5
        lea r9, [r8+rsi]
        lea r10, [r9+rsi]
        lea r11, [r10+rsi]
        lea r12, [r11+rsi]
        lea rbx, [r12+rsi]
        mov rsi, [rip+job_rows]
        shl rsi, 2                           # y row bytes
        mov rdx, rsi
        imul rdx, r14
        add rdx, [rip+job_y]
        lea rdx, [rdx+r13*4]                 # y[t0][r]
        mov rax, rsp
        lea rcx, [rsp+r15*4]
        call qword ptr [rsp+Q8N_LOC+16]
        add r14, [rsp+Q8N_LOC+8]
        jmp q8_tok
q8_next:add r13d, 2
        jmp q8_row
q8_done:add rsp, Q8N_LOC+32
        pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# q8tile<NT>: rax/rcx = f32 rows r, r+1 (scaled); r8, r9, r10, r11, r12, rbx = x of the NT tokens;
# r15 = in; rdx = &y[t0][r], rsi = y row bytes. Accumulators: ymm(2j) row r, ymm(2j+1) row r+1 for
# token j. Clobbers rdi, rdx.
        .macro Q8TOK xptr, a, b, off
        vmovups ymm14, [\xptr+rdi*4+\off*4]
        vfmadd231ps ymm\a, ymm12, ymm14
        vfmadd231ps ymm\b, ymm13, ymm14
        .endm
        .macro Q8SUB nt, off                 # 8 inputs of both rows, every token
        vmovups ymm12, [rax+rdi*4+\off*4]
        vmovups ymm13, [rcx+rdi*4+\off*4]
        Q8TOK r8, 0, 1, \off
        .if \nt > 1
        Q8TOK r9, 2, 3, \off
        .endif
        .if \nt > 2
        Q8TOK r10, 4, 5, \off
        .endif
        .if \nt > 3
        Q8TOK r11, 6, 7, \off
        .endif
        .if \nt > 4
        Q8TOK r12, 8, 9, \off
        .endif
        .if \nt > 5
        Q8TOK rbx, 10, 11, \off
        .endif
        .endm
        .macro Q8RED a, b                    # y[t][r], y[t][r+1] = sums of ymm\a, ymm\b
        vhaddps ymm\a, ymm\a, ymm\b          # [a01 a23 b01 b23 | a45 a67 b45 b67]
        vextractf128 xmm15, ymm\a, 1
        vaddps xmm15, xmm15, xmm\a
        vhaddps xmm15, xmm15, xmm15          # [a b a b]
        vmovlps [rdx], xmm15
        add rdx, rsi
        .endm
        .macro Q8TILE nt
q8tile\nt:
        .irp j,0,1,2,3,4,5,6,7,8,9,10,11
        .if \j < 2*\nt
        vxorps ymm\j, ymm\j, ymm\j
        .endif
        .endr
        xor edi, edi
1:      Q8SUB \nt, 0
        Q8SUB \nt, 8
        Q8SUB \nt, 16
        Q8SUB \nt, 24
        add edi, 32
        cmp edi, r15d
        jb 1b
        Q8RED 0, 1
        .if \nt > 1
        Q8RED 2, 3
        .endif
        .if \nt > 2
        Q8RED 4, 5
        .endif
        .if \nt > 3
        Q8RED 6, 7
        .endif
        .if \nt > 4
        Q8RED 8, 9
        .endif
        .if \nt > 5
        Q8RED 10, 11
        .endif
        ret
        .endm
        Q8TILE 1
        Q8TILE 2
        Q8TILE 3
        Q8TILE 4
        Q8TILE 5
        Q8TILE 6
        .section .rodata
        .balign 8
q8tab:  .quad q8tile1, q8tile2, q8tile3, q8tile4, q8tile5, q8tile6
        .text

# ---------------------------------------------------------------------------- single-token integer kernels
# Decode (one token) is bound by how fast the weights stream in, so these avoid converting every weight
# to float: the input vector is quantised once per call and the products are summed as integers per
# block of 32, then scaled. int8 layers: x as int16 (relative error ~1.5e-5, far below the int8 weight
# error), vpmovsxbw + vpmaddwd. 4-bit candidate scan: x as int8 (vpmaddubsw on the nibbles); its
# errors only move candidates, which are rescored exactly.

# quant16(rdi = x f32, edx = in): xq16 = int16 x, xsc[b] = scale of block b (x ~ xq16 * xsc)
quant16:
        push rbx
        lea r10, [rip+xq16]
        lea r11, [rip+xsc]
        xor ebx, ebx
        vbroadcastss ymm7, [rip+c_absm]
        vbroadcastss ymm6, [rip+c_32767]
1:      vmovups ymm0, [rdi+rbx*4]
        vmovups ymm1, [rdi+rbx*4+32]
        vmovups ymm2, [rdi+rbx*4+64]
        vmovups ymm3, [rdi+rbx*4+96]
        call blk_inv                         # xmm4 = 0 or 32767/absmax (bcast in ymm4), xmm5 = absmax/32767
        vmovss [r11], xmm5
        vcvtps2dq ymm0, ymm0
        vcvtps2dq ymm1, ymm1
        vcvtps2dq ymm2, ymm2
        vcvtps2dq ymm3, ymm3
        vpackssdw ymm0, ymm0, ymm1           # [x0-3 x8-11 | x4-7 x12-15]
        vpermq ymm0, ymm0, 0xD8
        vpackssdw ymm2, ymm2, ymm3
        vpermq ymm2, ymm2, 0xD8
        vmovdqu [r10], ymm0
        vmovdqu [r10+32], ymm2
        add r10, 64
        add r11, 4
        add ebx, 32
        cmp ebx, edx
        jb 1b
        pop rbx
        ret

# blk_inv: ymm0-3 = 32 floats, ymm6 = bcast(max level), ymm7 = abs mask. Scales ymm0-3 by level/absmax
# in place; xmm5 = absmax/level (0 if the block is all zero). Clobbers ymm4, ymm5, ymm8.
blk_inv:
        vandps ymm4, ymm0, ymm7
        vandps ymm5, ymm1, ymm7
        vmaxps ymm4, ymm4, ymm5
        vandps ymm5, ymm2, ymm7
        vmaxps ymm4, ymm4, ymm5
        vandps ymm5, ymm3, ymm7
        vmaxps ymm4, ymm4, ymm5
        vextractf128 xmm5, ymm4, 1
        vmaxps xmm4, xmm4, xmm5
        vshufps xmm5, xmm4, xmm4, 0x4E
        vmaxps xmm4, xmm4, xmm5
        vshufps xmm5, xmm4, xmm4, 0xB1
        vmaxps xmm4, xmm4, xmm5              # absmax in every lane
        vxorps xmm5, xmm5, xmm5
        vucomiss xmm4, xmm5
        jbe 1f
        vdivss xmm5, xmm4, xmm6              # absmax/level
        vdivps xmm4, xmm6, xmm4              # level/absmax
        vbroadcastss ymm4, xmm4
        jmp 2f
1:      vxorps ymm4, ymm4, ymm4
2:      vmulps ymm0, ymm0, ymm4
        vmulps ymm1, ymm1, ymm4
        vmulps ymm2, ymm2, ymm4
        vmulps ymm3, ymm3, ymm4
        ret

# quant8p(rdi = x f32, edx = in): xq8 = int8 x per block in the nibble order of the 4-bit format
# [x0-7 x16-23 x8-15 x24-31], xs8[b] = block scale; xsum[b] = exact block sums.
quant8p:
        push rbx
        push rcx
        lea r10, [rip+xq8]
        lea r11, [rip+xs8]
        xor ebx, ebx
        vbroadcastss ymm7, [rip+c_absm]
        vbroadcastss ymm6, [rip+c_127]
        vmovdqu ymm9, [rip+c_perm8]
1:      vmovups ymm0, [rdi+rbx*4]
        vmovups ymm1, [rdi+rbx*4+32]
        vmovups ymm2, [rdi+rbx*4+64]
        vmovups ymm3, [rdi+rbx*4+96]
        vaddps ymm4, ymm0, ymm1              # exact block sum
        vaddps ymm5, ymm2, ymm3
        vaddps ymm4, ymm4, ymm5
        vextractf128 xmm5, ymm4, 1
        vaddps xmm4, xmm4, xmm5
        vhaddps xmm4, xmm4, xmm4
        vhaddps xmm4, xmm4, xmm4
        mov eax, ebx
        shr eax, 5
        lea rcx, [rip+xsum]
        vmovss [rcx+rax*4], xmm4
        call blk_inv
        vmovss [r11], xmm5
        vcvtps2dq ymm0, ymm0
        vcvtps2dq ymm1, ymm1
        vcvtps2dq ymm2, ymm2
        vcvtps2dq ymm3, ymm3
        vpackssdw ymm0, ymm0, ymm2           # [x0-3 x16-19 | x4-7 x20-23] (words)
        vpackssdw ymm1, ymm1, ymm3           # [x8-11 x24-27 | x12-15 x28-31]
        vpacksswb ymm0, ymm0, ymm1           # dwords: [0-3 16-19 8-11 24-27 | 4-7 20-23 12-15 28-31]
        vpermd ymm0, ymm9, ymm0              # -> [0-7 16-23 8-15 24-31]
        vmovdqu [r10], ymm0
        add r10, 32
        add r11, 4
        add ebx, 32
        cmp ebx, edx
        jb 1b
        pop rcx
        pop rbx
        ret

        .macro RED4                          # ymm0-3 int32 -> xmm0 = the 4 rows' float sums
        vcvtdq2ps ymm0, ymm0
        vcvtdq2ps ymm1, ymm1
        vcvtdq2ps ymm2, ymm2
        vcvtdq2ps ymm3, ymm3
        vhaddps ymm0, ymm0, ymm1
        vhaddps ymm2, ymm2, ymm3
        vhaddps ymm0, ymm0, ymm2
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        .endm

# mv_q8v(edi=r0, esi=r1): one token, int8 weights (layout of mv_q8n), x from quant16. 4 rows at a time.
        .macro Q8VROW ptr, j
        vpmovsxbw ymm12, [\ptr+rdi]
        vpmaddwd ymm12, ymm12, ymm8
        vpmovsxbw ymm13, [\ptr+rdi+16]
        vpmaddwd ymm13, ymm13, ymm9
        vpaddd ymm\j, ymm12, ymm13
        .endm
mv_q8v: push rbx
        push rbp
        push r12
        push r13
        push r14
        push rsi                             # [rsp] = r1
        mov r9, [rip+job_w]
        mov r10, [rip+job_in]
        mov r11, [rip+job_y]
        mov rax, [rip+job_rows]
        imul rax, r10
        lea r14, [r9+rax]                    # scales
        lea r8, [rip+xq16]
        mov r12d, edi
v8_row: cmp r12d, [rsp]
        jae v8_done
        mov eax, r12d
        imul rax, r10
        add rax, r9
        lea rcx, [rax+r10]
        lea rdx, [rcx+r10]
        lea r13, [rdx+r10]
        mov esi, r12d                        # scales of the 4-row group: (r/4) * in/4 bytes
        shr esi, 2
        mov rbx, r10
        shr rbx, 2
        imul rsi, rbx
        add rsi, r14
        lea rbp, [rip+xsc]
        vxorps xmm6, xmm6, xmm6
        xor edi, edi
v8_b:   vmovdqu ymm8, [r8+rdi*2]
        vmovdqu ymm9, [r8+rdi*2+32]
        Q8VROW rax, 0
        Q8VROW rcx, 1
        Q8VROW rdx, 2
        Q8VROW r13, 3
        RED4
        vcvtph2ps xmm4, qword ptr [rsi]
        vbroadcastss xmm5, [rbp]
        vmulps xmm4, xmm4, xmm5
        vfmadd231ps xmm6, xmm0, xmm4
        add rsi, 8
        add rbp, 4
        add edi, 32
        cmp rdi, r10
        jb v8_b
        vmovups [r11+r12*4], xmm6
        add r12d, 4
        jmp v8_row
v8_done:pop rsi
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# mv_q4(edi=r0, esi=r1): one token, 4-bit weights: per row in/2 bytes (block of 32: byte k
# = q[k] | q[k+8]<<4, byte 8+k = q[16+k] | q[24+k]<<4), then fp16 scales [rows/4][in/32][4], then
# fp16 mins in the same layout. w = q*scale + min, so row.x = sum_b scale*xs8*(q.xq8)_b + min*xsum[b].
        .macro Q4ROW ptr, j                  # ymm\j = q.xq8 over this block (int32 x 8) for one row
        vmovdqu xmm12, [\ptr+rdi]
        vpsrlw xmm13, xmm12, 4
        vinserti128 ymm12, ymm12, xmm13, 1   # low nibbles | high nibbles = q0-7 q16-23 | q8-15 q24-31
        vpand ymm12, ymm12, ymm15
        vpmaddubsw ymm12, ymm12, ymm8
        vpmaddwd ymm\j, ymm12, ymm14
        .endm
mv_q4:  push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        push rsi                             # [rsp] = r1
        lea r8, [rip+xq8]
        mov r9, [rip+job_w]
        mov r10, [rip+job_in]
        mov r11, [rip+job_y]
        mov rbx, r10
        shr rbx, 1                           # row bytes
        mov rax, [rip+job_rows]
        imul rax, rbx
        lea r14, [r9+rax]                    # scales
        mov rax, [rip+job_rows]
        imul rax, r10
        shr rax, 4                           # rows * in/32 * 2 bytes
        lea r15, [r14+rax]                   # mins
        vpbroadcastb ymm15, [rip+c_nib]
        vpbroadcastw ymm14, [rip+c_one16]
        mov r12d, edi
q4_row: cmp r12d, [rsp]
        jae q4_done
        mov eax, r12d
        imul rax, rbx
        add rax, r9
        lea rcx, [rax+rbx]
        lea rdx, [rcx+rbx]
        lea r13, [rdx+rbx]
        mov esi, r12d                        # scale/min offset of the 4-row group: (r/4) * in/4 bytes
        shr esi, 2
        mov rdi, r10
        shr rdi, 2
        imul rsi, rdi
        lea rbp, [rip+xs8]
        vxorps xmm6, xmm6, xmm6
        xor edi, edi                         # block byte offset in the row (16 per block)
q4_b:   vmovdqu ymm8, [r8+rdi*2]
        Q4ROW rax, 0
        Q4ROW rcx, 1
        Q4ROW rdx, 2
        Q4ROW r13, 3
        RED4
        vcvtph2ps xmm4, qword ptr [r14+rsi]
        vbroadcastss xmm5, [rbp]
        vmulps xmm4, xmm4, xmm5
        vfmadd231ps xmm6, xmm0, xmm4
        vcvtph2ps xmm5, qword ptr [r15+rsi]
        vbroadcastss xmm7, [rbp+xsum-xs8]    # xsum[b] (same index as xs8)
        vfmadd231ps xmm6, xmm5, xmm7
        add rsi, 8
        add rbp, 4
        add edi, 16
        cmp rdi, rbx
        jb q4_b
        vmovups [r11+r12*4], xmm6
        add r12d, 4
        jmp q4_row
q4_done:pop rsi
        pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# mv_part(edi = job generation): claim chunks of the job's items and run job_fn on them until none
# are left. A claim is a cmpxchg on (generation, next item), so a thread that arrives late (or was
# descheduled by the host) cannot take items of a later job; the job ends when all its items are done,
# not when every thread has checked in.
mv_part:
        push rbx
        push r12
        push r13
        mov r12d, edi
1:      mov rax, [rip+job_next]
2:      mov rdx, rax
        shr rdx, 32
        cmp edx, r12d
        jne 3f                               # a later job: ours is finished
        mov ecx, eax
        cmp rcx, [rip+job_rows]
        jae 3f
        mov ebx, [rip+job_chunk]
        lea rdx, [rax+rbx]
        lock cmpxchg [rip+job_next], rdx     # claim items ecx .. ecx+chunk (rax reloaded on failure)
        jne 2b
        mov edi, ecx
        lea esi, [rcx+rbx]
        mov rdx, [rip+job_rows]
        cmp rsi, rdx
        cmova esi, edx
        mov r13d, esi
        sub r13d, edi                        # items claimed
        call qword ptr [rip+job_fn]
        lock add [rip+job_ndone], r13d
        jmp 1b
3:      pop r13
        pop r12
        pop rbx
        ret

# parallel(rdi = fn, ecx = items, edx = chunk): run fn(edi = first, esi = end) over 0..items on all threads
parallel:
        mov [rip+job_fn], rdi
        mov eax, ecx
        mov [rip+job_rows], rax
        call cur_nth
        mov [rip+job_nth], eax
        cmp eax, 1
        je 5f
        mov [rip+job_chunk], edx
        mov dword ptr [rip+job_ndone], 0
        mov eax, [rip+job_gen]
        inc eax
        push rax                             # this job's generation
        shl rax, 32
        mov [rip+job_next], rax
        lock inc dword ptr [rip+job_gen]     # publish (full barrier)
        cmp dword ptr [rip+sleepers], 0
        jne 1f
        mov eax, [rip+job_nth]
        cmp eax, [rip+nthreads]
        jbe 2f
        cmp dword ptr [rip+sleepers_hi], 0
        je 2f
1:      mov eax, 202                         # futex(job_gen, FUTEX_WAKE_PRIVATE, INT_MAX)
        lea rdi, [rip+job_gen]
        mov esi, 129
        mov edx, 0x7fffffff
        syscall
2:      pop rdi
        call mv_part
3:      mov eax, [rip+job_ndone]
        cmp rax, [rip+job_rows]
        jae 4f
        pause
        jmp 3b
4:      ret
5:      mov esi, ecx
        mov rax, rdi
        xor edi, edi
        jmp rax

# cur_nth: eax = threads for jobs of the current step (batch_threads when it has several tokens)
cur_nth:mov eax, [rip+nthreads]
        cmp dword ptr [rip+g_T], 1
        jbe 1f
        mov eax, [rip+nth_pf]
1:      ret

# matvec(rdi=x f32 [T][in], rsi=W [rows][in], edx=in (mult. of 32), ecx=rows (mult. of 4), r8=y f32 [T][rows],
# r9d=T) in the weight format of the run; matvec_k: format in eax (0 bf16, 1 int8, 2 4-bit, T must be 1)
matvec: mov eax, [rip+quant]
matvec_k:
        cmp r9d, 1                           # one token: quantise x for the integer kernels
        jne 7f
        cmp eax, 1
        jne 6f
        call quant16
        mov eax, 3
        jmp 7f
6:      cmp eax, 2
        jne 7f
        call quant8p
        mov eax, 2
7:      mov [rip+job_q], eax
        mov [rip+job_x], rdi
        mov [rip+job_w], rsi
        mov [rip+job_in], rdx
        mov [rip+job_y], r8
        mov r9d, r9d
        mov [rip+job_t], r9
        mov [rip+job_rows], rcx
        cmp ecx, 256
        jb 5f
        mov r8d, ecx                         # chunk = rows / (4 * threads), multiple of 4, >= 16
        call cur_nth
        shl eax, 2
        mov r9d, eax
        mov eax, ecx
        xor edx, edx
        div r9d
        and eax, -4
        cmp eax, 16
        jae 4f
        mov eax, 16
4:      mov edx, eax
        mov ecx, r8d
        lea rdi, [rip+mv_range]
        jmp parallel
5:      xor edi, edi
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
wk_zz:  lea r14, [rip+sleepers]              # sleep on the futex until the next job
        cmp ebx, [rip+nthreads]
        jb 1f
        lea r14, [rip+sleepers_hi]
1:      lock inc dword ptr [r14]
        mov eax, 202                         # futex(job_gen, FUTEX_WAIT_PRIVATE, r15d, NULL)
        lea rdi, [rip+job_gen]
        mov esi, 128
        mov edx, r15d
        xor r10d, r10d
        syscall
        lock dec dword ptr [r14]
        jmp wk_loop
wk_go:  mov r15d, eax
        cmp ebx, [rip+job_nth]               # not needed for this job: sleep instead of spinning
        jae wk_zz
        mov edi, r15d
        call mv_part
        jmp wk_loop

# ---------------------------------------------------------------------------- layers
# The layers work on the batch: bufX/bufH/bufT hold g_T tokens. Matrices run on the whole batch at once;
# the per-token parts (conv, recurrence, attention) run token by token on copies in the one-token buffers.

# copyf(rdi = dst, rsi = src, ecx = floats, multiple of 8)
copyf:  xor eax, eax
1:      vmovups ymm0, [rsi+rax*4]
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, ecx
        jb 1b
        ret

# norm_rows(rdi = src [T][D], rsi = dst [T][D], rdx = gain): rmsnorm of each token row
norm_rows:
        push r12
        push r13
        push r14
        push r15
        mov r12, rdi
        mov r13, rsi
        mov r14, rdx
        xor r15d, r15d
1:      cmp r15d, [rip+g_T]
        jae 2f
        mov rdi, r12
        mov rsi, r13
        mov rdx, r14
        mov ecx, D
        call rmsnorm
        add r12, D*4
        add r13, D*4
        inc r15d
        jmp 1b
2:      pop r15
        pop r14
        pop r13
        pop r12
        ret

# mlp: rbp = layer slot row. bufH -> bufT
mlp:    MATVEC bufH, [rbp+2*8], D, FF, bufG
        MATVEC bufH, [rbp+3*8], D, FF, bufU
        lea rdi, [rip+bufG]
        mov ecx, [rip+g_T]
        imul ecx, ecx, FF
        push rcx
        call silu_buf
        pop rcx
        lea rdi, [rip+bufG]
        lea rsi, [rip+bufU]
        xor eax, eax
1:      vmovups ymm0, [rdi+rax*4]
        vmulps ymm0, ymm0, [rsi+rax*4]
        vmovups [rdi+rax*4], ymm0
        add eax, 8
        cmp eax, ecx
        jb 1b
        MATVEC bufG, [rbp+4*8], FF, D, bufT
        ret

# attn_layer: rbp = slot row, r12d = position of the batch's first token, ebx = full-attention layer index.
# bufH -> bufT. Inside the token loop r12d is the token's position.
attn_layer:
        push r13
        push r14
        MATVEC bufH, [rbp+5*8], D, 4096, bufQKV
        MATVEC bufH, [rbp+6*8], D, 512, bufK
        MATVEC bufH, [rbp+7*8], D, 512, bufV
        TICK 5                               # 5: attention q/k/v projections
        mov dword ptr [rip+g_t], 0
at_t:   mov eax, [rip+g_t]
        cmp eax, [rip+g_T]
        jae at_done
        mov r12d, [rip+g_p0]
        add r12d, eax
        COPYIN pqkv, bufQKV, 4096
        COPYIN pk, bufK, 512
        COPYIN pv, bufV, 512
        call rope_tables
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
        COPYOUT qn, bufQN, 2048
        inc dword ptr [rip+g_t]
        jmp at_t
at_done:mov r12d, [rip+g_p0]
        mov [rip+cur_attn], ebx              # scores, softmax, values: every (token, head) on the pool
        lea rdi, [rip+attn_job]
        mov ecx, [rip+g_T]
        shl ecx, 3
        mov edx, 1
        call parallel
        mov dword ptr [rip+g_t], 0           # output gate: ao *= sigmoid(gate)
at_g:   mov eax, [rip+g_t]
        cmp eax, [rip+g_T]
        jae at_gd
        xor r13d, r13d
5:      mov eax, [rip+g_t]
        shl eax, 14
        lea rdi, [rip+bufQKV+1024]
        add rdi, rax
        mov eax, r13d
        shl eax, 11
        add rdi, rax
        mov r14, rdi
        mov ecx, 256
        call sigm_buf
        mov eax, [rip+g_t]
        shl eax, 13
        lea rdi, [rip+bufAO]
        add rdi, rax
        mov eax, r13d
        shl eax, 10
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
        inc dword ptr [rip+g_t]
        jmp at_g
at_gd:  TICK 6                               # 6: q/k norm, rope, scores, softmax, gate
        MATVEC bufAO, [rbp+8*8], 2048, D, bufT
        TICK 7                               # 7: attention output projection
        pop r14
        pop r13
        ret

# rope_tables: ropec/ropes for position r12d
rope_tables:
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
        ret

# attn_job(edi = first item, esi = end): item = token*8 + head of the batch (pool job). Each thread
# uses its own scores buffer, found from its stack (workers' stacks lie in `stacks`; the main thread's does not).
attn_job:
        push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        push rsi                             # [rsp+8] = end
        push rdi                             # [rsp] = item
        mov rax, rsp
        lea rcx, [rip+stacks]
        sub rax, rcx
        jb 1f
        xor edx, edx
        mov ecx, STK
        div rcx
        cmp rax, NTMAX
        jb 2f
1:      xor eax, eax
2:      imul rax, rax, (CTX+8)*4
        lea rbp, [rip+tscores]
        add rbp, rax
        mov ebx, [rip+cur_attn]
3:      mov eax, [rsp]
        cmp eax, [rsp+8]
        jae 4f
        mov r13d, eax
        and r13d, 7                          # head
        shr eax, 3                           # token
        mov r12d, [rip+g_p0]
        add r12d, eax
        shl eax, 13
        lea r14, [rip+bufQN]
        add r14, rax
        lea r15, [rip+bufAO]
        add r15, rax
        call attn_head
        inc dword ptr [rsp]
        jmp 3b
4:      pop rdi
        pop rsi
        pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# attn_head: r13d = q head, ebx = layer index, r12d = pos, r14 = q of the token (8 heads x 256),
# r15 = its output (8 x 256), rbp = scores buffer. Writes out[head*256 ..]
attn_head:
        mov eax, r13d
        shl eax, 10
        lea rsi, [r14+rax]                   # q
        mov eax, ebx
        imul rax, rax, KV_LAYER
        mov ecx, r13d
        shr ecx, 2                           # kv head = q head / 4
        shl ecx, 10
        add rax, rcx
        mov r9, rax                          # offset of kv head inside cache rows
        lea rdi, [rip+kcache]
        add rdi, r9
        mov r8, rbp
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
        lea r11, [r15+rax]                   # output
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

# lin_layer: rbp = slot row, r15d = linear layer index. bufH -> bufT (gated delta rule)
lin_layer:
        push r13
        push r14
        MATVEC bufH, [rbp+5*8], D, 6144, bufQKV
        MATVEC bufH, [rbp+6*8], D, 2048, bufZ
        MATVEC bufH, [rbp+7*8], D, 16, bufB
        MATVEC bufH, [rbp+8*8], D, 16, bufA
        TICK 1                               # 1: linear-attn input projections
        mov dword ptr [rip+g_t], 0
ll_t:   mov eax, [rip+g_t]
        cmp eax, [rip+g_T]
        jae ll_done
        COPYIN pqkv, bufQKV, 6144
        COPYIN pz, bufZ, 2048
        COPYIN pb, bufB, 16
        COPYIN pa, bufA, 16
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
        TICK 2                               # 2: conv, gates, l2 norms
        mov [rip+cur_lin], r15d              # the 16 heads on the thread pool
        lea rdi, [rip+delta_job]
        mov ecx, 16
        mov edx, 1
        call parallel
        TICK 3                               # 3: delta-rule recurrence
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
        COPYOUT ao, bufAO, 2048
        inc dword ptr [rip+g_t]
        jmp ll_t
ll_done:MATVEC bufAO, [rbp+13*8], 2048, D, bufT
        TICK 4                               # 4: gated norm + output projection
        pop r14
        pop r13
        ret

# delta_job(edi = first head, esi = end): the delta rule for heads of linear layer cur_lin (pool job)
delta_job:
        push r13
        push r15
        push rsi
        mov r15d, [rip+cur_lin]
        mov r13d, edi
1:      cmp r13d, [rsp]
        jae 2f
        call delta_head
        inc r13d
        jmp 1b
2:      pop rsi
        pop r15
        pop r13
        ret

# delta_head: r13d = head, r15d = linear layer index. The recurrent state S[k][v] (128x128) is kept
# without the previous token's rank-1 update, which waits in dpend as (kp, dp) and is applied while
# S streams through, so S is read and written once per token instead of twice:
#   S = decay*(S + kp dp^T); kv = S^T k; sq = S^T q; delta = (v - kv)*beta
#   out = sq + delta*(k.q)  (= (S + k delta^T)^T q);  then kp, dp = k, delta
        .macro DHCOL j, s                    # column group j of this quarter for row kk
        vmovups ymm12, [rax+\j*32]
        vfmadd231ps ymm12, ymm8, [rbx+512+rdx+\j*32]
        vmulps ymm12, ymm12, ymm9
        vmovups [rax+\j*32], ymm12
        vfmadd231ps ymm\j, ymm12, ymm10
        vfmadd231ps ymm\s, ymm12, ymm11
        .endm
delta_head:
        push rbx
        mov eax, r15d
        shl eax, 4
        add eax, r13d                        # state index = layer*16 + head
        mov ecx, eax
        imul rax, rax, 65536
        lea rsi, [rip+dstate]
        add rsi, rax                         # S
        imul ecx, ecx, DPEND
        lea rbx, [rip+dpend]
        add rbx, rcx                         # kp[128], dp[128]
        mov eax, r13d
        shl eax, 9
        lea r9, [rip+pqkv]
        add r9, rax                          # q
        lea r10, [r9+8192]                   # k
        lea r11, [r9+16384]                  # v
        lea r8, [rip+kvm]
        add r8, rax                          # kv scratch of this head
        lea rdi, [rip+ao]
        add rdi, rax                         # out
        lea rax, [rip+pa]
        vbroadcastss ymm9, [rax+r13*4]       # decay
        xor edx, edx                         # column quarter: byte offset 0, 128, 256, 384
dh_1:   .irp j,0,1,2,3,4,5,6,7
        vxorps ymm\j, ymm\j, ymm\j
        .endr
        lea rax, [rsi+rdx]
        xor ecx, ecx
dh_1k:  vbroadcastss ymm8, [rbx+rcx*4]       # kp[kk]
        vbroadcastss ymm10, [r10+rcx*4]      # k[kk]
        vbroadcastss ymm11, [r9+rcx*4]       # q[kk]
        DHCOL 0, 4
        DHCOL 1, 5
        DHCOL 2, 6
        DHCOL 3, 7
        add rax, 512
        inc ecx
        cmp ecx, 128
        jb dh_1k
        .irp j,0,1,2,3
        vmovups [r8+rdx+\j*32], ymm\j
        .endr
        vmovups [rdi+rdx], ymm4
        vmovups [rdi+rdx+32], ymm5
        vmovups [rdi+rdx+64], ymm6
        vmovups [rdi+rdx+96], ymm7
        add edx, 128
        cmp edx, 512
        jb dh_1
        vxorps ymm0, ymm0, ymm0              # k.q
        xor eax, eax
1:      vmovups ymm1, [r10+rax*4]
        vfmadd231ps ymm0, ymm1, [r9+rax*4]
        add eax, 8
        cmp eax, 128
        jb 1b
        HSUM
        vbroadcastss ymm14, xmm0
        lea rax, [rip+pb]
        vbroadcastss ymm13, [rax+r13*4]      # beta
        xor eax, eax
2:      vmovups ymm0, [r11+rax*4]            # delta = (v - kv)*beta
        vsubps ymm0, ymm0, [r8+rax*4]
        vmulps ymm0, ymm0, ymm13
        vmovups [rbx+512+rax*4], ymm0        # dp = delta
        vmovups ymm1, [rdi+rax*4]
        vfmadd231ps ymm1, ymm0, ymm14        # out = sq + delta*(k.q)
        vmovups [rdi+rax*4], ymm1
        vmovups ymm1, [r10+rax*4]            # kp = k
        vmovups [rbx+rax*4], ymm1
        add eax, 8
        cmp eax, 128
        jb 2b
        pop rbx
        ret

# stepn(rdi = token ids, esi = T (1..TMAX), edx = position of the first, ecx = logits mode):
# run T tokens through the model. Logits for the last token: mode 0 none, 1 candidates (4-bit scan +
# int8 rescoring into cand_i and logits), 2 exact full logits (dump). x = last token's hidden state.
stepn:  push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        mov [rip+g_T], esi
        mov [rip+g_p0], edx
        mov r12d, edx
        mov r14d, ecx
        mov r13, rdi
        vxorps ymm0, ymm0, ymm0              # reset the cycle counters for this step
        vmovups [rip+counters], ymm0
        vmovups [rip+counters+32], ymm0
        vmovups [rip+counters+64], ymm0
        MARK
        lea rdi, [rip+bufX]                    # bufX[t] = embed[token] (bf16 -> f32)
        xor edx, edx
0:      cmp edx, [rip+g_T]
        jae 2f
        mov eax, [r13+rdx*4]
        shl rax, 11
        add rax, [rip+slots]
        xor ecx, ecx
1:      vpmovzxwd ymm0, [rax+rcx*2]
        vpslld ymm0, ymm0, 16
        vmovups [rdi+rcx*4], ymm0
        add ecx, 8
        cmp ecx, D
        jb 1b
        add rdi, D*4
        inc edx
        jmp 0b
2:      TICK 0                               # 0: embedding
        xor r13d, r13d                       # layer
        xor ebx, ebx                         # full-attention index
        xor r15d, r15d                       # linear-attention index
st_l:   cmp r13d, [rip+nlayers]
        jae st_end
        mov eax, r13d
        shl eax, 7
        lea rbp, [rip+slots+64]
        add rbp, rax                         # this layer's slot row
        lea rdi, [rip+bufX]
        lea rsi, [rip+bufH]
        mov rdx, [rbp]
        call norm_rows
        TICK 9                               # 9: norms + residual adds
        mov eax, r13d
        and eax, 3
        cmp eax, 3
        jne 3f
        call attn_layer
        inc ebx
        jmp 4f
3:      call lin_layer
        inc r15d
4:      lea rdi, [rip+bufX]
        lea rsi, [rip+bufT]
        mov ecx, [rip+g_T]
        imul ecx, ecx, D
        call vadd
        lea rdi, [rip+bufX]
        lea rsi, [rip+bufH]
        mov rdx, [rbp+8]
        call norm_rows
        TICK 9
        call mlp
        TICK 8                               # 8: MLP
        lea rdi, [rip+bufX]
        lea rsi, [rip+bufT]
        mov ecx, [rip+g_T]
        imul ecx, ecx, D
        call vadd
        mov eax, [rip+g_T]                   # hidden-state norm of the last token after this layer
        dec eax
        imul eax, eax, D*4
        lea rdi, [rip+bufX]
        add rdi, rax
        vxorps ymm0, ymm0, ymm0
        xor eax, eax
7:      vmovups ymm1, [rdi+rax*4]
        vfmadd231ps ymm0, ymm1, ymm1
        add eax, 8
        cmp eax, D
        jb 7b
        HSUM
        vsqrtss xmm0, xmm0, xmm0
        lea rax, [rip+xnorms]
        vmovss [rax+r13*4], xmm0
        TICK 9
        inc r13d
        jmp st_l
st_end: mov eax, [rip+g_T]                   # x = the last token's row
        dec eax
        imul eax, eax, D*4
        lea rsi, [rip+bufX]
        add rsi, rax
        lea rdi, [rip+x]
        mov ecx, D
        call copyf
        test r14d, r14d
        jz 5f
        lea rdi, [rip+x]
        lea rsi, [rip+h]
        mov rdx, [rip+slots+8]
        mov ecx, D
        call rmsnorm
        call lm_head
        TICK 10                              # 10: final norm + output layer
5:      pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

# lm_head: r14d = mode (1 candidates, 2 exact). h -> logits, cand_i (TOPK token ids)
lm_head:
        cmp dword ptr [rip+quant], 0
        jne 1f
        mov rsi, [rip+slots]                 # bf16: exact logits from the tied embeddings
        xor eax, eax
        jmp 3f
1:      cmp r14d, 2
        jne 2f
        mov rsi, [rip+slots+3*8]             # exact: the int8 copy
        mov eax, 1
        jmp 3f
2:
        mov rsi, [rip+slots+4*8]
        mov eax, 2
3:      push rax
        lea rdi, [rip+h]
        mov edx, D
        mov ecx, NV
        lea r8, [rip+logits]
        mov r9d, 1
        call matvec_k
        call topk
        pop rax
        cmp eax, 2
        jne 4f
        call rescore
4:      ret

# topk: cand_i = ids of the TOPK largest logits (cand_v: their values, sorted descending)
topk:   lea rdi, [rip+cand_v]
        lea r8, [rip+cand_i]
        vbroadcastss ymm0, [rip+c_neg]
        xor eax, eax
1:      vmovups [rdi+rax*4], ymm0
        mov dword ptr [r8+rax*4], 0
        mov dword ptr [r8+rax*4+4], 0
        mov dword ptr [r8+rax*4+8], 0
        mov dword ptr [r8+rax*4+12], 0
        mov dword ptr [r8+rax*4+16], 0
        mov dword ptr [r8+rax*4+20], 0
        mov dword ptr [r8+rax*4+24], 0
        mov dword ptr [r8+rax*4+28], 0
        add eax, 8
        cmp eax, TOPK
        jb 1b
        vmovaps ymm7, ymm0                   # threshold = smallest kept value
        lea rsi, [rip+logits]
        xor ecx, ecx
tk_scan:vcmpps ymm1, ymm7, [rsi+rcx*4], 1    # threshold < v
        vmovmskps eax, ymm1
        test eax, eax
        jnz tk_hit
tk_nx:  add ecx, 8
        cmp ecx, NV
        jb tk_scan
        ret
tk_hit: tzcnt r9d, eax                       # insert each lane above the threshold
        btr eax, r9d
        add r9d, ecx
        vmovss xmm0, [rsi+r9*4]
        vucomiss xmm0, [rdi+(TOPK-1)*4]
        jbe 4f
        mov edx, TOPK-1
2:      test edx, edx
        jz 3f
        vmovss xmm1, [rdi+rdx*4-4]
        vucomiss xmm0, xmm1
        jbe 3f
        vmovss [rdi+rdx*4], xmm1
        mov r10d, [r8+rdx*4-4]
        mov [r8+rdx*4], r10d
        dec edx
        jmp 2b
3:      vmovss [rdi+rdx*4], xmm0
        mov [r8+rdx*4], r9d
4:      test eax, eax
        jnz tk_hit
        vbroadcastss ymm7, [rdi+(TOPK-1)*4]
        jmp tk_nx

# rescore: logits[c] = exact int8 h.W[c] for every candidate c (int8 lm head in slot 3)
rescore:
        push rbx
        push r12
        mov r8, [rip+slots+3*8]              # int8 rows
        mov r9, r8
        add r9, NV*D                         # fp16 scales [NV/4][D/32][4]
        lea r10, [rip+h]
        lea r11, [rip+logits]
        xor r12d, r12d
rs_c:   lea rax, [rip+cand_i]
        mov ebx, [rax+r12*4]                 # token id
        mov rax, rbx
        shl rax, 10
        add rax, r8                          # its row
        mov ecx, ebx                         # its scales: (id/4)*(D/32)*8 + (id%4)*2
        shr ecx, 2
        imul ecx, ecx, D/4
        mov edx, ebx
        and edx, 3
        lea rcx, [rcx+rdx*2]
        add rcx, r9
        vxorps ymm6, ymm6, ymm6
        xor edx, edx
rs_b:   vpmovsxbd ymm0, [rax+rdx]
        vcvtdq2ps ymm0, ymm0
        vmulps ymm4, ymm0, [r10+rdx*4]
        vpmovsxbd ymm0, [rax+rdx+8]
        vcvtdq2ps ymm0, ymm0
        vfmadd231ps ymm4, ymm0, [r10+rdx*4+32]
        vpmovsxbd ymm0, [rax+rdx+16]
        vcvtdq2ps ymm0, ymm0
        vfmadd231ps ymm4, ymm0, [r10+rdx*4+64]
        vpmovsxbd ymm0, [rax+rdx+24]
        vcvtdq2ps ymm0, ymm0
        vfmadd231ps ymm4, ymm0, [r10+rdx*4+96]
        vpbroadcastw xmm5, word ptr [rcx]
        vcvtph2ps ymm5, xmm5
        vfmadd231ps ymm6, ymm4, ymm5
        add rcx, 8
        add edx, 32
        cmp edx, D
        jb rs_b
        vmovaps ymm0, ymm6
        HSUM
        vmovss [r11+rbx*4], xmm0
        inc r12d
        cmp r12d, TOPK
        jb rs_c
        pop r12
        pop rbx
        ret

# ---------------------------------------------------------------------------- sampling
# sample: eax = next token (greedy if temp == 0; else temperature + top-k 20 + top-p 0.8)
sample: MARK
        call sample_core
        push rax
        TICK 11                              # 11: sampling (+ stats)
        pop rax
        ret

# The candidates are the TOPK output-layer winners (cand_i, exact logits in logits[id]); the true
# top 20 is among them.
sample_core:
        lea rsi, [rip+logits]
        lea r10, [rip+cand_i]
        cmp dword ptr [rip+temp], 0
        jne sp_k
        cmp dword ptr [rip+stats], 0
        jne sp_k
        mov eax, [r10]
        vmovss xmm1, [rsi+rax*4]
        mov ecx, 1
1:      mov edx, [r10+rcx*4]
        vmovss xmm0, [rsi+rdx*4]
        vucomiss xmm0, xmm1
        jbe 2f
        vmovaps xmm1, xmm0
        mov eax, edx
2:      inc ecx
        cmp ecx, TOPK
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
        xor r11d, r11d
sp_scan:mov ecx, [r10+r11*4]
        vmovss xmm0, [rsi+rcx*4]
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
sp_next:inc r11d
        cmp r11d, TOPK
        jb sp_scan
        cmp dword ptr [rip+stats], 0
        je sp_t
        call stats_fill
sp_t:   lea rdi, [rip+topv]
        lea r8, [rip+topi]
        cmp dword ptr [rip+temp], 0
        jne sp_p
        mov dword ptr [rip+rec_kept], 1      # greedy with stats: the top candidate
        mov eax, [r8]
        ret
sp_p:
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
        mov [rip+rec_kept], ecx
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

# stats_fill: copy the top-20 ids/logits into the record and compute logsumexp over all logits
stats_fill:
        lea rsi, [rip+topi]
        lea rdi, [rip+rec_ids]
        mov ecx, 20
        rep movsd
        lea rsi, [rip+topv]
        lea rdi, [rip+rec_lg]
        mov ecx, 20
        rep movsd
        vbroadcastss ymm6, [rip+topv]        # max logit
        vxorps ymm7, ymm7, ymm7
        lea rsi, [rip+logits]
        xor ecx, ecx
1:      vmovups ymm0, [rsi+rcx*4]
        vsubps ymm0, ymm0, ymm6
        call vexp
        vaddps ymm7, ymm7, ymm0
        add ecx, 8
        cmp ecx, NV
        jb 1b
        vmovaps ymm0, ymm7
        HSUM
        vmovss [rip+fscratch], xmm0
        fldln2
        fld dword ptr [rip+fscratch]
        fyl2x
        fadd dword ptr [rip+topv]
        fstp dword ptr [rip+rec_lse]
        ret

# nsnow: rax = CLOCK_MONOTONIC in ns
nsnow:  mov eax, 228
        mov edi, 1
        lea rsi, [rip+tsbuf]
        syscall
        mov rax, [rip+tsbuf]
        imul rax, rax, 1000000000
        add rax, [rip+tsbuf+8]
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
2:      mov eax, [rip+nthreads]              # batch threads (default: threads)
        mov [rip+nth_pf], eax
        cmp qword ptr [r12], 7
        jb 1f
        mov rsi, [r12+56]
        call atoi
        test eax, eax
        jz 1f
        cmp eax, NTMAX
        ja 1f
        mov [rip+nth_pf], eax
1:      mov eax, [rip+nthreads]
        cmp eax, [rip+nth_pf]
        jae 1f
        mov eax, [rip+nth_pf]
1:      mov [rip+nth_all], eax
      mov rsi, [rip+sm_base]               # pointer table -> absolute addresses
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
6:      cmp r12d, [rip+nth_all]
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
        call nsnow                           # calibrate the cycle counter (20 ms)
        mov r13, rax
        rdtsc
        shl rdx, 32
        or rax, rdx
        mov r14, rax
        mov qword ptr [rip+ts2], 0
        mov qword ptr [rip+ts2+8], 20000000
        mov eax, 35
        lea rdi, [rip+ts2]
        xor esi, esi
        syscall
        rdtsc
        shl rdx, 32
        or rax, rdx
        sub rax, r14
        imul rax, rax, 1000000
        mov r14, rax
        call nsnow
        sub rax, r13
        mov rcx, rax
        mov rax, r14
        xor edx, edx
        div rcx
        mov [rip+rec_khz], eax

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
        mov rcx, 18*LIN_STATE + 18*CONV_STATE + 18*16*DPEND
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
        mov ecx, eax                         # bit 30: stats mode
        shr ecx, 30
        and ecx, 1
        mov [rip+stats], ecx
        and eax, 0x3FFFFFFF
        mov [rip+temp], eax
        test eax, eax
        jz 2f
        vcvtsi2ss xmm0, xmm0, eax
        vmovss xmm1, [rip+c_1000]
        vdivss xmm1, xmm1, xmm0
        vmovss [rip+inv_temp], xmm1
2:      xor r13d, r13d                       # prefill, TMAX tokens per batch
m_pre:  mov esi, [rip+req_n]
        sub esi, r13d
        jbe m_gen
        mov eax, CTX
        sub eax, [rip+g_pos]
        jbe m_done
        cmp esi, TMAX
        jbe 1f
        mov esi, TMAX
1:      cmp esi, eax
        cmova esi, eax                       # n = min(left, TMAX, room)
        lea eax, [r13+rsi]
        xor ecx, ecx                         # logits only for the last prompt token
        cmp eax, [rip+req_n]
        jne 1f
        mov ecx, 1
        cmp dword ptr [rip+req_temp], 0xFFFFFFFF
        jne 1f
        mov ecx, 2                           # dump: exact full logits
1:      push rsi
        push rsi
        lea rdi, [rip+ids]
        lea rdi, [rdi+r13*4]
        mov edx, [rip+g_pos]
        call stepn
        pop rsi
        pop rsi
        add [rip+g_pos], esi
        add r13d, esi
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
        cmp dword ptr [rip+stats], 0
        je m_tok
        mov dword ptr [rip+rec_mark], 0xFFFFFFFD
        lea rsi, [rip+rec_mark]
        mov edx, REC_LEN
        call write_all
m_tok:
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
        lea rdi, [rip+tokbuf]
        mov esi, 1
        mov edx, eax
        mov ecx, 1
        call stepn
        inc dword ptr [rip+g_pos]
        inc r13d
        jmp 4b
m_done: call send_end
        jmp m_loop
m_exit: mov eax, 231
        xor edi, edi
        syscall
        .section .note.GNU-stack,"",@progbits
