'use strict';
// PARTS (Claude, 8 Dec 2026, make_part.js): opts.windows = the window numbers to judge, opts.onWindow(record) after each. Nothing else of Neon's is changed.
// judge.js: Exact Out-of-Core Krasikov-Lagarias Certificate Judge
// Uses 3-adic discrete logarithm + linearized periodic windowing + WebAssembly i64 exact integer arithmetic.
// Zero scratch disk, bounded memory (configurable budget, << 260 MB RSS at k=19), 100% sequential file reads.

const fs = require('fs');
const path = require('path');

const POW40_BIG = 1n << 40n;
const POW45 = 35184372088832.0; // 2^45 exact in IEEE 754 float64
const MAGIC_EXPECTED = 0x5a4b4c3233n;
const SCALE_BITS = 8; // Exact rational c(i) = C(i) / 2^8; flooring loss < 1.45 / 256 < 0.0057 units of c'
const SCALE_BIG = 1n << BigInt(SCALE_BITS);

// ============================================================================
// Minimal hand-written WebAssembly Binary Emitter (no external dependencies)
// ============================================================================
const W = {
  I32: 0x7f, I64: 0x7e, F32: 0x7d, F64: 0x7c, VOID: 0x40,
  BLOCK: 0x02, LOOP: 0x03, IF: 0x04, ELSE: 0x05, END: 0x0b,
  BR: 0x0c, BR_IF: 0x0d, RETURN: 0x0f, CALL: 0x10, DROP: 0x1a,
  LGET: 0x20, LSET: 0x21, LTEE: 0x22,
  I32_LD: 0x28, I64_LD: 0x29, F32_LD: 0x2a, F64_LD: 0x2b,
  I32_ST: 0x36, I64_ST: 0x37, F32_ST: 0x38, F64_ST: 0x39,
  I32_C: 0x41, I64_C: 0x42, F64_C: 0x44,
  I32_EQZ: 0x45, I32_EQ: 0x46, I32_NE: 0x47, I32_LT_S: 0x48, I32_LT_U: 0x49, I32_GT_S: 0x4a, I32_GE_S: 0x4e, I32_GE_U: 0x4f,
  I64_EQZ: 0x50, I64_EQ: 0x51, I64_LT_S: 0x53, I64_LT_U: 0x54, I64_GT_S: 0x55, I64_GE_S: 0x59,
  F64_LT: 0x63, F64_GT: 0x64, F64_LE: 0x65, F64_GE: 0x66,
  I32_ADD: 0x6a, I32_SUB: 0x6b, I32_MUL: 0x6c, I32_REM_U: 0x70, I32_AND: 0x71, I32_SHL: 0x74, I32_SHR_U: 0x76,
  I64_ADD: 0x7c, I64_SUB: 0x7d, I64_MUL: 0x7e, I64_AND: 0x83, I64_OR: 0x84, I64_SHL: 0x86, I64_SHR_U: 0x88,
  F64_FLOOR: 0x9c, F64_MUL: 0xa2, F64_DIV: 0xa3,
  I64_TRUNC_F64_U: 0xb1, F64_CVT_I64_S: 0xb9, F64_CVT_I64_U: 0xba, F64_PROM_F32: 0xbb,
};

function uleb(v) {
  const out = [];
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
  return out;
}

function sleb32(v) {
  const out = [];
  let x = v | 0;
  let more = true;
  while (more) {
    let b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function sleb64(v) {
  const out = [];
  let x = BigInt(v);
  let more = true;
  while (more) {
    let b = Number(x & 0x7fn);
    x >>= 7n;
    if ((x === 0n && (b & 0x40) === 0) || (x === -1n && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function f64Bytes(v) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, v, true);
  return Array.from(new Uint8Array(buf));
}

function encodeSection(id, payload) {
  return [id, ...uleb(payload.length), ...payload];
}

function encodeStr(s) {
  const bytes = Array.from(Buffer.from(s, 'utf8'));
  return [...uleb(bytes.length), ...bytes];
}

function encodeBody(localDecls, code) {
  // localDecls: array of [count, type]
  const body = [...uleb(localDecls.length)];
  for (const [cnt, typ] of localDecls) body.push(...uleb(cnt), typ);
  body.push(...code, W.END);
  return [...uleb(body.length), ...body];
}

function buildWasmBinary() {
  // Imports: env.memory
  // Functions:
  //   0: mulShift40(A_lo:i64, A_hi:i64, B:i64) -> i64
  //      exact floor((A * B) / 2^40) for A = A_hi*2^32 + A_lo (< 2^44), B < 2^56
  //   1: mulAddShift40(A_lo:i64, A_hi:i64, B:i64, C_lo:i64, C_hi:i64, D:i64) -> i64
  //      exact floor((A * B + C * D) / 2^40)
  //   2: scatter(filePtr:i32, dstPtr:i32, offPtr:i32, idxPtr:i32, strPtr:i32, S_win:i32, destM:i32, numBlocks:i32, fileStride:i32) -> void
  //   3: runWindow(
  //        req0Ptr:i32, req2Ptr:i32, d0Ptr:i32, d2Ptr:i32, cStatePtr:i32, outPtr:i32,
  //        S_win:i32, W_warm:i32, M:i32, M3:i32, p0Mod3Start:i32,
  //        Na:i64, N1:i64, N3:i64, Ka:i64
  //      ) -> void

  // Output struct at outPtr (all 8-byte aligned):
  //   [0]:  i64 failCount
  //   [8]:  i64 failSub0
  //   [16]: i64 failSub1
  //   [24]: i64 failSub2
  //   [32]: i64 borderlineCount (-2 <= diff < 0)
  //   [40]: i64 badFloatCount (x <= 0 || x >= 2 || NaN || cp == 0)
  //   [48]: i64 minMargin (signed i64, scaled by 2^8; initialized to 0x7fffffffffffffff)
  //   [56]: i32 minSlot, [60]: i32 minP1, [64]: i32 minSub, [68]: i32 sampleCount (max 32)
  //   [72]: i64 minC, [80]: i64 minReq
  //   [88]: f64 minRelMargin (initialized to +1e300)
  //   [96]: i32 minRelSlot, [100]: i32 minRelP1, [104]: i32 minRelSub, [108]: i32 pad
  //   [112]: i64 minMarginSub0, [120]: i64 minMarginSub1, [128]: i64 minMarginSub2
  //   [136]: samples[0..31], each 32 bytes:
  //          +0: i32 slot, +4: i32 p1, +8: i32 sub, +12: i32 pad
  //          +16: i64 cVal, +24: i64 reqVal

  const types = [
    [0x60, 3, W.I64, W.I64, W.I64, 1, W.I64], // 0: mulShift40
    [0x60, 6, W.I64, W.I64, W.I64, W.I64, W.I64, W.I64, 1, W.I64], // 1: mulAddShift40
    [0x60, 9, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, 0], // 2: scatter
    [0x60, 15, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I32, W.I64, W.I64, W.I64, W.I64, 0], // 3: runWindow
  ];

  // Helper to emit inline mulShift40 into (hi, lo) locals or stack
  // For function 0: params 0=A_lo, 1=A_hi, 2=B; locals 3=B_lo, 4=B_hi, 5=p00, 6=mid
  const f0Code = [
    // B_lo = B & 0xffffffff
    W.LGET, 2, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 3,
    // B_hi = B >>> 32
    W.LGET, 2, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 4,
    // p00 = A_lo * B_lo
    W.LGET, 0, W.LGET, 3, W.I64_MUL, W.LSET, 5,
    // mid = (p00 >>> 32) + A_lo * B_hi + A_hi * B_lo
    W.LGET, 5, W.I64_C, ...sleb64(32n), W.I64_SHR_U,
    W.LGET, 0, W.LGET, 4, W.I64_MUL, W.I64_ADD,
    W.LGET, 1, W.LGET, 3, W.I64_MUL, W.I64_ADD,
    W.LSET, 6,
    // return ((A_hi * B_hi) << 24) + (mid >>> 8)
    W.LGET, 1, W.LGET, 4, W.I64_MUL, W.I64_C, ...sleb64(24n), W.I64_SHL,
    W.LGET, 6, W.I64_C, ...sleb64(8n), W.I64_SHR_U,
    W.I64_ADD,
  ];
  const f0Body = encodeBody([[4, W.I64]], f0Code);

  // Function 1: mulAddShift40(0:A_lo, 1:A_hi, 2:B, 3:C_lo, 4:C_hi, 5:D) -> i64
  // locals: 6:lo_x, 7:hi_x, 8:p00, 9:mid, 10:hi1, 11:lo1, 12:hi2, 13:lo2
  function emitProd40(aLoIdx, aHiIdx, bIdx, hiOutIdx, loOutIdx) {
    return [
      W.LGET, bIdx, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 6,
      W.LGET, bIdx, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 7,
      W.LGET, aLoIdx, W.LGET, 6, W.I64_MUL, W.LSET, 8,
      W.LGET, 8, W.I64_C, ...sleb64(32n), W.I64_SHR_U,
      W.LGET, aLoIdx, W.LGET, 7, W.I64_MUL, W.I64_ADD,
      W.LGET, aHiIdx, W.LGET, 6, W.I64_MUL, W.I64_ADD,
      W.LSET, 9,
      // hiOut = ((A_hi * B_hi) << 24) + (mid >>> 8)
      W.LGET, aHiIdx, W.LGET, 7, W.I64_MUL, W.I64_C, ...sleb64(24n), W.I64_SHL,
      W.LGET, 9, W.I64_C, ...sleb64(8n), W.I64_SHR_U, W.I64_ADD, W.LSET, hiOutIdx,
      // loOut = (p00 & 0xffffffff) | ((mid & 0xff) << 32)
      W.LGET, 8, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND,
      W.LGET, 9, W.I64_C, ...sleb64(0xffn), W.I64_AND, W.I64_C, ...sleb64(32n), W.I64_SHL,
      W.I64_OR, W.LSET, loOutIdx,
    ];
  }
  const f1Code = [
    ...emitProd40(0, 1, 2, 10, 11),
    ...emitProd40(3, 4, 5, 12, 13),
    W.LGET, 10, W.LGET, 12, W.I64_ADD,
    W.LGET, 11, W.LGET, 13, W.I64_ADD, W.I64_C, ...sleb64(40n), W.I64_SHR_U,
    W.I64_ADD,
  ];
  const f1Body = encodeBody([[8, W.I64]], f1Code);

  // Function 2: scatter(0:filePtr, 1:dstPtr, 2:offPtr, 3:idxPtr, 4:strPtr, 5:S_win, 6:destM, 7:numBlocks, 8:fileStride)
  // locals (i32): 9:slot, 10:idx, 11:st, 12:dstBase, 13:srcPtr, 14:srcStep, 15:b, 16:dstStep
  const f2Code = [
    // if (numBlocks <= 0) return
    W.LGET, 7, W.I32_C, ...sleb32(0), W.I32_GE_S, W.I32_EQZ, W.IF, W.VOID, W.RETURN, W.END,
    // srcStep = fileStride << 2
    W.LGET, 8, W.I32_C, ...sleb32(2), W.I32_SHL, W.LSET, 14,
    // dstStep = destM << 2
    W.LGET, 6, W.I32_C, ...sleb32(2), W.I32_SHL, W.LSET, 16,
    // dstBase = dstPtr
    W.LGET, 1, W.LSET, 12,
    // slot = 0
    W.I32_C, ...sleb32(0), W.LSET, 9,
    W.BLOCK, W.VOID,
      W.LOOP, W.VOID,
        W.LGET, 9, W.LGET, 5, W.I32_GE_S, W.BR_IF, 1,
        // srcPtr = filePtr + (i32.load(offPtr + slot*4) << 2)
        W.LGET, 0,
        W.LGET, 2, W.LGET, 9, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD, W.I32_LD, 2, 0,
        W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD, W.LSET, 13,
        // idx = i32.load(idxPtr + slot*4)
        W.LGET, 3, W.LGET, 9, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD, W.I32_LD, 2, 0, W.LSET, 10,
        // st = i32.load(strPtr + slot*4)
        W.LGET, 4, W.LGET, 9, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD, W.I32_LD, 2, 0, W.LSET, 11,
        // b = 0
        W.I32_C, ...sleb32(0), W.LSET, 15,
        W.BLOCK, W.VOID,
          W.LOOP, W.VOID,
            W.LGET, 15, W.LGET, 7, W.I32_GE_S, W.BR_IF, 1,
            // dstBase[idx] = *srcPtr
            W.LGET, 12, W.LGET, 10, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD,
            W.LGET, 13, W.I32_LD, 2, 0,
            W.I32_ST, 2, 0,
            // srcPtr += srcStep
            W.LGET, 13, W.LGET, 14, W.I32_ADD, W.LSET, 13,
            // idx += st; if (idx >= destM) idx -= destM
            W.LGET, 10, W.LGET, 11, W.I32_ADD, W.LTEE, 10,
            W.LGET, 6, W.I32_GE_S,
            W.IF, W.VOID,
              W.LGET, 10, W.LGET, 6, W.I32_SUB, W.LSET, 10,
            W.END,
            // b++
            W.LGET, 15, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 15,
            W.BR, 0,
          W.END,
        W.END,
        // save idx back
        W.LGET, 3, W.LGET, 9, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD, W.LGET, 10, W.I32_ST, 2, 0,
        // dstBase += dstStep; slot++
        W.LGET, 12, W.LGET, 16, W.I32_ADD, W.LSET, 12,
        W.LGET, 9, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 9,
        W.BR, 0,
      W.END,
    W.END,
  ];
  const f2Body = encodeBody([[8, W.I32]], f2Code);

  // Function 3: runWindow
  // Params:
  //   0:req0Ptr, 1:req2Ptr, 2:d0Ptr, 3:d2Ptr, 4:cStatePtr, 5:outPtr,
  //   6:S_win, 7:W_warm, 8:M, 9:M3, 10:p0Mod3Start,
  //   11:Na, 12:N1, 13:N3, 14:Ka
  // Locals:
  //   i32 (15..29): 15:slot, 16:r1, 17:arc, 18:p1, 19:p0Mod3, 20:d0Row, 21:d2Row, 22:req0Row, 23:req2Row, 24:req0PrevRow,
  //                 25:MBytes, 26:M3Bytes, 27:tmpI32, 28:d0Indirect, 29:d2Indirect
  //   i64 (30..53): 30:Na_lo, 31:Na_hi, 32:N1_lo, 33:N1_hi, 34:N3_lo, 35:N3_hi, 36:Ka_lo, 37:Ka_hi,
  //                 38:cPrev, 39:c2, 40:c1, 41:c0, 42:d0Val, 43:d2Val,
  //                 44:req0S, 45:req2S, 46:req1S, 47:diff, 48:tmpI64,
  //                 49:minMargin, 50:failCnt, 51:badFltCnt, 52:cChk, 53:reqChk
  //   f64 (54..57): 54:fx, 55:rel, 56:minRel, 57:fTmp

  const i32LocalsCount = 15; // 15..29
  const i64LocalsCount = 24; // 30..53
  const f64LocalsCount = 4;  // 54..57

  // Helper: load float32 at addr (already on stack), validate 0 < x < 2, convert to exact floor(x * 2^45) in i64
  // Uses local 54 (fx) and local 48 (tmpI64), increments local 51 (badFltCnt) if invalid.
  function emitLoadCp(addrOps) {
    return [
      ...addrOps,
      W.F32_LD, 2, 0,
      W.F64_PROM_F32, W.LTEE, 54,
      // check (fx > 0.0) && (fx < 2.0)
      W.F64_C, ...f64Bytes(0.0), W.F64_GT,
      W.LGET, 54, W.F64_C, ...f64Bytes(2.0), W.F64_LT,
      W.I32_AND,
      W.IF, W.I64,
        W.LGET, 54, W.F64_C, ...f64Bytes(POW45), W.F64_MUL, W.F64_FLOOR, W.I64_TRUNC_F64_U, W.LTEE, 48,
        W.I64_EQZ,
        W.IF, W.VOID,
          W.LGET, 51, W.I64_C, ...sleb64(1n), W.I64_ADD, W.LSET, 51,
        W.END,
        W.LGET, 48,
      W.ELSE,
        W.LGET, 51, W.I64_C, ...sleb64(1n), W.I64_ADD, W.LSET, 51,
        W.I64_C, ...sleb64(0n),
      W.END,
    ];
  }

  // Helper: check one sub-class (sub in {0, 1, 2}):
  // cLocal = 41 (sub0), 40 (sub1), 39 (sub2); reqLocal = 44 (sub0), 45 (sub1), 46 (sub2)
  function emitCheckSub(sub, cLocal, reqLocal, failSubOff, minSubOff) {
    return [
      // diff = c - req
      W.LGET, cLocal, W.LGET, reqLocal, W.I64_SUB, W.LSET, 47,
      // update per-sub minMargin at outPtr + minSubOff
      W.LGET, 47, W.LGET, 5, W.I64_LD, 3, ...uleb(minSubOff), W.I64_LT_S,
      W.IF, W.VOID,
        W.LGET, 5, W.LGET, 47, W.I64_ST, 3, ...uleb(minSubOff),
      W.END,
      // update global minMargin (local 49)
      W.LGET, 47, W.LGET, 49, W.I64_LT_S,
      W.IF, W.VOID,
        W.LGET, 47, W.LSET, 49,
        W.LGET, 5, W.LGET, 15, W.I32_ST, 2, 56, // minSlot
        W.LGET, 5, W.LGET, 18, W.I32_ST, 2, 60, // minP1
        W.LGET, 5, W.I32_C, ...sleb32(sub), W.I32_ST, 2, 64, // minSub
        W.LGET, 5, W.LGET, cLocal, W.I64_ST, 3, 72, // minC
        W.LGET, 5, W.LGET, reqLocal, W.I64_ST, 3, 80, // minReq
      W.END,
      // update minRelMargin (diagnostic only, never decides pass/fail)
      W.LGET, reqLocal, W.I64_EQZ, W.I32_EQZ,
      W.IF, W.VOID,
        W.LGET, 47, W.F64_CVT_I64_S,
        W.LGET, reqLocal, W.F64_CVT_I64_U,
        W.F64_DIV, W.LTEE, 55,
        W.LGET, 56, W.F64_LT,
        W.IF, W.VOID,
          W.LGET, 55, W.LSET, 56,
          W.LGET, 5, W.LGET, 15, W.I32_ST, 2, 96,
          W.LGET, 5, W.LGET, 18, W.I32_ST, 2, 100,
          W.LGET, 5, W.I32_C, ...sleb32(sub), W.I32_ST, 2, 104,
        W.END,
      W.END,
      // EXACT INTEGER PASS/FAIL DECISION: diff < 0
      W.LGET, 47, W.I64_C, ...sleb64(0n), W.I64_LT_S,
      W.IF, W.VOID,
        // failCnt++
        W.LGET, 50, W.I64_C, ...sleb64(1n), W.I64_ADD, W.LSET, 50,
        // failSub++
        W.LGET, 5, W.LGET, 5, W.I64_LD, 3, ...uleb(failSubOff), W.I64_C, ...sleb64(1n), W.I64_ADD, W.I64_ST, 3, ...uleb(failSubOff),
        // borderline check: diff >= -2 (i.e. within 2/256 < 0.008 integer units)
        W.LGET, 47, W.I64_C, ...sleb64(-2n), W.I64_GE_S,
        W.IF, W.VOID,
          W.LGET, 5, W.LGET, 5, W.I64_LD, 3, 32, W.I64_C, ...sleb64(1n), W.I64_ADD, W.I64_ST, 3, 32,
        W.END,
        // sample recording (up to 32 samples)
        W.LGET, 5, W.I32_LD, 2, 68, W.LTEE, 27,
        W.I32_C, ...sleb32(32), W.I32_LT_S,
        W.IF, W.VOID,
          // base = outPtr + 136 + tmpI32 * 32
          W.LGET, 5, W.LGET, 27, W.I32_C, ...sleb32(5), W.I32_SHL, W.I32_ADD, W.I32_C, ...sleb32(136), W.I32_ADD, W.LSET, 27,
          W.LGET, 27, W.LGET, 15, W.I32_ST, 2, 0,
          W.LGET, 27, W.LGET, 18, W.I32_ST, 2, 4,
          W.LGET, 27, W.I32_C, ...sleb32(sub), W.I32_ST, 2, 8,
          W.LGET, 27, W.LGET, cLocal, W.I64_ST, 3, 16,
          W.LGET, 27, W.LGET, reqLocal, W.I64_ST, 3, 24,
          // sampleCount++
          W.LGET, 5, W.LGET, 5, W.I32_LD, 2, 68, W.I32_C, ...sleb32(1), W.I32_ADD, W.I32_ST, 2, 68,
        W.END,
      W.END,
    ];
  }

  const f3Code = [
    // Split Na, N1, N3, Ka into lo/hi 32-bit limbs
    W.LGET, 11, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 30,
    W.LGET, 11, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 31,
    W.LGET, 12, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 32,
    W.LGET, 12, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 33,
    W.LGET, 13, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 34,
    W.LGET, 13, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 35,
    W.LGET, 14, W.I64_C, ...sleb64(0xffffffffn), W.I64_AND, W.LSET, 36,
    W.LGET, 14, W.I64_C, ...sleb64(32n), W.I64_SHR_U, W.LSET, 37,

    // Zero cState[0..M-1]
    W.I32_C, ...sleb32(0), W.LSET, 18,
    W.BLOCK, W.VOID,
      W.LOOP, W.VOID,
        W.LGET, 18, W.LGET, 8, W.I32_GE_S, W.BR_IF, 1,
        W.LGET, 4, W.LGET, 18, W.I32_C, ...sleb32(3), W.I32_SHL, W.I32_ADD,
        W.I64_C, ...sleb64(0n), W.I64_ST, 3, 0,
        W.LGET, 18, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 18,
        W.BR, 0,
      W.END,
    W.END,

    // Load cached accumulators from outPtr
    W.LGET, 5, W.I64_LD, 3, 0, W.LSET, 50,   // failCnt
    W.LGET, 5, W.I64_LD, 3, 40, W.LSET, 51,  // badFltCnt
    W.LGET, 5, W.I64_LD, 3, 48, W.LSET, 49,  // minMargin
    W.LGET, 5, W.F64_LD, 3, 88, W.LSET, 56,  // minRel

    // Row byte strides
    W.LGET, 8, W.I32_C, ...sleb32(2), W.I32_SHL, W.LSET, 25,  // MBytes = M * 4
    W.LGET, 9, W.I32_C, ...sleb32(2), W.I32_SHL, W.LSET, 26,  // M3Bytes = M3 * 4
    W.LGET, 2, W.LSET, 20, // d0Row = d0Ptr
    W.LGET, 3, W.LSET, 21, // d2Row = d2Ptr
    W.LGET, 0, W.LSET, 22, // req0Row = req0Ptr
    W.LGET, 1, W.LSET, 23, // req2Row = req2Ptr
    W.LGET, 0, W.LGET, 26, W.I32_SUB, W.LSET, 24, // req0PrevRow = req0Ptr - M3Bytes

    W.LGET, 10, W.LSET, 19, // p0Mod3 = p0Mod3Start
    W.I32_C, ...sleb32(0), W.LSET, 15, // slot = 0

    // Outer loop over slot = 0 .. S_win - 1
    W.BLOCK, W.VOID,
      W.LOOP, W.VOID,
        W.LGET, 15, W.LGET, 6, W.I32_GE_S, W.BR_IF, 1,

        // d0Indirect = (p0Mod3 == 1), d2Indirect = (p0Mod3 == 0)
        W.LGET, 19, W.I32_C, ...sleb32(1), W.I32_EQ, W.LSET, 28,
        W.LGET, 19, W.I32_EQZ, W.LSET, 29,

        // Branch: warmup (slot < W_warm) vs checked (slot >= W_warm)
        W.LGET, 15, W.LGET, 7, W.I32_LT_S,
        W.IF, W.VOID,
          // WARMUP: loop p1 = 0 .. M - 1 (no req checks!)
          W.I32_C, ...sleb32(0), W.LSET, 18,
          W.BLOCK, W.VOID,
            W.LOOP, W.VOID,
              W.LGET, 18, W.LGET, 8, W.I32_GE_S, W.BR_IF, 1,
              // cPrev = cState[p1]
              W.LGET, 4, W.LGET, 18, W.I32_C, ...sleb32(3), W.I32_SHL, W.I32_ADD, W.I64_LD, 3, 0, W.LSET, 38,
              // d2Val
              ...emitLoadCp([W.LGET, 21, W.LGET, 18, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
              W.LSET, 43,
              W.LGET, 29, W.IF, W.VOID,
                W.LGET, 36, W.LGET, 37, W.LGET, 43, W.CALL, 0, W.LSET, 43,
              W.END,
              W.LGET, 43, W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 43,
              // d0Val
              ...emitLoadCp([W.LGET, 20, W.LGET, 18, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
              W.LSET, 42,
              W.LGET, 28, W.IF, W.VOID,
                W.LGET, 36, W.LGET, 37, W.LGET, 42, W.CALL, 0, W.LSET, 42,
              W.END,
              W.LGET, 42, W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 42,
              // c2 = mulShift40(Na, cPrev)
              W.LGET, 30, W.LGET, 31, W.LGET, 38, W.CALL, 0, W.LSET, 39,
              // c1 = mulAddShift40(Na, c2, N3, d2Val)
              W.LGET, 30, W.LGET, 31, W.LGET, 39, W.LGET, 34, W.LGET, 35, W.LGET, 43, W.CALL, 1, W.LSET, 40,
              // c0 = mulAddShift40(Na, c1, N1, d0Val)
              W.LGET, 30, W.LGET, 31, W.LGET, 40, W.LGET, 32, W.LGET, 33, W.LGET, 42, W.CALL, 1, W.LSET, 41,
              // cState[p1] = c0
              W.LGET, 4, W.LGET, 18, W.I32_C, ...sleb32(3), W.I32_SHL, W.I32_ADD, W.LGET, 41, W.I64_ST, 3, 0,
              // p1++
              W.LGET, 18, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 18,
              W.BR, 0,
            W.END,
          W.END,
        W.ELSE,
          // CHECKED: loop r1 = 0 .. M3 - 1, sharing req0/req2/req1 across the 3 arcs!
          W.I32_C, ...sleb32(0), W.LSET, 16,
          W.BLOCK, W.VOID,
            W.LOOP, W.VOID,
              W.LGET, 16, W.LGET, 9, W.I32_GE_S, W.BR_IF, 1,

              // Load req0S, req2S, req1S once for all 3 arcs!
              ...emitLoadCp([W.LGET, 22, W.LGET, 16, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
              W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 44,

              ...emitLoadCp([W.LGET, 23, W.LGET, 16, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
              W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 45,

              ...emitLoadCp([W.LGET, 24, W.LGET, 16, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
              W.LSET, 48,
              W.LGET, 36, W.LGET, 37, W.LGET, 48, W.CALL, 0,
              W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 46,

              // Loop arc = 0 .. 2, p1 = r1 + arc * M3
              W.LGET, 16, W.LSET, 18,
              W.I32_C, ...sleb32(0), W.LSET, 17,
              W.BLOCK, W.VOID,
                W.LOOP, W.VOID,
                  W.LGET, 17, W.I32_C, ...sleb32(3), W.I32_GE_S, W.BR_IF, 1,

                  // cPrev = cState[p1]
                  W.LGET, 4, W.LGET, 18, W.I32_C, ...sleb32(3), W.I32_SHL, W.I32_ADD, W.I64_LD, 3, 0, W.LSET, 38,
                  // d2Val
                  ...emitLoadCp([W.LGET, 21, W.LGET, 18, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
                  W.LSET, 43,
                  W.LGET, 29, W.IF, W.VOID,
                    W.LGET, 36, W.LGET, 37, W.LGET, 43, W.CALL, 0, W.LSET, 43,
                  W.END,
                  W.LGET, 43, W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 43,
                  // d0Val
                  ...emitLoadCp([W.LGET, 20, W.LGET, 18, W.I32_C, ...sleb32(2), W.I32_SHL, W.I32_ADD]),
                  W.LSET, 42,
                  W.LGET, 28, W.IF, W.VOID,
                    W.LGET, 36, W.LGET, 37, W.LGET, 42, W.CALL, 0, W.LSET, 42,
                  W.END,
                  W.LGET, 42, W.I64_C, ...sleb64(BigInt(SCALE_BITS)), W.I64_SHL, W.LSET, 42,

                  // c2, c1, c0
                  W.LGET, 30, W.LGET, 31, W.LGET, 38, W.CALL, 0, W.LSET, 39,
                  W.LGET, 30, W.LGET, 31, W.LGET, 39, W.LGET, 34, W.LGET, 35, W.LGET, 43, W.CALL, 1, W.LSET, 40,
                  W.LGET, 30, W.LGET, 31, W.LGET, 40, W.LGET, 32, W.LGET, 33, W.LGET, 42, W.CALL, 1, W.LSET, 41,
                  W.LGET, 4, W.LGET, 18, W.I32_C, ...sleb32(3), W.I32_SHL, W.I32_ADD, W.LGET, 41, W.I64_ST, 3, 0,

                  // Check sub 0 (i0 = 0 mod 3: c0 >= req0S)
                  ...emitCheckSub(0, 41, 44, 8, 112),
                  // Check sub 1 (i1 = 2 mod 3: c1 >= req2S)
                  ...emitCheckSub(1, 40, 45, 16, 120),
                  // Check sub 2 (i2 = 1 mod 3: c2 >= req1S)
                  ...emitCheckSub(2, 39, 46, 24, 128),

                  // p1 += M3; arc++
                  W.LGET, 18, W.LGET, 9, W.I32_ADD, W.LSET, 18,
                  W.LGET, 17, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 17,
                  W.BR, 0,
                W.END,
              W.END,

              // r1++
              W.LGET, 16, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 16,
              W.BR, 0,
            W.END,
          W.END,
        W.END,

        // Advance row pointers and p0Mod3
        W.LGET, 20, W.LGET, 25, W.I32_ADD, W.LSET, 20,
        W.LGET, 21, W.LGET, 25, W.I32_ADD, W.LSET, 21,
        W.LGET, 22, W.LGET, 26, W.I32_ADD, W.LSET, 22,
        W.LGET, 23, W.LGET, 26, W.I32_ADD, W.LSET, 23,
        W.LGET, 24, W.LGET, 26, W.I32_ADD, W.LSET, 24,
        W.LGET, 19, W.I32_C, ...sleb32(1), W.I32_ADD, W.LTEE, 19,
        W.I32_C, ...sleb32(3), W.I32_EQ,
        W.IF, W.VOID, W.I32_C, ...sleb32(0), W.LSET, 19, W.END,
        W.LGET, 15, W.I32_C, ...sleb32(1), W.I32_ADD, W.LSET, 15,
        W.BR, 0,
      W.END,
    W.END,

    // Store cached accumulators back to outPtr
    W.LGET, 5, W.LGET, 50, W.I64_ST, 3, 0,
    W.LGET, 5, W.LGET, 51, W.I64_ST, 3, 40,
    W.LGET, 5, W.LGET, 49, W.I64_ST, 3, 48,
    W.LGET, 5, W.LGET, 56, W.F64_ST, 3, 88,
  ];
  const f3Body = encodeBody([
    [i32LocalsCount, W.I32],
    [i64LocalsCount, W.I64],
    [f64LocalsCount, W.F64],
  ], f3Code);

  const typeSec = encodeSection(1, [...uleb(types.length), ...types.flat()]);
  // Import section (2): env.memory (min=1 page, no max)
  const importSec = encodeSection(2, [
    1,
    ...encodeStr('env'), ...encodeStr('memory'),
    0x02, 0x00, 1,
  ]);
  const funcSec = encodeSection(3, [4, 0, 1, 2, 3]);
  const exportSec = encodeSection(7, [
    4,
    ...encodeStr('mulShift40'), 0x00, 0,
    ...encodeStr('mulAddShift40'), 0x00, 1,
    ...encodeStr('scatter'), 0x00, 2,
    ...encodeStr('runWindow'), 0x00, 3,
  ]);
  const codeSec = encodeSection(10, [4, ...f0Body, ...f1Body, ...f2Body, ...f3Body]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec, ...importSec, ...funcSec, ...exportSec, ...codeSec,
  ]);
}

// ============================================================================
// 3-Adic Modular Arithmetic Helpers (BigInt for setup & exact verification)
// ============================================================================
function modPowBig(base, exp, mod) {
  let res = 1n;
  base = ((base % mod) + mod) % mod;
  while (exp > 0n) {
    if (exp & 1n) res = (res * base) % mod;
    base = (base * base) % mod;
    exp >>= 1n;
  }
  return res;
}

function modInvBig(a, mod) {
  let t = 0n, newt = 1n;
  let r = mod, newr = ((a % mod) + mod) % mod;
  while (newr !== 0n) {
    const q = r / newr;
    [t, newt] = [newt, t - q * newt];
    [r, newr] = [newr, r - q * newr];
  }
  if (r !== 1n) throw new Error('modInvBig: not invertible');
  return t < 0n ? t + mod : t;
}

// Build 3-adic discrete log tables for reverse-cycle generator g = 64^-1 mod 3^k.
// Returns helpers to compute (p0, p1) and linearized strides for all 8 scatter roles.
function build3AdicContext(k, q) {
  if (2 * (q + 2) < k) throw new Error(`q=${q} too small for linearization at k=${k}`);
  if (q > k - 3) throw new Error(`q=${q} too large for k=${k}`);

  const pow3k = 3n ** BigInt(k);
  const N = 3n ** BigInt(k - 2);
  const N3 = N / 3n;
  const Q = 3n ** BigInt(q);
  const Q3 = Q / 3n;
  const Q9 = 9n * Q;
  const M = N / Q;
  const M3 = M / 3n;

  const QNum = Number(Q);
  const Q3Num = Number(Q3);
  const MNum = Number(M);
  const M3Num = Number(M3);

  const inv2 = (pow3k + 1n) / 2n;
  const g = modInvBig(64n, pow3k); // reverse-cycle generator: z(u_p) = g^p mod 3^k

  // Table mapping (g^p0 mod Q9 - 1)/9 -> p0, and p0 -> 64^p0 mod 3^k
  const p0Tab = new Int32Array(QNum);
  const p64Tab = new BigUint64Array(QNum); // exact for k <= 40 (3^40 < 2^64)
  let gp = 1n;
  let p64 = 1n;
  for (let p0 = 0; p0 < QNum; p0++) {
    p0Tab[Number((gp - 1n) / 9n)] = p0;
    p64Tab[p0] = p64;
    gp = (gp * g) % Q9;
    p64 = (p64 * 64n) % pow3k;
  }

  // c_g = ((g^Q - 1) / Q9) mod M
  const gQ = modPowBig(g, Q, pow3k);
  if ((gQ - 1n) % Q9 !== 0n) throw new Error('g^Q - 1 not divisible by 9Q');
  const cg = ((gQ - 1n) / Q9) % M;
  const cgInv = modInvBig(cg, M);

  // Full 3-adic dlog: given u in [0, N), returns [p0, p1] with p = p0 + Q * p1
  function dlog(uBig) {
    const z = (1n + 9n * uBig * inv2) % pow3k;
    const p0 = p0Tab[Number(((z % Q9) - 1n) / 9n)];
    const z1 = (z * p64Tab[p0]) % pow3k;
    const p1 = Number((((z1 - 1n) / Q9) * cgInv) % M);
    return [p0, p1];
  }

  // Exact inverse: given (p0, p1), returns u_p as BigInt in [0, N)
  function pToU(p0, p1) {
    const p = BigInt(p0) + Q * BigInt(p1);
    const z = modPowBig(g, p, pow3k);
    return (((z - 1n) / 9n) * 2n) % N;
  }

  // Exact class index i in [0, 3N) for (p0, p1, sub)
  function pSubToI(p0, p1, sub) {
    const u = pToU(p0, p1);
    const nBig = 3n * N;
    if (sub === 0) return 3n * u;
    if (sub === 1) return (12n * u + 2n) % nBig;
    if (sub === 2) return (48n * u + 10n) % nBig;
    throw new Error('bad sub');
  }

  // Precompute per-p0 scatter tables (indexed by p0 in [0, Q))!
  // For req0 (j=3v, off=2*v0 in [0, 2Q), M3):
  //   u(v) = v (mod N3)
  // For req2 (j=3v+2, off=2*v0+1 in [0, 2Q), M3):
  //   4*u = v (mod N3) -> u = inv4_N3 * v mod N3
  // For d0 (period Q3 in v, off in [0, 2*Q3), M):
  //   p0%3==0: 4u = 3v (mod N) -> u = 3*inv4_N * v
  //   p0%3==1: 16u+2 = 3v (mod N) -> u = inv16_N * (3v - 2)
  //   p0%3==2: 4u = 3v+2 (mod N) -> u = inv4_N * (3v + 2)
  // For d2 (period Q3 in v, off in [0, 2*Q3), M):
  //   p0%3==0: 32u+6 = 3v (mod N) -> u = inv32_N * (3v - 6)
  //   p0%3==1: 8u+1 = 3v (mod N) -> u = inv8_N * (3v - 1)
  //   p0%3==2: 8u+1 = 3v+2 (mod N) -> u = inv8_N * (3v + 1)

  const req0Off = new Int32Array(QNum), req0Init = new Int32Array(QNum), req0Str = new Int32Array(QNum);
  const req2Off = new Int32Array(QNum), req2Init = new Int32Array(QNum), req2Str = new Int32Array(QNum);
  const d0Off = new Int32Array(QNum), d0Init = new Int32Array(QNum), d0Str = new Int32Array(QNum);
  const d2Off = new Int32Array(QNum), d2Init = new Int32Array(QNum), d2Str = new Int32Array(QNum);

  const inv4_N3 = modInvBig(4n, N3);
  const inv4_N = modInvBig(4n, N);
  const inv8_N = modInvBig(8n, N);
  const inv16_N = modInvBig(16n, N);
  const inv32_N = modInvBig(32n, N);

  // Fill req0 and req2 over v0 in [0, Q)
  for (let v0 = 0; v0 < QNum; v0++) {
    const vBig = BigInt(v0);
    // req0: u = v
    {
      const [p0, p1] = dlog(vBig);
      const r1 = p1 % M3Num;
      const stride = Number((inv2 * p64Tab[p0] * cgInv) % M3);
      req0Off[p0] = 2 * v0;
      req0Init[p0] = r1;
      req0Str[p0] = stride;
    }
    // req2: u = (inv4_N3 * v) mod N3
    {
      const u = (inv4_N3 * vBig) % N3;
      const [p0, p1] = dlog(u);
      const r1 = p1 % M3Num;
      // When v -> v + Q, u -> u + inv4_N3 * Q (mod N3), so stride multiplies by inv4_N3
      const stride = Number((inv2 * inv4_N3 * p64Tab[p0] * cgInv) % M3);
      req2Off[p0] = 2 * v0 + 1;
      req2Init[p0] = r1;
      req2Str[p0] = stride;
    }
  }

  // Fill d0 and d2 over v0 in [0, Q3)
  for (let v0 = 0; v0 < Q3Num; v0++) {
    const vBig = BigInt(v0);
    const v3 = 3n * vBig;
    // d0_from_0 (x0, off=2*v0): u = (inv4_N * 3v) mod N; v->v+Q3 shifts u by inv4_N * Q
    {
      const u = (inv4_N * v3) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv4_N * p64Tab[p0] * cgInv) % M);
      d0Off[p0] = 2 * v0;
      d0Init[p0] = p1;
      d0Str[p0] = stride;
    }
    // d0_from_1 (x0, off=2*v0): u = (inv16_N * (3v - 2)) mod N; v->v+Q3 shifts u by inv16_N * Q
    {
      const u = (inv16_N * ((v3 - 2n + N) % N)) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv16_N * p64Tab[p0] * cgInv) % M);
      d0Off[p0] = 2 * v0;
      d0Init[p0] = p1;
      d0Str[p0] = stride;
    }
    // d0_from_2 (x2, off=2*v0+1): u = (inv4_N * (3v + 2)) mod N; v->v+Q3 shifts u by inv4_N * Q
    {
      const u = (inv4_N * (v3 + 2n)) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv4_N * p64Tab[p0] * cgInv) % M);
      d0Off[p0] = 2 * v0 + 1;
      d0Init[p0] = p1;
      d0Str[p0] = stride;
    }
    // d2_from_1 (x0, off=2*v0): u = (inv32_N * (3v - 6)) mod N; v->v+Q3 shifts u by inv32_N * Q
    {
      const u = (inv32_N * ((v3 - 6n + N) % N)) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv32_N * p64Tab[p0] * cgInv) % M);
      d2Off[p0] = 2 * v0;
      d2Init[p0] = p1;
      d2Str[p0] = stride;
    }
    // d2_from_0 (x0, off=2*v0): u = (inv8_N * (3v - 1)) mod N; v->v+Q3 shifts u by inv8_N * Q
    {
      const u = (inv8_N * ((v3 - 1n + N) % N)) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv8_N * p64Tab[p0] * cgInv) % M);
      d2Off[p0] = 2 * v0;
      d2Init[p0] = p1;
      d2Str[p0] = stride;
    }
    // d2_from_2 (x2, off=2*v0+1): u = (inv8_N * (3v + 1)) mod N; v->v+Q3 shifts u by inv8_N * Q
    {
      const u = (inv8_N * (v3 + 1n)) % N;
      const [p0, p1] = dlog(u);
      const stride = Number((inv2 * inv8_N * p64Tab[p0] * cgInv) % M);
      d2Off[p0] = 2 * v0 + 1;
      d2Init[p0] = p1;
      d2Str[p0] = stride;
    }
  }

  return {
    k, q, pow3k, N, N3, Q: QNum, Q3: Q3Num, M: MNum, M3: M3Num,
    dlog, pToU, pSubToI,
    req0Off, req0Init, req0Str,
    req2Off, req2Init, req2Str,
    d0Off, d0Init, d0Str,
    d2Off, d2Init, d2Str,
  };
}

// ============================================================================
// Independent Exact BigInt Spot-Checker (direct random reads from file for 1 class i)
// Used ONLY to independently verify reported failing/tightest/borderline classes!
// ============================================================================
let Z = null; // the open z12a file, or null for f32
function open12(fd, size) {
  const h = Buffer.alloc(96); if (fs.readSync(fd, h, 0, 96, 0) !== 96) throw new Error('Short header'); const g = i => Number(h.readBigInt64LE(8 * i));
  if (h.readBigInt64LE(0) !== 0x6132314c4b5an) throw new Error('Bad magic'); const ns = g(4), FB = g(5), R0 = g(6), E0 = g(7), na2 = g(8), na3 = na2 / 2, aOff = 96 + 4 * 2 ** FB, data = aOff + Math.ceil(na2 / 4) * 8;
  let t = na3; while (t % 3 === 0) t /= 3; if (t !== 1 || FB < 8 || FB > 12) throw new Error('z12a header'); if (size !== data + ns / 2 * 3) throw new Error('File size mismatch: actual=' + size + ' expected=' + (data + ns / 2 * 3));
  const mb = Buffer.alloc(4 * 2 ** FB); fs.readSync(fd, mb, 0, mb.length, 96); const F = new Float32Array(65536), LUT = new Int32Array(F.buffer);
  for (let T = -32768; T < 32768; T++) { const m = mb.readFloatLE(4 * (T & (2 ** FB - 1))), e = (T >> FB) - E0; F[T + 32768] = m >= 1 && m < 2 && e >= -126 && e <= 127 ? m * 2 ** e : 0; }
  return { FB, R0, E0, na2, na3, aOff, data, LUT, F, sc: 2 ** (FB - 8), anch: null, per: null };
}
function value12(fd, pair, e) { const b = Buffer.alloc(3), a = Buffer.alloc(2); fs.readSync(fd, b, 0, 3, Z.data + 3 * pair); fs.readSync(fd, a, 0, 2, Z.aOff + 2 * (2 * (pair % Z.na3) + e)); const w = b[0] | b[1] << 8 | b[2] << 16, T = (e ? w >> 12 : w & 4095) + a.readInt16LE(0) * Z.sc + Z.R0; return T >= -32768 && T < 32768 ? Z.F[T + 32768] : 0; }
// the anchors each slot will need, for the four roles: slot s meets pairs o, o + Qx, o + 2 Qx, ...; their anchors repeat after na3 / Qx of them
function anchors12(fd, offV, S, Q, Q3) {
  const Qx = [Q, Q, Q3, Q3]; Z.per = Qx.map(x => Math.max(1, Z.na3 / x)); Z.anch = Z.per.map(p => new Int32Array(S * p)); const cp = Math.min(Q, Z.na3), b = Buffer.alloc(4 * cp), v = new Int16Array(b.buffer, b.byteOffset, 2 * cp);
  for (let c = 0; c * cp < Z.na3; c++) { let got = 0; while (got < b.length) { const r = fs.readSync(fd, b, got, b.length - got, Z.aOff + 4 * cp * c + got); if (r <= 0) throw new Error('anchors short'); got += r; }
    for (let r = 0; r < 4; r++) { const P = Z.per[r], n = Math.min(P, Math.max(1, cp / Qx[r])), A = Z.anch[r]; for (let s = 0; s < S; s++) { const o = offV[r][s] >> 1, e = offV[r][s] & 1; for (let t = 0; t < n; t++) A[s * P + c * n + t] = v[2 * ((o + t * Qx[r]) % cp) + e] * Z.sc + Z.R0; } } }
}
function scatter12(role, mem8, I32, filePtr, dstPtr, offV, idxV, strV, S, destM, nb, fileStride, firstBlk) {
  const step = fileStride / 2 * 3, A = Z.anch[role], P = Z.per[role], LUT = Z.LUT, f0 = firstBlk % P;
  for (let s = 0; s < S; s++) { const off = offV[s], st = strV[s], base = dstPtr / 4 + s * destM, a0 = s * P; let p = filePtr + (off >> 1) * 3, idx = idxV[s], t = f0;
    if (off & 1) for (let b = 0; b < nb; b++) { I32[base + idx] = LUT[(mem8[p + 1] >> 4 | mem8[p + 2] << 4) + A[a0 + t] + 32768]; p += step; idx += st; if (idx >= destM) idx -= destM; if (++t === P) t = 0; }
    else for (let b = 0; b < nb; b++) { I32[base + idx] = LUT[(mem8[p] | (mem8[p + 1] & 15) << 8) + A[a0 + t] + 32768]; p += step; idx += st; if (idx >= destM) idx -= destM; if (++t === P) t = 0; }
    idxV[s] = idx; }
}
function verifyClassExactBigInt(fd, k, KaBig, NaBig, N1Big, N3Big, iBig, steps = 60) {
  const N = 3n ** BigInt(k - 2);
  const n = 3n * N;
  const fBuf = Buffer.alloc(4);
  let bytesRead = 0;

  function readCp(jBig) {
    const r3 = Number(jBig % 3n);
    if (r3 === 1) {
      const nxt = (4n * jBig + 2n) % N;
      return (KaBig * readCp(nxt)) >> 40n;
    }
    const u = jBig / 3n;
    const s = r3 === 0 ? 2n * u : 2n * u + 1n;
    if (Z) { const x = value12(fd, Number(u), r3 === 0 ? 0 : 1); bytesRead += 5; return x > 0 ? BigInt(Math.floor(x * POW45)) : -1n; }
    const offset = 48 + Number(s) * 4;
    fs.readSync(fd, fBuf, 0, 4, offset);
    bytesRead += 4;
    const x = fBuf.readFloatLE(0);
    if (!Number.isFinite(x) || x <= 0) return -1n;
    return BigInt(Math.floor(x * POW45));
  }

  // Trace forward `steps` along T(i) = (4i + 2) mod n
  const chain = [iBig];
  for (let t = 0; t < steps; t++) {
    chain.push((4n * chain[t] + 2n) % n);
  }
  // Exact scaled recurrence (S = 8) AND exact unscaled (S = 0) AND exact rational (BigInt fraction / 2^(40*steps))
  let cS8 = 0n;
  let cS0 = 0n;
  // Also compute exact floating-point c* via BigInt scaled by 2^64 (loss < 10^-19 units!)
  const S64 = 64n;
  let cS64 = 0n;
  for (let t = steps - 1; t >= 0; t--) {
    const idx = chain[t];
    const r3 = Number(idx % 3n);
    let dInt = 0n;
    if (r3 === 0) {
      const j = (4n * (idx / 3n)) % N;
      dInt = N1Big * readCp(j);
    } else if (r3 === 2) {
      const j = ((2n * idx - 1n) / 3n) % N;
      dInt = N3Big * readCp(j);
    }
    cS0 = (NaBig * cS0 + dInt) >> 40n;
    cS8 = (NaBig * cS8 + (dInt << BigInt(SCALE_BITS))) >> 40n;
    cS64 = (NaBig * cS64 + (dInt << S64)) >> 40n;
  }
  const req = readCp(iBig % N);
  const diffS8 = cS8 - (req << BigInt(SCALE_BITS));
  const diffS64 = cS64 - (req << S64);
  return {
    i: iBig,
    req,
    cS0,
    cS8,
    diffS8,
    diffExactFloat: Number(diffS64) / Math.pow(2, 64),
    cExactFloat: Number(cS64) / Math.pow(2, 64),
    bytesRead,
  };
}

// ============================================================================
// Main Judge Entrypoint
// ============================================================================
let cachedWasmModule = null;
let cachedWasmMem = null;
let cachedWasmPages = 0;
let cachedWasmInst = null;
const ctxCache = new Map();

function getWasmModule() {
  if (!cachedWasmModule) {
    const bytes = buildWasmBinary();
    cachedWasmModule = new WebAssembly.Module(bytes);
  }
  return cachedWasmModule;
}

function getWasmInstance(neededPages) {
  if (!cachedWasmMem) {
    cachedWasmMem = new WebAssembly.Memory({ initial: neededPages });
    cachedWasmPages = neededPages;
    cachedWasmInst = new WebAssembly.Instance(getWasmModule(), { env: { memory: cachedWasmMem } });
  } else if (neededPages > cachedWasmPages) {
    cachedWasmMem.grow(neededPages - cachedWasmPages);
    cachedWasmPages = neededPages;
  }
  return { wasmMem: cachedWasmMem, wasmInst: cachedWasmInst };
}

function get3AdicContext(k, q) {
  const key = `${k}:${q}`;
  let ctx = ctxCache.get(key);
  if (!ctx) {
    ctx = build3AdicContext(k, q);
    ctxCache.set(key, ctx);
  }
  return ctx;
}

function chooseDefaultQ(k) {
  // Needs 2*(q + 2) >= k and q <= k - 3.
  // Aim for M = 3^(k-2-q) = 2187 (q = k - 9) so each slot slice (8.7 KB) stays in L1 cache,
  // capped at q <= 12 so setup tables stay small even at k=24,25.
  const qMin = Math.ceil(k / 2) - 2;
  const qMax = Math.min(k - 3, 12);
  return Math.min(qMax, Math.max(qMin, k - 9));
}

function judgeFile(filePath, meta, opts = {}) {
  const tTotal0 = performance.now();
  let peakRss = process.memoryUsage().rss;
  function sampleRss() {
    const r = process.memoryUsage().rss;
    if (r > peakRss) peakRss = r;
    return r;
  }

  const fd = fs.openSync(filePath, 'r');
  let bytesRead = 0;
  let bytesWritten = 0; // ALWAYS 0 (zero scratch disk!)

  try {
    const stat = fs.fstatSync(fd);
    const hdrBuf = Buffer.alloc(48);
    const hGot = fs.readSync(fd, hdrBuf, 0, 48, 0);
    bytesRead += hGot;
    if (hGot !== 48) throw new Error(`Short header: ${hGot}`);

    const dv = new DataView(hdrBuf.buffer, hdrBuf.byteOffset, 48);
    const magic = dv.getBigUint64(0, true);
    const k = Number(dv.getBigUint64(8, true));
    const bits = Number(dv.getBigUint64(16, true));
    const KaBig = dv.getBigUint64(24, true);
    const ns = Number(dv.getBigUint64(32, true));
    const z0 = dv.getBigUint64(40, true);

    Z = bits === 12 ? open12(fd, stat.size) : null;
    if (!Z && magic !== MAGIC_EXPECTED) throw new Error(`Bad magic: 0x${magic.toString(16)}`);
    if (!Z && bits !== 32) throw new Error(`Unsupported bits: ${bits}`);
    if (meta.k !== undefined && k !== meta.k) throw new Error(`k mismatch: hdr=${k} meta=${meta.k}`);

    const NBig = 3n ** BigInt(k - 2);
    const nBig = 3n * NBig;
    const expectedNs = Number((2n * NBig) / 3n);
    if (ns !== expectedNs) throw new Error(`ns mismatch: hdr=${ns} expected=${expectedNs}`);
    const expectedSize = 48 + 4 * ns;
    if (!Z && stat.size !== expectedSize) throw new Error(`File size mismatch: actual=${stat.size} expected=${expectedSize}`);

    const NaBig = BigInt(meta.Na);
    const N1Big = BigInt(meta.N1);
    const N3Big = BigInt(meta.N3);
    const LIM44 = 1n << 44n;
    if (NaBig < 0n || NaBig >= LIM44 || N1Big < 0n || N1Big >= LIM44 ||
        N3Big < 0n || N3Big >= LIM44 || KaBig < 0n || KaBig >= LIM44) {
      throw new Error('Constants out of 44-bit unsigned range');
    }

    // Choose q and window count from memory budget (default 142 MB for Wasm linear memory -> RSS ~195 MB < 260 MB!)
    const q = opts.q !== undefined ? opts.q : chooseDefaultQ(k);
    const W_warm = opts.warmup !== undefined ? opts.warmup : 14; // 14 phi-steps = 42 T-steps (a^42 < 3e-23!)
    if (W_warm < 1) throw new Error('warmup must be >= 1');
    const maxWasmBytes = opts.maxWasmBytes !== undefined ? opts.maxWasmBytes : (142 * 1048576);

    const tSetup0 = performance.now();
    const ctx = opts.noCacheCtx ? build3AdicContext(k, q) : get3AdicContext(k, q);
    const tSetup = (performance.now() - tSetup0) / 1000;
    sampleRss();

    const sliceBytes = (2 * ctx.M + 2 * ctx.M3) * 4;
    // Choose file read chunk size (~6 MB, exact multiple of 8*Q bytes) to minimize per-chunk scatter overhead
    const blockBytes = (Z ? 3 : 8) * ctx.Q;
    const targetChunkBytes = opts.chunkBytes !== undefined ? opts.chunkBytes : (6 * 1048576);
    const chunkBlocks = Math.max(1, Math.min(ctx.M3, Math.floor(targetChunkBytes / blockBytes)));
    const fileBufBytes = chunkBlocks * blockBytes;

    // Overhead inside Wasm memory: fileBuf + cState + scatter descriptor tables + outStruct + alignment
    const fixedWasmBytes = fileBufBytes + ctx.M * 8 + 65536;
    let numWindows;
    if (opts.numWindows !== undefined) {
      numWindows = opts.numWindows;
    } else {
      const availForSlices = Math.max(sliceBytes * (W_warm + 1), maxWasmBytes - fixedWasmBytes);
      const maxSlots = Math.floor(availForSlices / sliceBytes);
      const maxUseful = Math.max(1, maxSlots - W_warm);
      numWindows = Math.max(1, Math.ceil(ctx.Q / maxUseful));
    }
    const W_useful = Math.ceil(ctx.Q / numWindows);
    const S_win_max = W_useful + W_warm;

    // Layout Wasm memory (all 8-byte aligned)
    const align8 = (x) => (x + 7) & ~7;
    let ptr = 64;
    const outPtr = ptr; ptr += 4096;
    const cStatePtr = align8(ptr); ptr = cStatePtr + ctx.M * 8;
    const offPtr = align8(ptr); ptr = offPtr + S_win_max * 4;
    const idxPtr = align8(ptr); ptr = idxPtr + S_win_max * 4;
    const strPtr = align8(ptr); ptr = strPtr + S_win_max * 4;
    // Actually keep 4 separate (off, idx, str) sets so we don't rebuild per chunk!
    const offPtrs = [], idxPtrs = [], strPtrs = [];
    ptr = offPtr;
    for (let r = 0; r < 4; r++) {
      offPtrs.push(align8(ptr)); ptr = offPtrs[r] + S_win_max * 4;
      idxPtrs.push(align8(ptr)); ptr = idxPtrs[r] + S_win_max * 4;
      strPtrs.push(align8(ptr)); ptr = strPtrs[r] + S_win_max * 4;
    }
    const filePtr = align8(ptr); ptr = filePtr + fileBufBytes;
    const req0Ptr = align8(ptr); ptr = req0Ptr + S_win_max * ctx.M3 * 4;
    const req2Ptr = align8(ptr); ptr = req2Ptr + S_win_max * ctx.M3 * 4;
    const d0Ptr   = align8(ptr); ptr = d0Ptr   + S_win_max * ctx.M * 4;
    const d2Ptr   = align8(ptr); ptr = d2Ptr   + S_win_max * ctx.M * 4;

    const totalWasmBytes = align8(ptr);
    const wasmPages = Math.ceil(totalWasmBytes / 65536);
    const { wasmMem, wasmInst } = getWasmInstance(wasmPages);
    const { scatter, runWindow } = wasmInst.exports;

    const memBuf = wasmMem.buffer;
    const fileU8 = new Uint8Array(memBuf, filePtr, fileBufBytes);
    const outDV = new DataView(memBuf, outPtr, 4096);
    const offViews = offPtrs.map(p => new Int32Array(memBuf, p, S_win_max));
    const idxViews = idxPtrs.map(p => new Int32Array(memBuf, p, S_win_max));
    const strViews = strPtrs.map(p => new Int32Array(memBuf, p, S_win_max));
    sampleRss();

    // Global stats across all windows
    let totalFail = 0n;
    let totalFailSub = [0n, 0n, 0n];
    let totalBorderline = 0n;
    let totalBadFloat = 0n;
    let globalMinMargin = (1n << 62n);
    let globalMinInfo = null;
    let globalMinSub = [1n << 62n, 1n << 62n, 1n << 62n];
    let globalMinRel = Infinity;
    let globalMinRelInfo = null;
    const sampleFails = [];

    let tIo = 0;
    let tScatter = 0;
    let tRecur = 0;
    let totalFileReads = 0;
    let totalScatterOps = 0;
    let totalUsefulChecked = 0n;

    if (totalWasmBytes < 0 || S_win_max * sliceBytes + fixedWasmBytes > 2147000000) throw new Error('PARTS: over the 2 GB layout');
    const partList = opts.windows || Array.from({ length: numWindows }, (_, i) => i);
    for (const win of partList) {
      const partT0 = performance.now(), partIo0 = tIo, partSc0 = tScatter;
      const usefulStart = win * W_useful;
      const usefulEnd = Math.min(ctx.Q, usefulStart + W_useful);
      const curUseful = usefulEnd - usefulStart;
      if (curUseful <= 0) continue;
      const S_win = W_warm + curUseful;

      // Populate scatter descriptors for the 4 roles:
      // 0=req0 (M3), 1=req2 (M3), 2=d0 (M), 3=d2 (M)
      // Slot s represents p0_raw = usefulStart - W_warm + s.
      // If p0_raw < 0, it wraps to p0 = p0_raw + Q and belongs to the PREVIOUS p1,
      // so we shift its init index by +1 mod destM so that index p1 in the buffer aligns with useful p1!
      for (let s = 0; s < S_win; s++) {
        const p0Raw = usefulStart - W_warm + s;
        const wrapped = p0Raw < 0;
        const p0 = wrapped ? (p0Raw + ctx.Q) : p0Raw;
        const shiftM3 = wrapped ? 1 : 0;
        const shiftM = wrapped ? 1 : 0;

        offViews[0][s] = ctx.req0Off[p0];
        idxViews[0][s] = (ctx.req0Init[p0] + shiftM3) % ctx.M3;
        strViews[0][s] = ctx.req0Str[p0];

        offViews[1][s] = ctx.req2Off[p0];
        idxViews[1][s] = (ctx.req2Init[p0] + shiftM3) % ctx.M3;
        strViews[1][s] = ctx.req2Str[p0];

        offViews[2][s] = ctx.d0Off[p0];
        idxViews[2][s] = (ctx.d0Init[p0] + shiftM) % ctx.M;
        strViews[2][s] = ctx.d0Str[p0];

        offViews[3][s] = ctx.d2Off[p0];
        idxViews[3][s] = (ctx.d2Init[p0] + shiftM) % ctx.M;
        strViews[3][s] = ctx.d2Str[p0];
      }

      // Stream the entire file sequentially ONCE for this window!
      let blkDone = 0;
      let filePos = Z ? Z.data : 48;
      const mem8 = new Uint8Array(memBuf), memI = new Int32Array(memBuf); if (Z) anchors12(fd, offViews, S_win, ctx.Q, ctx.Q3);
      while (blkDone < ctx.M3) {
        const curBlocks = Math.min(chunkBlocks, ctx.M3 - blkDone);
        const curBytes = curBlocks * blockBytes;
        const t0 = performance.now();
        let got = 0;
        while (got < curBytes) {
          const r = fs.readSync(fd, fileU8, got, curBytes - got, filePos + got);
          if (r <= 0) throw new Error(`Unexpected EOF at ${filePos + got}`);
          got += r;
        }
        bytesRead += got;
        filePos += got;
        totalFileReads++;
        const t1 = performance.now();
        tIo += (t1 - t0);

        if (Z) scatter12(0, mem8, memI, filePtr, req0Ptr, offViews[0], idxViews[0], strViews[0], S_win, ctx.M3, curBlocks, 2 * ctx.Q, blkDone); else scatter(filePtr, req0Ptr, offPtrs[0], idxPtrs[0], strPtrs[0], S_win, ctx.M3, curBlocks, 2 * ctx.Q);
        if (Z) scatter12(1, mem8, memI, filePtr, req2Ptr, offViews[1], idxViews[1], strViews[1], S_win, ctx.M3, curBlocks, 2 * ctx.Q, blkDone); else scatter(filePtr, req2Ptr, offPtrs[1], idxPtrs[1], strPtrs[1], S_win, ctx.M3, curBlocks, 2 * ctx.Q);
        if (Z) scatter12(2, mem8, memI, filePtr, d0Ptr,   offViews[2], idxViews[2], strViews[2], S_win, ctx.M,  3 * curBlocks, 2 * ctx.Q3, 3 * blkDone); else scatter(filePtr, d0Ptr,   offPtrs[2], idxPtrs[2], strPtrs[2], S_win, ctx.M,  3 * curBlocks, 2 * ctx.Q3);
        if (Z) scatter12(3, mem8, memI, filePtr, d2Ptr,   offViews[3], idxViews[3], strViews[3], S_win, ctx.M,  3 * curBlocks, 2 * ctx.Q3, 3 * blkDone); else scatter(filePtr, d2Ptr,   offPtrs[3], idxPtrs[3], strPtrs[3], S_win, ctx.M,  3 * curBlocks, 2 * ctx.Q3);
        totalScatterOps += S_win * (2 * curBlocks + 6 * curBlocks);
        tScatter += (performance.now() - t1);

        blkDone += curBlocks;
      }

      // Initialize per-window output struct
      outDV.setBigInt64(0, 0n, true);
      outDV.setBigInt64(8, 0n, true);
      outDV.setBigInt64(16, 0n, true);
      outDV.setBigInt64(24, 0n, true);
      outDV.setBigInt64(32, 0n, true);
      outDV.setBigInt64(40, 0n, true);
      outDV.setBigInt64(48, (1n << 62n), true);
      outDV.setInt32(56, -1, true);
      outDV.setInt32(60, -1, true);
      outDV.setInt32(64, -1, true);
      outDV.setInt32(68, 0, true);
      outDV.setBigInt64(72, 0n, true);
      outDV.setBigInt64(80, 0n, true);
      outDV.setFloat64(88, 1e300, true);
      outDV.setInt32(96, -1, true);
      outDV.setInt32(100, -1, true);
      outDV.setInt32(104, -1, true);
      outDV.setBigInt64(112, (1n << 62n), true);
      outDV.setBigInt64(120, (1n << 62n), true);
      outDV.setBigInt64(128, (1n << 62n), true);

      const p0StartMod3 = (((usefulStart - W_warm) % 3) + 3) % 3;
      const tr0 = performance.now();
      runWindow(
        req0Ptr, req2Ptr, d0Ptr, d2Ptr, cStatePtr, outPtr,
        S_win, W_warm, ctx.M, ctx.M3, p0StartMod3,
        NaBig, N1Big, N3Big, KaBig
      );
      tRecur += (performance.now() - tr0);
      totalUsefulChecked += BigInt(curUseful) * BigInt(ctx.M) * 3n;

      // Harvest window stats
      totalFail += outDV.getBigInt64(0, true);
      totalFailSub[0] += outDV.getBigInt64(8, true);
      totalFailSub[1] += outDV.getBigInt64(16, true);
      totalFailSub[2] += outDV.getBigInt64(24, true);
      totalBorderline += outDV.getBigInt64(32, true);
      totalBadFloat += outDV.getBigInt64(40, true);

      const wMin = outDV.getBigInt64(48, true);
      if (wMin < globalMinMargin) {
        globalMinMargin = wMin;
        const mSlot = outDV.getInt32(56, true);
        const mP1 = outDV.getInt32(60, true);
        const mSub = outDV.getInt32(64, true);
        const p0 = usefulStart + (mSlot - W_warm);
        globalMinInfo = {
          p0, p1: mP1, sub: mSub,
          cS8: outDV.getBigInt64(72, true),
          reqS8: outDV.getBigInt64(80, true),
          diffS8: wMin,
        };
      }
      for (let sub = 0; sub < 3; sub++) {
        const ms = outDV.getBigInt64(112 + sub * 8, true);
        if (ms < globalMinSub[sub]) globalMinSub[sub] = ms;
      }
      const wMinRel = outDV.getFloat64(88, true);
      if (wMinRel < globalMinRel) {
        globalMinRel = wMinRel;
        const rSlot = outDV.getInt32(96, true);
        const rP1 = outDV.getInt32(100, true);
        const rSub = outDV.getInt32(104, true);
        const p0 = usefulStart + (rSlot - W_warm);
        globalMinRelInfo = { p0, p1: rP1, sub: rSub, rel: wMinRel };
      }

      const wSamples = outDV.getInt32(68, true);
      for (let si = 0; si < wSamples && sampleFails.length < 32; si++) {
        const base = 136 + si * 32;
        const sSlot = outDV.getInt32(base, true);
        const sP1 = outDV.getInt32(base + 4, true);
        const sSub = outDV.getInt32(base + 8, true);
        const cS8 = outDV.getBigInt64(base + 16, true);
        const reqS8 = outDV.getBigInt64(base + 24, true);
        const p0 = usefulStart + (sSlot - W_warm);
        sampleFails.push({ p0, p1: sP1, sub: sSub, cS8, reqS8, diffS8: cS8 - reqS8 });
      }
      sampleRss();
      if (opts.onWindow) {
        const pS = outDV.getInt32(56, true), pI = pS < 0 ? null : ctx.pSubToI(usefulStart + (pS - W_warm), outDV.getInt32(60, true), outDV.getInt32(64, true));
        const pV = pI === null ? null : verifyClassExactBigInt(fd, k, KaBig, NaBig, N1Big, N3Big, pI, 60);
        opts.onWindow({ win, numWindows, k, q, W_warm, Q: ctx.Q, from: usefulStart, to: usefulEnd, checked: BigInt(curUseful) * BigInt(ctx.M) * 3n, fail: outDV.getBigInt64(0, true), badFloat: outDV.getBigInt64(40, true), borderline: outDV.getBigInt64(32, true),
          minS8: wMin, minI: pI, spotS8: pV && pV.diffS8, minRel: wMinRel, Ka: KaBig, Na: NaBig, N1: N1Big, N3: N3Big, size: stat.size, bits, sec: (performance.now() - partT0) / 1000, io: (tIo - partIo0) / 1000, scatter: (tScatter - partSc0) / 1000 });
      }
    }

    if (opts.windows) return { partial: true, verdict: 'PART', numWindows, peakRssBytes: peakRss };
    if (totalUsefulChecked !== nBig) {
      throw new Error(`Coverage bug: checked ${totalUsefulChecked} != n=${nBig}`);
    }

    // Resolve exact class indices i for globalMinInfo, globalMinRelInfo, and sampleFails
    // AND independently verify the tightest/worst class with 60-step BigInt directly from file!
    if (globalMinInfo) {
      globalMinInfo.i = ctx.pSubToI(globalMinInfo.p0, globalMinInfo.p1, globalMinInfo.sub);
      const spot = verifyClassExactBigInt(fd, k, KaBig, NaBig, N1Big, N3Big, globalMinInfo.i, 60);
      bytesRead += spot.bytesRead;
      globalMinInfo.spotCheck = spot;
    }
    if (globalMinRelInfo) {
      globalMinRelInfo.i = ctx.pSubToI(globalMinRelInfo.p0, globalMinRelInfo.p1, globalMinRelInfo.sub);
    }
    for (const sf of sampleFails) {
      sf.i = ctx.pSubToI(sf.p0, sf.p1, sf.sub);
    }

    const tTotal = (performance.now() - tTotal0) / 1000;
    sampleRss();

    const verdict = (totalFail === 0n && totalBadFloat === 0n) ? 'PROVEN' : 'REFUSED';

    return {
      name: path.basename(filePath),
      k, N: NBig, n: nBig, ns, fileSize: stat.size,
      Ka: KaBig, Na: NaBig, N1: N1Big, N3: N3Big,
      q, Q: ctx.Q, M: ctx.M, M3: ctx.M3,
      W_warm, numWindows, W_useful, S_win_max,
      wasmBytes: totalWasmBytes, chunkBlocks, fileBufBytes,
      verdict,
      totalChecked: totalUsefulChecked,
      failCount: totalFail,
      failSub: totalFailSub, // [sub0 (0 mod 3), sub1 (2 mod 3), sub2 (1 mod 3)]
      borderlineCount: totalBorderline,
      badFloatCount: totalBadFloat,
      minMarginS8: globalMinMargin,
      minMarginInfo: globalMinInfo,
      minMarginSubS8: globalMinSub,
      minRelMargin: globalMinRel,
      minRelInfo: globalMinRelInfo,
      sampleFails,
      seconds: tTotal,
      tSetup,
      tIo: tIo / 1000,
      tScatter: tScatter / 1000,
      tRecur: tRecur / 1000,
      peakRssBytes: peakRss,
      bytesRead,
      bytesWritten,
      totalFileReads,
      totalScatterOps,
      scatterOpsPerClass: totalScatterOps / Number(nBig),
      diskFloatReadsPerClass: (bytesRead - 48) / 4 / Number(nBig),
      filePasses: numWindows,
    };
  } finally {
    fs.closeSync(fd);
  }
}

module.exports = {
  buildWasmBinary,
  getWasmModule,
  build3AdicContext,
  chooseDefaultQ,
  verifyClassExactBigInt,
  judgeFile,
  SCALE_BITS,
};

// Allow standalone CLI execution: node work\judge.js <file.z> <Na> <N1> <N3> [maxWasmMB]
if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length < 4) {
    console.error('Usage: node judge.js <file.z> <Na> <N1> <N3> [maxWasmMB]');
    process.exit(1);
  }
  const [fp, Na, N1, N3, maxMB] = args;
  const res = judgeFile(fp, { Na: BigInt(Na), N1: BigInt(N1), N3: BigInt(N3) }, {
    maxWasmBytes: maxMB ? Number(maxMB) * 1048576 : 142 * 1048576,
  });
  console.log(JSON.stringify(res, (_, v) => typeof v === 'bigint' ? v.toString() : v, 2));
}
