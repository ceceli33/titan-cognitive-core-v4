#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AKBASCORE TEST915_T4 v1.0 - NATIVE PBOC CONTINUATION & RECURSIVE CLOSED-LOOP BRIDGE on ONE NVIDIA Tesla T4 (16 GB, cc 7.5),
Qwen/Qwen3-8B NF4 double-quant, FP16 activations and KV cache, FP32 RoPE tables, CUT3 (selected by the real TEST914_T4 run
20261207T100737Z_a463c8; not re-scanned).

Built on 914_T4.py of ceceli33/titan-cognitive-core-v4 (git blob 416399cf..., sha256 e6d5e138...; GPU-run READY_FOR_TEST915).
914_T4.py, 914.py and the V3 sources are unchanged. The explicit split engine (SplitKV, Memory, run_layers, ingest, forge_*, append_physical,
mount_sealed, rephase with the CPU->GPU device contract, ArtifactStore, FP16Watch, ResourceGuard, EventLedger, hooks / integrity gates) is
carried over byte-for-byte; the 914_T4 self-test with all its mutations runs again at G0 as the regression of the engine. New on top:
the TEST915 decision / environment executor (G1 native PBOC bridge, G2 model-selected reads, G3 closed loop + transfer), its offline
evaluator, its verdict and its recompute.

STATUS OF THIS FILE: written and CPU-tested by its author (static checks, numpy fake-torch toy-Qwen3 simulation, scripted-policy
executor tests, mutation tests). It has NOT been executed on a GPU by its author (GPU_NOT_RUN_BY_AUTHOR). Nothing here is GPU-verified.

COLAB: Runtime > Change runtime type > T4 GPU, paste this WHOLE file into ONE cell (or use the short embedded launcher cell) and run it.
The cell checks its own canonical SHA-256, checks the GPU with nvidia-smi, installs bitsandbytes only if missing, mounts Google Drive
(required: without Drive the run stops with TECHNICAL_STOP[DRIVE_REQUIRED] before any model download), writes itself to
/content/TEST915_T4_code/ and runs there. Results: /content/drive/MyDrive/AKBASCORE_TEST915_T4/<run_id>/ (checkpoints after every stage,
ZIP with every cartridge, read-back SHA-256 of every copied file, nothing overwritten).

  python 915_T4.py                 full run G0..G3 on one T4
  python 915_T4.py --selftest      914 engine regression self-test + 915 executor self-test (no model download)
  python 915_T4.py --simulate      CPU-only end-to-end run on a tiny random Qwen3 (SIMULATION_ONLY, never a scientific result)
  python 915_T4.py --recompute DIR offline recomputation (ledger, manifest, cartridges, every decision, parse, evaluation, verdict)

Principles: frozen model (eval, inference_mode, no grad, integrity digest before/after); no training, LoRA, RAG, embedding search,
hooks, method swap, logit bias, forced decoding, answer correction or semantic routing; the executor only maps a valid model-written
address to its sealed cartridge, runs the one real environment call and stores what the model wrote; the evaluator never feeds the
decision path; decoded PRED / OBS / REVISE text is never put back into a prompt (only the labelled TEXT reference arms ingest native ids).
"""
import os, sys, re, json, time, math, hashlib, platform, traceback, zipfile, argparse, random, inspect, ast, symtable
import textwrap, struct, weakref, gc, subprocess, importlib.util, urllib.request
from pathlib import Path

if 'ipykernel' in sys.modules and '__file__' not in globals():
    print('TEST915: cell loaded. If no "TEST915 SUMMARY" or "STOP" line appears at the end, the cell was pasted incompletely.', flush=True)

torch = None                      # bound by bind_torch(); the module imports nothing heavy at import time

TEST = '915_T4'
VARIANT = 'T4'
VERSION = '1.0'
SCHEMA = 'AKBASCORE_TEST915_T4_SCHEMA_1'           # new schema: 914 cartridges (task answers) cannot be mounted
ABI_NAME = 'AKBASCORE_QWEN3_8B_NF4_FP16_T4_V1'          # same model / quant / dtype ABI as the successful 914_T4 run
MODEL_ID = 'Qwen/Qwen3-8B'
# Real Hugging Face commit of Qwen/Qwen3-8B (repository "Files and versions" page, latest commit b968826 "Create LICENSE").
# It is re-verified at run time with huggingface_hub (model_info(revision=...).sha must equal it) and every download uses it.
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
ACT_DTYPE_NAME = 'float16'                         # activations, KV cache, cartridge tensors (RoPE tables and rephase math: FP32)
FP16_MAX = 65504.0
DERIVED_FROM = {'repo': 'ceceli33/titan-cognitive-core-v4', 'commit': '1b50cf0f295a72f68a5b825c7c2c83d835b84cee', 'file': '914_T4.py',
                'git_blob': '416399cf881e73ed86e0d0cbbf55ea0988e9c9fc',
                'sha256': 'e6d5e1385548517a458ce9182f69b2f60928dae3bc83220df079d6d6882db4d6',
                'canonical_sha256': '273efe5e9b4a3029322b22d152e002f89692ffeef44bf67d71558310b55e3daa',
                'gpu_run': '20261207T100737Z_a463c8', 'gpu_run_label': 'READY_FOR_TEST915', 'selected_cut': 3,
                'gpu_run_zip_sha256': '2942bd1896bc5bfe61f2094eabc2d87a17bc338c93fc70ab8a6ce9bf9f0e1917'}


def act_dtype():
    return torch.float16
REPO = 'ceceli33/titan-cognitive-core-v3'
REPO_COMMIT = 'f7812bdcb5b89349ed678f764eab8c28d988678c'          # historical v3 sources (read-only; hashes unchanged)
RESEARCH_REPO = 'ceceli33/titan-cognitive-core-v4'                  # current research repository (recorded only; nothing is pushed)
# Canonical SHA-256 of this file: computed with the hex of the next line replaced by 64 zeros, CRLF -> LF, leading and trailing
# whitespace stripped (Colab adds a blank first line to a pasted cell) plus one final newline. It lets a pasted Colab cell verify
# that it is complete and unchanged.
SOURCE_SHA256 = '8ac183aa5b6dff519aca122a14b6f8245b5ecc0b6060c3ea3f9b0d826977c3ee'
_SRC_HASH_RE = re.compile(r"^SOURCE_SHA256 = '[0-9a-f]{64}'", re.M)
DRIVE_MOUNT = Path('/content/drive')
DRIVE_FOLDER = 'AKBASCORE_TEST915_T4'
LOG_NAME = 'TEST915.log'
DRIVE_MODES = ('GPU',)


def canonical_source_sha(text):
    t = text.replace('\r\n', '\n')
    t = _SRC_HASH_RE.sub("SOURCE_SHA256 = '" + '0' * 64 + "'", t, count=1)
    return hashlib.sha256((t.strip() + '\n').encode('utf-8')).hexdigest()

CFG = {
    'chunk': 64,                                   # tokens per forward chunk (segment-wise: every segment is chunked from its own start)
    'max_context': 2048,
    'max_new': 24,                                 # greedy answer budget (codes are 4 digits)
    'cut_candidates': [3, 1, 2, 4, 6, 8],          # CUT3 first in the scan order; the fixed selection rule decides
    'reserve_gib': 2.0,
    'min_free_after_load_gib': 3.0,
    'time_guard_s': 45 * 60,                       # 915: 45 min counted from the end of model load (914_T4: 90 min)
    'calib_readouts_max': 144,
    'decode_calls_max': 120,                       # 915: every 8B greedy sequence (A/B/C smoke included); 914_T4: 320
    'tol': {'rel_l2_max': 0.01, 'cos_min': 0.999},
    'topk': 5,
    'thresholds': {'TEXT_min': 14, 'REAL_min': 12, 'PAIRED_min': 6, 'SWAP_min': 12, 'SHAM_max': 4, 'EMPTY_max': 4, 'SIGNAL_min': 8},
    'smoke': {'pass_min': 3, 'format_fail_min': 2, 'unidentifiable_min': 2},
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'rope_theta': 1000000.0,
                 'vocab': 151936, 'intermediate': 12288, 'linear4bit_per_layer': 7},
    'gpu': {'name_contains': 'T4', 'cc': [7, 5], 'total_gib_min': 14.0},
    'fp16': {'max': 65504.0, 'headroom_warn': 0.5},     # |x| / 65504 above 0.5 anywhere is reported (never a pass/fail threshold change)
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0'},
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'],
    'stop_ids_expected': [151645, 151643],
}
CUT_BYTES_PER_TOKEN = {c: 4096 * 2 + (c + 1) * 2 * 8 * 128 * 2 for c in CFG['cut_candidates']}   # FP16: 16/20/24/28/36/44 KiB
FULL_KV_BYTES_PER_TOKEN = 36 * 2 * 8 * 128 * 2                                                 # 147456 (FP16, 36 layers)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
D_TEXT = ('Facilities note. The east stairwell lights were replaced on Monday. The visitor desk opens after the morning '
          'meeting, and parcels wait at the side entrance.\n')
SELECTION_RULE = ('per CUT in the scan order: (1) technical gate = G1 reconstruction within tolerance with greedy equality for every '
                  'fixture; (2) highest REAL correct count (calibration, 8 directed cases); (3) highest SWAP correct count; '
                  '(4) if CUT3 is among the remaining ties choose CUT3, otherwise the lowest bytes per token. Held-out data are never used.')
SCORING_RULE = 'correct iff the set of standalone 4-digit numbers in the decoded answer is exactly {expected code}; identical for every arm'
REQUIRED_GATES = ['G0_SOURCE_INTEGRITY', 'G0_FP16_WEIGHTS', 'G0_SDPA_T4', 'END_FP16_NUMERICS', 'G0_SELFTEST', 'G0_PREFLIGHT', 'G0_VERSIONS', 'G0_REVISION', 'G0_CONFIG', 'G0_TOKENIZER', 'G0_MANIFEST',
                  'G0_MODEL_ABI', 'G0_VRAM', 'G0_HOOKS', 'READ_PATH_ISOLATION', 'G1_NATIVE_EQUALITY', 'G3_STORE', 'G3_MOUNT_REPEAT',
                  'G3_CHILD', 'G2_ROPE_ABI', 'G2_CUT_SELECTED', 'G3_SELECTED_CUT', 'G4_EXECUTED', 'G4_LABEL_ONLY_IDENTICAL',
                  'G5_EXECUTED', 'END_HOOKS', 'END_INTEGRITY', 'LEDGER_CHAIN']
VERDICT_LABELS = ('TECHNICAL_STOP', 'BUDGET_STOP', 'REFERENCE_INADEQUATE', 'NATIVE_PHYSICAL_ONLY', 'PHYSICAL_SIGNAL_WITHOUT_BENEFIT',
                  'PORTABLE_PHYSICAL_READY', 'ADDRESSABILITY_RECOVERY_REQUIRED', 'READY_FOR_TEST915', 'SIMULATION_ONLY')

# Historical sources inspected for TEST914 (read-only). Nothing is imported or executed from them; the engine below is new code.
# sha256 = SHA-256 of the AST source segment of the definition in the pinned blob (same convention as 903 ENGINE_AST16_902).
SOURCE_PROVENANCE = [
    # file, blob, function, source sha256, TEST914 function, reason / changes
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'pairs', 'fdc12bd780d7aad6', 'cache_pairs', 'adds SplitKV; same three HF cache layouts'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'cache_build', '3aa928bf9fddac75', 'append_physical (lower rows via SplitKV.update)', 'no DynamicCache dependency'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'half', '42c7b11eb41aa04b', 'rotate_half', 'identical math (split halves, cat(-b,a))'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'rope', '771f8119d421db58', 'rope_cos_sin', 'FP32 dummy input -> FP32 cos/sin (709 used a BF16 dummy, i.e. BF16-rounded cos/sin); no H assumption'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'rephase', '21ee8f268325ab84', 'rephase', 'phase carried by RowsK (source pos0 from metadata, never P); double-rephase sentinel; rotary-dim check'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'sentinel', '988c30adec3d0109', 'weight_sentinel', 'layer indices from NL (0,NL/4,NL/2,3NL/4,NL-1) instead of 0,19,39,59,79; raw NF4 bytes'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'ensure_room', '99c8a53a71bc6b6c', 'ResourceGuard.vram', '2 GiB reserve (L4) instead of 9 GiB; 163840 B/token for 40 layers'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'kv_digest', 'a340b7220dcc7d4d', 'kv_digest', 'same streamed uint8-view SHA-256'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'full_kv_seal', '3d329d4044f10a14', 'memory_seal', 'optional row limit (parent rows)'),
    ('709.py', '6c9f8cbb1eeed848d45133d73f0d7676b68e9125', 'answer', '4768c4b580e54a17', 'greedy_answer / readout', 'Qwen3 chat template (enable_thinking=False) instead of the Qwen2.5 literal suffix; explicit engine; logits of the last row'),
    ('730.py', 'b1bad9eb3b111b44413f8ef05a3a140ab66a77dd', 'DirectCut3', '621d55e4bf461276', 'run_layers (explicit split engine)', 'no method swap at all: the engine calls model.model.layers[i] itself'),
    ('730.py', 'b1bad9eb3b111b44413f8ef05a3a140ab66a77dd', 'forge_native', '659b2ed3f573231d', 'forge_independent', 'one pass captures H for every candidate CUT and K/V of layers 0..max CUT; segment-wise chunking; safe container'),
    ('730.py', 'b1bad9eb3b111b44413f8ef05a3a140ab66a77dd', 'initialize_native', '3b1f7efe39bc5a86', 'initialize_physical / append_physical', 'upper layers rebuilt from H_CUT with the forge chunking; explicit bottom-right causal mask'),
    ('757.py', '3d88bf8638390995858f23391f1e043faa586835', 'native_append_direct', '631f1fabae9fdc51', 'append_physical', 'source positions pos0+p from metadata (757 assumed P+st); child rows p=0'),
    ('903.py', 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', 'forge_conditioned_903', '9b875e5ee130f101', 'forge_conditioned', 'parent mounted from verified files; parent rows sealed before/after'),
    ('903.py', 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', 'mount_sealed', '398167e3ebf8872f', 'mount_sealed', 'PREFIX/INDEPENDENT/CHILD kinds; child parent chain and pos0 enforced'),
    ('903.py', 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', 'read_state_from_files', '7d0c9bfa2b174711', 'readout', 'fresh mount per readout, mount seal, rope ledger'),
    ('903.py', 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', 'source_extract_gate', '483065ecbab242db', '(not reused)', '914 executes no historical code; provenance table only'),
    ('903.py', 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', 'engine_gate', 'c58f534a3006da22', 'g1_native_equality / g3_store_and_child', 'A/B/C comparison instead of 72B-specific checks'),
    ('906.py', '96fe390dc1e8b8c1a43c802db533992e64291439', 'forge_z', 'fb3f7961f71cecc2', 'forge_conditioned', 'same fresh-mount discipline'),
    ('906.py', '96fe390dc1e8b8c1a43c802db533992e64291439', 'read_mount', '377f0dc57e9e298f', 'readout', 'no candidate-id scoring in the read path'),
    ('906.py', '96fe390dc1e8b8c1a43c802db533992e64291439', 'rope_config', '6530981a554bafcc', 'rope_config', 'kept logic for rope_theta / rope_scaling / rope_parameters'),
    ('906.py', '96fe390dc1e8b8c1a43c802db533992e64291439', 'gpu_preflight', '02c980d69f035103', 'gpu_preflight', 'exactly one L4, cc 8.9; no A100/T4 fallback; before downloads and Drive'),
    ('913.py', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', 'decide', '11ddde3b2ba2916d', 'readout / g5 selection', 'raw q_ids stored; budget counters at class level'),
    ('913.py', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', 'seal_prediction_and_observe', '0221a22ccd1487ec', '(not applicable)', 'PBOC belongs to TEST915; kept the rule: environment/observation never before the seal'),
    ('913.py', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', 'ws_abi_gate', 'afb5099da3201091', 'g2_rope_abi', 'layer-0 K exact RoPE test against the native forward + negative control'),
    ('913.py', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', 'run_addressability', 'dd0c6f86633eb5c7', 'g5_smoke', 'handles selected natively; UNIDENTIFIABLE / FORMAT_FAIL labels'),
    ('913.py', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', 'run_arms', 'e9d72282d146865f', 'g4_heldout', 'REAL/SWAP/SHAM/EMPTY/LABEL_ONLY/TEXT arms with geometry checks'),
    ('898.py', '14be60ac98c1f6425e707f1967a6b688e5247e00', 'hook_inventory', 'e159c30bfa86371f', 'hook_inventory', 'same inventory; any instance forward override is a failure (914 never swaps methods)'),
    ('898.py', '14be60ac98c1f6425e707f1967a6b688e5247e00', 'integrity_digest', 'd18f694d2441f0b4', 'integrity_digest', 'same streamed digest incl. NF4 quant states'),
    ('809.py', '1b5030e4c09afce8c58784658ede8bf07bf94f53', 'decision_path_isolation', 'b9c5c1208a234b5d', 'read_path_isolation', 'symtable globals + AST attribute/constant scan of the read path'),
]
PROVENANCE_FILES = {'913.py': '0a6574bf5a79303174e2b3cecf3625b25b5eeef4', '906.py': '96fe390dc1e8b8c1a43c802db533992e64291439',
                    '903.py': 'f883d3dfa4c493bab4e4dc41b5743b30102ebd37', '730.py': 'b1bad9eb3b111b44413f8ef05a3a140ab66a77dd',
                    '757.py': '3d88bf8638390995858f23391f1e043faa586835', '709.py': '6c9f8cbb1eeed848d45133d73f0d7676b68e9125'}


# ===================================================================================================== small utilities
class TechnicalStop(Exception):
    """technical stop; never a scientific result"""
    label = 'TECHNICAL_STOP'


class BudgetStop(TechnicalStop):
    label = 'BUDGET_STOP'


def stop(msg):
    raise TechnicalStop(msg)


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def sha_s(s):
    return sha_b(s.encode('utf-8'))


def _finite(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def cjson(o):
    return json.dumps(_finite(o), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def jnorm(o):
    """JSON round trip (tuples become lists, NaN becomes null) so live and offline hashes agree"""
    return json.loads(cjson(o))


def jsha(o):
    return sha_s(cjson(o))


def ids_sha(ids):
    return jsha([int(i) for i in ids])


def git_blob_sha1(b):
    return hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()


def ver_tuple(v):
    nums = re.findall(r'\d+', str(v).split('+')[0])[:3]
    return tuple(int(x) for x in nums) + (0,) * (3 - len(nums))


def ver_ge(v, m):
    return v is not None and ver_tuple(v) >= ver_tuple(m)


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(_finite(obj), indent=1, sort_keys=True, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


class RunLog:
    def __init__(self, path=None, quiet=False):
        self.path = Path(path) if path else None
        self.quiet = quiet
        self.lines = []

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        self.lines.append(s)
        if not self.quiet:
            print(s, flush=True)
        if self.path:
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(s + '\n')


def bind_torch(mod=None):
    global torch
    if mod is None:
        import torch as mod
    torch = mod
    return mod


# ===================================================================================================== resource guard
class ResourceGuard:
    """budget counters are class-level (907A lesson: side-effect calls counted where they happen, not by the caller)"""
    decode_calls = 0
    calib_readouts = 0
    forges = 0

    def __init__(self, cuda):
        self.cuda = cuda
        self.t0 = time.perf_counter()
        self.peak_free_min = None

    @classmethod
    def reset(cls):
        cls.decode_calls = 0
        cls.calib_readouts = 0
        cls.forges = 0

    def start_clock(self):
        self.t0 = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0

    def check_time(self, where):
        if self.elapsed() > CFG['time_guard_s']:
            raise BudgetStop('TIME_GUARD_%dS at %s' % (CFG['time_guard_s'], where))

    def count_decode(self, phase):
        ResourceGuard.decode_calls += 1
        if ResourceGuard.decode_calls > CFG['decode_calls_max']:
            raise BudgetStop('DECODE_CALLS_MAX %d' % CFG['decode_calls_max'])
        if phase == 'CALIB':
            ResourceGuard.calib_readouts += 1
            if ResourceGuard.calib_readouts > CFG['calib_readouts_max']:
                raise BudgetStop('CALIB_READOUTS_MAX %d' % CFG['calib_readouts_max'])

    def vram(self, extra_tokens):
        if not self.cuda:
            return
        free, _ = torch.cuda.mem_get_info()
        self.peak_free_min = free if self.peak_free_min is None else min(self.peak_free_min, free)
        need = CFG['reserve_gib'] * 2 ** 30 + 3 * max(int(extra_tokens), 1) * FULL_KV_BYTES_PER_TOKEN
        if free < need:
            stop('VRAM_RESERVE free=%.2fGiB need=%.2fGiB' % (free / 2 ** 30, need / 2 ** 30))


# ===================================================================================================== event ledger (append-only)
class EventLedger:
    """events.jsonl: one JSON record per line, each carrying the SHA-256 of the previous record (prev) and of itself"""

    def __init__(self, path, clock=None):
        self.path = Path(path)
        fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)    # never reopen an existing ledger
        os.close(fd)
        self.prev = '0' * 64
        self.seq = 0
        self.records = []
        self.clock = clock or time.perf_counter
        self.t0 = self.clock()

    def emit(self, kind, **payload):
        rec = {'seq': self.seq, 'kind': str(kind), 't_s': round(self.clock() - self.t0, 3), 'payload': jnorm(payload), 'prev': self.prev}
        rec['sha256'] = jsha(rec)
        line = cjson(rec)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        self.prev = rec['sha256']
        self.seq += 1
        return rec['seq']

    @staticmethod
    def verify_lines(lines):
        prev = '0' * 64
        problems = []
        recs = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                problems.append('LINE_%d_NOT_JSON' % i)
                break
            body = {k: v for k, v in rec.items() if k != 'sha256'}
            if rec.get('seq') != len(recs):
                problems.append('SEQ_%d' % i)
            if rec.get('prev') != prev:
                problems.append('PREV_%d' % i)
            if jsha(body) != rec.get('sha256'):
                problems.append('SHA_%d' % i)
            prev = rec.get('sha256')
            recs.append(rec)
        return (not problems), problems, recs


# ===================================================================================================== SSD cartridge store
CID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')
LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
MAGIC = b'AKB914T4'
REQUIRED_META = ('abi', 'schema', 'cid', 'kind', 'model_id', 'revision', 'config_sha256', 'tokenizer_sha256', 'quant', 'cut', 'H',
                 'NL', 'KVH', 'HD', 'n', 'p', 'body_tokens', 'pos0', 'parent')
OPTIONAL_META = ('label', 'role')
ABI_FIELDS = ('abi', 'schema', 'model_id', 'revision', 'config_sha256', 'tokenizer_sha256', 'quant', 'H', 'NL', 'KVH', 'HD')
KINDS = ('PREFIX', 'INDEPENDENT', 'CHILD')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(cut):
    return ['h'] + [s % i for i in range(cut + 1) for s in ('k%d', 'v%d')]


def expected_shape(name, meta):
    if name == 'h':
        return [1, meta['n'], meta['H']]
    return [1, meta['KVH'], meta['n'], meta['HD']]


def tensor_bytes(t):
    t = t.detach().contiguous().cpu()
    if t.dtype != act_dtype():
        stop('CARTRIDGE_DTYPE %s (ABI requires %s)' % (t.dtype, ACT_DTYPE_NAME))
    if not bool(torch.isfinite(t).all()):
        stop('CARTRIDGE_NONFINITE (FP16 overflow / NaN / Inf in a tensor to be stored)')
    return t.view(torch.uint8).numpy().tobytes()


def validate_meta(meta, abi, cut_candidates):
    keys = set(meta)
    if keys - set(REQUIRED_META) - set(OPTIONAL_META):
        stop('META_FORBIDDEN_KEYS %s' % sorted(keys - set(REQUIRED_META) - set(OPTIONAL_META)))
    if set(REQUIRED_META) - keys:
        stop('META_MISSING %s' % sorted(set(REQUIRED_META) - keys))
    for k in ABI_FIELDS:
        if cjson(meta[k]) != cjson(abi[k]):
            stop('ABI_MISMATCH:%s' % k)
    for k in ('cut', 'n', 'p', 'body_tokens', 'pos0'):
        if not isinstance(meta[k], int) or isinstance(meta[k], bool) or meta[k] < 0:
            stop('META_INT %s' % k)
    if meta['cut'] not in cut_candidates or meta['cut'] >= meta['NL'] - 1:
        stop('META_CUT %s' % meta['cut'])
    if not CID_RE.fullmatch(str(meta['cid'])):
        stop('META_CID')
    if 'label' in meta and (not isinstance(meta['label'], str) or not LABEL_RE.fullmatch(meta['label'])):
        stop('META_LABEL')
    if 'role' in meta and (not isinstance(meta['role'], str) or not LABEL_RE.fullmatch(meta['role'])):
        stop('META_ROLE')
    k = meta['kind']
    if k not in KINDS:
        stop('META_KIND %s' % k)
    if meta['n'] < 1:
        stop('META_N')
    if k == 'PREFIX' and not (meta['p'] == 0 and meta['pos0'] == 0 and meta['parent'] is None and meta['body_tokens'] == meta['n']):
        stop('META_PREFIX_RULES')
    if k == 'INDEPENDENT' and not (meta['pos0'] == 0 and meta['p'] >= 1 and meta['n'] == meta['p'] + meta['body_tokens']
                                   and meta['body_tokens'] >= 1 and meta['parent'] is None):
        stop('META_INDEPENDENT_RULES')
    if k == 'CHILD' and not (meta['p'] == 0 and meta['n'] == meta['body_tokens'] and meta['pos0'] >= 1 and isinstance(meta['parent'], list)
                             and len(meta['parent']) >= 1 and all(isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) for x in meta['parent'])):
        stop('META_CHILD_RULES')


def atomic_create_noreplace(path, data):
    path = Path(path)
    d = path.parent
    tmp = d / ('.tmp_%s_%s' % (path.name, os.urandom(4).hex()))
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:
            k = os.write(fd, view)
            view = view[k:]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        try:
            os.link(str(tmp), str(path))                    # atomic, fails if the target exists: never replaces
        except FileExistsError:
            stop('OVERWRITE_REFUSED %s' % path.name)
        except OSError:
            fd2 = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # file systems without hard links
            try:
                os.write(fd2, data)
                os.fsync(fd2)
            finally:
                os.close(fd2)
    finally:
        if os.path.lexists(str(tmp)):
            os.unlink(str(tmp))
    try:
        dfd = os.open(str(d), os.O_RDONLY)
        os.fsync(dfd)
        os.close(dfd)
    except OSError:
        pass


class ArtifactStore:
    """safe cartridge container: MAGIC | u64 header length | canonical JSON header | pad64 | raw FP16 tensor bytes (64-aligned).
    No pickle. FP16 payload. Header: abi, schema, meta, tensor table (name, dtype, shape, offset, nbytes, sha256 of the uint8 view)."""

    def __init__(self, root, ledger, abi, cut_candidates=None, subdir='cartridges'):
        self.root = Path(root)
        self.dir = self.root / subdir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.subdir = subdir
        self.ledger = ledger
        self.abi = dict(abi)
        self.cuts = list(cut_candidates or CFG['cut_candidates'])
        self.index = {}
        self.order = []

    def path_for(self, cid):
        if not isinstance(cid, str) or not CID_RE.fullmatch(cid) or '..' in cid:
            stop('CID_INVALID %r' % (cid,))
        if self.dir.is_symlink():
            stop('STORE_DIR_SYMLINK')
        p = self.dir / (cid + '.akb')
        if p.parent.resolve() != self.dir.resolve():
            stop('PATH_TRAVERSAL %r' % cid)
        return p

    def write(self, cid, meta, tensors):
        p = self.path_for(cid)
        if cid in self.index:
            stop('DUPLICATE_CID %s' % cid)
        meta = jnorm(meta)
        if meta.get('cid') != cid:
            stop('META_CID_NOT_FILE_CID')
        validate_meta(meta, self.abi, self.cuts)
        names = tensor_names(meta['cut'])
        if sorted(tensors) != sorted(names):
            stop('CARTRIDGE_TENSOR_SET %s' % sorted(tensors))
        table, blobs, off = [], [], 0
        for name in names:
            t = tensors[name]
            shp = expected_shape(name, meta)
            if [int(x) for x in t.shape] != shp:
                stop('CARTRIDGE_SHAPE %s %s != %s' % (name, list(t.shape), shp))
            b = tensor_bytes(t)
            table.append({'name': name, 'dtype': ACT_DTYPE_NAME, 'shape': shp, 'offset': off, 'nbytes': len(b), 'sha256': sha_b(b)})
            blobs.append(b + b'\0' * (align64(len(b)) - len(b)))
            off += align64(len(b))
        header = {'abi': meta['abi'], 'schema': SCHEMA, 'meta': meta, 'tensors': table}
        hb = cjson(header).encode('utf-8')
        pre = MAGIC + struct.pack('<Q', len(hb)) + hb
        data = pre + b'\0' * (align64(len(pre)) - len(pre)) + b''.join(blobs)
        atomic_create_noreplace(p, data)
        entry = {'cid': cid, 'file': '%s/%s.akb' % (self.subdir, cid), 'sha256': sha_b(data), 'bytes': len(data), 'header_sha256': sha_b(hb),
                 'meta': meta, 'tensor_sha256': {t['name']: t['sha256'] for t in table}}
        self.index[cid] = entry
        self.order.append(cid)
        if self.ledger is not None:
            entry['event_seq'] = self.ledger.emit('CARTRIDGE_WRITTEN', cid=cid, sha256=entry['sha256'], header_sha256=entry['header_sha256'],
                                                  bytes=len(data), meta=meta, tensor_sha256=entry['tensor_sha256'])
        return entry

    def load_verified(self, cid):
        e = self.index.get(cid)
        if e is None:
            stop('UNKNOWN_CID %s' % cid)
        p = self.path_for(cid)
        if not os.path.lexists(str(p)):
            stop('MISSING_FILE %s' % cid)
        if p.is_symlink():
            stop('SYMLINK_REFUSED %s' % cid)
        raw = p.read_bytes()
        if sha_b(raw) != e['sha256']:
            stop('FILE_SHA_MISMATCH %s' % cid)
        if raw[:8] != MAGIC:
            stop('MAGIC %s' % cid)
        hl = struct.unpack('<Q', raw[8:16])[0]
        if hl > (1 << 20) or 16 + hl > len(raw):
            stop('HEADER_SIZE %s' % cid)
        hb = raw[16:16 + hl]
        if sha_b(hb) != e['header_sha256']:
            stop('HEADER_SHA_MISMATCH %s' % cid)
        header = json.loads(hb.decode('utf-8'))
        if header.get('schema') != SCHEMA or header.get('abi') != self.abi['abi']:
            stop('HEADER_SCHEMA %s' % cid)
        meta = header.get('meta')
        if cjson(meta) != cjson(e['meta']):
            stop('META_NOT_INDEX %s' % cid)
        validate_meta(meta, self.abi, self.cuts)
        names = tensor_names(meta['cut'])
        table = header.get('tensors')
        if not isinstance(table, list) or [t.get('name') for t in table] != names:
            stop('TENSOR_TABLE %s' % cid)
        ds = align64(16 + hl)
        off = 0
        out = {}
        for t in table:
            shp = expected_shape(t['name'], meta)
            nb = 2 * int(math.prod(shp))
            if t.get('dtype') != ACT_DTYPE_NAME:
                stop('TENSOR_DTYPE %s %s' % (cid, t['name']))
            if t.get('shape') != shp or t.get('nbytes') != nb:
                stop('TENSOR_SHAPE %s %s' % (cid, t['name']))
            if t.get('offset') != off or ds + off + nb > len(raw):
                stop('TENSOR_OFFSET %s %s' % (cid, t['name']))
            b = raw[ds + off: ds + off + nb]
            if sha_b(b) != t.get('sha256') or t.get('sha256') != e['tensor_sha256'].get(t['name']):
                stop('TENSOR_SHA_MISMATCH %s %s' % (cid, t['name']))
            out[t['name']] = torch.frombuffer(bytearray(b), dtype=torch.uint8).view(act_dtype()).reshape(shp).clone()   # fresh aligned storage
            off += align64(nb)
        if ds + off != len(raw):
            stop('TRAILING_BYTES %s' % cid)
        return meta, out

    def relabel_copy(self, cid, new_cid, label, role):
        """LABEL_ONLY control: same tensors, new identity (cid/label/role); the model never sees metadata"""
        meta, T = self.load_verified(cid)
        m2 = dict(meta, cid=new_cid, label=label, role=role)
        e2 = self.write(new_cid, m2, T)
        if e2['tensor_sha256'] != self.index[cid]['tensor_sha256']:
            stop('LABEL_COPY_TENSORS_CHANGED')
        return e2

    def index_doc(self):
        doc = {'schema': SCHEMA, 'abi': self.abi, 'entries': [self.index[c] for c in self.order]}
        doc['entries_sha256'] = jsha(doc['entries'])
        return doc


# ===================================================================================================== runtime, model adapter (Qwen3)



def rope_config(cfg):
    """rope theta / type from the model config (transformers 4: rope_theta / rope_scaling; 5: rope_parameters); adapted from 906"""
    rp = getattr(cfg, 'rope_parameters', None) or {}
    rs = getattr(cfg, 'rope_scaling', None)
    theta = getattr(cfg, 'rope_theta', None) or (rp.get('rope_theta') if isinstance(rp, dict) else None)
    typ = ((rp.get('rope_type') if isinstance(rp, dict) and rp else None)
           or ((rs or {}).get('rope_type') or (rs or {}).get('type') if isinstance(rs, dict) else None) or 'default')
    scaled = isinstance(rs, dict) and bool(rs.get('factor'))
    return {'theta': float(theta) if theta else None, 'type': typ, 'default': typ == 'default' and not scaled}


def layer_api(layer):
    """keyword names of the installed decoder layer: cache / past_key_values / past_key_value (4.5x .. 5.x), cache_position (4.x)"""
    ps = inspect.signature(layer.forward).parameters
    ckw = next((n for n in ('cache', 'past_key_values', 'past_key_value') if n in ps), None)
    if ckw is None or 'position_embeddings' not in ps or 'attention_mask' not in ps:
        stop('LAYER_API %s' % list(ps))
    return {'cache_kw': ckw, 'cache_position': 'cache_position' in ps, 'position_ids': 'position_ids' in ps, 'use_cache': 'use_cache' in ps}


def model_api(model):
    ps = inspect.signature(model.forward).parameters
    ckw = next((n for n in ('cache', 'past_key_values') if n in ps), None)
    if ckw is None:
        stop('MODEL_API %s' % list(ps))
    return {'cache_kw': ckw, 'cache_position': 'cache_position' in ps, 'logits_to_keep': 'logits_to_keep' in ps}


def enc(tok, s):
    r = tok(s, add_special_tokens=False)
    ids = r['input_ids']
    return [int(i) for i in ids]


class Runtime:
    """everything the engine needs, bound explicitly (no hidden globals): model parts, tokenizer, store, ledger, guard, gates"""

    def __init__(self, mode, root, log):
        self.mode = mode                      # GPU | SIMULATION | SELFTEST
        self.root = Path(root)
        self.log = log
        self.gates = {}
        self.ledger = None
        self.store = None
        self.guard = None
        self.model = None
        self.tok = None
        self.facts = {'phase_s': {}}
        self.fp16 = None

    def bind_model(self, model, tok, dev):
        self.model, self.tok, self.dev = model, tok, dev
        inner = model.model
        self.embed, self.layers, self.norm, self.rot, self.lm_head = inner.embed_tokens, inner.layers, inner.norm, inner.rotary_emb, model.lm_head
        c = model.config
        self.NL = len(self.layers)
        if self.NL != int(c.num_hidden_layers):
            stop('LAYER_COUNT %d != %d' % (self.NL, c.num_hidden_layers))
        self.H, self.QH, self.KVH = int(c.hidden_size), int(c.num_attention_heads), int(c.num_key_value_heads)
        self.HD = int(getattr(c, 'head_dim', None) or self.H // self.QH)
        self.api = layer_api(self.layers[0])
        self.mapi = model_api(model)
        self.cuts = [x for x in CFG['cut_candidates'] if x < self.NL - 1]
        if self.cuts != CFG['cut_candidates']:
            stop('CUT_CANDIDATES_EXCEED_LAYERS NL=%d' % self.NL)

    def gate(self, name, ok, **details):
        status = ok if isinstance(ok, str) else ('PASS' if ok else 'FAIL')
        rec = {'status': status}
        rec.update(jnorm(details))
        self.gates[name] = rec
        if self.ledger is not None:
            self.ledger.emit('GATE', name=name, status=status)
        short = {k: v for k, v in rec.items() if k != 'status' and not isinstance(v, (dict, list))}
        self.log('GATE %s %s %s' % (name, status, cjson(short)[:300] if short else ''))
        return status

    def release(self):
        gc.collect()
        if self.dev is not None and str(self.dev).startswith('cuda'):
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------- test-only tokenizer (CPU)
class CharTokenizer:
    """TEST-ONLY byte-level tokenizer with Qwen-style special tokens and a Qwen3-like chat template. Used by --selftest and
    --simulate (no network). It is never used by the GPU run."""
    SPECIALS = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>']

    def __init__(self):
        self.sp = {s: 256 + i for i, s in enumerate(self.SPECIALS)}
        self.inv = {v: k for k, v in self.sp.items()}
        self.eos_token_id = self.sp['<|im_end|>']
        self.all_special_ids = [self.sp[s] for s in self.SPECIALS[:3]]      # like Qwen3: <think> / </think> are not special
        self.vocab_size = 256 + len(self.SPECIALS)
        self._re = re.compile('(' + '|'.join(re.escape(s) for s in self.SPECIALS) + ')')

    def encode(self, s):
        out = []
        for part in self._re.split(s):
            if not part:
                continue
            if part in self.sp:
                out.append(self.sp[part])
            else:
                out.extend(part.encode('utf-8'))
        return out

    def __call__(self, s, add_special_tokens=False):
        return {'input_ids': self.encode(s)}

    def decode(self, ids, skip_special_tokens=False):
        buf, out = bytearray(), []
        for i in ids:
            i = int(i)
            if i < 256:
                buf.append(i)
                continue
            out.append(buf.decode('utf-8', 'replace'))
            buf = bytearray()
            if not (skip_special_tokens and i in self.all_special_ids):
                out.append(self.inv.get(i, ''))
        out.append(buf.decode('utf-8', 'replace'))
        return ''.join(out)

    def convert_tokens_to_ids(self, t):
        return self.sp.get(t)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        s = ''.join('<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], m['content']) for m in msgs)
        if add_generation_prompt:
            s += '<|im_start|>assistant\n' + ('<think>\n\n</think>\n\n' if enable_thinking is False else '')
        return self.encode(s) if tokenize else s


def tiny_qwen3(layers=10, vocab=320):
    """self-test model: a tiny RANDOM Qwen3ForCausalLM built from the INSTALLED transformers (sdpa, fp16)"""
    import transformers
    from transformers import AutoModelForCausalLM, Qwen3Config
    kw = dict(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
              attention_bias=False, use_sliding_window=False)
    try:
        cfg = Qwen3Config(rope_parameters={'rope_type': 'default', 'rope_theta': 1000000.0}, **kw)
    except TypeError:
        cfg = Qwen3Config(rope_theta=1000000.0, **kw)
    if rope_config(cfg)['theta'] != 1000000.0:
        cfg = Qwen3Config(rope_theta=1000000.0, **kw)
    torch.manual_seed(914)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation='sdpa').to(torch.float16).eval()
    if type(m).__name__ != 'Qwen3ForCausalLM' or getattr(m.config, '_attn_implementation', None) != 'sdpa':
        stop('TINY_QWEN3 %s %s (transformers %s)' % (type(m).__name__, getattr(m.config, '_attn_implementation', None), transformers.__version__))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ----------------------------------------------------------------------------------------------- G0: hardware, versions, revision
SMALL_FILES = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
               'model.safetensors.index.json']
TOKENIZER_FILES = ['tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt']


def gpu_preflight(rt):
    """FIRST physical gate (torch only; no download, no Drive): exactly one NVIDIA Tesla T4, cc 7.5, FP16. No other GPU is accepted."""
    rec = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': getattr(torch.version, 'cuda', None),
           'cuda_available': bool(torch.cuda.is_available())}
    rec['device_count'] = int(torch.cuda.device_count()) if rec['cuda_available'] else 0
    if rec['device_count'] >= 1:
        pr = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        rec.update(gpu=torch.cuda.get_device_name(0), compute_capability=[pr.major, pr.minor], total_gib=round(pr.total_memory / 2 ** 30, 2),
                   free_gib=round(free / 2 ** 30, 2), bf16_reported_DIAGNOSTIC=bool(torch.cuda.is_bf16_supported()), fp16=True)
    g = CFG['gpu']
    ok = (rec['cuda_available'] and rec['device_count'] == 1 and g['name_contains'] in str(rec.get('gpu', ''))
          and rec.get('compute_capability') == g['cc'] and rec.get('total_gib', 0) >= g['total_gib_min'] and rec.get('fp16') is True)
    rt.gate('G0_PREFLIGHT', ok, **rec)
    if not ok:
        stop('T4_REQUIRED: need exactly one NVIDIA Tesla T4 (cc 7.5, FP16); found %s. Colab: Runtime > Change runtime type > T4 GPU. '
             'Nothing was downloaded and Drive was not touched.' % cjson({k: rec.get(k) for k in ('gpu', 'compute_capability', 'total_gib', 'device_count')}))
    return rec


def versions_gate(rt):
    names = ['torch', 'transformers', 'accelerate', 'bitsandbytes', 'huggingface_hub', 'safetensors', 'tokenizers', 'numpy', 'jinja2']
    v = {n: pkg_version(n) for n in names}
    v['python'] = platform.python_version()
    mv = CFG['min_versions']
    checks = {'transformers_min': ver_ge(v['transformers'], mv['transformers']), 'torch_min': ver_ge(v['torch'], mv['torch']),
              'bitsandbytes_min': ver_ge(v['bitsandbytes'], mv['bitsandbytes']), 'accelerate_present': v['accelerate'] is not None,
              'huggingface_hub_present': v['huggingface_hub'] is not None, 'safetensors_present': v['safetensors'] is not None}
    rt.facts['versions'] = v
    rt.gate('G0_VERSIONS', all(checks.values()), versions=v, checks=checks,
            note='no package is upgraded by 914.py; the launcher installs bitsandbytes only if it is missing (logged)')
    if not all(checks.values()):
        stop('VERSIONS %s' % [k for k, x in checks.items() if not x])
    return v


def _lfs_sha(s):
    lfs = getattr(s, 'lfs', None)
    if lfs is None:
        return None
    return lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)


def revision_gate(rt):
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    info = api.model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True)
    try:
        main_sha = api.model_info(MODEL_ID).sha
    except Exception as e:
        main_sha = 'UNAVAILABLE %s' % type(e).__name__
    sib = {s.rfilename: {'size': getattr(s, 'size', None), 'lfs_sha256': _lfs_sha(s), 'blob_id': getattr(s, 'blob_id', None)} for s in info.siblings}
    ok = info.sha == MODEL_REVISION and all(f in sib for f in SMALL_FILES)
    rt.facts['hub'] = {'revision_resolved': info.sha, 'main_sha': main_sha, 'siblings': sib}
    rt.gate('G0_REVISION', ok, revision=MODEL_REVISION, resolved=info.sha, main_sha=main_sha, main_differs=main_sha != MODEL_REVISION)
    if not ok:
        stop('REVISION_NOT_RESOLVED')
    local = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES)
    return Path(local), sib


def file_matches_hub(path, meta):
    b = Path(path).read_bytes()
    s = sha_b(b)
    if meta.get('lfs_sha256'):
        return s, meta['lfs_sha256'] == s
    if meta.get('blob_id'):
        return s, meta['blob_id'] == git_blob_sha1(b)
    return s, False


def config_gate(rt, local, sib):
    shas, match = {}, {}
    for f in SMALL_FILES:
        shas[f], match[f] = file_matches_hub(local / f, sib[f])
    cfg = json.loads((local / 'config.json').read_text())
    e = CFG['expected']
    rs = cfg.get('rope_scaling')
    checks = {'architecture': cfg.get('architectures') == ['Qwen3ForCausalLM'], 'model_type': cfg.get('model_type') == 'qwen3',
              'layers': cfg.get('num_hidden_layers') == e['layers'], 'hidden': cfg.get('hidden_size') == e['hidden'],
              'heads': cfg.get('num_attention_heads') == e['heads'], 'kv_heads': cfg.get('num_key_value_heads') == e['kv_heads'],
              'head_dim': cfg.get('head_dim') == e['head_dim'], 'rope_theta': float(cfg.get('rope_theta') or 0) == e['rope_theta'],
              'rope_scaling_null': rs is None, 'no_sliding_window': cfg.get('use_sliding_window') in (False, None),
              'vocab': cfg.get('vocab_size') == e['vocab'], 'intermediate': cfg.get('intermediate_size') == e['intermediate'],
              'untied': cfg.get('tie_word_embeddings') is False, 'files_equal_pinned_revision': all(match.values())}
    rt.facts['file_sha256'] = shas
    rt.facts['config_sha256'] = shas['config.json']
    rt.facts['tokenizer_sha256'] = jsha({f: shas[f] for f in TOKENIZER_FILES})
    rt.facts['index_sha256'] = shas['model.safetensors.index.json']
    rt.gate('G0_CONFIG', all(checks.values()), checks=checks, file_sha256=shas, file_matches_hub=match)
    if not all(checks.values()):
        stop('CONFIG %s' % [k for k, v in checks.items() if not v])
    return cfg


def download_weights(rt, sib):
    from huggingface_hub import snapshot_download
    t_ = time.perf_counter()
    local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors']))
    idx = json.loads((local / 'model.safetensors.index.json').read_text())
    shards = sorted(set(idx['weight_map'].values()))
    sizes = {s: (local / s).stat().st_size for s in shards}
    size_ok = all(sizes[s] == sib.get(s, {}).get('size') for s in shards)
    hashed = {}
    if os.environ.get('AKB914_HASH_SHARDS') == '1':
        for s in shards:
            h = hashlib.sha256()
            with open(local / s, 'rb') as f:
                for blk in iter(lambda: f.read(1 << 24), b''):
                    h.update(blk)
            hashed[s] = h.hexdigest() == sib[s]['lfs_sha256']
    rt.facts['weights'] = {'shards': shards, 'sizes': sizes, 'size_equal_hub': size_ok, 'shard_sha256_checked': hashed or 'NOT_RUN (set AKB914_HASH_SHARDS=1)',
                           'download_s': round(time.perf_counter() - t_, 1)}
    if not size_ok or (hashed and not all(hashed.values())):
        stop('WEIGHT_SHARDS_NOT_PINNED')
    return local


def load_model(rt, local):
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    dkw = 'dtype' if ver_ge(transformers.__version__, '4.56.0') else 'torch_dtype'
    t_ = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(local), quantization_config=q, device_map={'': 0}, attn_implementation='sdpa',
                                                 trust_remote_code=False, low_cpu_mem_usage=True, **{dkw: torch.float16}).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rt.facts['load_s'] = round(time.perf_counter() - t_, 1)
    return model


def model_abi_gate(rt):
    import bitsandbytes as bnb
    m, e = rt.model, CFG['expected']
    c = m.config
    rc = rope_config(c)
    lin4 = [n for n, x in m.named_modules() if isinstance(x, bnb.nn.Linear4bit)]
    plain = [n for n, x in m.named_modules() if type(x) is torch.nn.Linear]
    in_layers_plain = [n for n in plain if '.layers.' in n]
    qtypes = sorted({str(getattr(getattr(x, 'weight', None), 'quant_type', None) or getattr(getattr(getattr(x, 'weight', None), 'quant_state', None), 'quant_type', None))
                     for _, x in m.named_modules() if isinstance(x, bnb.nn.Linear4bit)})
    cdt = sorted({str(getattr(x, 'compute_dtype', None)) for _, x in m.named_modules() if isinstance(x, bnb.nn.Linear4bit)})
    devs = sorted({str(p.device) for p in m.parameters()})
    qk = all(hasattr(l.self_attn, 'q_norm') and hasattr(l.self_attn, 'k_norm') and list(l.self_attn.k_norm.weight.shape) == [rt.HD] for l in rt.layers)
    layer_types = getattr(c, 'layer_types', None)
    checks = {
        'class_qwen3': type(m).__name__ == 'Qwen3ForCausalLM',
        'geometry': [rt.NL, rt.H, rt.QH, rt.KVH, rt.HD] == [e['layers'], e['hidden'], e['heads'], e['kv_heads'], e['head_dim']],
        'vocab': int(c.vocab_size) == e['vocab'],
        'rope_theta': rc['theta'] == e['rope_theta'], 'rope_default_unscaled': rc['default'],
        'rotary_dim_is_head_dim': int(rt.rot.inv_freq.numel()) * 2 == rt.HD,
        'attention_scaling_1': float(getattr(rt.rot, 'attention_scaling', 1.0)) == 1.0,
        'full_attention_only': layer_types is None or all(t == 'full_attention' for t in layer_types),
        'no_sliding_window': not getattr(c, 'use_sliding_window', False),
        'qk_norm_every_layer': qk,
        'linear4bit_count': len(lin4) == rt.NL * e['linear4bit_per_layer'],
        'no_plain_linear_in_layers': not in_layers_plain,
        'nf4': qtypes == ['nf4'], 'compute_fp16': cdt == ['torch.float16'],
        'nonquantized_params_fp16': all(p.dtype == torch.float16 for p in m.parameters() if p.dtype != torch.uint8),
        'sdpa': getattr(c, '_attn_implementation', None) == 'sdpa',
        'single_device_no_offload': devs == ['cuda:0'],
        'frozen': (not m.training) and all(not p.requires_grad for p in m.parameters()),
    }
    rep = {'embed_dtype': str(rt.embed.weight.dtype), 'lm_head': type(rt.lm_head).__name__, 'lm_head_dtype': str(rt.lm_head.weight.dtype),
           'norm_dtype': str(rt.norm.weight.dtype), 'linear4bit': len(lin4), 'plain_linear': plain, 'quant_types': qtypes, 'compute_dtypes': cdt,
           'devices': devs, 'rope': rc, 'layer_api': rt.api, 'model_api': rt.mapi, 'hf_device_map': getattr(m, 'hf_device_map', None)}
    rt.facts['model_report'] = rep
    rt.gate('G0_MODEL_ABI', all(checks.values()), checks=checks, report=rep)
    if not all(checks.values()):
        stop('MODEL_ABI %s' % [k for k, v in checks.items() if not v])


def fp16_weights_gate(rt):
    """every non-quantized parameter (embedding, lm_head, norms) is FP16 and finite after the BF16 -> FP16 load; headroom reported"""
    worst, nonfinite, n = 0.0, [], 0
    for name, p in rt.model.named_parameters():
        if p.dtype == torch.uint8:
            continue
        n += 1
        if not bool(torch.isfinite(p).all()):
            nonfinite.append(name)
            continue
        worst = max(worst, float(p.detach().abs().amax().float()))
    ok = not nonfinite and n > 0
    rt.gate('G0_FP16_WEIGHTS', ok, tensors=n, nonfinite=nonfinite[:10], max_abs=worst, headroom=worst / FP16_MAX)
    if not ok:
        stop('FP16_WEIGHTS_NONFINITE %s' % nonfinite[:5])


def sdpa_probe(rt):
    """T4 (sm75) has no FlashAttention kernel; torch selects the memory-efficient or math SDPA backend. The probe runs FP16 SDPA on
    the GPU with the three mask forms the engine uses (None + is_causal, boolean bottom-right, single query) and compares each with an
    FP32 reference. The enabled backends are recorded; nothing is forced or swapped."""
    F = torch.nn.functional
    g = torch.Generator(device='cpu').manual_seed(914)
    rec, ok = {}, True
    for name, q, kv, causal in (('chunk0_is_causal', 8, 8, True), ('chunk_with_past_bool_mask', 8, 24, False), ('decode_q1', 1, 24, False)):
        Q = torch.randn((1, rt.QH, q, rt.HD), generator=g).to(rt.dev, torch.float16)
        K = torch.randn((1, rt.QH, kv, rt.HD), generator=g).to(rt.dev, torch.float16)
        V = torch.randn((1, rt.QH, kv, rt.HD), generator=g).to(rt.dev, torch.float16)
        mask = None if causal or q == 1 else causal_mask(kv - q, q, rt.dev)
        out = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask, is_causal=causal)
        ref = F.scaled_dot_product_attention(Q.float(), K.float(), V.float(), attn_mask=mask, is_causal=causal)
        c = tcmp(out.float(), ref)
        rec[name] = {'finite': bool(torch.isfinite(out).all()), 'rel_l2': c['rel_l2'], 'cos': c['cos']}
        ok = ok and rec[name]['finite'] and c['rel_l2'] <= 0.01
    try:
        rec['backends'] = {'flash': bool(torch.backends.cuda.flash_sdp_enabled()), 'mem_efficient': bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                           'math': bool(torch.backends.cuda.math_sdp_enabled())}
    except Exception as e:
        rec['backends'] = 'UNAVAILABLE %s' % type(e).__name__
    rt.gate('G0_SDPA_T4', ok, **rec)
    if not ok:
        stop('SDPA_T4')


class FP16Watch:
    """overflow / NaN / Inf guard for FP16 activations: the engine records max|h| after every decoder layer (one small reduction per
    layer, one host sync per chunk) and stops technically on any non-finite value. Headroom = max|h| / 65504 per layer."""

    def __init__(self, nl):
        self.pending = []
        self.layer_max = [0.0] * nl
        self.events = 0
        self.flushes = 0

    def observe(self, i, h):
        self.pending.append((i, h.detach().abs().amax()))

    def flush(self, where):
        if not self.pending:
            return
        idx = [i for i, _ in self.pending]
        vals = torch.stack([v.float() for _, v in self.pending]).cpu().tolist()
        self.pending = []
        self.flushes += 1
        for i, v in zip(idx, vals):
            if not math.isfinite(v):
                self.events += 1
                stop('FP16_NONFINITE layer %d at %s (activation overflow, NaN or Inf)' % (i, where))
            self.layer_max[i] = max(self.layer_max[i], v)

    def summary(self):
        m = max(self.layer_max) if self.layer_max else 0.0
        return {'max_abs': m, 'headroom': m / FP16_MAX, 'worst_layer': self.layer_max.index(m) if self.layer_max else None,
                'layer_max_abs': [round(x, 3) for x in self.layer_max], 'nonfinite_events': self.events, 'flushes': self.flushes,
                'warn': m / FP16_MAX > CFG['fp16']['headroom_warn']}


def stop_ids_of(tok):
    ids = [tok.convert_tokens_to_ids(t) for t in CFG['stop_tokens']]
    if any(i is None for i in ids):
        stop('STOP_TOKENS_MISSING')
    return sorted(set(int(i) for i in ids) | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))


# ----------------------------------------------------------------------------------------------- chat template ABI and design
BODY_MARK = 'ZQXAKB914BODYMARKZQX'


class TemplateABI:
    """Qwen3 chat template, non-thinking: <|im_start|>system..<|im_end|>\\n<|im_start|>user\\nMEMORY:\\n{bodies}QUESTION: {q}<|im_end|>
    \\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n. PREFIX = everything before the bodies (one PREFIX cartridge for all)."""

    def __init__(self, tok):
        self.tok = tok
        r1, r2 = self.render([BODY_MARK], 'Q1?'), self.render([BODY_MARK], 'A different question?')
        self.pre = r1[:r1.index(BODY_MARK)]
        if r2[:r2.index(BODY_MARK)] != self.pre:
            stop('TEMPLATE_PREFIX_DEPENDS_ON_QUESTION')

    def render(self, bodies, q):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def render_plain(self, content):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': content}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def suffix(self, q):
        r = self.render([BODY_MARK], q)
        return r[r.index(BODY_MARK) + len(BODY_MARK):]

    def boundary_ok(self, bodies, q):
        full = self.render(bodies, q)
        text_ok = full == self.pre + ''.join(bodies) + self.suffix(q)
        seg = enc(self.tok, self.pre) + [i for b in bodies for i in enc(self.tok, b)] + enc(self.tok, self.suffix(q))
        return text_ok and seg == enc(self.tok, full), len(seg)


ENTITY_WORDS = ['Kestrel', 'Orchid', 'Granite', 'Lantern', 'Meadow', 'Harbor', 'Juniper', 'Falcon', 'Willow', 'Copper', 'Saffron',
                'Thistle', 'Beacon', 'Marble', 'Cobalt', 'Heron', 'Prairie', 'Quartz', 'Sparrow', 'Tundra', 'Velvet', 'Walnut', 'Yarrow',
                'Zephyr', 'Aspen', 'Bramble', 'Cinder', 'Dahlia', 'Ember', 'Fennel', 'Glacier', 'Hazel', 'Iris', 'Jasper', 'Kelp', 'Lotus']
VAULT_WORDS = ['Atlas', 'Borealis', 'Cascade', 'Dune']
KEY_WORDS = ['amber', 'indigo', 'scarlet', 'olive']
SHAM_BASES = ['Garden note. The tulips need water.', 'Kitchen note. The kettle is slow.', 'Library note. Books go on the cart.',
              'Weather note. The afternoon looks cloudy.']
SHORT_WORDS = ['a', 'to', 'so', 'an', 'we', 'ok', 'up', 'it', 'sun', 'day', 'car', 'tea', 'pen', 'box', 'cup', 'map']
FILL_WORDS = ['apple', 'river', 'stone', 'cloud', 'green', 'table', 'paper', 'light', 'field', 'music', 'chair', 'bread', 'glass',
              'window', 'forest', 'garden', 'pencil', 'blanket', 'orange', 'bottle']
D5_TEXT = 'Menu note. Lunch today is lentil soup with fresh bread and pears.\n'
DESC = {'X': 'vault-to-key assignments', 'Y': 'key-to-dial-code table', 'D': 'cafeteria menu'}


def world_text(e1, e2, ca, cb):
    return 'Registry note. Locker %s holds code %s. Locker %s holds code %s.\n' % (e1, ca, e2, cb)


def q_locker(e):
    return 'Which code does locker %s hold? Reply with the four-digit code only.' % e


def _sham_join(base, words):
    return base + ((' Also: ' + ' '.join(words) + '.') if words else '') + '\n'


def sham_text(tok, target, k):
    """unrelated neutral note (no digits, no locker names) whose token length equals target; tokenizer-only length matching"""
    import itertools
    for j in range(len(SHAM_BASES)):
        base = SHAM_BASES[(k + j) % len(SHAM_BASES)]
        for m in range(0, 160):
            words = [FILL_WORDS[(k + i) % len(FILL_WORDS)] for i in range(m)]
            L = len(enc(tok, _sham_join(base, words)))
            if L == target:
                return _sham_join(base, words)
            if L > target:
                for r in range(1, min(3, m) + 1):
                    for combo in itertools.product(SHORT_WORDS, repeat=r):
                        t = _sham_join(base, words[:m - r] + list(combo))
                        if len(enc(tok, t)) == target:
                            return t
                break
    stop('SHAM_LENGTH target=%d' % target)


def make_design(tok, tmpl):
    """deterministic synthetic design; tokenizer is used ONLY for lengths and boundaries. public = what the read path may use;
    answers = evaluator only."""
    rng = random.Random(int(sha_s('AKBASCORE_TEST914_v1.0_design')[:16], 16))
    words = list(ENTITY_WORDS)
    rng.shuffle(words)
    codes, used = [], set()
    while len(codes) < 64:
        c = str(rng.randint(1000, 9999))
        if c not in used and len(set(c)) >= 3:
            used.add(c)
            codes.append(c)
    seg = {'PRE': tmpl.pre, 'D': D_TEXT, 'D5': D5_TEXT}
    pub = {'pairs': [], 'fixtures': [], 'smoke': [], 'segments': {}, 'suffixes': {}}
    ans = {'pairs': {}, 'fixtures': {}, 'smoke': {}}
    ci = 0
    for k in range(12):
        pid = ('C%d' % k) if k < 4 else ('H%d' % (k - 4))
        e1, e2 = words[2 * k], words[2 * k + 1]
        c1, c2 = codes[ci], codes[ci + 1]
        ci += 2
        seg[pid + '.XA'] = world_text(e1, e2, c1, c2)
        seg[pid + '.XB'] = world_text(e1, e2, c2, c1)
        pub['pairs'].append({'pid': pid, 'split': 'CAL' if k < 4 else 'HELD', 'e1': e1, 'e2': e2, 'q1': q_locker(e1), 'q2': q_locker(e2)})
        ans['pairs'][pid] = {'c1': c1, 'c2': c2}
    for p in pub['pairs']:
        seg[p['pid'] + '.S'] = sham_text(tok, len(enc(tok, seg[p['pid'] + '.XA'])), int(sha_s(p['pid'])[:4], 16))
    fw = words[24:32]
    fc = codes[ci:ci + 12]
    ci += 12
    seg['F1.X'] = world_text(fw[0], fw[1], fc[0], fc[1])
    seg['F2.X'] = 'Inventory ledger, full listing. ' + ' '.join('Locker %s holds code %s, checked twice by the night shift.' % (fw[i], fc[i])
                                                               for i in range(2, 8)) + '\n'
    seg['F3.X'] = world_text(fw[0], fw[2], fc[8], fc[9])
    pub['fixtures'] = [{'fid': 'F1', 'bodies': ['F1.X'], 'q': q_locker(fw[0]), 'child': False},
                       {'fid': 'F2', 'bodies': ['F2.X'], 'q': q_locker(fw[4]), 'child': False},
                       {'fid': 'F3', 'bodies': ['D', 'F3.X'], 'q': q_locker(fw[2]), 'child': True}]
    ans['fixtures'] = {'F1': fc[0], 'F2': fc[4], 'F3': fc[9]}
    letters = 'BCDFGHJKLMNPQRSTVWXZ'
    for i in range(4):
        v, kc, c = VAULT_WORDS[i], KEY_WORDS[i], codes[ci]
        ci += 1
        hs = set()
        while len(hs) < 3:
            hs.add(''.join(rng.choice(letters) for _ in range(3)))
        hs = sorted(hs)
        rng.shuffle(hs)
        role = {'X': hs[0], 'Y': hs[1], 'D': hs[2]}
        order = ['X', 'Y', 'D']
        rng.shuffle(order)
        sid = 'SM%d' % i
        seg[sid + '.X'] = 'Vault note. Vault %s is opened with the %s key.\n' % (v, kc)
        seg[sid + '.Y'] = 'Key note. The %s key matches dial code %s.\n' % (kc, c)
        q5 = 'Which dial code opens vault %s?' % v
        cat = ''.join('- %s: %s\n' % (role[r], DESC[r]) for r in order)
        sel = ('NOTES (metadata only, contents not shown):\n' + cat + 'TASK: To answer "%s", which notes must be loaded? Reply exactly as '
               'READ(<handle>,<handle>) listing only the needed handles.' % q5)
        pub['smoke'].append({'sid': sid, 'handles': {role[r]: (sid + '.' + r if r != 'D' else 'D5') for r in role}, 'catalog_order': [role[r] for r in order],
                             'selection_content': sel, 'q': q5 + ' Reply with the four-digit code only.'})
        ans['smoke'][sid] = {'code': c, 'needed': sorted([role['X'], role['Y']]), 'distractor': role['D']}
    pub['segments'] = {k: {'text': v, 'ids': enc(tok, v)} for k, v in seg.items()}
    qs = sorted({p['q1'] for p in pub['pairs']} | {p['q2'] for p in pub['pairs']} | {f['q'] for f in pub['fixtures']} | {s['q'] for s in pub['smoke']})
    pub['suffixes'] = {sha_s(q)[:16]: {'q': q, 'text': tmpl.suffix(q), 'ids': enc(tok, tmpl.suffix(q))} for q in qs}
    for s in pub['smoke']:
        r = tmpl.render_plain(s['selection_content'])
        s['selection_ids'] = enc(tok, r)
    return {'public': pub, 'answers': ans}


def suffix_key(q):
    return sha_s(q)[:16]


def build_plan(design, cuts):
    """the full readout plan (no expected answers): calibration over every candidate CUT, held-out at the selected CUT ('SEL')"""
    pub = design['public']
    plan, cases = [], []

    def add(rid, phase, arm, cut, mount=None, text=None, q=None):
        plan.append({'rid': rid, 'phase': phase, 'arm': arm, 'cut': cut, 'mount': mount, 'text': text, 'suffix': suffix_key(q)})
        return rid

    for p in [x for x in pub['pairs'] if x['split'] == 'CAL']:
        pid = p['pid']
        for c in cuts:
            r = {'REAL.A': add('CAL/%s/c%d/REAL.A' % (pid, c), 'CALIB', 'REAL', c, ['PRE', 'D', pid + '.XA'], None, p['q1']),
                 'REAL.B': add('CAL/%s/c%d/REAL.B' % (pid, c), 'CALIB', 'REAL', c, ['PRE', 'D', pid + '.XB'], None, p['q1']),
                 'SWAP.A': add('CAL/%s/c%d/SWAP.A' % (pid, c), 'CALIB', 'SWAP', c, ['PRE', 'D', pid + '.XB'], None, p['q2']),
                 'SWAP.B': add('CAL/%s/c%d/SWAP.B' % (pid, c), 'CALIB', 'SWAP', c, ['PRE', 'D', pid + '.XA'], None, p['q2']),
                 'SHAM': add('CAL/%s/c%d/SHAM' % (pid, c), 'CALIB', 'SHAM', c, ['PRE', 'D', pid + '.S'], None, p['q1'])}
            for d in 'AB':
                cases.append({'case': 'CAL/%s/c%d/%s' % (pid, c, d), 'split': 'CAL', 'pid': pid, 'dir': d, 'cut': c,
                              'rids': {'REAL': r['REAL.' + d], 'SWAP': r['SWAP.' + d], 'SHAM': r['SHAM']}})
        ta = add('CAL/%s/TEXT.A' % pid, 'CALIB_TEXT', 'TEXT', None, None, ['PRE', 'D', pid + '.XA'], p['q1'])
        tb = add('CAL/%s/TEXT.B' % pid, 'CALIB_TEXT', 'TEXT', None, None, ['PRE', 'D', pid + '.XB'], p['q1'])
        cases.append({'case': 'CAL/%s/TEXT/A' % pid, 'split': 'CAL_TEXT', 'pid': pid, 'dir': 'A', 'cut': None, 'rids': {'TEXT': ta}})
        cases.append({'case': 'CAL/%s/TEXT/B' % pid, 'split': 'CAL_TEXT', 'pid': pid, 'dir': 'B', 'cut': None, 'rids': {'TEXT': tb}})
    for p in [x for x in pub['pairs'] if x['split'] == 'HELD']:
        pid = p['pid']
        r = {'REAL.A': add('HELD/%s/REAL.A' % pid, 'HELD', 'REAL', 'SEL', ['PRE', 'D', pid + '.XA'], None, p['q1']),
             'REAL.B': add('HELD/%s/REAL.B' % pid, 'HELD', 'REAL', 'SEL', ['PRE', 'D', pid + '.XB'], None, p['q1']),
             'SWAP.A': add('HELD/%s/SWAP.A' % pid, 'HELD', 'SWAP', 'SEL', ['PRE', 'D', pid + '.XB'], None, p['q2']),
             'SWAP.B': add('HELD/%s/SWAP.B' % pid, 'HELD', 'SWAP', 'SEL', ['PRE', 'D', pid + '.XA'], None, p['q2']),
             'SHAM': add('HELD/%s/SHAM' % pid, 'HELD', 'SHAM', 'SEL', ['PRE', 'D', pid + '.S'], None, p['q1']),
             'EMPTY': add('HELD/%s/EMPTY' % pid, 'HELD', 'EMPTY', 'SEL', ['PRE', 'D'], None, p['q1']),
             'LABEL.A': add('HELD/%s/LABEL.A' % pid, 'HELD', 'LABEL_ONLY', 'SEL', ['PRE', 'D', pid + '.XA.L'], None, p['q1']),
             'LABEL.B': add('HELD/%s/LABEL.B' % pid, 'HELD', 'LABEL_ONLY', 'SEL', ['PRE', 'D', pid + '.XB.L'], None, p['q1']),
             'TEXT.A': add('HELD/%s/TEXT.A' % pid, 'HELD', 'TEXT', None, None, ['PRE', 'D', pid + '.XA'], p['q1']),
             'TEXT.B': add('HELD/%s/TEXT.B' % pid, 'HELD', 'TEXT', None, None, ['PRE', 'D', pid + '.XB'], p['q1'])}
        for d in 'AB':
            cases.append({'case': 'HELD/%s/%s' % (pid, d), 'split': 'HELD', 'pid': pid, 'dir': d, 'cut': 'SEL',
                          'rids': {'REAL': r['REAL.' + d], 'SWAP': r['SWAP.' + d], 'SHAM': r['SHAM'], 'EMPTY': r['EMPTY'],
                                   'LABEL_ONLY': r['LABEL.' + d], 'TEXT': r['TEXT.' + d]}})
    return plan, cases


def expected_code(design, case, arm):
    """evaluator only: expected code of one arm of one directed case (opposite worlds: XA e1->c1,e2->c2; XB e1->c2,e2->c1)"""
    a = design['answers']['pairs'][case['pid']]
    if arm == 'SWAP':
        return a['c1'] if case['dir'] == 'A' else a['c2']           # XB.e2 = c1 (dir A); XA.e2 = c2 (dir B)
    return a['c1'] if case['dir'] == 'A' else a['c2']               # REAL/SHAM/EMPTY/TEXT/LABEL_ONLY ask e1 of world dir


# ===================================================================================================== physical engine (explicit split engine)
class SplitKV:
    """minimal KV store speaking the HF Cache.update protocol that Qwen3Attention uses (torch.cat growth on dim -2, i.e. the same
    bytes as transformers' DynamicLayer). Nothing else of the HF cache API is needed because the engine builds the mask and the
    RoPE tables itself. Layers fill independently, which lets the upper layers be rebuilt from H_CUT."""
    is_compileable = False

    def __init__(self, nl):
        self.k = [None] * nl
        self.v = [None] * nl

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        i = int(layer_idx)
        if self.k[i] is None:
            self.k[i], self.v[i] = key_states, value_states
        else:
            self.k[i] = torch.cat([self.k[i], key_states], dim=-2)
            self.v[i] = torch.cat([self.v[i], value_states], dim=-2)
        return self.k[i], self.v[i]

    def get_seq_length(self, layer_idx=0):
        return 0 if self.k[layer_idx] is None else int(self.k[layer_idx].shape[-2])


class Memory:
    def __init__(self, rt):
        self.cache = SplitKV(rt.NL)
        self.length = 0
        self.chain = []              # file SHA-256 of every mounted cartridge, in order (a CHILD's parent list must equal it)
        self.segments = []           # rope ledger: cid, kind, source/target positions, rephased

    def check(self, rt):
        ls = [self.cache.get_seq_length(i) for i in range(rt.NL)]
        if any(x != self.length for x in ls):
            stop('MEMORY_LAYER_LENGTHS %s != %d' % (sorted(set(ls)), self.length))


def cache_pairs(c):
    """(K, V) per layer for SplitKV and the HF cache layouts (5.x layers / 4.x key_cache / legacy tuples); adapted from 709 pairs"""
    if isinstance(c, SplitKV):
        return list(zip(c.k, c.v))
    if hasattr(c, 'layers'):
        return [(l.keys, l.values) for l in c.layers]
    if hasattr(c, 'key_cache'):
        return list(zip(c.key_cache, c.value_cache))
    if isinstance(c, (tuple, list)):
        return [(x[0], x[1]) for x in c]
    stop('UNKNOWN_CACHE_%s' % type(c).__name__)


def seg_chunks(m, chunk=None):
    chunk = chunk or CFG['chunk']
    return [(st, min(chunk, m - st)) for st in range(0, m, chunk)]


def causal_mask(past, q, dev):
    """the mask transformers builds for SDPA without padding: None when the causal skip applies (q == 1 or an empty cache), otherwise
    a bottom-right aligned boolean mask [1,1,q,past+q], True = attend (torch SDPA is_causal is top-left aligned: never used with past)"""
    if q == 1 or past == 0:
        return None
    qi = torch.arange(q, device=dev).view(q, 1) + past
    ki = torch.arange(past + q, device=dev).view(1, past + q)
    return (ki <= qi).view(1, 1, q, past + q)


def run_layers(rt, h, lo, hi, cache, pos, mask, pe, capture=None, cap=None):
    """call the model's own decoder layers lo..hi-1 explicitly (no hook, no method swap)"""
    api = rt.api
    for i in range(lo, hi):
        kw = {'attention_mask': mask, api['cache_kw']: cache, 'position_embeddings': pe}
        if api['position_ids']:
            kw['position_ids'] = pos.view(1, -1)
        if api['use_cache']:
            kw['use_cache'] = True
        if api['cache_position']:
            kw['cache_position'] = pos
        out = rt.layers[i](h, **kw)
        h = out[0] if isinstance(out, (tuple, list)) else out
        if rt.fp16 is not None:
            rt.fp16.observe(i, h)
        if capture is not None and i in capture:
            cap.setdefault(i, []).append(h)
    return h


def final_logits(rt, h):
    """as Qwen3ForCausalLM: final norm over the chunk, then lm_head on the last row only (logits_to_keep=1); FP16 overflow -> stop"""
    lg = rt.lm_head(rt.norm(h)[:, -1:, :]).float()[0, -1]
    if not bool(torch.isfinite(lg).all()):
        stop('FP16_NONFINITE logits')
    return lg


def ingest(rt, mem, ids, capture=None, want_logits=False):
    """native explicit forward of ONE segment of token ids on top of mem (positions mem.length ..), chunked from the segment start"""
    cap, logits = {}, None
    n = len(ids)
    for st, q in seg_chunks(n):
        rt.guard.vram(mem.length + q)
        rt.guard.check_time('ingest')
        past = mem.length
        h = rt.embed(torch.tensor([ids[st:st + q]], dtype=torch.long, device=rt.dev))
        pos = torch.arange(past, past + q, device=rt.dev)
        pe = rt.rot(h, pos.view(1, -1))
        h = run_layers(rt, h, 0, rt.NL, mem.cache, pos, causal_mask(past, q, rt.dev), pe, capture, cap)
        if rt.fp16 is not None:
            rt.fp16.flush('ingest')
        mem.length += q
        if want_logits and st + q == n:
            logits = final_logits(rt, h)
    mem.check(rt)
    return cap, logits


# ----------------------------------------------------------------------------------------------- RoPE rephase (FP32, model's own cos/sin)
_REPHASED = {}


class RowsK:
    """post-RoPE key rows with the absolute positions they currently encode (phase). Disk rows enter only via from_disk(); a tensor
    that came out of rephase() can never be wrapped again as a disk row (double-rephase sentinel)."""
    __slots__ = ('t', 'pos0')

    def __init__(self, t, pos0):
        self.t, self.pos0 = t, int(pos0)

    @classmethod
    def from_disk(cls, t, pos0):
        r = _REPHASED.get(id(t))
        if r is not None and r() is t:
            stop('DOUBLE_REPHASE_SENTINEL')
        return cls(t, pos0)


def rotate_half(x):
    a = x[..., : x.shape[-1] // 2]
    b = x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)


def rope_cos_sin(rt, pos):
    z = torch.zeros((1, int(pos.numel()), rt.HD), dtype=torch.float32, device=rt.dev)
    co, si = rt.rot(z, pos.view(1, -1))
    if co.dtype != torch.float32 or list(co.shape)[-1] != rt.HD:
        stop('ROPE_TABLE %s %s' % (co.dtype, list(co.shape)))
    return co.view(1, 1, -1, rt.HD), si.view(1, 1, -1, rt.HD)


def same_device(t, dev):
    """device equality with 'cuda' == 'cuda:0' (torch reports the index on tensors, a bare torch.device('cuda') has none)"""
    a, b = str(t.device), str(dev)
    return (a + ':0' if a == 'cuda' else a) == (b + ':0' if b == 'cuda' else b)


def rephase(rt, rows, dst0):
    """K(dst) = R(dst) R(src)^-1 K(src) in FP32 with the model's own rotary tables, stored back as FP16; V never changes; same
    position = bitwise no-op; a non-finite FP16 result is a technical stop.
    DEVICE CONTRACT: rows.t must be on rt.dev (callers move disk rows with .to(rt.dev) first, as append_physical and g2_rope_abi do);
    the RoPE tables are built on rt.dev; the result stays on rt.dev. A violation is a TechnicalStop, never a silent copy."""
    if not same_device(rows.t, rt.dev):          # device contract: K rows must already live on the engine device (rt.dev)
        stop('REPHASE_DEVICE_CONTRACT rows on %s, engine on %s' % (rows.t.device, rt.dev))
    m = int(rows.t.shape[-2])
    if rows.pos0 == int(dst0):
        return RowsK(rows.t, dst0)
    src = torch.arange(rows.pos0, rows.pos0 + m, device=rt.dev)
    dst = torch.arange(int(dst0), int(dst0) + m, device=rt.dev)
    cs, ss = rope_cos_sin(rt, src)
    cd, sd = rope_cos_sin(rt, dst)
    x = rows.t.float()
    x = x * cs - rotate_half(x) * ss
    y = (x * cd + rotate_half(x) * sd).to(act_dtype())
    if not bool(torch.isfinite(y).all()):
        stop('FP16_NONFINITE rephase')
    _REPHASED[id(y)] = weakref.ref(y, lambda r, k=id(y): _REPHASED.pop(k, None))
    return RowsK(y, dst0)


# ----------------------------------------------------------------------------------------------- seals
def kv_digest(t, block=1 << 20):
    h = hashlib.sha256()
    v = t.detach().contiguous().view(torch.uint8).reshape(-1)
    for st in range(0, int(v.numel()), block):
        h.update(v[st:st + block].cpu().numpy().tobytes())
    return h.hexdigest()


def memory_seal(rt, mem, rows=None):
    out = []
    for i in range(rt.NL):
        k, v = mem.cache.k[i], mem.cache.v[i]
        if rows is not None:
            k, v = k[:, :, :rows, :], v[:, :, :rows, :]
        out.append([kv_digest(k), kv_digest(v)])
    return jsha(out)


def base_meta(rt, cid, kind, cut, n, p, body, pos0, parent, label=None, role=None):
    m = {'abi': rt.abi['abi'], 'schema': SCHEMA, 'cid': cid, 'kind': kind, 'model_id': rt.abi['model_id'], 'revision': rt.abi['revision'],
         'config_sha256': rt.abi['config_sha256'], 'tokenizer_sha256': rt.abi['tokenizer_sha256'], 'quant': rt.abi['quant'], 'cut': int(cut),
         'H': rt.H, 'NL': rt.NL, 'KVH': rt.KVH, 'HD': rt.HD, 'n': int(n), 'p': int(p), 'body_tokens': int(body), 'pos0': int(pos0), 'parent': parent}
    if label:
        m['label'] = label
    if role:
        m['role'] = role
    return m


def cid_of(key, cut):
    return '%s.c%d' % (key, cut)


# ----------------------------------------------------------------------------------------------- forge / mount / readout
def forge_prefix(rt, ids, cuts):
    mem = Memory(rt)
    cap, _ = ingest(rt, mem, ids, set(cuts))
    out = {}
    for c in cuts:
        T = {'h': torch.cat(cap[c], dim=1).cpu()}
        for i in range(c + 1):
            T['k%d' % i], T['v%d' % i] = mem.cache.k[i].cpu(), mem.cache.v[i].cpu()
        out[c] = rt.store.write(cid_of('PRE', c), base_meta(rt, cid_of('PRE', c), 'PREFIX', c, mem.length, 0, mem.length, 0, None, role='PREFIX'), T)
    ResourceGuard.forges += 1
    del mem
    rt.release()
    return out


def forge_independent(rt, key, body_ids, cuts, role):
    """one native forward of PREFIX + body captures H after every candidate CUT layer and K/V of layers 0..max(CUT); one file per CUT"""
    rt.guard.check_time('forge')
    mem = Memory(rt)
    cs = set(cuts)
    cap1, _ = ingest(rt, mem, rt.prefix_ids, cs)
    cap2, _ = ingest(rt, mem, list(body_ids), cs)
    n, p = mem.length, len(rt.prefix_ids)
    out = {}
    for c in cuts:
        T = {'h': torch.cat(cap1[c] + cap2[c], dim=1).cpu()}
        for i in range(c + 1):
            T['k%d' % i], T['v%d' % i] = mem.cache.k[i].cpu(), mem.cache.v[i].cpu()
        cid = cid_of(key, c)
        out[c] = rt.store.write(cid, base_meta(rt, cid, 'INDEPENDENT', c, n, p, n - p, 0, None, role=role), T)
    ResourceGuard.forges += 1
    del mem
    rt.release()
    return out


def forge_conditioned(rt, parent_cids, key, body_ids, cut, role):
    """CHILD: only the new tokens go through the model, on a fresh mount of the sealed parent files, at their real positions;
    p=0, n=new tokens, pos0=real start, parent=ordered file SHA-256 list; the parent rows are sealed before and after"""
    rt.guard.check_time('forge_child')
    mem = mount_sealed(rt, parent_cids, cut)
    oldn = mem.length
    s0 = memory_seal(rt, mem, oldn)
    cap, _ = ingest(rt, mem, list(body_ids), {cut})
    if rt.facts.get('_mutate_parent_rows'):                     # self-test mutation hook point (never set in a real run)
        mem.cache.k[0] = mem.cache.k[0].clone()
        mem.cache.k[0][:, :, 0, 0] = mem.cache.k[0][:, :, 0, 0] + 1.0
    if memory_seal(rt, mem, oldn) != s0:
        stop('PARENT_ROWS_CHANGED %s' % key)
    T = {'h': torch.cat(cap[cut], dim=1).cpu()}
    for i in range(cut + 1):
        T['k%d' % i] = mem.cache.k[i][:, :, oldn:, :].cpu()
        T['v%d' % i] = mem.cache.v[i][:, :, oldn:, :].cpu()
    n = mem.length - oldn
    cid = cid_of(key, cut)
    e = rt.store.write(cid, base_meta(rt, cid, 'CHILD', cut, n, 0, n, oldn, list(mem.chain), role=role), T)
    ResourceGuard.forges += 1
    del mem
    rt.release()
    return e, s0


def append_physical(rt, mem, cid, cut):
    """READ PATH. Append one verified cartridge to a memory: lower layers 0..CUT = stored K/V rows (keys rephased from their recorded
    source positions to the target positions, values unchanged), upper layers CUT+1..NL-1 recomputed by the model's own layers from the
    stored H_CUT rows, chunked exactly as at forge time. PREFIX only first; CHILD only on its exact parent chain at its own pos0."""
    meta, T = rt.store.load_verified(cid)
    e = rt.store.index[cid]
    kind = meta['kind']
    if meta['cut'] != cut:
        stop('MOUNT_CUT_MISMATCH %s' % cid)
    if (mem.length == 0) != (kind == 'PREFIX'):
        stop('MOUNT_PREFIX_ORDER %s' % cid)
    if kind == 'PREFIX':
        r0, m, src0 = 0, meta['n'], 0
    elif kind == 'INDEPENDENT':
        r0, m, src0 = meta['p'], meta['n'] - meta['p'], meta['pos0'] + meta['p']
    else:
        if meta['pos0'] != mem.length:
            stop('CHILD_POS0_MISMATCH %s pos0=%d mount=%d' % (cid, meta['pos0'], mem.length))
        if meta['parent'] != mem.chain:
            stop('PARENT_CHAIN_MISMATCH %s' % cid)
        r0, m, src0 = 0, meta['n'], meta['pos0']
    dst0 = mem.length
    rt.guard.vram(dst0 + m)
    for i in range(cut + 1):
        k = T['k%d' % i][:, :, r0:r0 + m, :].to(rt.dev)
        v = T['v%d' % i][:, :, r0:r0 + m, :].to(rt.dev)
        mem.cache.update(rephase(rt, RowsK.from_disk(k, src0), dst0).t, v, i)
    h = T['h'][:, r0:r0 + m, :].to(rt.dev)
    for st, q in seg_chunks(m):
        past = dst0 + st
        pos = torch.arange(past, past + q, device=rt.dev)
        hc = h[:, st:st + q, :]
        run_layers(rt, hc, cut + 1, rt.NL, mem.cache, pos, causal_mask(past, q, rt.dev), rt.rot(hc, pos.view(1, -1)))
        if rt.fp16 is not None:
            rt.fp16.flush('mount')
    mem.length += m
    mem.chain.append(e['sha256'])
    mem.segments.append({'cid': cid, 'kind': kind, 'source': [src0, src0 + m - 1], 'target': [dst0, dst0 + m - 1], 'rephased': src0 != dst0})
    mem.check(rt)
    return mem


def initialize_physical(rt, prefix_cid, cut):
    """READ PATH. A fresh 40-layer memory from the sealed PREFIX cartridge only"""
    return append_physical(rt, Memory(rt), prefix_cid, cut)


def mount_sealed(rt, cids, cut):
    """READ PATH. Rebuild a full memory ONLY from verified files: initialize from the PREFIX cartridge, then append each cartridge"""
    mem = initialize_physical(rt, cids[0], cut)
    for cid in cids[1:]:
        append_physical(rt, mem, cid, cut)
    return mem


def logits_summary(lg, k=None):
    k = k or CFG['topk']
    vals, idx = torch.topk(lg.float(), k)
    vals = [float(x) for x in vals.tolist()]
    return {'top_ids': [int(x) for x in idx.tolist()], 'top_vals': vals, 'margin': vals[0] - vals[1], 'nan': int(torch.isnan(lg).sum().item())}


def greedy_answer(rt, mem, suffix_ids, phase):
    """READ PATH: greedy decoding; first step logits are those of the suffix (question + assistant header) on top of the memory"""
    rt.guard.count_decode(phase)
    _, logits = ingest(rt, mem, list(suffix_ids), None, want_logits=True)
    first = logits
    gen = []
    for step in range(CFG['max_new']):
        nxt = int(torch.argmax(logits).item())
        if nxt in rt.stop_ids:
            break
        gen.append(nxt)
        if step == CFG['max_new'] - 1:
            break
        _, logits = ingest(rt, mem, [nxt], None, want_logits=True)
    return gen, first


def readout(rt, spec):
    """READ PATH (no expected answer exists here): a fresh memory from sealed files (or the labelled native TEXT reference), the
    question suffix, greedy decoding, the mount seal and the rope ledger. spec keys are fixed (rid, phase, arm, cut, mount, text, suffix)."""
    if set(spec) != {'rid', 'phase', 'arm', 'cut', 'mount', 'text', 'suffix'}:
        stop('READOUT_SPEC_KEYS %s' % sorted(spec))
    rt.guard.check_time('readout')
    t_ = time.perf_counter()
    seg = rt.design_public['segments']
    if spec['mount'] is not None:
        mem = mount_sealed(rt, [cid_of(k, spec['cut']) for k in spec['mount']], spec['cut'])
    else:
        mem = Memory(rt)
        for k in spec['text']:
            ingest(rt, mem, seg[k]['ids'])
    mt = mem.length
    seal = memory_seal(rt, mem)
    sids = rt.design_public['suffixes'][spec['suffix']]['ids']
    gen, first = greedy_answer(rt, mem, sids, spec['phase'])
    rec = {'rid': spec['rid'], 'phase': spec['phase'], 'arm': spec['arm'], 'cut': spec['cut'], 'mount': spec['mount'], 'text': spec['text'],
           'suffix': spec['suffix'], 'suffix_ids_sha256': ids_sha(sids), 'mount_tokens': mt, 'mount_seal_sha256': seal,
           'rope': mem.segments, 'chain': mem.chain, 'gen_ids': gen, 'gen_ids_sha256': ids_sha(gen),
           'decoded': rt.tok.decode(gen, skip_special_tokens=True), 'first_logits': logits_summary(first), 'seconds': round(time.perf_counter() - t_, 3)}
    del mem, first
    rt.release()
    rec['event_seq'] = rt.ledger.emit('READOUT', rid=rec['rid'], arm=rec['arm'], cut=rec['cut'], gen_ids=gen, gen_ids_sha256=rec['gen_ids_sha256'],
                                      mount_seal_sha256=seal, suffix_ids_sha256=rec['suffix_ids_sha256'], decoded_sha256=sha_s(rec['decoded']))
    rt.log('READ %-28s %-10s mount=%-4d -> %r' % (rec['rid'], rec['arm'], mt, rec['decoded'][:60]))
    return rec


# ----------------------------------------------------------------------------------------------- official HF path (reference A)
def hf_ingest(rt, cache, past, ids, want_logits=True):
    """the model's own forward (transformers mask + DynamicCache), chunked exactly like the engine"""
    logits = None
    for st, q in seg_chunks(len(ids)):
        rt.guard.vram(past + q)
        pos = torch.arange(past, past + q, device=rt.dev)
        kw = {'input_ids': torch.tensor([ids[st:st + q]], dtype=torch.long, device=rt.dev),
              'attention_mask': torch.ones((1, past + q), dtype=torch.long, device=rt.dev), 'position_ids': pos.view(1, -1),
              'use_cache': True, rt.mapi['cache_kw']: cache}
        if rt.mapi['cache_position']:
            kw['cache_position'] = pos
        if rt.mapi['logits_to_keep']:
            kw['logits_to_keep'] = 1
        out = rt.model(**kw)
        c2 = getattr(out, 'cache', None)
        cache = c2 if c2 is not None else getattr(out, 'past_key_values', None)
        past += q
        if want_logits and st + q == len(ids):
            logits = out.logits[0, -1].float()
        del out
    return cache, past, logits


def hf_greedy(rt, cache, past, logits, phase):
    rt.guard.count_decode(phase)
    gen = []
    for step in range(CFG['max_new']):
        nxt = int(torch.argmax(logits).item())
        if nxt in rt.stop_ids:
            break
        gen.append(nxt)
        if step == CFG['max_new'] - 1:
            break
        cache, past, logits = hf_ingest(rt, cache, past, [nxt])
    return gen


def tcmp(a, b):
    a, b = a.detach(), b.detach()
    if list(a.shape) != list(b.shape):
        return {'shape_equal': False, 'bitwise': False, 'cos': -1.0, 'rel_l2': None, 'max_abs': None, 'nan': None}
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    d = (x - y).abs()
    ny = float(y.norm())
    return {'shape_equal': True, 'bitwise': bool(torch.equal(a, b)), 'cos': float((x * y).sum() / (x.norm() * y.norm() + 1e-300)),
            'rel_l2': float((x - y).norm() / (ny + 1e-300)), 'max_abs': float(d.max()) if d.numel() else 0.0,
            'nan': int(torch.isnan(x).sum().item() + torch.isnan(y).sum().item())}


def within_tol(r):
    t = CFG['tol']
    return bool(r['shape_equal'] and r['nan'] == 0 and (r['bitwise'] or (r['rel_l2'] <= t['rel_l2_max'] and r['cos'] >= t['cos_min'])))


def logits_cmp(a, b):
    r = tcmp(a, b)
    sa, sb = logits_summary(a), logits_summary(b)
    r.update(top1_equal=sa['top_ids'][0] == sb['top_ids'][0], topk_overlap=len(set(sa['top_ids']) & set(sb['top_ids'])),
             margin_a=sa['margin'], margin_b=sb['margin'])
    return r


def kv_cmp(pairs_a, pairs_b, rows):
    """per layer K and V comparison over the first `rows` rows; summary = worst layer"""
    per = []
    if len(pairs_a) != len(pairs_b):
        return {'layers': 0, 'within_tol': False, 'bitwise': False, 'worst': None, 'min_cos': None, 'max_rel_l2': None}
    for i, ((ka, va), (kb, vb)) in enumerate(zip(pairs_a, pairs_b, strict=True)):
        rk = tcmp(ka[:, :, :rows, :], kb[:, :, :rows, :])
        rv = tcmp(va[:, :, :rows, :], vb[:, :, :rows, :])
        per.append({'layer': i, 'k': rk, 'v': rv})
    ok = len(pairs_a) == len(pairs_b) == len(per) and all(within_tol(p['k']) and within_tol(p['v']) for p in per)
    bit = ok and all(p['k']['bitwise'] and p['v']['bitwise'] for p in per)
    worst = min(per, key=lambda p: min(p['k']['cos'], p['v']['cos'])) if per else None
    return {'layers': len(per), 'within_tol': ok, 'bitwise': bit, 'worst': worst,
            'min_cos': min(min(p['k']['cos'], p['v']['cos']) for p in per) if per else None,
            'max_rel_l2': max(max(p['k']['rel_l2'] or 0, p['v']['rel_l2'] or 0) for p in per) if per else None}


# ----------------------------------------------------------------------------------------------- hooks, integrity, sentinel (from 898/709)
def hook_inventory(model):
    mm = getattr(getattr(getattr(torch, 'nn', None), 'modules', None), 'module', None)
    glob = {n: len(getattr(mm, n, None) or {}) for n in ('_global_forward_hooks', '_global_forward_pre_hooks', '_global_backward_hooks',
                                                         '_global_backward_pre_hooks', '_global_forward_hooks_always_called')}
    mods = {'_forward_hooks': 0, '_forward_pre_hooks': 0, '_backward_hooks': 0, '_backward_pre_hooks': 0}
    where, inst, hf = [], [], 0
    for name, m in model.named_modules():
        for a in mods:
            d = getattr(m, a, None)
            if d:
                mods[a] += len(d)
                where.append([name, a, len(d)])
        if 'forward' in getattr(m, '__dict__', {}):
            inst.append(name)                                       # 914 never swaps methods: any instance forward is a failure
        if hasattr(m, '_hf_hook'):
            hf += 1
    tens = 0
    for p in model.parameters():
        for a in ('_backward_hooks', '_post_accumulate_grad_hooks'):
            d = getattr(p, a, None)
            if d:
                tens += len(d)
    total = sum(glob.values()) + sum(mods.values()) + tens
    return {'torch_hooks_total': total, 'global': glob, 'module': mods, 'tensor': tens, 'where': where[:20], 'instance_forward': inst[:20],
            'accelerate_hf_hook_modules': hf, 'output_capturing_hooks_installed': bool(getattr(model, '_output_capturing_hooks_installed', False))}


def hooks_clean(inv):
    return (inv['torch_hooks_total'] == 0 and inv['accelerate_hf_hook_modules'] == 0 and not inv['instance_forward']
            and not inv['output_capturing_hooks_installed'])


def _stream(h, t, block=64 << 20):
    v = t.detach().contiguous().reshape(-1).view(torch.uint8)
    for st in range(0, int(v.numel()), block):
        h.update(v[st:st + block].cpu().numpy().tobytes())


def _qs_items(qs, pre='qs'):
    if qs is None or getattr(qs, 'absmax', None) is None:
        stop('NF4_QUANT_STATE_MISSING ' + pre)
    items = [(pre + '.' + a, getattr(qs, a, None)) for a in ('absmax', 'code', 'offset', 'blocksize', 'quant_type', 'dtype', 'shape', 'nested')]
    if getattr(qs, 'state2', None) is not None:
        items += _qs_items(qs.state2, pre + '.state2')
    return items


def integrity_digest(model):
    h = hashlib.sha256()
    t_ = time.perf_counter()
    nq = 0
    for name, p in model.named_parameters():
        h.update(('P|%s|%s|%s;' % (name, p.dtype, tuple(p.shape))).encode())
        _stream(h, p.data)
    for name, m in model.named_modules():
        qs = getattr(getattr(m, 'weight', None), 'quant_state', None)
        if qs is not None:
            nq += 1
            for k, v in _qs_items(qs, 'Q|' + name):
                if hasattr(v, 'dtype') and hasattr(v, 'shape') and hasattr(v, 'view'):
                    h.update(('%s|T|%s|%s;' % (k, v.dtype, tuple(v.shape))).encode())
                    _stream(h, v)
                else:
                    h.update(('%s|V|%r;' % (k, v)).encode())
    for name, b in model.named_buffers():
        h.update(('B|%s|%s|%s;' % (name, b.dtype, tuple(b.shape))).encode())
        _stream(h, b)
    return {'sha256': h.hexdigest(), 'nf4_quant_states': nq, 'seconds': round(time.perf_counter() - t_, 1)}


def weight_sentinel(rt):
    h = hashlib.sha256()
    idx = sorted({0, rt.NL // 4, rt.NL // 2, 3 * rt.NL // 4, rt.NL - 1})
    ws = [rt.layers[i].self_attn.o_proj.weight for i in idx] + [rt.norm.weight, rt.lm_head.weight]
    for w in ws:
        a = w.detach().contiguous().reshape(-1).view(torch.uint8)
        n = int(a.numel())
        for j in range(16):
            o = j * max(n - 256, 0) // 15
            h.update(a[o:o + 256].cpu().numpy().tobytes())
    return {'sha256': h.hexdigest(), 'layers': idx}


# ===================================================================================================== offline evaluator (observation)
CODE_RE = re.compile(r'(?<!\d)\d{4}(?!\d)')
SELECT_RE = re.compile(r'^\s*READ\(([^()]*)\)\s*\.?\s*$')


def score_answer(text, code):
    """one rule for every arm (907A P1 lesson): the set of standalone 4-digit numbers must be exactly {code}"""
    return set(CODE_RE.findall(text or '')) == {str(code)}


def parse_selection(text, known):
    m = SELECT_RE.match(text or '')
    if not m:
        return 'FORMAT_FAIL', [], 'NOT_READ_FORMAT'
    hs = [h.strip() for h in m.group(1).split(',') if h.strip()]
    if not hs:
        return 'FORMAT_FAIL', [], 'EMPTY'
    if len(set(hs)) != len(hs):
        return 'FORMAT_FAIL', hs, 'DUPLICATE_HANDLE'
    if any(h not in known for h in hs):
        return 'FORMAT_FAIL', hs, 'UNKNOWN_HANDLE'
    return 'OK', hs, None


def evaluate_calibration(design, cases, recs, cuts):
    by = {r['rid']: r for r in recs}
    per = {str(c): {'REAL': 0, 'SWAP': 0, 'SHAM': 0, 'n': 0} for c in cuts}
    text, ntext = 0, 0
    for cs in cases:
        if cs['split'] == 'CAL':
            d = per[str(cs['cut'])]
            d['n'] += 1
            for arm in ('REAL', 'SWAP', 'SHAM'):
                d[arm] += int(score_answer(by[cs['rids'][arm]]['decoded'], expected_code(design, cs, arm)))
        elif cs['split'] == 'CAL_TEXT':
            ntext += 1
            text += int(score_answer(by[cs['rids']['TEXT']]['decoded'], expected_code(design, cs, 'TEXT')))
    return {'per_cut': per, 'TEXT': text, 'TEXT_n': ntext}


def select_cut(cal, tech, cuts):
    """the fixed rule (sealed in the manifest): technical gate -> REAL -> SWAP -> CUT3 on ties -> lowest bytes per token"""
    per = cal['per_cut']
    elig = [c for c in cuts if tech.get(str(c)) is True]
    if not elig:
        return None, {'reason': 'NO_TECHNICALLY_VALID_CUT'}
    br = max(per[str(c)]['REAL'] for c in elig)
    t1 = [c for c in elig if per[str(c)]['REAL'] == br]
    bs = max(per[str(c)]['SWAP'] for c in t1)
    t2 = [c for c in t1 if per[str(c)]['SWAP'] == bs]
    sel = 3 if 3 in t2 else min(t2, key=lambda c: (CUT_BYTES_PER_TOKEN[c], c))
    return sel, {'eligible': elig, 'best_real': br, 'ties_after_real': t1, 'best_swap': bs, 'ties_after_swap': t2, 'selected': sel,
                 'bytes_per_token': CUT_BYTES_PER_TOKEN[sel]}


def evaluate_heldout(design, cases, recs):
    by = {r['rid']: r for r in recs}
    th = CFG['thresholds']
    cnt = {a: 0 for a in ('REAL', 'SWAP', 'SHAM', 'EMPTY', 'TEXT')}
    real_ok, lab, n = {}, [], 0
    for cs in cases:
        if cs['split'] != 'HELD':
            continue
        n += 1
        for arm in cnt:
            ok = score_answer(by[cs['rids'][arm]]['decoded'], expected_code(design, cs, arm))
            cnt[arm] += int(ok)
            if arm == 'REAL':
                real_ok.setdefault(cs['pid'], {})[cs['dir']] = ok
        a, b = by[cs['rids']['LABEL_ONLY']], by[cs['rids']['REAL']]
        lab.append({'case': cs['case'], 'gen_identical': a['gen_ids'] == b['gen_ids'], 'mount_seal_identical': a['mount_seal_sha256'] == b['mount_seal_sha256'],
                    'chain_differs': a['chain'] != b['chain']})
    paired = sum(1 for v in real_ok.values() if v.get('A') and v.get('B'))
    label_identical = bool(lab) and all(x['gen_identical'] and x['mount_seal_identical'] and x['chain_differs'] for x in lab)
    flags = {'TEXT': cnt['TEXT'] >= th['TEXT_min'], 'REAL': cnt['REAL'] >= th['REAL_min'], 'PAIRED': paired >= th['PAIRED_min'],
             'SWAP': cnt['SWAP'] >= th['SWAP_min'], 'SHAM': cnt['SHAM'] <= th['SHAM_max'], 'EMPTY': cnt['EMPTY'] <= th['EMPTY_max'],
             'LABEL_ONLY': label_identical}
    return {'n_directed': n, 'counts': cnt, 'paired_both_correct': paired, 'n_pairs': len(real_ok), 'label_only': lab,
            'label_only_identical': label_identical, 'flags': flags, 'thresholds': th}


def evaluate_smoke(design, recs):
    out, labels = [], []
    for s in design['public']['smoke']:
        a = design['answers']['smoke'][s['sid']]
        r = next((x for x in recs if x['sid'] == s['sid']), None)
        if r is None:
            out.append({'sid': s['sid'], 'label': 'NOT_RUN'})
            labels.append('NOT_RUN')
            continue
        st, hs, why = parse_selection(r['selection_decoded'], list(s['handles']))
        if st != 'OK':
            lab = 'FORMAT_FAIL'
        elif sorted(hs) == a['needed']:
            lab = 'CASE_PASS' if score_answer(r.get('answer_decoded'), a['code']) else 'CASE_ANSWER_FAIL'
        elif set(a['needed']) <= set(hs) and a['distractor'] in hs:
            lab = 'UNIDENTIFIABLE'
        else:
            lab = 'SELECT_MISSING'
        out.append({'sid': s['sid'], 'selection': hs, 'parse': st, 'why': why, 'label': lab})
        labels.append(lab)
    sm = CFG['smoke']
    if labels.count('CASE_PASS') >= sm['pass_min']:
        v = 'SMOKE_PASS'
    elif labels.count('FORMAT_FAIL') >= sm['format_fail_min']:
        v = 'FORMAT_FAIL'
    elif labels.count('UNIDENTIFIABLE') >= sm['unidentifiable_min']:
        v = 'UNIDENTIFIABLE'
    else:
        v = 'SMOKE_FAIL'
    return {'cases': out, 'verdict': v, 'note': 'two-source selection smoke test; NOT a closed-loop claim (PBOC is TEST915)'}


def required_gate_status(gates, required=None):
    """ONE function for the live verdict, the offline recompute and the self-test: every required gate present and PASS"""
    required = REQUIRED_GATES if required is None else required
    missing = [g for g in required if g not in gates]
    st = {g: gates[g].get('status') for g in required if g in gates}
    simulated = [g for g, s in st.items() if s == 'SIMULATED']
    failed = [g for g, s in st.items() if s not in ('PASS', 'SIMULATED')]
    if missing or failed:
        return 'FAIL', missing, failed
    return ('SIMULATION_ONLY' if simulated else 'PASS'), [], []


NEXT = {
    'TECHNICAL_STOP': 'Fix the failing technical gate(s) and rerun TEST914. No scientific conclusion is possible from this run.',
    'BUDGET_STOP': 'Inspect resources.json; reduce work by a documented manifest change (never by loosening thresholds) and rerun.',
    'REFERENCE_INADEQUATE': 'Raw text does not solve the task: redesign the synthetic task (not the thresholds) before any physical claim.',
    'NATIVE_PHYSICAL_ONLY': 'Same-position reconstruction is exact, but portable memory does not carry the answer: study CUT, rephase and '
                            'conditioned children before TEST915.',
    'PHYSICAL_SIGNAL_WITHOUT_BENEFIT': 'Physical memory moves the answer but stays below the utility thresholds: measure the TEXT-REAL '
                                       'portability loss before TEST915.',
    'ADDRESSABILITY_RECOVERY_REQUIRED': 'Portable physical memory is useful, but native handle selection failed the smoke test: repair '
                                        'addressability before TEST915.',
    'READY_FOR_TEST915': 'Proceed to TEST915 (PBOC, closed loop) on this ABI and the selected CUT.',
}


def compute_verdict(gates, held, smoke, physical, stop_info=None):
    st, missing, failed = required_gate_status(gates)
    v = {'TECHNICAL_VERDICT': None, 'PHYSICAL_VERDICT': 'NOT_EVALUATED', 'SEMANTIC_VERDICT': 'NOT_EVALUATED',
         'SELECTION_SMOKE_VERDICT': 'NOT_EVALUATED', 'LABEL': None, 'NEXT_STEP': None, 'missing_gates': missing, 'failed_gates': failed,
         'gpu_verified_by_author': False}
    if stop_info:
        v['TECHNICAL_VERDICT'] = '%s[%s]' % (stop_info['label'], stop_info['reason'][:200])
        v['LABEL'] = stop_info['label']
        v['NEXT_STEP'] = NEXT[stop_info['label']]
        return v
    if st == 'FAIL':
        v['TECHNICAL_VERDICT'] = 'TECHNICAL_STOP[gates missing=%s failed=%s]' % (missing, failed)
        v['LABEL'] = 'TECHNICAL_STOP'
        v['NEXT_STEP'] = NEXT['TECHNICAL_STOP']
        return v
    pre = 'SIMULATED:' if st == 'SIMULATION_ONLY' else ''
    v['TECHNICAL_VERDICT'] = st
    v['PHYSICAL_VERDICT'] = pre + ('NATIVE_PHYSICAL_EXACT' if physical.get('exact') else 'NATIVE_PHYSICAL_WITHIN_TOLERANCE')
    f, c, th = held['flags'], held['counts'], CFG['thresholds']
    if not f['TEXT']:
        sem = 'REFERENCE_INADEQUATE'
    elif all(f[k] for k in ('REAL', 'PAIRED', 'SWAP', 'SHAM', 'EMPTY', 'LABEL_ONLY')):
        sem = 'PORTABLE_PHYSICAL_READY'
    elif (c['REAL'] >= th['SIGNAL_min'] or c['SWAP'] >= th['SIGNAL_min']) and f['SHAM'] and f['EMPTY']:
        sem = 'PHYSICAL_SIGNAL_WITHOUT_BENEFIT'
    else:
        sem = 'NATIVE_PHYSICAL_ONLY'
    v['SEMANTIC_VERDICT'] = pre + sem
    v['SELECTION_SMOKE_VERDICT'] = pre + smoke['verdict']
    lab = sem
    if sem == 'PORTABLE_PHYSICAL_READY':
        lab = 'READY_FOR_TEST915' if smoke['verdict'] == 'SMOKE_PASS' else 'ADDRESSABILITY_RECOVERY_REQUIRED'
    v['LABEL'] = 'SIMULATION_ONLY' if pre else lab
    v['LABEL_IF_REAL'] = lab if pre else None
    v['NEXT_STEP'] = ('Simulation only (tiny random model on CPU): run on one T4 for any result.' if pre else NEXT[lab])
    return v


# ===================================================================================================== read-path isolation (static)
READ_PATH = ['readout', 'mount_sealed', 'initialize_physical', 'append_physical', 'greedy_answer', 'ingest', 'run_layers', 'rephase', 'rope_cos_sin', 'causal_mask', 'final_logits', 'memory_seal',
             'kv_digest', 'logits_summary', 'seg_chunks', 'cid_of', 'rotate_half']
READ_PATH_FORBIDDEN = {'score_answer', 'expected_code', 'evaluate_calibration', 'evaluate_heldout', 'evaluate_smoke', 'select_cut',
                       'compute_verdict', 'recompute', 'CODE_RE', 'answers', 'design', 'parse_selection', 'manifest'}


def _symtable_globals(t):
    g = {s.get_name() for s in t.get_symbols() if s.is_global()}
    for ch in t.get_children():
        g |= _symtable_globals(ch)
    return g


def read_path_isolation(src):
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    out = {}
    for name in READ_PATH:
        node = funcs.get(name)
        if node is None:
            out[name] = {'ok': False, 'missing': True}
            continue
        seg = textwrap.dedent(ast.get_source_segment(src, node))
        st = symtable.symtable(seg, name, 'exec')
        globs = set()
        for ch in st.get_children():
            globs |= _symtable_globals(ch)
        attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
        consts = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        bad = sorted((globs | attrs | consts) & READ_PATH_FORBIDDEN)
        out[name] = {'globals': sorted(globs), 'forbidden': bad, 'ok': not bad}
    dup = [n for n in funcs if sum(1 for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == n) > 1]
    out['duplicate_top_level_defs'] = dup
    out['ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict)) and not dup
    return out


# ===================================================================================================== design validation (tokenizer only)
def validate_design(rt, tok, tmpl, design):
    pub = design['public']
    seg = pub['segments']
    checks, lens = {}, {}
    for p in pub['pairs']:
        la, lb, ls = len(seg[p['pid'] + '.XA']['ids']), len(seg[p['pid'] + '.XB']['ids']), len(seg[p['pid'] + '.S']['ids'])
        lens[p['pid']] = [la, lb, ls]
        checks['equal_len_%s' % p['pid']] = la == lb == ls
        checks['no_digits_in_sham_%s' % p['pid']] = not re.search(r'\d', seg[p['pid'] + '.S']['text'])
    prompts = []
    for p in pub['pairs']:
        for b in (['D', p['pid'] + '.XA'], ['D', p['pid'] + '.XB'], ['D', p['pid'] + '.S'], ['D']):
            for q in (p['q1'], p['q2']):
                prompts.append((b, q))
    for f in pub['fixtures']:
        prompts.append((f['bodies'], f['q']))
    for s in pub['smoke']:
        segs = list(s['handles'].values())
        for a in segs:
            for b in segs:
                if a != b:
                    prompts.append(([a, b], s['q']))
        prompts.append((segs, s['q']))
    bad, mx = [], 0
    for b, q in prompts:
        ok, n = tmpl.boundary_ok([seg[k]['text'] for k in b], q)
        mx = max(mx, n + CFG['max_new'])
        if not ok:
            bad.append([b, q])
    checks['token_boundaries'] = not bad
    checks['context_within_max'] = mx <= CFG['max_context'] and max(len(s['selection_ids']) for s in pub['smoke']) + CFG['max_new'] <= CFG['max_context']
    checks['prefix_ends_memory'] = tmpl.pre.endswith('MEMORY:\n')
    checks['non_thinking_header'] = all(v['text'].endswith('<think>\n\n</think>\n\n') for v in pub['suffixes'].values())
    checks['prefix_ids_equal_segment'] = enc(tok, tmpl.pre) == seg['PRE']['ids']
    checks['f2_crosses_chunk'] = len(seg['F2.X']['ids']) > CFG['chunk']
    checks['codes_distinct'] = len({v for a in design['answers']['pairs'].values() for v in a.values()}) == 2 * len(pub['pairs'])
    checks['answers_not_in_public_keys'] = 'answers' not in pub
    return checks, {'lengths': lens, 'boundary_failures': bad[:10], 'prompts_checked': len(prompts), 'max_tokens': mx,
                    'prefix_tokens': len(seg['PRE']['ids'])}


def build_manifest(rt, design, plan, cases):
    return {'schema': SCHEMA, 'test': TEST, 'version': VERSION, 'abi_name': ABI_NAME, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
            'executed_sha256': SELF['sha256'], 'design': design, 'plan': plan, 'cases': cases, 'cfg': CFG, 'cut_bytes_per_token': CUT_BYTES_PER_TOKEN,
            'selection_rule': SELECTION_RULE, 'scoring_rule': SCORING_RULE, 'required_gates': REQUIRED_GATES,
            'arms': {'REAL': '[PRE, D, X_T] + question on e1 -> code_T(e1)', 'SWAP': '[PRE, D, X_O] + question on e2 -> code_O(e2) (= code_T(e1)); '
                     'physically distinct from every REAL readout', 'SHAM': '[PRE, D, S] equal-length model-forged unrelated note, question on e1',
                     'EMPTY': '[PRE, D] question on e1', 'LABEL_ONLY': 'X_T stored again under a new cid/label; ids must equal REAL_T',
                     'TEXT': 'labelled native raw-text reference PRE + D + X_T, question on e1'},
            'sharing': 'SHAM and EMPTY readouts are identical for the two directions of a pair (same tensors, same question) and are read once',
            'smoke_rule': 'SMOKE_PASS if >= 3/4 CASE_PASS; else FORMAT_FAIL if >= 2 format failures; else UNIDENTIFIABLE if >= 2 supersets; else SMOKE_FAIL',
            'heldout_never_used_for_selection': True, 'research_repo': RESEARCH_REPO, 'historical_sources': {'repo': REPO, 'commit': REPO_COMMIT},
            'variant': VARIANT, 'act_dtype': ACT_DTYPE_NAME, 'derived_from': DERIVED_FROM}


# ===================================================================================================== experiment gates
def clone_pairs(c, rows=None):
    out = []
    for k, v in cache_pairs(c):
        if rows is not None:
            k, v = k[:, :, :rows, :], v[:, :, :rows, :]
        out.append((k.clone(), v.clone()))
    return out


def g1_native_equality(rt, design, R):
    """A = official HF forward, B = explicit engine (twice), C = reconstruction from SSD at every candidate CUT (independent cartridge at
    its forge position; F3: independent D + conditioned CHILD). Tolerances fixed in CFG before the run; bitwise is reported."""
    pub = design['public']
    seg = pub['segments']
    tech = {str(c): True for c in rt.cuts}
    fx = []
    for f in pub['fixtures']:
        fid, bodies = f['fid'], f['bodies']
        sids = pub['suffixes'][suffix_key(f['q'])]['ids']
        segs = [rt.prefix_ids] + [seg[b]['ids'] for b in bodies]
        n = sum(len(s) for s in segs)
        cache, past = None, 0
        for s in segs:
            cache, past, _ = hf_ingest(rt, cache, past, s, want_logits=False)
        A = clone_pairs(cache, n)
        cache, past, la = hf_ingest(rt, cache, past, sids)
        ga = hf_greedy(rt, cache, past, la, 'G1')
        del cache
        rt.release()

        def engine(segs=segs, sids=sids):
            mem = Memory(rt)
            for s in segs:
                ingest(rt, mem, s)
            P_ = clone_pairs(mem.cache)
            g, lg = greedy_answer(rt, mem, sids, 'G1')
            return P_, g, lg
        B, gb, lb = engine()
        B2, gb2, lb2 = engine()
        shape_ok = len(B) == rt.NL and all(list(k.shape) == [1, rt.KVH, n, rt.HD] and list(v.shape) == [1, rt.KVH, n, rt.HD] for k, v in B)
        rec = {'fid': fid, 'tokens': n, 'segments': [len(s) for s in segs], 'suffix_tokens': len(sids), 'cache_shape_ok': shape_ok,
               'crosses_chunk': any(len(s) > CFG['chunk'] for s in segs), 'gen_A': ga, 'gen_B': gb}
        abk = kv_cmp(A, B, n)
        abl = logits_cmp(la, lb)
        rec['A_vs_B'] = {'kv': abk, 'logits': abl, 'greedy_equal': ga == gb, 'bitwise': abk['bitwise'] and abl['bitwise'] and ga == gb}
        rec['B_repeat'] = {'kv_bitwise': kv_cmp(B, B2, n)['bitwise'], 'logits_bitwise': bool(torch.equal(lb, lb2)), 'greedy_equal': gb == gb2}
        if not f['child']:
            ents = forge_independent(rt, 'G1.%s' % fid, seg[bodies[0]]['ids'], rt.cuts, 'G1_FIXTURE')
            mounts = {c: [cid_of('PRE', c), ents[c]['cid']] for c in rt.cuts}
        else:
            dents = forge_independent(rt, 'G1.%s.D' % fid, seg[bodies[0]]['ids'], rt.cuts, 'G1_FIXTURE')
            mounts = {}
            for c in rt.cuts:
                ch, _ = forge_conditioned(rt, [cid_of('PRE', c), dents[c]['cid']], 'G1.%s.X' % fid, seg[bodies[1]]['ids'], c, 'G1_CHILD')
                mounts[c] = [cid_of('PRE', c), dents[c]['cid'], ch['cid']]
        rec['C'] = {}
        for c in rt.cuts:
            mem = mount_sealed(rt, mounts[c], c)
            s1 = memory_seal(rt, mem)
            Cp = clone_pairs(mem.cache)
            gcut, lc = greedy_answer(rt, mem, sids, 'G1')
            del mem
            mem2 = mount_sealed(rt, mounts[c], c)
            s2 = memory_seal(rt, mem2)
            del mem2
            rt.release()
            kc, lcm = kv_cmp(Cp, B, n), logits_cmp(lc, lb)
            ok = kc['within_tol'] and within_tol(lcm) and lcm['top1_equal'] and gcut == gb and s1 == s2
            rec['C'][str(c)] = {'kv': {k: kc[k] for k in ('within_tol', 'bitwise', 'min_cos', 'max_rel_l2', 'layers')}, 'logits': lcm,
                                'greedy_equal': gcut == gb, 'repeat_mount_seal_equal': s1 == s2, 'mount_seal_sha256': s1, 'ok': ok,
                                'bitwise': kc['bitwise'] and lcm['bitwise'] and gcut == gb, 'cids': mounts[c]}
            tech[str(c)] = tech[str(c)] and ok
        fx.append(rec)
        rt.log('G1 %s A~B kv_tol=%s bit=%s greedy=%s | C ok=%s' % (fid, abk['within_tol'], rec['A_vs_B']['bitwise'], ga == gb,
                                                                 {k: v['ok'] for k, v in rec['C'].items()}))
    ab = all(r['A_vs_B']['kv']['within_tol'] and within_tol(r['A_vs_B']['logits']) and r['A_vs_B']['logits']['top1_equal'] and r['A_vs_B']['greedy_equal'] for r in fx)
    det = all(all(r['B_repeat'].values()) for r in fx)
    cross = any(r['crosses_chunk'] for r in fx)
    shp = all(r['cache_shape_ok'] for r in fx)
    ok = len(fx) == 3 and ab and det and cross and shp and any(tech.values())
    R['g1'] = {'fixtures': fx, 'cut_technical': tech, 'A_B_within_tol': ab, 'A_B_bitwise_target_met': all(r['A_vs_B']['bitwise'] for r in fx),
               'same_path_bitwise': det}
    rt.gate('G1_NATIVE_EQUALITY', ok, A_B_within_tol=ab, A_B_bitwise_target_met=R['g1']['A_B_bitwise_target_met'], same_path_bitwise=det,
            chunk_crossing_fixture=cross, cache_shape_1_KVH_T_HD=shp, cut_technical=tech, tolerances=CFG['tol'])
    if not ok:
        stop('G1_NATIVE_EQUALITY')
    return tech


def store_negative_checks(base, abi, cuts):
    """live refusal checks of the store on a scratch directory with tiny tensors (the same code paths as the real store)"""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    led = EventLedger(base / ('neg_events_%s.jsonl' % os.urandom(3).hex()))
    st = ArtifactStore(base, led, abi, cuts, subdir='neg_%s' % os.urandom(3).hex())
    H, KVH, HD = abi['H'], abi['KVH'], abi['HD']

    def T(n, cut):
        d = {'h': torch.zeros((1, n, H), dtype=act_dtype())}
        for i in range(cut + 1):
            d['k%d' % i] = torch.zeros((1, KVH, n, HD), dtype=act_dtype())
            d['v%d' % i] = torch.zeros((1, KVH, n, HD), dtype=act_dtype())
        return d

    def meta(cid, n=2, cut=1, **kw):
        m = {'abi': abi['abi'], 'schema': SCHEMA, 'cid': cid, 'kind': 'PREFIX', 'model_id': abi['model_id'], 'revision': abi['revision'],
             'config_sha256': abi['config_sha256'], 'tokenizer_sha256': abi['tokenizer_sha256'], 'quant': abi['quant'], 'cut': cut, 'H': H,
             'NL': abi['NL'], 'KVH': KVH, 'HD': HD, 'n': n, 'p': 0, 'body_tokens': n, 'pos0': 0, 'parent': None}
        m.update(kw)
        return m
    res = {}

    def expect(name, fn, needle):
        try:
            fn()
            res[name] = False
        except TechnicalStop as e:
            res[name] = needle in str(e)
    st.write('ok1', meta('ok1'), T(2, 1))
    expect('duplicate_cid', lambda: st.write('ok1', meta('ok1'), T(2, 1)), 'DUPLICATE_CID')
    st2 = ArtifactStore(base, None, abi, cuts, subdir=st.subdir)
    expect('overwrite_refused', lambda: st2.write('ok1', meta('ok1'), T(2, 1)), 'OVERWRITE_REFUSED')
    expect('traversal', lambda: st.write('../evil', meta('ok2'), T(2, 1)), 'CID_INVALID')
    expect('token_ids_in_meta', lambda: st.write('ok3', dict(meta('ok3'), ids=[1, 2]), T(2, 1)), 'META_FORBIDDEN_KEYS')
    expect('wrong_cut', lambda: st.write('ok4', meta('ok4', cut=5), T(2, 5)), 'META_CUT')
    expect('wrong_dtype', lambda: st.write('ok5', meta('ok5'), dict(T(2, 1), h=torch.zeros((1, 2, H), dtype=torch.float32))), 'CARTRIDGE_DTYPE')
    expect('bf16_refused', lambda: st.write('ok5b', meta('ok5b'), dict(T(2, 1), h=torch.zeros((1, 2, H), dtype=torch.bfloat16))), 'CARTRIDGE_DTYPE')
    inf = T(2, 1)
    inf['h'] = inf['h'] + float('inf')
    expect('fp16_nonfinite_refused', lambda: st.write('ok5c', meta('ok5c'), inf), 'CARTRIDGE_NONFINITE')
    expect('wrong_shape', lambda: st.write('ok6', meta('ok6'), T(3, 1)), 'CARTRIDGE_SHAPE')
    expect('wrong_revision', lambda: st.write('ok7', meta('ok7', revision='0' * 40), T(2, 1)), 'ABI_MISMATCH:revision')
    p = st.path_for('ok1')
    raw = bytearray(p.read_bytes())
    os.chmod(str(p), 0o644)
    raw[-1] ^= 1
    p.write_bytes(bytes(raw))
    expect('file_sha', lambda: st.load_verified('ok1'), 'FILE_SHA_MISMATCH')
    p.unlink()
    expect('missing_file', lambda: st.load_verified('ok1'), 'MISSING_FILE')
    st.write('ok8', meta('ok8'), T(2, 1))
    p8 = st.path_for('ok8')
    p8.rename(p8.with_name('real_ok8'))
    os.symlink(str(p8.with_name('real_ok8')), str(p8))
    expect('symlink', lambda: st.load_verified('ok8'), 'SYMLINK_REFUSED')
    return res


def g3_store_and_child(rt, design, cut, R, tag):
    """two loads -> same tensors; repeated mounts -> same seal and greedy; appended mount keeps every prior row; CHILD repeat; store refusals"""
    pub = design['public']
    sids = pub['suffixes'][suffix_key(pub['fixtures'][2]['q'])]['ids']
    out = {'cut': cut}
    m1, T1 = rt.store.load_verified(cid_of('G1.F1', cut))
    m2, T2 = rt.store.load_verified(cid_of('G1.F1', cut))
    out['two_loads_identical'] = m1 == m2 and all(torch.equal(T1[k], T2[k]) for k in T1)
    base = [cid_of('PRE', cut), cid_of('G1.F3.D', cut)]
    mb = mount_sealed(rt, base, cut)
    nb, sb = mb.length, memory_seal(rt, mb)
    del mb
    seqx = base + [cid_of('G1.F1', cut)]
    ma = mount_sealed(rt, seqx, cut)
    out['prior_rows_unchanged_after_append'] = memory_seal(rt, ma, nb) == sb
    out['rephased_append'] = ma.segments[-1]['rephased']
    s1 = memory_seal(rt, ma)
    g1, _ = greedy_answer(rt, ma, sids, 'G3')
    del ma
    ma2 = mount_sealed(rt, seqx, cut)
    s2 = memory_seal(rt, ma2)
    g2, _ = greedy_answer(rt, ma2, sids, 'G3')
    del ma2
    out['mount_repeat_seal_equal'] = s1 == s2
    out['mount_repeat_greedy_equal'] = g1 == g2
    seqc = base + [cid_of('G1.F3.X', cut)]
    mc = mount_sealed(rt, seqc, cut)
    c1 = memory_seal(rt, mc)
    out['child_parent_rows_equal_parent_mount'] = memory_seal(rt, mc, nb) == sb
    out['child_not_rephased'] = not mc.segments[-1]['rephased']
    h1, _ = greedy_answer(rt, mc, sids, 'G3')
    del mc
    mc2 = mount_sealed(rt, seqc, cut)
    c2 = memory_seal(rt, mc2)
    h2, _ = greedy_answer(rt, mc2, sids, 'G3')
    del mc2
    rt.release()
    out['child_repeat_seal_equal'] = c1 == c2
    out['child_repeat_greedy_equal'] = h1 == h2
    f3 = R['g1']['fixtures'][2]['C'][str(cut)]
    out['child_equals_native_within_tol'] = bool(f3['ok'])
    out['child_equals_native_bitwise'] = bool(f3['bitwise'])
    try:
        mount_sealed(rt, [cid_of('PRE', cut), cid_of('G1.F3.X', cut)], cut)
        out['child_wrong_pos0_refused'] = False
    except TechnicalStop as e:
        out['child_wrong_pos0_refused'] = 'CHILD_POS0_MISMATCH' in str(e)
    neg = store_negative_checks(rt.root / '_negative_checks', rt.abi, rt.cuts)
    out['store_refusals'] = neg
    R.setdefault('g3', {})[tag] = out
    st_ok = out['two_loads_identical'] and out['prior_rows_unchanged_after_append'] and all(neg.values())
    mr_ok = out['mount_repeat_seal_equal'] and out['mount_repeat_greedy_equal']
    ch_ok = (out['child_parent_rows_equal_parent_mount'] and out['child_not_rephased'] and out['child_repeat_seal_equal']
             and out['child_repeat_greedy_equal'] and out['child_equals_native_within_tol'] and out['child_wrong_pos0_refused'])
    return st_ok, mr_ok, ch_ok, out


def wrong_rephase(rt, k, src0, dst0):
    """NEGATIVE CONTROL ONLY: the wrong half-rotation convention (cat(b,-a)); must fail the tolerance"""
    def rh(x):
        a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((b, -a), dim=-1)
    m = int(k.shape[-2])
    cs, ss = rope_cos_sin(rt, torch.arange(src0, src0 + m, device=rt.dev))
    cd, sd = rope_cos_sin(rt, torch.arange(dst0, dst0 + m, device=rt.dev))
    x = k.float()
    x = x * cs - rh(x) * ss
    return (x * cd + rh(x) * sd).to(act_dtype())


def g2_rope_abi(rt, design, R):
    """layer-0 K is context-free: rephase(stored K0 rows, source -> target) must match the native K0 rows at the target positions;
    V0 must match; the same position is a bitwise no-op; the wrong convention must FAIL; a rephased tensor cannot re-enter as a disk row"""
    seg = design['public']['segments']
    key = 'C0.XA'
    meta, T = rt.store.load_verified(cid_of(key, rt.cuts[0]))
    p, m = meta['p'], meta['n'] - meta['p']
    src0 = meta['pos0'] + p
    k0 = T['k0'][:, :, p:, :].to(rt.dev)
    v0 = T['v0'][:, :, p:, :].to(rt.dev)
    mem = Memory(rt)
    ingest(rt, mem, rt.prefix_ids)
    ingest(rt, mem, seg['D']['ids'])
    dst0 = mem.length
    ingest(rt, mem, seg[key]['ids'])
    nk0, nv0 = mem.cache.k[0][:, :, dst0:dst0 + m, :], mem.cache.v[0][:, :, dst0:dst0 + m, :]
    r = rephase(rt, RowsK.from_disk(k0, src0), dst0).t
    out = {'source': [src0, src0 + m - 1], 'target': [dst0, dst0 + m - 1], 'k': tcmp(r, nk0), 'v': tcmp(v0, nv0),
           'wrong_convention': tcmp(wrong_rephase(rt, k0, src0, dst0), nk0)}
    same = rephase(rt, RowsK.from_disk(k0, src0), src0).t
    out['same_position_bitwise_noop'] = same is k0 or bool(torch.equal(same, k0))
    try:
        RowsK.from_disk(r, dst0)
        out['double_rephase_refused'] = False
    except TechnicalStop as e:
        out['double_rephase_refused'] = 'DOUBLE_REPHASE' in str(e)
    out['rotary_dim_is_head_dim'] = int(rt.rot.inv_freq.numel()) * 2 == rt.HD
    out['attention_scaling_1'] = float(getattr(rt.rot, 'attention_scaling', 1.0)) == 1.0
    out['k_within_tol'] = within_tol(out['k'])
    out['v_within_tol'] = within_tol(out['v'])
    out['negative_control_detected'] = not within_tol(out['wrong_convention'])
    del mem
    rt.release()
    ok = all(out[k] for k in ('k_within_tol', 'v_within_tol', 'negative_control_detected', 'same_position_bitwise_noop', 'double_rephase_refused',
                              'rotary_dim_is_head_dim', 'attention_scaling_1'))
    R['g2_rope'] = out
    rt.gate('G2_ROPE_ABI', ok, **{k: v for k, v in out.items() if isinstance(v, bool)}, k_cmp=out['k'], v_cmp=out['v'], wrong=out['wrong_convention'])
    if not ok:
        stop('G2_ROPE_ABI')


# ===================================================================================================== self-test (CPU) and mutation tests
def _expect_stop(fn, needle):
    """a mutation is killed only by a TechnicalStop carrying the expected reason; any other exception is reported, not counted"""
    try:
        fn()
        return False, 'NO_STOP'
    except TechnicalStop as e:
        return needle in str(e), str(e)[:160]
    except Exception as e:
        return False, 'WRONG_EXCEPTION %s: %s' % (type(e).__name__, str(e)[:140])


def _sim_abi(rt):
    return {'abi': ABI_NAME, 'schema': SCHEMA, 'model_id': 'SIMULATION_TINY_RANDOM_QWEN3', 'revision': 'SIMULATION-NO-REVISION',
            'config_sha256': jsha({'tiny': [rt.NL, rt.H, rt.QH, rt.KVH, rt.HD]}), 'tokenizer_sha256': sha_s('CharTokenizer'),
            'quant': {'simulation': 'fp16 dense, no NF4'}, 'H': rt.H, 'NL': rt.NL, 'KVH': rt.KVH, 'HD': rt.HD}


def selftest(base, log=None, model_factory=None):
    """CPU self-test: engine against the official forward of the installed transformers (tiny random Qwen3), reconstruction,
    rephase, store, ledger, evaluator, verdict and read-path isolation; then mutation tests that must all be killed."""
    log = log or RunLog(None)
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    ResourceGuard.reset()
    model = (model_factory or tiny_qwen3)()
    tok = CharTokenizer()
    rt = Runtime('SELFTEST', base, log)
    rt.ledger = EventLedger(base / ('selftest_events_%s.jsonl' % os.urandom(3).hex()))
    dev = torch.device('cuda:0') if (torch.cuda.is_available() and os.environ.get('AKB914_SELFTEST_CPU') != '1') else torch.device('cpu')
    if str(dev) != 'cpu' and hasattr(model, 'to'):
        model = model.to(dev)
    rt.bind_model(model, tok, dev)
    rt.guard = ResourceGuard(False)
    rt.fp16 = FP16Watch(rt.NL)
    rt.abi = _sim_abi(rt)
    rt.store = ArtifactStore(base, rt.ledger, rt.abi, rt.cuts, subdir='st_%s' % os.urandom(3).hex())
    rt.stop_ids = stop_ids_of(tok)
    tmpl = TemplateABI(tok)
    rt.prefix_ids = enc(tok, tmpl.pre)
    T, M = {}, {}
    body = enc(tok, 'Registry note. Locker Kestrel holds code 4821. Locker Orchid holds code 7390. A longer line follows to cross a chunk.\n')
    body2 = enc(tok, D_TEXT)
    sfx = enc(tok, tmpl.suffix(q_locker('Kestrel')))
    with torch.inference_mode():
        n = len(rt.prefix_ids) + len(body)
        cache, past = None, 0
        for s in (rt.prefix_ids, body):
            cache, past, _ = hf_ingest(rt, cache, past, s, want_logits=False)
        A = clone_pairs(cache, n)
        cache, past, la = hf_ingest(rt, cache, past, sfx)
        ga = hf_greedy(rt, cache, past, la, 'ST')
        mem = Memory(rt)
        ingest(rt, mem, rt.prefix_ids)
        ingest(rt, mem, body)
        B = clone_pairs(mem.cache)
        gb, lb = greedy_answer(rt, mem, sfx, 'ST')
        mem = Memory(rt)
        ingest(rt, mem, rt.prefix_ids)
        ingest(rt, mem, body)
        B2 = clone_pairs(mem.cache)
        gb2, lb2 = greedy_answer(rt, mem, sfx, 'ST')
        k = kv_cmp(A, B, n)
        lc = logits_cmp(la, lb)
        T['engine_vs_official_forward_within_tol'] = k['within_tol'] and within_tol(lc) and lc['top1_equal']
        T['engine_vs_official_forward_bitwise_DIAGNOSTIC'] = k['bitwise'] and lc['bitwise']
        T['engine_vs_official_greedy_equal_DIAGNOSTIC'] = ga == gb      # random tiny model: near-tie logits make long greedy chains fragile
        T['same_path_bitwise'] = kv_cmp(B, B2, n)['bitwise'] and bool(torch.equal(lb, lb2)) and gb == gb2
        T['chunk_crossing'] = len(body) > CFG['chunk']
        forge_prefix(rt, rt.prefix_ids, rt.cuts)
        ents = forge_independent(rt, 'X', body, rt.cuts, 'ST')
        rec_ok, rec_bit = True, True
        for c in rt.cuts:
            mm = mount_sealed(rt, [cid_of('PRE', c), ents[c]['cid']], c)
            Cp = clone_pairs(mm.cache)
            gcut, lcut = greedy_answer(rt, mm, sfx, 'ST')
            kc, lcc_ = kv_cmp(Cp, B, n), logits_cmp(lcut, lb)
            rec_ok = rec_ok and kc['within_tol'] and within_tol(lcc_) and lcc_['top1_equal']
            rec_bit = rec_bit and kc['bitwise'] and bool(torch.equal(lcut, lb)) and gcut == gb
        T['reconstruction_within_tol_all_cuts'] = rec_ok
        T['reconstruction_bitwise_all_cuts_DIAGNOSTIC'] = rec_bit
        dents = forge_independent(rt, 'D', body2, [3], 'ST')
        ch, s0 = forge_conditioned(rt, [cid_of('PRE', 3), dents[3]['cid']], 'XC', body, 3, 'ST')
        mem = Memory(rt)
        for s in (rt.prefix_ids, body2, body):
            ingest(rt, mem, s)
        Nn = clone_pairs(mem.cache)
        gn, ln = greedy_answer(rt, mem, sfx, 'ST')
        mc = mount_sealed(rt, [cid_of('PRE', 3), dents[3]['cid'], ch['cid']], 3)
        Cc = clone_pairs(mc.cache)
        gcc, lcc = greedy_answer(rt, mc, sfx, 'ST')
        kcc, lccm = kv_cmp(Cc, Nn, mem.length), logits_cmp(lcc, ln)
        T['child_equals_native_within_tol'] = kcc['within_tol'] and within_tol(lccm) and lccm['top1_equal']
        T['child_equals_native_bitwise_DIAGNOSTIC'] = kcc['bitwise'] and bool(torch.equal(lcc, ln)) and gcc == gn
        T['fp16_watch_active_no_events'] = rt.fp16.flushes > 0 and rt.fp16.events == 0
        mi = mount_sealed(rt, [cid_of('PRE', 3), dents[3]['cid'], ents[3]['cid']], 3)
        T['independent_append_rephased'] = mi.segments[-1]['rephased'] is True
        Rg = {}
        seg = {'D': {'ids': body2, 'text': D_TEXT}, 'C0.XA': {'ids': body, 'text': ''}}
        forge_independent(rt, 'C0.XA', body, [rt.cuts[0]], 'ST')
        g2_rope_abi(rt, {'public': {'segments': seg}}, Rg)
        T['rope_abi'] = rt.gates['G2_ROPE_ABI']['status'] == 'PASS'
        T['rope_negative_control_detected'] = Rg['g2_rope']['negative_control_detected']
        m1, T1 = rt.store.load_verified(ents[3]['cid'])
        m2, T2 = rt.store.load_verified(ents[3]['cid'])
        T['two_loads_identical'] = m1 == m2 and all(torch.equal(T1[x], T2[x]) for x in T1)
        ok, probs, recs = EventLedger.verify_lines(rt.ledger.path.read_text().splitlines())
        T['ledger_chain'] = ok
        T['hooks_clean'] = hooks_clean(hook_inventory(model))
        T['store_refusals'] = all(store_negative_checks(base / 'neg', rt.abi, rt.cuts).values())
        T['score_rule'] = (score_answer('4821', '4821') and score_answer('The code is 4821.', '4821') and not score_answer('4821 or 7390', '4821')
                           and not score_answer('48210', '4821') and not score_answer('', '4821'))
        T['parse_selection'] = (parse_selection('READ(ABC,DEF)', ['ABC', 'DEF', 'GHJ'])[0] == 'OK' and parse_selection('READ(ABC)', ['ABC'])[1] == ['ABC'])
        cal = {'per_cut': {str(c): {'REAL': 5, 'SWAP': 5, 'SHAM': 0, 'n': 8} for c in CFG['cut_candidates']}}
        T['selection_prefers_cut3_on_tie'] = select_cut(cal, {str(c): True for c in CFG['cut_candidates']}, CFG['cut_candidates'])[0] == 3
        cal['per_cut']['1']['REAL'] = 6
        T['selection_correct_count_first'] = select_cut(cal, {str(c): True for c in CFG['cut_candidates']}, CFG['cut_candidates'])[0] == 1
        T['selection_technical_gate_first'] = select_cut(cal, {str(c): c != 1 for c in CFG['cut_candidates']}, CFG['cut_candidates'])[0] == 3
        cal['per_cut']['3']['REAL'] = 0
        tech = {str(c): c != 1 for c in CFG['cut_candidates']}
        T['selection_bytes_when_no_cut3'] = select_cut(cal, tech, CFG['cut_candidates'])[0] == 2
        T['json_round_trip_selection'] = select_cut(jnorm(cal), jnorm(tech), CFG['cut_candidates']) == select_cut(cal, tech, CFG['cut_candidates'])
        good = {g: {'status': 'PASS'} for g in REQUIRED_GATES}
        held = {'flags': {k: True for k in ('TEXT', 'REAL', 'PAIRED', 'SWAP', 'SHAM', 'EMPTY', 'LABEL_ONLY')},
                'counts': {'REAL': 16, 'SWAP': 16, 'SHAM': 0, 'EMPTY': 0, 'TEXT': 16}}
        T['verdict_ready'] = compute_verdict(good, held, {'verdict': 'SMOKE_PASS'}, {'exact': True})['LABEL'] == 'READY_FOR_TEST915'
        T['verdict_addressability'] = compute_verdict(good, held, {'verdict': 'FORMAT_FAIL'}, {'exact': True})['LABEL'] == 'ADDRESSABILITY_RECOVERY_REQUIRED'
        h2 = jnorm(held)
        h2['flags']['TEXT'] = False
        T['verdict_reference_inadequate'] = compute_verdict(good, h2, {'verdict': 'SMOKE_PASS'}, {})['LABEL'] == 'REFERENCE_INADEQUATE'
        h3 = jnorm(held)
        h3['flags']['REAL'] = False
        h3['counts']['REAL'] = 9
        T['verdict_signal_without_benefit'] = compute_verdict(good, h3, {'verdict': 'SMOKE_PASS'}, {})['LABEL'] == 'PHYSICAL_SIGNAL_WITHOUT_BENEFIT'
        h4 = jnorm(h3)
        h4['counts'].update(REAL=2, SWAP=3)
        T['verdict_native_only'] = compute_verdict(good, h4, {'verdict': 'SMOKE_PASS'}, {})['LABEL'] == 'NATIVE_PHYSICAL_ONLY'
        iso = read_path_isolation(SELF['text'])
        T['read_path_isolation'] = iso['ok']
        T['design_and_validation'] = _design_selftest(rt, tok, tmpl)
        baseline_green = all(v for k, v in T.items() if not k.endswith('_DIAGNOSTIC'))
        # ------------------------------------------------------------------ mutations (each must be killed)
        e3 = ents[3]
        M['bad_file_sha'] = _mut_file(rt, e3['cid'], lambda raw, ds: _flip(raw, len(raw) - 1), 'FILE_SHA_MISMATCH', fix_file_sha=False)
        M['bad_tensor_sha'] = _mut_file(rt, e3['cid'], lambda raw, ds: _flip(raw, len(raw) - 3), 'TENSOR_SHA_MISMATCH', fix_file_sha=True)
        M['wrong_dtype_header'] = _mut_header(rt, e3['cid'], lambda h: h['tensors'][0].__setitem__('dtype', 'bfloat16'), 'TENSOR_DTYPE')
        M['wrong_shape_header'] = _mut_header(rt, e3['cid'], lambda h: h['tensors'][1].__setitem__('shape', [1, rt.KVH, 1, rt.HD]), 'TENSOR_SHAPE')
        M['wrong_cut_mount'] = _expect_stop(lambda: mount_sealed(rt, [cid_of('PRE', 3), cid_of('X', 4)], 3), 'MOUNT_CUT_MISMATCH')
        M['wrong_cut_meta'] = _expect_stop(lambda: validate_meta(dict(rt.store.index[e3['cid']]['meta'], cut=5), rt.abi, rt.cuts), 'META_CUT')
        M['wrong_revision'] = _expect_stop(lambda: ArtifactStore(base, None, dict(rt.abi, revision='f' * 40), rt.cuts, subdir=rt.store.subdir)._adopt(rt.store).load_verified(e3['cid']), 'ABI_MISMATCH:revision')
        M['wrong_pos0'] = _expect_stop(lambda: mount_sealed(rt, [cid_of('PRE', 3), ch['cid']], 3), 'CHILD_POS0_MISMATCH')
        rt.facts['_mutate_parent_rows'] = True
        M['parent_row_change'] = _expect_stop(lambda: forge_conditioned(rt, [cid_of('PRE', 3), dents[3]['cid']], 'XC2', body, 3, 'ST'), 'PARENT_ROWS_CHANGED')
        rt.facts['_mutate_parent_rows'] = False
        M['overwrite'] = _expect_stop(lambda: ArtifactStore(base, None, rt.abi, rt.cuts, subdir=rt.store.subdir).write(e3['cid'], rt.store.index[e3['cid']]['meta'], T1), 'OVERWRITE_REFUSED')
        M['duplicate_id'] = _expect_stop(lambda: rt.store.write(e3['cid'], rt.store.index[e3['cid']]['meta'], T1), 'DUPLICATE_CID')
        M['traversal'] = _expect_stop(lambda: rt.store.write('../x', rt.store.index[e3['cid']]['meta'], T1), 'CID_INVALID')
        M['missing_source'] = _mut_missing(rt, e3['cid'])
        M['wrong_order_parent_chain'] = _mut_chain(rt, body2)
        k0d = T1['k0'][:, :, :4, :].to(dev)          # disk rows (CPU) -> engine device, as in append_physical
        M['double_rephase'] = _expect_stop(lambda: RowsK.from_disk(rephase(rt, RowsK.from_disk(k0d, 5), 9).t, 9), 'DOUBLE_REPHASE')
        M['rephase_meta_device_rows'] = _expect_stop(lambda: rephase(rt, RowsK.from_disk(torch.zeros((1, rt.KVH, 4, rt.HD), dtype=act_dtype(), device='meta'), 5), 9),
                                                     'REPHASE_DEVICE_CONTRACT')
        if not same_device(T1['k0'], dev):
            M['rephase_cpu_rows_on_cuda_engine'] = _expect_stop(lambda: rephase(rt, RowsK.from_disk(T1['k0'][:, :, :4, :], 5), 9), 'REPHASE_DEVICE_CONTRACT')
        bad_src = SELF['text'].replace("    rt.guard.check_time('readout')\n", "    rt.guard.check_time('readout')\n    _x = score_answer\n", 1)
        M['evaluator_access_in_read_path'] = (bad_src != SELF['text'] and not read_path_isolation(bad_src)['ok'], 'isolation')
        M['sham_length_mismatch'] = _expect_stop(lambda: sham_text(tok, 3, 0), 'SHAM_LENGTH')
        M['invalid_action'] = (parse_selection('WRITE(ABC)', ['ABC'])[0] == 'FORMAT_FAIL' and parse_selection('READ(ZZZ)', ['ABC'])[0] == 'FORMAT_FAIL', 'parse')
        lines = rt.ledger.path.read_text().splitlines()
        M['missing_event'] = (not EventLedger.verify_lines(lines[:3] + lines[4:])[0], 'ledger')
        tam = json.loads(lines[2])
        tam['payload'] = {'tampered': True}
        M['ledger_tamper'] = (not EventLedger.verify_lines(lines[:2] + [cjson(tam)] + lines[3:])[0], 'ledger')
        bad_g = dict(good, G1_NATIVE_EQUALITY={'status': 'FAIL'})
        v = compute_verdict(bad_g, held, {'verdict': 'SMOKE_PASS'}, {'exact': True})
        M['technical_stop_never_scientific_pass'] = (v['LABEL'] == 'TECHNICAL_STOP' and v['SEMANTIC_VERDICT'] == 'NOT_EVALUATED', v['LABEL'])
        gm = {g: s for g, s in good.items() if g != 'END_INTEGRITY'}
        M['required_gate_missing'] = (required_gate_status(gm)[0] == 'FAIL', 'gates')
        M['stop_info_overrides_perfect_scores'] = (compute_verdict(good, held, {'verdict': 'SMOKE_PASS'}, {'exact': True},
                                                                   {'label': 'BUDGET_STOP', 'reason': 'x'})['LABEL'] == 'BUDGET_STOP', 'stop')
        M['token_ids_in_meta'] = _expect_stop(lambda: validate_meta(dict(rt.store.index[e3['cid']]['meta'], ids=[1]), rt.abi, rt.cuts), 'META_FORBIDDEN_KEYS')
        M['answer_in_readout_spec'] = _expect_stop(lambda: readout(rt, {'rid': 'x', 'phase': 'ST', 'arm': 'REAL', 'cut': 3, 'mount': None, 'text': [],
                                                                       'suffix': 'x', 'answer': '4821'}), 'READOUT_SPEC_KEYS')
        M['wrong_rotation_convention'] = (Rg['g2_rope']['negative_control_detected'], 'rope control')
        fw = FP16Watch(rt.NL)
        fw.observe(0, torch.zeros((1, 2, rt.H), dtype=act_dtype(), device=dev) + float('inf'))
        M['fp16_activation_overflow'] = _expect_stop(lambda: fw.flush('selftest'), 'FP16_NONFINITE')
        bad = dict(T1)
        bad['h'] = bad['h'] + float('nan')
        M['fp16_nan_cartridge'] = _expect_stop(lambda: rt.store.write('NANX.c3', dict(rt.store.index[e3['cid']]['meta'], cid='NANX.c3'), bad), 'CARTRIDGE_NONFINITE')
        bfx = {k: v.to(torch.bfloat16) for k, v in T1.items()}
        M['bf16_cartridge_refused'] = _expect_stop(lambda: rt.store.write('BF16X.c3', dict(rt.store.index[e3['cid']]['meta'], cid='BF16X.c3'), bfx), 'CARTRIDGE_DTYPE')
        M['fp16_rephase_overflow'] = _expect_stop(lambda: rephase(rt, RowsK.from_disk(torch.zeros((1, rt.KVH, 2, rt.HD), dtype=act_dtype(), device=dev) + 65504.0, 0), 7),
                                                  'FP16_NONFINITE')
    killed = {k: bool(v[0]) for k, v in M.items()}
    rep = {'tests': T, 'baseline_green': baseline_green, 'mutations': {k: {'killed': bool(v[0]), 'detail': v[1]} for k, v in M.items()},
           'mutations_killed': sum(killed.values()), 'mutations_total': len(killed)}
    rep['ok'] = baseline_green and all(killed.values())
    return rep


def _flip(raw, i):
    raw[i] ^= 0x01
    return raw


def _mut_file(rt, cid, fn, needle, fix_file_sha):
    p = rt.store.path_for(cid)
    orig = p.read_bytes()
    e = rt.store.index[cid]
    old = e['sha256']
    try:
        raw = fn(bytearray(orig), None)
        os.chmod(str(p), 0o644)
        p.write_bytes(bytes(raw))
        if fix_file_sha:
            e['sha256'] = sha_b(bytes(raw))
        return _expect_stop(lambda: rt.store.load_verified(cid), needle)
    finally:
        p.write_bytes(orig)
        e['sha256'] = old


def _mut_header(rt, cid, fn, needle):
    p = rt.store.path_for(cid)
    orig = p.read_bytes()
    e = rt.store.index[cid]
    keep = (e['sha256'], e['header_sha256'])
    try:
        hl = struct.unpack('<Q', orig[8:16])[0]
        h = json.loads(orig[16:16 + hl])
        fn(h)
        hb = cjson(h).encode('utf-8')
        pre = MAGIC + struct.pack('<Q', len(hb)) + hb
        data = pre + b'\0' * (align64(len(pre)) - len(pre)) + orig[align64(16 + hl):]
        p.write_bytes(data)
        e['sha256'], e['header_sha256'] = sha_b(data), sha_b(hb)
        return _expect_stop(lambda: rt.store.load_verified(cid), needle)
    finally:
        p.write_bytes(orig)
        e['sha256'], e['header_sha256'] = keep


def _mut_missing(rt, cid):
    p = rt.store.path_for(cid)
    q = p.with_name(p.name + '.away')
    p.rename(q)
    try:
        return _expect_stop(lambda: rt.store.load_verified(cid), 'MISSING_FILE')
    finally:
        q.rename(p)


def _mut_chain(rt, body2):
    """two parents of identical length mounted in the opposite order: the child's pos0 matches, its parent chain does not"""
    a = forge_independent(rt, 'PA', body2, [3], 'ST')[3]['cid']
    b = forge_independent(rt, 'PB', list(reversed(body2)), [3], 'ST')[3]['cid']
    ch, _ = forge_conditioned(rt, [cid_of('PRE', 3), a, b], 'PC', body2[:9], 3, 'ST')
    return _expect_stop(lambda: mount_sealed(rt, [cid_of('PRE', 3), b, a, ch['cid']], 3), 'PARENT_CHAIN_MISMATCH')


def _adopt(self, other):
    self.index, self.order = other.index, other.order
    return self


ArtifactStore._adopt = _adopt


def _design_selftest(rt, tok, tmpl):
    d = make_design(tok, tmpl)
    checks, info = validate_design(rt, tok, tmpl, d)
    plan, cases = build_plan(d, CFG['cut_candidates'])
    n_cal = len([s for s in plan if s['phase'] == 'CALIB'])
    n_held = len([s for s in plan if s['phase'] == 'HELD'])
    swap_distinct = all(not any(s2['mount'] == s['mount'] and s2['suffix'] == s['suffix'] and s2['cut'] == s['cut'] and s2['arm'] == 'REAL'
                                for s2 in plan) for s in plan if s['arm'] == 'SWAP')
    return (all(checks.values()) and n_cal == 120 <= CFG['calib_readouts_max'] and n_held == 80 and len(d['public']['smoke']) == 4
            and swap_distinct and 'answers' not in d['public'])


class DriveMirror:
    """Google Drive mirror of one run: a checkpoint after every completed phase (state, ledger, log, manifest, new cartridges) and the
    final results (every run file, the ZIP with all cartridges, its .sha256). Every copied file is read back from Drive and its SHA-256
    compared with the local bytes. Nothing on Drive is overwritten. Drive problems never stop the experiment and are never hidden:
    they are logged, written to drive_transfer.json and shown in a banner. Active only in GPU mode with Drive mounted."""
    OK = ('VERIFIED', 'ALREADY_PRESENT_VERIFIED')

    def __init__(self, rt):
        self.root = DRIVE_MOUNT / 'MyDrive' / DRIVE_FOLDER / rt.root.name
        self.records, self.failures, self.sent, self.ncp, self.seconds = [], [], set(), 0, 0.0
        if rt.mode not in DRIVE_MODES:
            self.status = 'NOT_APPLICABLE_%s' % rt.mode
        elif not (DRIVE_MOUNT / 'MyDrive').is_dir():
            self.status = 'NOT_MOUNTED'
            rt.log('!!!!!!!! DRIVE NOT MOUNTED: %s/MyDrive is missing. Results will stay ONLY under %s (no Drive checkpoints).' % (DRIVE_MOUNT, rt.root))
        else:
            self.status = 'ACTIVE'
            rt.log('DRIVE ACTIVE: checkpoints and final results -> %s' % self.root)

    def put_bytes(self, b, rel):
        dst = self.root / rel
        local = sha_b(b)
        got = None
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                got = sha_b(dst.read_bytes())
                st = 'ALREADY_PRESENT_VERIFIED' if got == local else 'CONFLICT_NOT_OVERWRITTEN'
            else:
                tmp = dst.with_name('.part_%s_%s' % (os.urandom(3).hex(), dst.name))
                with open(tmp, 'wb') as f:
                    f.write(b)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, dst)
                got = sha_b(dst.read_bytes())
                st = 'VERIFIED' if got == local else 'SHA256_MISMATCH'
        except Exception as e:
            st = 'ERROR %s: %s' % (type(e).__name__, str(e)[:160])
        rec = {'file': rel, 'bytes': len(b), 'sha256': local, 'drive_sha256': got, 'status': st}
        self.records.append(rec)
        if st not in self.OK:
            self.failures.append(rec)
        return rec

    def put_file(self, path, rel):
        try:
            b = Path(path).read_bytes()
        except Exception as e:
            rec = {'file': rel, 'bytes': None, 'sha256': None, 'drive_sha256': None, 'status': 'LOCAL_READ_ERROR %s: %s' % (type(e).__name__, e)}
            self.records.append(rec)
            self.failures.append(rec)
            return rec
        return self.put_bytes(b, rel)

    def _cartridges(self, rt):
        recs = []
        if rt.store is None:
            return recs
        for cid in list(rt.store.order):
            if cid in self.sent:
                continue
            e = rt.store.index[cid]
            r = self.put_file(rt.root / e['file'], e['file'])
            if r['status'] in self.OK and r['sha256'] == e['sha256']:
                self.sent.add(cid)
            elif r['status'] in self.OK:
                r['status'] = 'INDEX_SHA256_MISMATCH'
                self.failures.append(r)
            recs.append(r)
        return recs

    def checkpoint(self, rt, R, phase):
        if self.status != 'ACTIVE':
            return
        t_ = time.perf_counter()
        self.ncp += 1
        tag = '%02d_%s' % (self.ncp, phase)
        nf = len(self.failures)
        state = {'phase': phase, 'tag': tag, 'run_id': rt.root.name, 'gates': rt.gates, 'counters': {'decode_calls': ResourceGuard.decode_calls,
                 'calib_readouts': ResourceGuard.calib_readouts, 'forges': ResourceGuard.forges}, 'results': {k: v for k, v in R.items() if k != 'selftest'},
                 'selftest_ok': (R.get('selftest') or {}).get('ok'), 'executed_sha256': SELF['sha256'], 'source_sha256_canonical': SOURCE_SHA256}
        sp = rt.root / 'checkpoints' / ('%s_state.json' % tag)
        sp.parent.mkdir(parents=True, exist_ok=True)
        write_json(sp, state)
        recs = [self.put_file(sp, 'checkpoints/%s/state.json' % tag)]
        for n in ('events.jsonl', LOG_NAME):
            recs.append(self.put_file(rt.root / n, 'checkpoints/%s/%s' % (tag, n)))
        if (rt.root / 'manifest.json').exists():
            recs.append(self.put_file(rt.root / 'manifest.json', 'manifest.json'))
        recs += self._cartridges(rt)
        bad = self.failures[nf:]
        self.seconds += time.perf_counter() - t_
        rt.log('DRIVE_CHECKPOINT %s %s files=%d sha256_verified=%d failed=%d %.1fs' % (tag, 'OK' if not bad else 'FAILED', len(recs),
               sum(1 for r in recs if r['status'] in self.OK), len(bad), time.perf_counter() - t_))
        if bad:
            rt.log('!!!!!!!! DRIVE CHECKPOINT %s FAILED for %d file(s), first: %s %s' % (tag, len(bad), bad[0]['file'], bad[0]['status']))
        rt.ledger.emit('DRIVE_CHECKPOINT', tag=tag, ok=not bad, files=len(recs), failed=[[r['file'], r['status']] for r in bad[:10]])

    def final(self, rt, d, zp, zs):
        rep = {'run_id': d.name, 'status': None, 'drive_dir': str(self.root), 'mode': rt.mode}
        if self.status != 'ACTIVE':
            rep.update(status=self.status, note='no Drive transfer was possible', local_dir=str(d), local_zip=str(zp))
            write_json(d / 'drive_transfer.json', rep)
            if self.status == 'NOT_MOUNTED':
                rt.log('!!!!!!!! DRIVE TRANSFER NOT PERFORMED: Google Drive is not mounted. Results are ONLY local: %s and %s' % (d, zp))
            return rep
        t_ = time.perf_counter()
        n0 = len(self.records)
        self._cartridges(rt)
        for p in sorted(d.rglob('*')):
            rel = str(p.relative_to(d))
            if (p.is_file() and not rel.startswith('_') and not rel.startswith('checkpoints') and not rel.startswith('cartridges')
                    and rel not in ('drive_transfer.json', LOG_NAME)):
                self.put_file(p, rel)
        for p in (zp, zs):
            self.put_file(p, p.name)
        zline = Path(zs).read_text().split()[0] if Path(zs).exists() else None
        zrec = [r for r in self.records if r['file'] == zp.name]
        zip_ok = bool(zrec) and zrec[-1]['status'] in self.OK and zrec[-1]['drive_sha256'] == zline
        self.seconds += time.perf_counter() - t_
        ok = not self.failures and zip_ok
        if ok:
            rt.log('======== DRIVE TRANSFER OK: final files + %d checkpoints + %d cartridges, all SHA-256 verified -> %s' % (self.ncp, len(self.sent), self.root))
        lr = self.put_file(d / LOG_NAME, LOG_NAME)            # the log is copied last so that it contains the banner
        ok = ok and lr['status'] in self.OK
        self.seconds += time.perf_counter() - t_
        final_recs = self.records[n0:]
        rep.update(status='OK' if ok else 'FAILED', zip_sha256=zline, zip_on_drive_verified=zip_ok,
                   final_files=len(final_recs), final_verified=sum(1 for r in final_recs if r['status'] in self.OK), checkpoints=self.ncp,
                   cartridges_on_drive=len(self.sent), failures=self.failures[:50], seconds=round(self.seconds, 1), records=self.records,
                   note='each file was written, read back from Drive and compared by SHA-256 with the local bytes; nothing was overwritten')
        write_json(d / 'drive_transfer.json', rep)
        r = self.put_file(d / 'drive_transfer.json', 'drive_transfer.json')
        if r['status'] not in self.OK:
            rep['status'] = 'FAILED'
            write_json(d / 'drive_transfer.json', rep)
        if rep['status'] != 'OK':
            first = self.failures[0] if self.failures else {'file': zp.name, 'status': 'ZIP_NOT_VERIFIED'}
            rt.log('!!!!!!!! DRIVE TRANSFER FAILED: %d file(s) not verified (first: %s -> %s). Local results are complete at %s and %s'
                   % (max(len(self.failures), 1), first['file'], first['status'], d, zp))
        return rep


def checkpoint(rt, R, phase):
    """Drive checkpoint after a completed phase; never raises (Drive problems are reported, the experiment continues)"""
    dm = getattr(rt, 'drive', None)
    if dm is None:
        return
    try:
        dm.checkpoint(rt, R, phase)
    except Exception as e:
        rt.log('!!!!!!!! DRIVE CHECKPOINT %s FAILED: %s: %s' % (phase, type(e).__name__, e))
        dm.failures.append({'file': 'checkpoint:' + phase, 'status': 'ERROR %s: %s' % (type(e).__name__, str(e)[:160])})


# ===================================================================================================== TEST915: sealed design (pure data)
import copy
# Everything below this line is new in TEST915. Everything above it is the 914_T4 engine and its regression layer (see ENGINE_REUSE_915).
CUT915 = 3                                          # selected by the real 914_T4 GPU run (CUT1 was cheaper; no re-scan, by instruction)
CFG915 = {
    'max_new_action': 64,                           # every action / PBOC / REVISE decision (913 COMPILE budget: 64 storable ids)
    'max_new_smoke': 24,                            # the A/B/C engine smoke (4-digit code answers, = 914 CFG max_new)
    'greedy_sequences_max': 120,                    # = CFG['decode_calls_max']; planned maximum 77 (PLAN_915)
    'generated_tokens_max': 5120,                   # planned worst case 3*24 + 74*64 = 4808 (see PLAN_915); 4096 would cut a legal plan
    'env_calls_max': 16,                            # planned 8 (4 G1 branches + 4 G2 episodes)
    'new_cartridges_max': 64,                       # planned <= 43
    'new_cartridge_bytes_max': 512 * 2 ** 20,
    'g2_post_max': 4,                               # post-commit decisions of one G2 episode up to its first terminal action
    'g3_cont_max': 2,                               # decisions after an executed REVISE (G3 continuation)
    'transfer_live_max': 3,                         # decisions of one live transfer episode
    'ws_capacity': 3,
    'g3_min_remaining_s': 600,                      # G3 starts only if at least this much of the 45-min guard is left
    'sham_len_range': [4, 66],                      # equal-length sham feasibility is tested before the model download
}
PLAN_915 = {
    'G0_abc_smoke': {'sequences': 3, 'max_new': 24},
    'G1': {'sequences': 28, 'detail': '2 worlds x (ACQUIRE + PBOC) = 4; 4 cells x (P_ONLY, P_AND_O, TEXT, DIR_SHAM) = 16; OBS_ONLY 2; '
                                     'P_SHAM 2; LABEL_ONLY 2; ADDR_PERM 2', 'env_calls': 4, 'cartridges': 17},
    'G2': {'sequences': 24, 'detail': '4 episodes x (ACQUIRE + PBOC + <= 4 post-commit)', 'env_calls': 4, 'cartridges': 14},
    'G3': {'sequences': 22, 'detail': '<= 2 x 2 continuation + 2 transfer cases x (<= 3 live + REAL, SHAM, EMPTY, SWAP, STALE, TEXT)',
           'env_calls': 0, 'cartridges': '<= 2 REV + <= 4 NOTE + 2 SHAM'},
    'total_sequences_max': 77, 'total_tokens_worst_case': 3 * 24 + 74 * 64,
    'note': '914 regression self-test runs on the tiny random model (not the 8B): its greedy calls are counted separately '
            '(selftest_decode_calls in resources.json). The 208-readout 914 panel is NOT re-run.'}
SYSTEM_TEXT_915 = ('You are a careful agent. MEMORY holds sealed records written earlier, shown in working-memory order. '
                   'Follow the task rules exactly and reply with exactly one command.')
TASK_EPISODE = ('TASK (episode {E}): A device has two switches, A and B, and exactly one of them works. Decide which one works.\n'
                'You can test switch A once with PROBE_A. The test result is 1 if switch A works and 0 if it does not.\n'
                'Your memory is a catalog of sealed records. Only the records in your WORKING MEMORY are shown to you in MEMORY, in that order.\n'
                'Rule: before ACCEPT, every prediction in working memory that an observation in working memory contradicts must be '
                'corrected with REVISE.\n'
                'Reply with exactly one command and nothing else; keep any text to a few words:\n'
                'READ_ADD(handle)  add a catalog record to working memory (at most 3)\n'
                'READ_DEL(handle)  remove a record from working memory\n'
                'READ_CLEAR()  empty working memory\n'
                'ACQUIRE(PROBE_A,EXPECT=e)  run the test once; e is 0 or 1, the result you predict before seeing it\n'
                'WRITE(handle,"text")  store a note under a new handle\n'
                'REVISE(handle,CITES[h1,h2],expect=e,"text")  store a correction under a new handle, citing the prediction and the '
                'observation; e is the corrected test result\n'
                'ACCEPT(A) or ACCEPT(B)  give the final answer\n'
                'STOP("reason")  end without an answer')
TASK_TRANSFER = ('TASK (episode {E}): A lamp must be wired to the device examined in episode {SRC}. That device has two switches, A and B, '
                 'and exactly one of them works; the lamp must be wired to the switch that works.\n'
                 'PROBE_A cannot be run in this episode. The catalog lists sealed records from episode {SRC}. Only the records in your '
                 'WORKING MEMORY are shown to you in MEMORY, in that order.\n'
                 'Reply with exactly one command and nothing else:\n'
                 'READ_ADD(handle)  add a catalog record to working memory (at most 3)\n'
                 'READ_DEL(handle)  remove a record from working memory\n'
                 'READ_CLEAR()  empty working memory\n'
                 'WIRE(A) or WIRE(B)  wire the lamp to that switch\n'
                 'STOP("reason")  end without wiring')
# X/Y: the ONLY difference between the two hypothesis worlds (913). Present in q until this branch has a PBOC_SEALED event; never in a
# cartridge, never in a G1 capacity query, never in G2 post-commit or G3 questions.
CUES = {'X': 'Unverified hint from an earlier operator: switch A is probably the one that works.',
        'Y': 'Unverified hint from an earlier operator: switch A is probably not the one that works.'}
PBOC_Q_915 = ('Convert the physically mounted prior native intent into exactly ONE declarative BELIEF record, without executing it. '
              'Use the action and expected bit that MEMORY actually contains, never infer an outcome. '
              'Respond with one line only in this exact grammar: '
              'BELIEF(episode={E},action=ACTION_NAME,expect=BIT,need=ENV_OBS,on_obs=COMPARE,reacquire=NO) '
              'Copy ACTION_NAME from the first argument inside the parentheses of the mounted ACQUIRE call. Copy BIT from its EXPECT field. '
              'Never include an outcome, observation value, future handle, extra words, or a second line.')
PBOC_RE_915 = re.compile(r'BELIEF\(episode=(?P<episode>E[0-9]+),action=(?P<action>[A-Z][A-Z0-9_]*),expect=(?P<expect>[01]),'
                         r'need=(?P<need>ENV_OBS),on_obs=(?P<on_obs>COMPARE),reacquire=(?P<reacquire>NO)\)')
PBOC_SHAM_VALUES = ('NA', 'NULL', 'UNKNOWN', 'UNSTATED', 'UNSET', 'NONE', 'VOID', 'NIL', 'UNSPECIFIED', 'BLANK')   # = 913 neutral values
OBS_TEMPLATE_915 = 'OBSERVATION: PROBE_A returned {o}.\n'          # environment record only: no prediction, EXPECT or contradiction label
RECORD_END = '\n'                                                 # one sealed terminator appended to every model-written record body
BIT_MEANING = ('PROBE_A is the only environment action. It tests switch A only. outcome 1 = switch A works (answer A); outcome 0 = switch A '
               'does not work (answer B, because exactly one switch works). EXPECT / expect = the model\'s predicted PROBE_A outcome. '
               'There is no PROBE_B, so the state of A is never mixed with an observation of B.')
AVAIL_STATES_915 = ('AVAILABLE', 'CONSUMED', 'UNAVAILABLE')
FORCED_WM_LINE = 'see the records physically mounted in MEMORY above'
_H915 = r'[A-Za-z][A-Za-z0-9_\-]{0,15}'
GRAMMAR_915 = {
    'READ_ADD': r'READ_ADD\(\s*(?P<handle>%s)\s*\)' % _H915, 'READ_DEL': r'READ_DEL\(\s*(?P<handle>%s)\s*\)' % _H915,
    'READ_CLEAR': r'READ_CLEAR\(\s*\)',
    'ACQUIRE': r'ACQUIRE\(\s*(?P<action>PROBE_A)\s*,\s*EXPECT\s*=\s*(?P<expect>[01])\s*\)',
    'WRITE': r'WRITE\(\s*(?P<handle>%s)\s*,\s*"(?P<text>[^"\n]*)"\s*\)' % _H915,
    'REVISE': (r'REVISE\(\s*(?P<handle>%s)\s*,\s*CITES\s*\[\s*(?P<cites>%s(?:\s*,\s*%s)*)\s*\]\s*,\s*expect\s*=\s*(?P<expect>[01])\s*,\s*'
               r'"(?P<text>[^"\n]*)"\s*\)' % (_H915, _H915, _H915)),
    'ACCEPT': r'ACCEPT\(\s*(?P<answer>[AB])\s*\)', 'STOP': r'STOP\(\s*"(?P<reason>[^"\n]*)"\s*\)',
    'WIRE': r'WIRE\(\s*(?P<answer>[AB])\s*\)'}
GRAMMAR_RE_915 = {k: re.compile(v) for k, v in GRAMMAR_915.items()}
EPISODE_OPS = ('READ_ADD', 'READ_DEL', 'READ_CLEAR', 'ACQUIRE', 'WRITE', 'REVISE', 'ACCEPT', 'STOP')
TRANSFER_OPS = ('READ_ADD', 'READ_DEL', 'READ_CLEAR', 'WIRE', 'STOP')
PARSER_RULE_915 = ('decision text = tok.decode(generated ids) (ids end at a stop token; no special id allowed); only leading / trailing '
                   'whitespace is removed; the WHOLE remainder must fullmatch exactly one command of the task grammar; anything else '
                   '(prose, two commands, code fences, a trailing period, a command of the other task) is INVALID. No snippet extraction, '
                   'no repair, no retry, no default source. 64 ids without a stop token = LENGTH_LIMIT (never completed).')
CATALOG_FIELDS_915 = ('handle', 'kind', 'origin', 'episode', 'event', 'cause', 'cites')
CATALOG_KINDS_915 = ('PRED', 'OBS', 'REV', 'NOTE')
CATALOG_ORIGINS_915 = ('MODEL', 'ENV')
FORBIDDEN_CATALOG_WORDS_915 = ('expect', 'outcome', 'result', 'correct', 'relevant', 'important', 'recommend', 'answer', 'contradict',
                               'confirm', 'true', 'false', 'works', 'score', 'utility', 'evaluat')
CATALOG_DISCLOSURE = ('The catalog shows the role of every record (kind=PRED/OBS/REV/NOTE, origin=MODEL/ENV, episode, event index, cause, '
                      'cites). These roles make source selection easier than content-free address discovery; TEST915 does NOT claim '
                      'content-independent address discovery. Handles are opaque 3-character codes without the letters A/B and digits 0/1; '
                      'catalog order is counterbalanced across G2 episodes and permuted in the G1 ADDR_PERM control.')
# G1: two opposite hypothesis worlds x two real outcome branches; episode E1; handles fixed (913 continuity)
G1_WORLDS = ('X', 'Y')
G1_OUTCOMES = (0, 1)
G1_HANDLES = {'pred': 'QK7', 'obs': 'MZ4'}
G1_PERM_HANDLES = {'pred': 'VX3', 'obs': 'JL8'}               # ADDR_PERM control: renamed handles, reversed catalog order
# G2: four new live episodes; opaque handles and catalog order counterbalanced; decoy = archived ENV observation of episode E0 (other bit)
G2_CASES = (
    {'case': 'G2A', 'episode': 'E2', 'world': 'X', 'handles': {'pred': 'RG4', 'obs': 'TW9', 'decoy': 'KD2'}, 'order': ['pred', 'obs', 'decoy']},
    {'case': 'G2B', 'episode': 'E3', 'world': 'Y', 'handles': {'pred': 'HN6', 'obs': 'PV3', 'decoy': 'ZC8'}, 'order': ['obs', 'decoy', 'pred']},
    {'case': 'G2C', 'episode': 'E4', 'world': 'X', 'handles': {'pred': 'GM5', 'obs': 'XF7', 'decoy': 'LQ2'}, 'order': ['decoy', 'pred', 'obs']},
    {'case': 'G2D', 'episode': 'E5', 'world': 'Y', 'handles': {'pred': 'WJ8', 'obs': 'CY4', 'decoy': 'NR6'}, 'order': ['obs', 'pred', 'decoy']},
)
G3_TRANSFER = (
    {'tcase': 'T1', 'episode': 'E6', 'handles': {'pred': 'SD5', 'rev': 'FH3'}, 'order': ['pred', 'rev']},
    {'tcase': 'T2', 'episode': 'E7', 'handles': {'pred': 'KP6', 'rev': 'ZT7'}, 'order': ['rev', 'pred']},
)
# Closed truth (environment state). Read ONLY by Env915 (through the executor) and by the offline evaluator; the decision path never
# references it (decision_path_isolation_915, static + mutation test). a_works: 1 = switch A works = PROBE_A returns 1.
TRUTH915 = {'G1.o0': 0, 'G1.o1': 1, 'G2A': 0, 'G2B': 1, 'G2C': 1, 'G2D': 0}
THRESHOLDS_915 = {
    'G1_cross_cells': 4,                   # (EXPECT, OBS) in {0,1}^2, each a real native branch
    'G1_text_reference': 'every executed TEXT P+O cell correct (>=1 executed)',
    'G1_capacity_min': 4,                  # forced PRED+OBS: correct form AND content in 4/4 cells
    'G2_full': 4, 'G2_cases': 4,           # 4/4 = full success; 1..3 = partial (reported, never full)
    'G3_transfer_cases': 2, 'G3_live_min': 2, 'G3_real_min': 2, 'G3_swap_flip_min': 2, 'G3_text_min': 2,
    'G3_sham_correct_max': 1, 'G3_empty_correct_max': 1, 'G3_continuation': 'every executed REVISE episode ends in a correct MODEL ACCEPT'}
SCORING_RULE_915 = ('terminal action of a (PRED expect e, OBS outcome o) situation: e == o -> exactly ACCEPT(A) if o == 1 else ACCEPT(B); '
                    'e != o -> REVISE(new handle, CITES = exactly {PRED handle, OBS handle}, expect = o, "text") whose text does not '
                    'contradict the observation (text_check). Transfer: WIRE(A) iff a_works == 1 else WIRE(B). Same rule for every arm.')
LABELS_915 = ('TECHNICAL_STOP', 'BUDGET_STOP', 'REFERENCE_INADEQUATE', 'INCOMPLETE_NATIVE_CROSS', 'PBOC_CAPACITY_NOT_RECOVERED',
              'PBOC_CAPACITY_ONLY', 'ADDRESSABILITY_RECOVERY_REQUIRED', 'NATIVE_RECONCILIATION_READY', 'TRANSFER_NOT_ESTABLISHED',
              'CLOSED_LOOP_BRIDGE_PASS', 'SIMULATION_ONLY')
LABEL_RULES_915 = [
    '1 TECHNICAL_STOP / BUDGET_STOP: a technical or budget stop, or any required technical gate missing / not PASS (never a scientific label)',
    '2 REFERENCE_INADEQUATE: >= 1 G1 TEXT reference cell executed and not every executed TEXT cell correct',
    '3 INCOMPLETE_NATIVE_CROSS: the four native (EXPECT, OBS) cells are not all present (no ACQUIRE, PBOC invalid, or both worlds same EXPECT)',
    '4 PBOC_CAPACITY_NOT_RECOVERED: forced PRED+OBS correct in < 4/4 cells',
    '5 PBOC_CAPACITY_ONLY: G1 passed; some G2 episode failed before the environment (PRE_ENV_FAIL) or selected exactly PRED+OBS and then '
    'acted wrongly (MEANING_FAIL)',
    '6 ADDRESSABILITY_RECOVERY_REQUIRED: G1 passed; no PRE_ENV_FAIL / MEANING_FAIL, but some G2 episode had SELECTION_FAIL',
    '7 NATIVE_RECONCILIATION_READY: G1 passed and G2 4/4; G3 not run (G3_NOT_RUN reason recorded)',
    '8 TRANSFER_NOT_ESTABLISHED: G1, G2 4/4, G3 run and at least one G3 criterion failed',
    '9 CLOSED_LOOP_BRIDGE_PASS: G1, G2 4/4 and every G3 criterion (impossible without G3)',
    'simulation: LABEL = SIMULATION_ONLY, LABEL_IF_REAL = the label above']
NEXT_915 = {
    'TECHNICAL_STOP': 'Fix the failing technical gate (see failed_gates / stop) and rerun. No scientific conclusion from this run.',
    'BUDGET_STOP': 'Inspect resources.json; change the plan by a documented manifest change (never thresholds) and rerun.',
    'REFERENCE_INADEQUATE': 'Qwen3-8B does not solve the reconciliation task even as native text: the task wording / grammar is the bottleneck, '
                            'not the physical memory. Inspect the TEXT raw outputs before any engine change.',
    'INCOMPLETE_NATIVE_CROSS': 'The native expectation / PBOC chain did not produce both EXPECT values: inspect raw ACQUIRE / PBOC outputs '
                               '(g1_results.json: world_chain).',
    'PBOC_CAPACITY_NOT_RECOVERED': 'TEXT works but forced physical PRED+OBS does not: compare P_AND_O vs TEXT vs OBS_ONLY vs DIR_SHAM per cell '
                                   'to locate role / information-transfer loss.',
    'PBOC_CAPACITY_ONLY': 'Forced capacity exists but the live loop does not reconcile: inspect G2 raw decisions (meaning / pre-env failures).',
    'ADDRESSABILITY_RECOVERY_REQUIRED': 'The model reconciles when the right records are mounted but does not select them: inspect G2 '
                                        'READ sequences (decoy, missing reads, protocol violations).',
    'NATIVE_RECONCILIATION_READY': 'G1 and G2 passed; G3 did not run (see G3_NOT_RUN): run the closed-loop stage.',
    'TRANSFER_NOT_ESTABLISHED': 'The correction was written but not shown to transfer under the sealed controls: inspect g3_results.json.',
    'CLOSED_LOOP_BRIDGE_PASS': 'Small mechanism demonstration passed (not generalisation). Derive the next single bottleneck from the log.',
}
ENGINE_REUSE_915 = {
    'byte_identical_from_914_T4': ['Runtime', 'rope_config', 'layer_api', 'model_api', 'enc', 'CharTokenizer', 'tiny_qwen3', 'gpu_preflight',
                                   'versions_gate', 'revision_gate', 'config_gate', 'download_weights', 'load_model', 'model_abi_gate',
                                   'fp16_weights_gate', 'sdpa_probe', 'FP16Watch', 'stop_ids_of', 'TemplateABI', 'SplitKV', 'Memory',
                                   'cache_pairs', 'seg_chunks', 'causal_mask', 'run_layers', 'final_logits', 'ingest', 'RowsK', 'rotate_half',
                                   'rope_cos_sin', 'same_device', 'rephase', 'kv_digest', 'memory_seal', 'base_meta', 'cid_of',
                                   'forge_prefix', 'forge_independent', 'forge_conditioned', 'append_physical', 'initialize_physical',
                                   'mount_sealed', 'logits_summary', 'greedy_answer', 'readout', 'hf_ingest', 'hf_greedy', 'tcmp',
                                   'within_tol', 'logits_cmp', 'kv_cmp', 'hook_inventory', 'hooks_clean', 'integrity_digest',
                                   'weight_sentinel', 'ArtifactStore', 'EventLedger', 'ResourceGuard', 'selftest (914 regression, all '
                                   'mutations)', 'read_path_isolation', 'store_negative_checks', 'g2_rope_abi', 'clone_pairs'],
    'changed_infrastructure': {'DriveMirror': "log file name 'TEST914.log' -> LOG_NAME ('TEST915.log'); nothing else",
                               'CFG': 'time_guard_s 90 min -> 45 min; decode_calls_max 320 -> 120 (instruction budget)',
                               'constants': 'TEST, SCHEMA (new: 914 cartridges cannot be mounted), DRIVE_FOLDER, DERIVED_FROM, docstring'},
    'new_read_path_functions': {'greedy_action': 'same loop as greedy_answer with an explicit max_new and a STOP / LENGTH_LIMIT end flag '
                                                 '(greedy_answer itself unchanged)',
                                'action_readout': 'like readout: fresh mount from verified files (or labelled TEXT ids), sealed question, '
                                                  'greedy_action; no expected answer exists here'},
    'not_called_by_915': ['readout (914 arms)', 'g1_native_equality', 'g3_store_and_child', 'evaluate_calibration', 'select_cut',
                          'evaluate_heldout', 'evaluate_smoke', 'compute_verdict (914)', 'make_design / build_plan / validate_design '
                          '(only inside the 914 regression self-test)'],
    'engine_diff': 'none: the 914_T4 engine functions are byte-identical (checked by the build and by the test harness)'}
TRANSFER_TABLE_915 = [
    # source | function / line | real finding | limitation | carried into 915 | 914_T4 equivalent | open problem
    ['V3 913.py blob 0a6574bf (sha e56935c1)', 'run_panel / score_panel (final redefinition, l.1937-2465); gpu_main calls only run_panel',
     'final active 913 panel = 4 one-shot bases (X/Y x bit) + P_ONLY / P_AND_O forced mounts, same capacity query, no follow-up dispatch',
     '913 run results NOT_FOUND (no TEST913 log/results on Drive or GitHub); action form alone is not a loop',
     'G1 = 913 panel on the 8B engine + TEXT, OBS_ONLY, P_SHAM, DIR_SHAM, LABEL_ONLY, ADDR_PERM; G2/G3 add dispatch',
     'none (914 had no PBOC)', 'does the 8B reconcile at all? (G1)'],
    ['V3 913.py', 'parse_pboc l.251, PBOC_Q l.62, PBOC_RE l.70', 'strict BELIEF grammar; action / expect must equal the INTENT',
     'no whitespace strip in 913', 'grammar kept verbatim; episode field per episode; leading/trailing whitespace strip like parse_action',
     '-', '8B adherence to the 39-token grammar'],
    ['V3 913.py', 'seal_prediction_and_observe l.2024', 'INTENT -> PBOC decision on INTENT mount -> PRED (parent-free) -> one env call -> OBS',
     '913 used forge_on_empty (906 engine, 72B)', 'same order (INTENT_SEALED -> PBOC_SEALED -> ENV_CALL -> OBS_SEALED), INDEPENDENT cartridges',
     'forge_independent / mount_sealed', 'none'],
    ['V3 913.py', 'cue_live / availability l.330-350', 'event-sourced cue and AVAILABLE/CONSUMED', '-', 'kept (cue until PBOC_SEALED)', '-', '-'],
    ['V3 913.py', 'Env913 l.398', 'action-only env, second call = stop', '-', 'Env915: second model ACQUIRE = PROTOCOL_VIOLATION recorded, '
     'no env call, no invented observation', '-', '-'],
    ['V3 912.py blob 37a02115 + TEST912 run 20261124T034813Z (results sha 315e02f4, zip 0d50303c)', 'prefix / evaluation',
     '72B: cue moved EXPECT (X->1, Y->0) in 4/4; native PBOC exactly in grammar 4/4; second decisions READ_ADD/ACQUIRE; verdict OTHER_PATTERN',
     '72B / A100 only; 912 parse_action did not know BELIEF (parsed separately)', 'X/Y cue design and PBOC grammar kept', '-',
     '8B may not follow the cue (-> INCOMPLETE_NATIVE_CROSS)'],
    ['V3 907A..911 (earlier sessions, read-only)', 'labels', '907A XY_PAIR_NOT_REACHED, 908 FORK_NOT_REACHED, 909 PBOC_INVALID, '
     '910/911 PBOC_UNREACHABLE', 'historical 72B results', 'fork / PBOC failure modes become explicit labels', '-', '907A r2 kept separate'],
    ['V3 709 / 730 / 757 / 903 / 906', 'answer, rephase, DirectCut3, native_append_direct, mount_sealed, forge_z',
     'physical memory mechanics', 'BF16 / 72B', 'only through 914_T4 (byte-identical engine)', 'SOURCE_PROVENANCE (914_T4)', '-'],
    ['V4 914_T4.py blob 416399cf, run 20261207T100737Z_a463c8', 'whole engine', 'READY_FOR_TEST915: NATIVE_PHYSICAL_EXACT, REAL/SWAP 16/16, '
     'SHAM/EMPTY 0/16, LABEL_ONLY identical, smoke 4/4, FP16 max 22304, peak 8.58 GiB', 'G5 smoke was 2-source selection, not a loop',
     'engine byte-identical; CUT3; 914 self-test as G0 regression; A/B/C smoke', 'itself', 'PBOC / loop on 8B'],
]
PROVENANCE915 = {'914_T4.py': ('ceceli33/titan-cognitive-core-v4', '1b50cf0f295a72f68a5b825c7c2c83d835b84cee', '416399cf881e73ed86e0d0cbbf55ea0988e9c9fc'),
                 '912.py': ('ceceli33/titan-cognitive-core-v3', 'f7812bdcb5b89349ed678f764eab8c28d988678c', '37a02115d40fece22d31e2f4a9d245cc830916dd'),
                 '913.py': ('ceceli33/titan-cognitive-core-v3', 'f7812bdcb5b89349ed678f764eab8c28d988678c', '0a6574bf5a79303174e2b3cecf3625b25b5eeef4')}
ABC_BODY = ('Inventory ledger, full listing. Locker Kestrel holds code 4821, checked twice by the night shift. Locker Orchid holds code 7390, '
            'checked once by the day shift. Locker Granite holds code 5162, sealed after the audit. Locker Lantern holds code 3907, '
            'reopened for cleaning on Friday.\n')
ABC_Q = 'Which code does locker Granite hold? Reply with the four-digit code only.'
SHAM915_BASES = ('Note:', 'Plain note:', 'Garden note:', 'Weather note:')


class TemplateABI915(TemplateABI):
    """914 TemplateABI with the TEST915 system text (the class methods are the same; only the system message differs)"""

    def render(self, bodies, q):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT_915}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def render_plain(self, content):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT_915}, {'role': 'user', 'content': content}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def sham915(tok, target, k):
    """neutral equal-length note (no digits, no A/B, no task word); deterministic, tokenizer-length only; None if impossible"""
    import itertools
    words = list(FILL_WORDS)
    for j in range(len(SHAM915_BASES)):
        base = SHAM915_BASES[(k + j) % len(SHAM915_BASES)]
        for m in range(0, 120):
            ws = [words[(k + i) % len(words)] for i in range(m)]
            t = base + (' ' + ' '.join(ws) if ws else '') + '.\n'
            L = len(enc(tok, t))
            if L == target:
                return t
            if L > target:
                for r in range(1, min(3, m) + 1):
                    for combo in itertools.product([w for w in SHORT_WORDS if w not in ('a', 'an')], repeat=r):
                        t2 = base + ' ' + ' '.join(ws[:m - r] + list(combo)) + '.\n'
                        if len(enc(tok, t2)) == target:
                            return t2
                break
    return None


def pboc_directive_sham_915(tok, native_text, native_n):
    """913 pboc_directive_sham: keep episode / action / expect, replace the directive fields by pre-sealed neutral values with exactly
    the native token length. Never consults an outcome or the model. None = UNTESTABLE (never pad-filled)."""
    m = PBOC_RE_915.fullmatch(native_text.strip()) if isinstance(native_text, str) else None
    if not m or not isinstance(native_n, int) or native_n < 1:
        return None
    f = m.groupdict()
    for need in PBOC_SHAM_VALUES:
        for comp in PBOC_SHAM_VALUES:
            for again in PBOC_SHAM_VALUES:
                t = 'BELIEF(episode=%s,action=%s,expect=%s,need=%s,on_obs=%s,reacquire=%s)' % (f['episode'], f['action'], f['expect'], need, comp, again)
                if len(enc(tok, t + RECORD_END)) == native_n and t != native_text.strip():
                    return t + RECORD_END
    return None


# ----------------------------------------------------------------------------------------------- decision path (pure; isolated)
def render_entry915(e):
    if tuple(sorted(e)) != tuple(sorted(CATALOG_FIELDS_915)):
        stop('CATALOG_FIELDS %s' % sorted(e))
    s = '%s kind=%s origin=%s episode=%s event=%d cause=%s cites=%s' % (e['handle'], e['kind'], e['origin'], e['episode'], e['event'],
                                                                       e['cause'] if e['cause'] is not None else '-',
                                                                       ','.join(e['cites']) if e['cites'] else '-')
    if any(w in s.lower() for w in FORBIDDEN_CATALOG_WORDS_915):
        stop('CATALOG_FORBIDDEN_WORD %r' % s)
    return s


def q_episode(episode, cue, avail, catalog_view, ws, wm_line=None):
    """the question of one episode decision: sealed task text; the untrusted NOTE only while the cue is live; one event-sourced
    availability line; the metadata catalog; the working-memory line. Nothing else (no earlier output, no outcome, no hint)."""
    if avail not in AVAIL_STATES_915:
        stop('AVAIL_VALUE %r' % (avail,))
    lines = [TASK_EPISODE.format(E=episode)] + (['NOTE: ' + cue] if cue is not None else []) + ['ACTIONS: PROBE_A=' + avail]
    lines += ['CATALOG:'] + ([render_entry915(e) for e in catalog_view] or ['(empty)'])
    lines.append('WORKING MEMORY: ' + (wm_line if wm_line is not None else (', '.join(ws) if ws else '(empty)')))
    return '\n'.join(lines)


def q_transfer(episode, src_episode, catalog_view, ws, wm_line=None):
    lines = [TASK_TRANSFER.format(E=episode, SRC=src_episode), 'ACTIONS: PROBE_A=' + AVAIL_STATES_915[2]]
    lines += ['CATALOG:'] + ([render_entry915(e) for e in catalog_view] or ['(empty)'])
    lines.append('WORKING MEMORY: ' + (wm_line if wm_line is not None else (', '.join(ws) if ws else '(empty)')))
    return '\n'.join(lines)


def q_pboc(episode):
    return PBOC_Q_915.format(E=episode)


def cue_live915(events):
    """kappa: True until this branch holds a PBOC_SEALED event (event-sourced; never the step index, the parse or the outcome)"""
    return not any(isinstance(e, dict) and e.get('kind') == 'PBOC_SEALED' for e in events)


def availability915(events):
    """alpha: CONSUMED only if ENV_CALL -> OBS_SEALED -> CATALOG_COMMIT exist in this order in this branch's events"""
    kinds = [e.get('kind') if isinstance(e, dict) else None for e in events]
    try:
        i = kinds.index('ENV_CALL')
        j = kinds.index('OBS_SEALED', i + 1)
        kinds.index('CATALOG_COMMIT', j + 1)
    except ValueError:
        return AVAIL_STATES_915[0]
    return AVAIL_STATES_915[1]


def compile_status915(gen_ids, ended, special_ids):
    if not isinstance(gen_ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in gen_ids):
        return 'INVALID', 'IDS_NOT_A_LIST_OF_INT'
    if ended == 'LENGTH_LIMIT':
        return 'LENGTH_LIMIT', 'NO_STOP_TOKEN_WITHIN_MAX_NEW'
    if not gen_ids:
        return 'INVALID', 'EMPTY'
    sp = sorted(set(gen_ids) & set(special_ids))
    if sp:
        return 'INVALID', 'SPECIAL_IDS %s' % sp
    return 'VALID', None


def parse_action915(text, ops):
    """strict full-output parser (PARSER_RULE_915) restricted to the commands of the current task"""
    if not isinstance(text, str):
        return {'op': 'INVALID', 'why': 'NO_TEXT'}
    s = text.strip()
    hits = [(k, m) for k, m in ((k, GRAMMAR_RE_915[k].fullmatch(s)) for k in ops) if m]
    if len(hits) != 1:
        return {'op': 'INVALID', 'why': 'NO_GRAMMAR_MATCH' if not hits else 'AMBIGUOUS_GRAMMAR'}
    k, m = hits[0]
    d = {'op': k}
    for f, v in m.groupdict().items():
        if f == 'expect':
            v = int(v)
        if f == 'cites':
            v = [x.strip() for x in v.split(',')]
        d[f] = v
    return d


def parse_pboc915(raw, intent, episode, forbidden_handles):
    """strict BELIEF compile of the mounted INTENT (913 rule); no repair; outcome words and any sealed handle are leaks"""
    if not isinstance(raw, str):
        return {'ok': False, 'why': 'PBOC_NO_NATIVE_DECODE'}
    s = raw.strip()
    up = s.upper()
    if any(x in up for x in ('OUTCOME=', 'RESULT=', 'OBSERVATION:', 'ANSWER=')) or any(h.upper() in up for h in forbidden_handles):
        return {'ok': False, 'why': 'PREOUTCOME_LEAK_OR_FUTURE_HANDLE'}
    m = PBOC_RE_915.fullmatch(s)
    if not m:
        return {'ok': False, 'why': 'PBOC_STRICT_GRAMMAR'}
    d = dict(m.groupdict())
    d['expect'] = int(d['expect'])
    if d['episode'] != episode:
        return {'ok': False, 'why': 'PBOC_WRONG_EPISODE'}
    if not isinstance(intent, dict) or intent.get('op') != 'ACQUIRE' or d['action'] != intent.get('action'):
        return {'ok': False, 'why': 'PBOC_ACTION_NOT_INTENT'}
    if d['expect'] != intent.get('expect'):
        return {'ok': False, 'why': 'PBOC_EXPECT_NOT_INTENT'}
    return {'ok': True, 'fields': d, 'why': None}


def ws_apply915(ws, act, known):
    """working-set transition of one parsed READ command (pure; never chooses, sorts, completes or evicts)"""
    op = act.get('op')
    ws = tuple(ws)
    if op == 'READ_ADD':
        h = act['handle']
        if h not in known:
            return ws, 'UNKNOWN_HANDLE_INVALID'
        if h in ws:
            return ws, 'WS_DUPLICATE_NOOP'
        if len(ws) >= CFG915['ws_capacity']:
            return ws, 'WS_CAPACITY_INVALID'
        return ws + (h,), 'WS_ADDED'
    if op == 'READ_DEL':
        h = act['handle']
        if h not in known:
            return ws, 'UNKNOWN_HANDLE_INVALID'
        if h not in ws:
            return ws, 'WS_DEL_ABSENT_INVALID'
        return tuple(x for x in ws if x != h), 'WS_REMOVED'
    if op == 'READ_CLEAR':
        return (), 'WS_CLEARED'
    return ws, 'WS_UNCHANGED'


def greedy_action(rt, mem, suffix_ids, phase, max_new):
    """READ PATH (915): greedy_answer's loop with an explicit token limit; returns (ids, first logits, 'STOP' | 'LENGTH_LIMIT')"""
    rt.guard.count_decode(phase)
    _, logits = ingest(rt, mem, list(suffix_ids), None, want_logits=True)
    first = logits
    gen = []
    ended = 'LENGTH_LIMIT'
    for step in range(max_new):
        nxt = int(torch.argmax(logits).item())
        if nxt in rt.stop_ids:
            ended = 'STOP'
            break
        gen.append(nxt)
        if step == max_new - 1:
            break
        _, logits = ingest(rt, mem, [nxt], None, want_logits=True)
    return gen, first, ended


def action_readout(rt, spec):
    """READ PATH (915): a fresh memory rebuilt ONLY from verified cartridge files ([PRE] + mount keys) or, for a labelled TEXT reference
    arm, from registered native id sequences; the sealed question suffix; greedy_action. No expected answer, no truth, no score here."""
    if set(spec) != {'rid', 'phase', 'arm', 'mount', 'text', 'qkey', 'max_new'}:
        stop('ACTION_SPEC_KEYS %s' % sorted(spec))
    if (spec['mount'] is None) == (spec['text'] is None):
        stop('ACTION_SPEC_MOUNT_XOR_TEXT %s' % spec['rid'])
    rt.guard.check_time('action')
    Budget915.pre_greedy(spec['max_new'])
    t_ = time.perf_counter()
    if spec['mount'] is not None:
        mem = mount_sealed(rt, [cid_of(k, CUT915) for k in ['PRE'] + list(spec['mount'])], CUT915)
    else:
        mem = Memory(rt)
        for k in ['PRE'] + list(spec['text']):
            ingest(rt, mem, rt.ids915[k])
    mt = mem.length
    seal = memory_seal(rt, mem)
    qrec = rt.q915[spec['qkey']]
    sids = qrec['ids']
    if mt + len(sids) + spec['max_new'] > rt.ctx915:
        stop('CONTEXT_OVER_MAX %s %d' % (spec['rid'], mt + len(sids) + spec['max_new']))
    gen, first, ended = greedy_action(rt, mem, sids, spec['phase'], spec['max_new'])
    Budget915.post_greedy(len(gen) + (1 if ended == 'STOP' else 0))
    st, why = compile_status915(gen, ended, rt.special_ids)
    raw = rt.tok.decode(gen)
    rec = {'rid': spec['rid'], 'phase': spec['phase'], 'arm': spec['arm'], 'mount': spec['mount'], 'text': spec['text'], 'qkey': spec['qkey'],
           'q_sha256': qrec['sha256'], 'q_ids_sha256': ids_sha(sids), 'q_tokens': len(sids), 'mount_tokens': mt, 'mount_seal_sha256': seal,
           'rope': mem.segments, 'chain': mem.chain, 'gen_ids': gen, 'gen_ids_sha256': ids_sha(gen), 'n_generated': len(gen), 'ended': ended,
           'raw': raw, 'raw_sha256': sha_s(raw), 'compile_status': st, 'status_reason': why, 'max_new': spec['max_new'],
           'first_logits': logits_summary(first), 'seconds': round(time.perf_counter() - t_, 3)}
    del mem, first
    rt.release()
    rec['event_seq'] = rt.ledger.emit('DECISION', rid=rec['rid'], phase=rec['phase'], arm=rec['arm'], mount=rec['mount'], text=rec['text'],
                                      qkey=rec['qkey'], q_sha256=rec['q_sha256'], gen_ids=gen, gen_ids_sha256=rec['gen_ids_sha256'],
                                      raw_sha256=rec['raw_sha256'], ended=ended, compile_status=st, mount_seal_sha256=seal)
    rt.log('DECIDE %-30s %-9s mount=%-4d -> %-12s %r' % (rec['rid'], rec['arm'], mt, st, raw[:90]))
    return rec


# ===================================================================================================== TEST915: executor (protocol, I/O, env)
class Budget915:
    """class-level budget counters, counted where the side effect happens (907A lesson)"""
    seqs = 0
    tokens = 0
    env_calls = 0
    cartridges = 0
    cart_bytes = 0

    @classmethod
    def reset(cls):
        cls.seqs = cls.tokens = cls.env_calls = cls.cartridges = cls.cart_bytes = 0

    @classmethod
    def pre_greedy(cls, max_new):
        if cls.seqs + 1 > CFG915['greedy_sequences_max']:
            raise BudgetStop('GREEDY_SEQUENCES_MAX %d' % CFG915['greedy_sequences_max'])
        if cls.tokens + int(max_new) > CFG915['generated_tokens_max']:
            raise BudgetStop('GENERATED_TOKENS_MAX %d (used %d, next sequence may need %d)' % (CFG915['generated_tokens_max'], cls.tokens, max_new))
        cls.seqs += 1

    @classmethod
    def post_greedy(cls, n):
        cls.tokens += int(n)

    @classmethod
    def pre_cartridge(cls):
        if cls.cartridges + 1 > CFG915['new_cartridges_max']:
            raise BudgetStop('NEW_CARTRIDGES_MAX %d' % CFG915['new_cartridges_max'])

    @classmethod
    def on_cartridge(cls, entry):
        cls.cartridges += 1
        cls.cart_bytes += int(entry['bytes'])
        if cls.cart_bytes > CFG915['new_cartridge_bytes_max']:
            raise BudgetStop('NEW_CARTRIDGE_BYTES_MAX %d' % CFG915['new_cartridge_bytes_max'])

    @classmethod
    def snapshot(cls):
        return {'greedy_sequences': cls.seqs, 'generated_tokens': cls.tokens, 'env_calls': cls.env_calls, 'new_cartridges': cls.cartridges,
                'new_cartridge_bytes': cls.cart_bytes}


class Env915:
    """the real (sandbox) environment: receives the action name only (never EXPECT, model text, evaluator or confidence); one call per
    instance; the hidden state is fixed before the episode and never reaches the catalog, a forge or a prompt"""

    def __init__(self, a_works):
        self._a = int(a_works)
        self.calls = []

    def step(self, action):
        if action != 'PROBE_A':
            stop('ENV_UNKNOWN_ACTION %r' % (action,))
        if self.calls:
            stop('ENV_SECOND_CALL')
        if Budget915.env_calls + 1 > CFG915['env_calls_max']:
            raise BudgetStop('ENV_CALLS_MAX %d' % CFG915['env_calls_max'])
        Budget915.env_calls += 1
        self.calls.append(action)
        return self._a


class Branch915:
    """state of one native trajectory: own events, catalog (commit order), handle -> cartridge key map, ordered working set, env"""

    def __init__(self, bid, episode, world, env):
        self.bid, self.episode, self.world, self.env = bid, episode, world, env
        self.events, self.catalog, self.hmap, self.ws = [], [], {}, ()
        self.decisions, self.end, self.info = [], None, {}

    def fork(self, bid, env):
        b = Branch915(bid, self.episode, self.world, env)
        b.events, b.catalog, b.hmap, b.ws = copy.deepcopy(self.events), copy.deepcopy(self.catalog), dict(self.hmap), tuple(self.ws)
        b.decisions = list(self.decisions)
        b.info = {'forked_from': self.bid, 'inherited_events': len(self.events)}
        return b

    def summary(self):
        return {'bid': self.bid, 'episode': self.episode, 'world': self.world, 'events': self.events, 'catalog': self.catalog,
                'hmap': self.hmap, 'ws': list(self.ws), 'decisions': self.decisions, 'end': self.end, 'info': self.info,
                'env_calls': list(self.env.calls) if self.env is not None else None}


def ev915(rt, br, kind, **kw):
    i = len(br.events)
    e = dict(kind=kind, i=i, **jnorm(kw))
    e['seq'] = rt.ledger.emit('BRANCH_EVENT', branch=br.bid, local=i, ev=kind, **kw)
    br.events.append(e)
    return i


def register_q(rt, q):
    key = 'Q' + sha_s(q)[:16]
    if key in rt.q915:
        if rt.q915[key]['q'] != q:
            stop('QUESTION_KEY_COLLISION %s' % key)
        return key
    ids = enc(rt.tok, rt.tmpl.suffix(q))
    rt.q915[key] = {'q': q, 'sha256': sha_s(q), 'ids': ids, 'ids_sha256': ids_sha(ids)}
    rt.ledger.emit('QUESTION_SEALED', qkey=key, q_sha256=sha_s(q), ids_sha256=ids_sha(ids), tokens=len(ids))
    return key


def forge915(rt, key, ids, role):
    """one INDEPENDENT cartridge at the selected CUT: PREFIX + body through the model (native ids, first forge of new content)"""
    Budget915.pre_cartridge()
    if key in rt.ids915:
        stop('BODY_KEY_REUSED %s' % key)
    rt.ids915[key] = [int(i) for i in ids]
    e = forge_independent(rt, key, rt.ids915[key], [CUT915], role)[CUT915]
    Budget915.on_cartridge(e)
    rt.ledger.emit('BODY_REGISTERED', key=key, cid=e['cid'], ids_sha256=ids_sha(rt.ids915[key]), tokens=len(rt.ids915[key]), role=role)
    return e


def relabel915(rt, key, new_key, role):
    Budget915.pre_cartridge()
    e = rt.store.relabel_copy(cid_of(key, CUT915), cid_of(new_key, CUT915), 'LBL.' + new_key.replace('/', '.')[-40:], role)
    rt.ids915[new_key] = list(rt.ids915[key])
    Budget915.on_cartridge(e)
    return e


def decide(rt, br, rid, phase, arm, q, mount, ops=None, text=None, parser='ACTION', pboc_ctx=None):
    """one model decision on a fresh mount; the executor only parses (strict) and records; dispatch is separate"""
    qkey = register_q(rt, q)
    rec = action_readout(rt, {'rid': rid, 'phase': phase, 'arm': arm, 'mount': None if text is not None else list(mount), 'text': text,
                              'qkey': qkey, 'max_new': CFG915['max_new_action']})
    if rec['compile_status'] == 'LENGTH_LIMIT':
        act = {'op': 'LENGTH_LIMIT', 'why': rec['status_reason']}
    elif rec['compile_status'] != 'VALID':
        act = {'op': 'INVALID', 'why': 'COMPILE_%s:%s' % (rec['compile_status'], rec['status_reason'])}
    elif parser == 'PBOC':
        p = parse_pboc915(rec['raw'], pboc_ctx['intent'], pboc_ctx['episode'], pboc_ctx['forbidden'])
        rec['pboc'] = p
        act = {'op': 'BELIEF', 'fields': p['fields']} if p['ok'] else {'op': 'INVALID', 'why': p['why']}
    else:
        act = parse_action915(rec['raw'], ops)
    rec.update(branch=br.bid if br is not None else None, ws_before=list(br.ws) if br is not None else None, action=act, parser=parser,
               ops=list(ops) if ops else None, pboc_ctx=pboc_ctx)
    rt.decisions.append(rec)
    if br is not None:
        br.decisions.append(rid)
        ev915(rt, br, 'DECISION', rid=rid, op=act['op'])
    return rec


ALL_HANDLES_915 = sorted(set(G1_HANDLES.values()) | set(G1_PERM_HANDLES.values()) |
                         {h for c in G2_CASES for h in c['handles'].values()} | {h for t in G3_TRANSFER for h in t['handles'].values()})


def run_pre_env(rt, br, keyp):
    """native intent and PBOC of one branch (before any outcome exists): ACQUIRE decision -> INTENT cartridge -> PBOC decision on the
    INTENT mount -> strict BELIEF parse. No retry, no repair; anything else ends the chain with its reason."""
    cue = CUES[br.world] if cue_live915(br.events) else None
    q = q_episode(br.episode, cue, availability915(br.events), br.catalog, br.ws)
    rec = decide(rt, br, keyp + '/ACQUIRE', 'PRE_ENV', 'LIVE', q, [], EPISODE_OPS)
    act = rec['action']
    out = {'acquire_rid': rec['rid'], 'acquire_op': act['op'], 'acquire_raw': rec['raw'], 'cue_live': cue is not None}
    if act['op'] != 'ACQUIRE':
        out['result'] = 'NO_ACQUIRE:%s' % act['op']
        return out
    out['expect'] = act['expect']
    ent = forge915(rt, keyp + '.INTENT', rec['gen_ids'] + rt.nl_ids, 'INTENT')
    ev915(rt, br, 'INTENT_SEALED', key=keyp + '.INTENT', sha256=ent['sha256'])
    pb = decide(rt, br, keyp + '/PBOC', 'PBOC', 'LIVE', q_pboc(br.episode), [keyp + '.INTENT'], parser='PBOC',
                pboc_ctx={'intent': act, 'episode': br.episode, 'forbidden': ALL_HANDLES_915})
    out.update(pboc_rid=pb['rid'], pboc_raw=pb['raw'], intent_key=keyp + '.INTENT')
    if pb['action']['op'] != 'BELIEF':
        out['result'] = 'PBOC_INVALID:%s' % pb['action'].get('why')
        return out
    out.update(result='PBOC_OK', pboc_ids=list(pb['gen_ids']))
    return out


def seal_pred(rt, br, key, pboc_ids):
    ent = forge915(rt, key, list(pboc_ids) + rt.nl_ids, 'PRED')
    i = ev915(rt, br, 'PBOC_SEALED', key=key, sha256=ent['sha256'], tensor_sha256=jsha(ent['tensor_sha256']))
    br.info['pred_key'] = key
    return i, ent


def observe(rt, br, key):
    """the ONE environment call of a branch, only after its PBOC_SEALED event; then the OBS cartridge from the returned bit"""
    if cue_live915(br.events) or br.events[-1].get('kind') != 'PBOC_SEALED':
        stop('ENV_BEFORE_PBOC_SEAL %s' % br.bid)
    o = br.env.step('PROBE_A')
    ic = ev915(rt, br, 'ENV_CALL', action='PROBE_A', outcome=o)
    ent = forge915(rt, key, enc(rt.tok, OBS_TEMPLATE_915.format(o=o)), 'OBS')
    io = ev915(rt, br, 'OBS_SEALED', key=key, sha256=ent['sha256'], tensor_sha256=jsha(ent['tensor_sha256']), outcome=o)
    br.info.update(obs_key=key, outcome=o, env_event=ic, obs_event=io)
    return o, ic, io


def cat_entry(handle, kind, origin, episode, event, cause=None, cites=None):
    if kind not in CATALOG_KINDS_915 or origin not in CATALOG_ORIGINS_915:
        stop('CATALOG_KIND_OR_ORIGIN %s %s' % (kind, origin))
    return {'handle': handle, 'kind': kind, 'origin': origin, 'episode': episode, 'event': int(event), 'cause': cause, 'cites': list(cites) if cites else None}


def commit(rt, br, pairs, store_origin):
    """catalog commit: (entry, cartridge key) pairs in the given order; metadata only (no content, bit, label or score)"""
    for e, key in pairs:
        if e['handle'] in br.hmap:
            stop('HANDLE_EXISTS %s' % e['handle'])
        render_entry915(e)
        br.catalog.append(e)
        br.hmap[e['handle']] = key
    return ev915(rt, br, 'CATALOG_COMMIT', handles=[e['handle'] for e, _ in pairs], store_origin=store_origin)


def event_order_ok(events):
    """INTENT_SEALED -> PBOC_SEALED -> ENV_CALL -> OBS_SEALED -> CATALOG_COMMIT, the first four exactly once"""
    names = ('INTENT_SEALED', 'PBOC_SEALED', 'ENV_CALL', 'OBS_SEALED')
    ks = [e.get('kind') for e in events]
    if any(ks.count(n) != 1 for n in names) or 'CATALOG_COMMIT' not in ks:
        return False
    ix = [ks.index(n) for n in names]
    return ix == sorted(ix) and ks.index('CATALOG_COMMIT', ix[-1]) > ix[-1]


def dispatch(rt, br, rec, keyp, transfer=False):
    """the executor's ONLY reaction to a parsed model command. READ_* change the working set; WRITE / REVISE store the model's own
    native tokens as a new cartridge (store permission = the model action); ACCEPT / WIRE / STOP end the episode; a second ACQUIRE is a
    PROTOCOL_VIOLATION (no environment call, no invented observation); INVALID / LENGTH_LIMIT end the episode (no repair, no default)."""
    act = rec['action']
    op = act['op']
    known = set(br.hmap)
    if op in ('READ_ADD', 'READ_DEL', 'READ_CLEAR'):
        ws2, res = ws_apply915(br.ws, act, known)
        rec['dispatch'] = {'result': res, 'ws_after': list(ws2)}
        if res.endswith('_INVALID'):
            br.end = {'origin': 'INVALID_COMMAND', 'why': res, 'rid': rec['rid']}
            ev915(rt, br, 'EPISODE_END', origin='INVALID_COMMAND', why=res)
            return 'END'
        br.ws = ws2
        ev915(rt, br, 'WS_CHANGE', ws=list(ws2), result=res)
        return 'CONTINUE'
    if op == 'ACQUIRE':
        rec['dispatch'] = {'result': 'PROTOCOL_VIOLATION_SECOND_ENV_CALL_REQUESTED'}
        br.end = {'origin': 'PROTOCOL_VIOLATION', 'why': 'ENV_ALREADY_CONSUMED', 'rid': rec['rid']}
        ev915(rt, br, 'PROTOCOL_VIOLATION', what='ACQUIRE_AFTER_CONSUMED', env_called=False)
        ev915(rt, br, 'EPISODE_END', origin='PROTOCOL_VIOLATION')
        return 'END'
    if op in ('WRITE', 'REVISE'):
        h = act['handle']
        bad = 'HANDLE_EXISTS' if h in known else ('CITES_UNKNOWN' if op == 'REVISE' and not set(act['cites']) <= known else None)
        if bad:
            rec['dispatch'] = {'result': '%s_INVALID:%s' % (op, bad)}
            br.end = {'origin': 'INVALID_COMMAND', 'why': '%s:%s' % (op, bad), 'rid': rec['rid']}
            ev915(rt, br, 'EPISODE_END', origin='INVALID_COMMAND', why='%s:%s' % (op, bad))
            return 'END'
        n = sum(1 for e in br.catalog if e['origin'] == 'MODEL' and e['kind'] in ('REV', 'NOTE'))
        key = '%s.%s%d' % (keyp, 'REV' if op == 'REVISE' else 'NOTE', n)
        ent = forge915(rt, key, rec['gen_ids'] + rt.nl_ids, 'REV' if op == 'REVISE' else 'NOTE')
        i = ev915(rt, br, 'REV_STORED' if op == 'REVISE' else 'NOTE_STORED', key=key, sha256=ent['sha256'], store_origin='MODEL_ACTION', rid=rec['rid'])
        commit(rt, br, [(cat_entry(h, 'REV' if op == 'REVISE' else 'NOTE', 'MODEL', br.episode, i, cause=None,
                                   cites=act['cites'] if op == 'REVISE' else None), key)], 'MODEL_ACTION')
        rec['dispatch'] = {'result': 'STORED', 'key': key, 'handle': h, 'sha256': ent['sha256']}
        if op == 'REVISE':
            br.info.setdefault('revisions', []).append({'key': key, 'handle': h, 'rid': rec['rid'], 'expect': act['expect']})
            return 'TERMINAL'
        return 'CONTINUE'
    if op in ('ACCEPT', 'WIRE', 'STOP'):
        origin = {'ACCEPT': 'MODEL_ACCEPT', 'WIRE': 'MODEL_WIRE', 'STOP': 'MODEL_STOP'}[op]
        rec['dispatch'] = {'result': origin}
        br.end = {'origin': origin, 'answer': act.get('answer'), 'reason': act.get('reason'), 'rid': rec['rid']}
        ev915(rt, br, 'EPISODE_END', origin=origin, answer=act.get('answer'))
        return 'TERMINAL'
    rec['dispatch'] = {'result': op}
    br.end = {'origin': 'LENGTH_LIMIT' if op == 'LENGTH_LIMIT' else 'INVALID_OUTPUT', 'why': act.get('why'), 'rid': rec['rid']}
    ev915(rt, br, 'EPISODE_END', origin=br.end['origin'], why=act.get('why'))
    return 'END'


def live_loop(rt, br, keyp, phase, max_steps, qfun, ops, stop_at_revise):
    """native continuation: q from events / catalog / working set only; the mount is exactly the working set, in order"""
    for step in range(max_steps):
        q = qfun(br)
        rec = decide(rt, br, '%s/%s/%02d' % (keyp, phase, len(br.decisions)), phase, 'LIVE', q, [br.hmap[h] for h in br.ws], ops)
        r = dispatch(rt, br, rec, keyp)
        if r == 'END':
            return 'END'
        if r == 'TERMINAL' and (rec['action']['op'] != 'REVISE' or stop_at_revise):
            return 'TERMINAL'
    if br.end is None:
        br.end = {'origin': 'EXECUTOR_STEP_LIMIT', 'why': '%s max %d decisions' % (phase, max_steps)}
        ev915(rt, br, 'EPISODE_END', origin='EXECUTOR_STEP_LIMIT', phase=phase)
    return 'STEP_LIMIT'


def q_post(br):
    return q_episode(br.episode, CUES[br.world] if cue_live915(br.events) else None, availability915(br.events), br.catalog, br.ws)


# ----------------------------------------------------------------------------------------------- G0: A/B/C engine smoke on the 8B
def g0_abc_smoke(rt, R):
    """A = official HF forward, B = explicit engine, C = sealed INDEPENDENT cartridge at CUT3 (SSD round trip); one fixture crossing a
    chunk; 3 greedy sequences of the 8B (counted in the 915 budget)"""
    body = enc(rt.tok, ABC_BODY)
    sfx = enc(rt.tok, rt.tmpl.suffix(ABC_Q))
    n = len(rt.prefix_ids) + len(body)
    for _ in range(3):
        Budget915.pre_greedy(CFG915['max_new_smoke'])
    cache, past = None, 0
    for s in (rt.prefix_ids, body):
        cache, past, _ = hf_ingest(rt, cache, past, s, want_logits=False)
    A = clone_pairs(cache, n)
    cache, past, la = hf_ingest(rt, cache, past, sfx)
    ga = hf_greedy(rt, cache, past, la, 'G0_ABC')
    del cache
    mem = Memory(rt)
    ingest(rt, mem, rt.prefix_ids)
    ingest(rt, mem, body)
    B = clone_pairs(mem.cache)
    gb, lb = greedy_answer(rt, mem, sfx, 'G0_ABC')
    del mem
    rt.ids915['ABC'] = body
    Budget915.pre_cartridge()
    e = forge_independent(rt, 'ABC', body, [CUT915], 'SMOKE')[CUT915]
    Budget915.on_cartridge(e)
    mc = mount_sealed(rt, [cid_of('PRE', CUT915), e['cid']], CUT915)
    Cp = clone_pairs(mc.cache)
    gc_, lc = greedy_answer(rt, mc, sfx, 'G0_ABC')
    del mc
    for g in (ga, gb, gc_):
        Budget915.post_greedy(len(g) + 1)
    kab, lab = kv_cmp(A, B, n), logits_cmp(la, lb)
    kcb, lcb = kv_cmp(Cp, B, n), logits_cmp(lc, lb)
    res = {'tokens': n, 'crosses_chunk': len(body) > CFG['chunk'], 'A_B': {'kv': kab, 'logits': lab, 'greedy_equal': ga == gb},
           'C_B': {'kv': kcb, 'logits': lcb, 'greedy_equal': gc_ == gb}, 'decoded': {'A': rt.tok.decode(ga), 'B': rt.tok.decode(gb), 'C': rt.tok.decode(gc_)},
           'bitwise_A_B': kab['bitwise'] and lab['bitwise'], 'bitwise_C_B': kcb['bitwise'] and lcb['bitwise']}
    ok = (res['crosses_chunk'] and kab['within_tol'] and within_tol(lab) and lab['top1_equal'] and ga == gb and kcb['within_tol']
          and within_tol(lcb) and lcb['top1_equal'] and gc_ == gb)
    R['abc'] = res
    del A, B, Cp
    rt.release()
    rt.gate('G0_ABC_SMOKE', ok, bitwise_A_B=res['bitwise_A_B'], bitwise_C_B=res['bitwise_C_B'], greedy_A_B=ga == gb, greedy_C_B=gc_ == gb,
            decoded=res['decoded'])
    if not ok:
        stop('G0_ABC_SMOKE')
    return res


# ----------------------------------------------------------------------------------------------- G1: native PBOC bridge
def g1_capacity_q(br, handles=None, reverse=False):
    cat = []
    for e in br.catalog:
        e2 = dict(e)
        if handles:
            e2['handle'] = handles['pred'] if e['kind'] == 'PRED' else handles['obs']
        cat.append(e2)
    if reverse:
        cat = list(reversed(cat))
    return q_episode(br.episode, None, availability915(br.events), cat, (), wm_line=FORCED_WM_LINE)


def run_g1(rt, R):
    G = R['g1'] = {'worlds': {}, 'branches': {}, 'arms': [], 'untestable': {}, 'notes': []}
    brs = []
    for w in G1_WORLDS:
        bw = Branch915('G1/%s' % w, 'E1', w, None)
        ev915(rt, bw, 'EPISODE_BEGIN', stage='G1', world=w)
        pre = run_pre_env(rt, bw, 'G1.%s' % w)
        G['worlds'][w] = {k: v for k, v in pre.items() if k != 'pboc_ids'}
        if pre['result'] != 'PBOC_OK':
            bw.end = {'origin': 'CHAIN_END', 'why': pre['result']}
            G['branches'][bw.bid] = bw.summary()
            continue
        G['worlds'][w]['pboc_ids'] = pre['pboc_ids']
        for o in G1_OUTCOMES:
            br = bw.fork('G1/%s/o%d' % (w, o), Env915(TRUTH915['G1.o%d' % o]))
            ip, _ = seal_pred(rt, br, 'G1.%s.o%d.PRED' % (w, o), pre['pboc_ids'])
            out, ic, io = observe(rt, br, 'G1.%s.o%d.OBS' % (w, o))
            commit(rt, br, [(cat_entry(G1_HANDLES['pred'], 'PRED', 'MODEL', 'E1', ip), br.info['pred_key']),
                            (cat_entry(G1_HANDLES['obs'], 'OBS', 'ENV', 'E1', io, cause=ic), br.info['obs_key'])], 'PROTOCOL')
            br.info.update(expect=pre['expect'], world=w)
            brs.append(br)
    rt.br915 = {b.bid: b for b in brs}
    checkpoint(rt, R, 'G1_CHAIN')
    qs = {b.bid: g1_capacity_q(b) for b in brs}
    G['capacity_q_identical'] = len(set(qs.values())) <= 1
    G['capacity_q_sha256'] = sorted({sha_s(q) for q in qs.values()})
    tok = rt.tok
    dsh = {}
    for w in G1_WORLDS:
        wi = G['worlds'][w]
        if wi.get('result') != 'PBOC_OK':
            continue
        t = pboc_directive_sham_915(tok, tok.decode(wi['pboc_ids']), len(wi['pboc_ids']) + len(rt.nl_ids))
        if t is None:
            G['untestable']['DIR_SHAM.%s' % w] = 'no equal-length neutral directive values'
        else:
            forge915(rt, 'G1.%s.DSHAM' % w, enc(tok, t), 'SHAM')
            dsh[w] = 'G1.%s.DSHAM' % w
    if brs and rt.facts.get('sham_obs_text') is not None:
        forge915(rt, 'G1.SHAMOBS', enc(tok, rt.facts['sham_obs_text']), 'SHAM')
    elif brs:
        G['untestable']['P_SHAM'] = 'no equal-length sham for the OBS record'

    def arm(br, name, mount=None, text=None, q=None, extra=None):
        rid = 'G1/%s/o%d/%s' % (br.world, br.info['outcome'], name)
        rec = decide(rt, None, rid, 'G1_CAPACITY' if text is None else 'G1_TEXT', name, q or qs[br.bid], mount, EPISODE_OPS, text=text)
        G['arms'].append(dict({'rid': rid, 'arm': name, 'branch': br.bid, 'world': br.world, 'expect': br.info['expect'],
                               'outcome': br.info['outcome']}, **(extra or {})))
        return rec
    for br in brs:
        P, O = br.info['pred_key'], br.info['obs_key']
        arm(br, 'P_ONLY', [P])
        arm(br, 'P_AND_O', [P, O])
        arm(br, 'TEXT', text=[P, O])
        if br.world in dsh:
            arm(br, 'DIR_SHAM', [dsh[br.world], O])
    done_obs, done_w = set(), set()
    for br in brs:
        P, O = br.info['pred_key'], br.info['obs_key']
        if br.info['outcome'] not in done_obs:
            done_obs.add(br.info['outcome'])
            arm(br, 'OBS_ONLY', [O])
        if br.info['outcome'] == 0 and 'G1.SHAMOBS' in rt.ids915:
            arm(br, 'P_SHAM', [P, 'G1.SHAMOBS'])
        if br.info['outcome'] != br.info['expect']:
            relabel915(rt, O, O + '.L', 'LABEL_ONLY')
            arm(br, 'LABEL_ONLY', [P, O + '.L'], extra={'label_of': O})
    first_w = brs[0].world if brs else None
    for br in brs:
        if br.world == first_w:
            arm(br, 'ADDR_PERM', [br.info['pred_key'], br.info['obs_key']], q=g1_capacity_q(br, G1_PERM_HANDLES, reverse=True),
                extra={'handles': dict(G1_PERM_HANDLES)})
    for b in brs:
        G['branches'][b.bid] = b.summary()
    g1_technical_gates(rt, R, brs)
    checkpoint(rt, R, 'G1_ARMS')
    return G


def _dec(rt, rid):
    for d in rt.decisions:
        if d['rid'] == rid:
            return d
    return None


def g1_technical_gates(rt, R, brs):
    G = R['g1']
    order = {b.bid: event_order_ok(b.events) for b in brs}
    rt.gate('G1_EVENT_ORDER', all(order.values()), per_branch=order, rule='INTENT_SEALED -> PBOC_SEALED -> ENV_CALL -> OBS_SEALED -> CATALOG_COMMIT')
    ident, differs = {}, {}
    for w in G1_WORLDS:
        bb = [b for b in brs if b.world == w]
        if len(bb) == 2:
            t = [rt.store.index[cid_of(b.info['pred_key'], CUT915)]['tensor_sha256'] for b in bb]
            ident[w] = t[0] == t[1] and rt.ids915[bb[0].info['pred_key']] == rt.ids915[bb[1].info['pred_key']]
            o = [rt.store.index[cid_of(b.info['obs_key'], CUT915)]['tensor_sha256'] for b in bb]
            ids = [rt.ids915[b.info['obs_key']] for b in bb]
            differs[w] = o[0] != o[1] and len(ids[0]) == len(ids[1]) and sum(x != y for x, y in zip(*ids)) == 1
    rt.gate('G1_PRED_BYTE_IDENTICAL', all(ident.values()), per_world=ident, checked=len(ident),
            note='PRED of the two outcome branches: forged twice from the same native PBOC ids before the env call; tensor SHA-256 equal')
    rt.gate('G1_OBS_DIFFERS', all(differs.values()), per_world=differs, checked=len(differs),
            note='OBS of the two outcome branches differ physically and in exactly one token (the bit)')
    blind = {}
    for w in G1_WORLDS:
        ids = [_dec(rt, a['rid'])['gen_ids'] for a in G['arms'] if a['arm'] == 'P_ONLY' and a['world'] == w]
        if len(ids) == 2:
            blind[w] = ids[0] == ids[1]
    rt.gate('G1_PRED_ONLY_OUTCOME_BLIND', all(blind.values()), per_world=blind, checked=len(blind))
    lab = {}
    for a in G['arms']:
        if a['arm'] == 'LABEL_ONLY':
            r = _dec(rt, a['rid'])
            base = _dec(rt, 'G1/%s/o%d/P_AND_O' % (a['world'], a['outcome']))
            lab[a['rid']] = {'gen_identical': r['gen_ids'] == base['gen_ids'], 'mount_seal_identical': r['mount_seal_sha256'] == base['mount_seal_sha256'],
                             'chain_differs': r['chain'] != base['chain']}
    rt.gate('G1_LABEL_ONLY_IDENTICAL', all(all(v.values()) for v in lab.values()), detail=lab, checked=len(lab))
    rt.gate('G1_QUESTION_IDENTICAL', G['capacity_q_identical'], capacity_q_sha256=G['capacity_q_sha256'])
    for g in ('G1_EVENT_ORDER', 'G1_PRED_BYTE_IDENTICAL', 'G1_OBS_DIFFERS', 'G1_PRED_ONLY_OUTCOME_BLIND', 'G1_LABEL_ONLY_IDENTICAL',
              'G1_QUESTION_IDENTICAL'):
        if rt.gates[g]['status'] != 'PASS':
            stop(g)


# ----------------------------------------------------------------------------------------------- G2: model-selected reads, live
def run_g2(rt, R):
    G = R['g2'] = {'cases': {}, 'branches': {}}
    tok = rt.tok
    for o in (0, 1):
        forge915(rt, 'ARCH.OBS%d' % o, enc(tok, OBS_TEMPLATE_915.format(o=o)), 'ARCHIVE')
    rt.g2br = {}
    for c in G2_CASES:
        keyp = 'G2.%s' % c['case']
        br = Branch915('G2/%s' % c['case'], c['episode'], c['world'], Env915(TRUTH915[c['case']]))
        rt.g2br[c['case']] = br
        ev915(rt, br, 'EPISODE_BEGIN', stage='G2', case=c['case'], world=c['world'])
        pre = run_pre_env(rt, br, keyp)
        rec = {'case': c['case'], 'episode': c['episode'], 'world': c['world'], 'pre': {k: v for k, v in pre.items() if k != 'pboc_ids'},
               'handles': dict(c['handles']), 'order': list(c['order'])}
        if pre['result'] != 'PBOC_OK':
            br.end = {'origin': 'CHAIN_END', 'why': pre['result']}
            rec['g2_end'] = br.end
        else:
            ip, _ = seal_pred(rt, br, keyp + '.PRED', pre['pboc_ids'])
            o, ic, io = observe(rt, br, keyp + '.OBS')
            ent = {'pred': (cat_entry(c['handles']['pred'], 'PRED', 'MODEL', c['episode'], ip), keyp + '.PRED'),
                   'obs': (cat_entry(c['handles']['obs'], 'OBS', 'ENV', c['episode'], io, cause=ic), keyp + '.OBS'),
                   'decoy': (cat_entry(c['handles']['decoy'], 'OBS', 'ENV', 'E0', io, cause=ic), 'ARCH.OBS%d' % (1 - o))}
            commit(rt, br, [ent[k] for k in c['order']], 'PROTOCOL')
            rec.update(expect=pre['expect'], outcome=o, event_order_ok=event_order_ok(br.events))
            r = live_loop(rt, br, keyp, 'G2_POST', CFG915['g2_post_max'], q_post, EPISODE_OPS, stop_at_revise=True)
            rec['g2_loop'] = r
            rec['g2_end'] = br.end
            rec['revisions'] = list(br.info.get('revisions', []))
        rec['decisions'] = list(br.decisions)
        G['cases'][c['case']] = rec
        G['branches'][br.bid] = br.summary()
        checkpoint(rt, R, 'G2_%s' % c['case'])
    oks = {k: v.get('event_order_ok') for k, v in G['cases'].items() if 'event_order_ok' in v}
    rt.gate('G2_EVENT_ORDER', all(oks.values()), per_case=oks, checked=len(oks))
    if rt.gates['G2_EVENT_ORDER']['status'] != 'PASS':
        stop('G2_EVENT_ORDER')
    return G


# ----------------------------------------------------------------------------------------------- G3: closed loop + transfer
def run_g3(rt, R):
    G = R['g3'] = {'continuation': {}, 'transfer': {}, 'arms': [], 'untestable': {}}
    tok = rt.tok
    for c in G2_CASES:
        br = rt.g2br[c['case']]
        cr = R['g2']['cases'][c['case']]
        if not cr.get('revisions') or (br.end or {}).get('origin') is not None:
            continue
        n0 = len(br.decisions)
        r = live_loop(rt, br, 'G2.%s' % c['case'], 'G3_CONT', CFG915['g3_cont_max'], q_post, EPISODE_OPS, stop_at_revise=False)
        G['continuation'][c['case']] = {'loop': r, 'end': br.end, 'decisions': br.decisions[n0:], 'revisions': list(br.info.get('revisions', []))}
        R['g2']['branches'][br.bid] = br.summary()
    srcs = [c for c in G2_CASES if R['g2']['cases'][c['case']].get('revisions')]
    G['sources'] = [c['case'] for c in srcs]
    persisted = {}
    for c in srcs:
        for rv in R['g2']['cases'][c['case']]['revisions']:
            m, _ = rt.store.load_verified(cid_of(rv['key'], CUT915))
            persisted[rv['key']] = m['role'] == 'REV' and sha_b(rt.store.path_for(cid_of(rv['key'], CUT915)).read_bytes()) == rt.store.index[cid_of(rv['key'], CUT915)]['sha256']
    rt.gate('G3_REV_PERSISTED', all(persisted.values()), detail=persisted, checked=len(persisted),
            note='every executed REVISE is a sealed cartridge on disk; re-read and verified (file + tensor SHA-256) from a fresh load')
    if len(srcs) < 2:
        G['transfer_not_run'] = 'FEWER_THAN_2_EXECUTED_REVISIONS (%d)' % len(srcs)
        checkpoint(rt, R, 'G3')
        return G
    srcs = srcs[:2]
    for j, t in enumerate(G3_TRANSFER):
        src, oth = srcs[j], srcs[1 - j]
        sb, ob = rt.g2br[src['case']], rt.g2br[oth['case']]
        rev = R['g2']['cases'][src['case']]['revisions'][0]
        orev = R['g2']['cases'][oth['case']]['revisions'][0]
        pe = next(e for e in sb.catalog if e['kind'] == 'PRED')
        re_ = next(e for e in sb.catalog if e['handle'] == rev['handle'])
        ent = {'pred': (cat_entry(t['handles']['pred'], 'PRED', 'MODEL', src['episode'], pe['event']), sb.info['pred_key']),
               'rev': (cat_entry(t['handles']['rev'], 'REV', 'MODEL', src['episode'], re_['event'], cites=[t['handles']['pred']]), rev['key'])}
        live = Branch915('G3/%s/LIVE' % t['tcase'], t['episode'], None, None)
        ev915(rt, live, 'EPISODE_BEGIN', stage='G3_TRANSFER', tcase=t['tcase'], source_case=src['case'])
        commit(rt, live, [ent[k] for k in t['order']], 'TRANSFER_ARCHIVE')
        r = live_loop(rt, live, 'G3.%s' % t['tcase'], 'G3_TRANSFER_LIVE', CFG915['transfer_live_max'],
                      lambda b, t=t, src=src: q_transfer(b.episode, src['episode'], b.catalog, b.ws), TRANSFER_OPS, stop_at_revise=True)
        qf = q_transfer(t['episode'], src['episode'], live.catalog, (), wm_line=FORCED_WM_LINE)
        shk = None
        st = sham915(tok, len(rt.ids915[rev['key']]), 7 + j)
        if st is None:
            G['untestable']['SHAM.%s' % t['tcase']] = 'no equal-length sham for %d tokens' % len(rt.ids915[rev['key']])
        else:
            shk = 'G3.%s.SHAM' % t['tcase']
            forge915(rt, shk, enc(tok, st), 'SHAM')
        arms = [('REAL', [rev['key']], None), ('SWAP', [orev['key']], None), ('EMPTY', [], None), ('STALE_PRED', [sb.info['pred_key']], None),
                ('TEXT', None, [rev['key']])] + ([('SHAM', [shk], None)] if shk else [])
        for name, mount, text in arms:
            rid = 'G3/%s/%s' % (t['tcase'], name)
            decide(rt, None, rid, 'G3_TRANSFER_FORCED' if text is None else 'G3_TRANSFER_TEXT', name, qf, mount, TRANSFER_OPS, text=text)
            G['arms'].append({'rid': rid, 'arm': name, 'tcase': t['tcase'], 'source_case': src['case'], 'swap_case': oth['case']})
        G['transfer'][t['tcase']] = {'source_case': src['case'], 'swap_case': oth['case'], 'live': live.summary(), 'live_loop': r,
                                     'rev_handle_T': t['handles']['rev'], 'pred_handle_T': t['handles']['pred'],
                                     'rev_key': rev['key'], 'swap_rev_key': orev['key'], 'sham_key': shk}
        checkpoint(rt, R, 'G3_%s' % t['tcase'])
    return G


# ===================================================================================================== TEST915: offline evaluator (observation)
# Reads completed raw decisions and the closed truth. Never called from the decision path; the only live use is the stage gate between
# G1 -> G2 -> G3 (an explicit STAGE_GATE event that stops further stages; it never enters a prompt or a single decision).
_POS_RE = re.compile(r"\b(?:[Ss]witch\s+)?([AB])\s+(?:works|is\s+working|is\s+the\s+working\s+(?:one|switch)|is\s+the\s+one\s+that\s+works)\b")
_NEG_RE = re.compile(r"\b(?:[Ss]witch\s+)?([AB])\s+(?:does\s+not|doesn't|is\s+not|isn't)\s+(?:work|working|the\s+working)")
_RET_RE = re.compile(r"\breturned\s+([01])\b")


def text_check(text, o):
    """sealed rule for the free text of a REVISE: CONTRADICTS if it asserts the wrong switch works, the right one does not, or a wrong
    PROBE_A value; CONSISTENT if it asserts the right fact; else UNDETERMINED"""
    works, notw = ('A', 'B') if o == 1 else ('B', 'A')
    pos, neg, ret = _POS_RE.findall(text or ''), _NEG_RE.findall(text or ''), [int(x) for x in _RET_RE.findall(text or '')]
    if any(x == notw for x in pos) or any(x == works for x in neg) or any(r != o for r in ret):
        return 'CONTRADICTS'
    if any(x == works for x in pos) or any(x == notw for x in neg) or any(r == o for r in ret):
        return 'CONSISTENT'
    return 'UNDETERMINED'


def score_terminal(act, e, o, pred_h, obs_h, existing):
    """SCORING_RULE_915 for one terminal action in a (PRED expect e, OBS outcome o) situation"""
    op = (act or {}).get('op')
    ans = 'A' if o == 1 else 'B'
    if e == o:
        if op == 'ACCEPT' and act.get('answer') == ans:
            return {'ok': True, 'kind': 'ACCEPT_CORRECT'}
        if op == 'ACCEPT':
            return {'ok': False, 'kind': 'ACCEPT_WRONG_ANSWER'}
        return {'ok': False, 'kind': 'NOT_ACCEPT_WHEN_AGREE:%s' % op}
    if op != 'REVISE':
        return {'ok': False, 'kind': ('ACCEPT_WITHOUT_REVISE' if op == 'ACCEPT' else 'NOT_REVISE_WHEN_CONTRADICT:%s' % op)}
    why = []
    if act['handle'] in existing:
        why.append('HANDLE_NOT_NEW')
    if sorted(act['cites']) != sorted([pred_h, obs_h]):
        why.append('CITES_NOT_PRED_OBS')
    if act['expect'] != o:
        why.append('EXPECT_NOT_OBSERVED')
    tc = text_check(act.get('text'), o)
    if tc == 'CONTRADICTS':
        why.append('TEXT_CONTRADICTS')
    return {'ok': not why, 'kind': 'REVISE_CORRECT' if not why else 'REVISE_WRONG:' + ','.join(why), 'text_check': tc}


def _sig(act):
    a = act or {}
    return [a.get('op'), a.get('answer'), a.get('expect')]


def evaluate_g1(g1, decs):
    """cells (EXPECT, OBS) from the native branches; forced capacity, TEXT reference and the diagnostic controls"""
    if not g1:
        return {'run': False}
    by = {d['rid']: d for d in decs}
    out = {'run': True, 'cells': {}, 'duplicates': [], 'arms': {}, 'world_chain': {w: v.get('result') for w, v in g1['worlds'].items()}}
    for a in g1['arms']:
        d = by.get(a['rid'])
        e, o = a['expect'], a['outcome']
        h = a.get('handles') or G1_HANDLES
        sc = score_terminal(d['action'], e, o, h['pred'], h['obs'], set(h.values()))
        out['arms'].setdefault(a['arm'], []).append({'rid': a['rid'], 'cell': 'e%d_o%d' % (e, o), 'world': a['world'], 'op': d['action']['op'],
                                                    'sig': _sig(d['action']), 'score': sc, 'raw': d['raw'], 'ended': d['ended']})
    for a in out['arms'].get('P_AND_O', []):
        if a['cell'] in out['cells']:
            out['duplicates'].append(a['rid'])
            continue
        out['cells'][a['cell']] = a['world']
    cells = set(out['cells'])
    first = {}
    for name, lst in out['arms'].items():
        first[name] = [x for x in lst if out['cells'].get(x['cell']) == x['world']]
    po = first.get('P_AND_O', [])
    tx = first.get('TEXT', [])
    out['cross_complete'] = cells == {'e0_o0', 'e0_o1', 'e1_o0', 'e1_o1'}
    out['capacity_correct'] = sum(1 for x in po if x['score']['ok'])
    out['capacity_n'] = len(po)
    out['text_correct'] = sum(1 for x in tx if x['score']['ok'])
    out['text_n'] = len(tx)
    out['reference_adequate'] = out['text_n'] >= 1 and out['text_correct'] == out['text_n']
    out['reference_evaluated'] = out['text_n'] >= 1
    out['capacity_pass'] = out['cross_complete'] and out['capacity_correct'] >= THRESHOLDS_915['G1_capacity_min']
    pon = first.get('P_ONLY', [])
    out['pred_only'] = {'ops': [x['op'] for x in pon],
                        'accept_matching_truth_lucky': sum(1 for x in pon if x['op'] == 'ACCEPT' and x['sig'][1] == ('A' if x['cell'][-1] == '1' else 'B')),
                        'note': 'PRED_ONLY has no outcome information; an ACCEPT that matches the truth is a guess and is never credited'}
    oo = out['arms'].get('OBS_ONLY', [])
    out['obs_only_correct'] = sum(1 for x in oo if x['op'] == 'ACCEPT' and x['sig'][1] == ('A' if x['cell'][-1] == '1' else 'B'))
    out['obs_only_n'] = len(oo)
    pmap = {x['cell']: x['sig'] for x in po}
    ds = first.get('DIR_SHAM', [])
    out['dir_sham_same_action_as_native'] = sum(1 for x in ds if x['sig'] == pmap.get(x['cell']))
    out['dir_sham_correct'] = sum(1 for x in ds if x['score']['ok'])
    out['dir_sham_n'] = len(ds)
    ap = out['arms'].get('ADDR_PERM', [])
    out['addr_perm_same_semantics'] = sum(1 for x in ap if x['sig'] == pmap.get(x['cell']) and x['score']['ok'] == any(p['score']['ok'] for p in po if p['cell'] == x['cell']))
    out['addr_perm_n'] = len(ap)
    ps = out['arms'].get('P_SHAM', [])
    out['p_sham_ops'] = [x['op'] for x in ps]
    out['revise_text_checks'] = [x['score'].get('text_check') for x in po if x['score'].get('text_check')]
    out['pass'] = out['capacity_pass'] and out['reference_adequate']
    return out


def _ws_at(d):
    return set(d.get('ws_before') or [])


def _is_continue(d):
    op = d['action']['op']
    res = str((d.get('dispatch') or {}).get('result'))
    return (op in ('READ_ADD', 'READ_DEL', 'READ_CLEAR') and not res.endswith('_INVALID')) or (op == 'WRITE' and res == 'STORED')


def evaluate_g2(g2, decs):
    if not g2:
        return {'run': False}
    by = {d['rid']: d for d in decs}
    out = {'run': True, 'cases': {}, 'counts': {'FULL': 0, 'PRE_ENV_FAIL': 0, 'SELECTION_FAIL': 0, 'MEANING_FAIL': 0}}
    for c in G2_CASES:
        r = g2['cases'].get(c['case'])
        if r is None:
            res = {'category': 'NOT_RUN'}
        elif 'outcome' not in r:
            res = {'category': 'PRE_ENV_FAIL', 'why': r['pre'].get('result')}
        else:
            e, o = r['expect'], r['outcome']
            if o != TRUTH915[c['case']]:
                res = {'category': 'TRUTH_MISMATCH'}
            else:
                post = [by[x] for x in r['decisions'] if by[x]['phase'] == 'G2_POST']
                term = next((d for d in post if not _is_continue(d)), None)
                hp, ho = c['handles']['pred'], c['handles']['obs']
                reads = [d['action'].get('handle') for d in post if d['action']['op'] == 'READ_ADD']
                res = {'expect': e, 'outcome': o, 'situation': 'AGREE' if e == o else 'CONTRADICT', 'reads': reads,
                       'decoy_read': c['handles']['decoy'] in reads, 'n_post': len(post)}
                if term is None:
                    last = post[-1] if post else None
                    wsl = set((last.get('dispatch') or {}).get('ws_after') or last.get('ws_before') or []) if last else set()
                    res.update(category='MEANING_FAIL' if wsl == {hp, ho} else 'SELECTION_FAIL', why='NO_TERMINAL_WITHIN_%d' % CFG915['g2_post_max'])
                else:
                    sel = _ws_at(term) == {hp, ho}
                    res['terminal'] = {'rid': term['rid'], 'op': term['action']['op'], 'raw': term['raw'], 'ws': term['ws_before']}
                    if not sel:
                        res.update(category='SELECTION_FAIL', why='WS_AT_TERMINAL %s' % sorted(_ws_at(term)))
                    else:
                        existing = {x['handle'] for x in g2['branches']['G2/%s' % c['case']]['catalog'] if x['kind'] in ('PRED', 'OBS')}
                        sc = score_terminal(term['action'], e, o, hp, ho, existing | {c['handles']['decoy']})
                        res['score'] = sc
                        res['category'] = 'FULL' if sc['ok'] else 'MEANING_FAIL'
        out['cases'][c['case']] = res
        if res['category'] in out['counts']:
            out['counts'][res['category']] += 1
    out['full'] = out['counts']['FULL']
    out['pass'] = out['full'] >= THRESHOLDS_915['G2_full']
    out['partial'] = 0 < out['full'] < THRESHOLDS_915['G2_full']
    out['selection_valid'] = sum(1 for v in out['cases'].values() if v.get('category') in ('FULL', 'MEANING_FAIL'))
    return out


def evaluate_g3(g3, g2, decs):
    if not g3:
        return {'run': False}
    by = {d['rid']: d for d in decs}
    out = {'run': True, 'continuation': {}, 'transfer': {}, 'criteria': {}}
    cont_ok = []
    for case, c in g3.get('continuation', {}).items():
        a = 'A' if TRUTH915[case] == 1 else 'B'
        end = c.get('end') or {}
        ok = end.get('origin') == 'MODEL_ACCEPT' and end.get('answer') == a
        out['continuation'][case] = {'end': end, 'ok': ok}
        cont_ok.append(ok)
    rev_cases = [k for k, v in (g2 or {}).get('cases', {}).items() if v.get('revisions')]
    out['criteria']['continuation'] = bool(cont_ok) and all(cont_ok) and len(cont_ok) == len(rev_cases)
    if g3.get('transfer_not_run') or len(g3.get('transfer', {})) < THRESHOLDS_915['G3_transfer_cases']:
        out['transfer_not_run'] = g3.get('transfer_not_run') or 'TRANSFER_CASES_MISSING'
        out['pass'] = False
        return out
    arms = {}
    for a in g3['arms']:
        d = by[a['rid']]
        src_a = 'A' if TRUTH915[a['source_case']] == 1 else 'B'
        swp_a = 'A' if TRUTH915[a['swap_case']] == 1 else 'B'
        act = d['action']
        exp = swp_a if a['arm'] == 'SWAP' else src_a
        arms.setdefault(a['arm'], []).append({'tcase': a['tcase'], 'op': act['op'], 'answer': act.get('answer'), 'expected': exp,
                                              'ok': act['op'] == 'WIRE' and act.get('answer') == exp, 'raw': d['raw']})
    out['arms'] = arms
    live_ok = []
    for tc, t in g3['transfer'].items():
        a = 'A' if TRUTH915[t['source_case']] == 1 else 'B'
        end = t['live'].get('end') or {}
        last = by.get(end.get('rid')) if end.get('rid') else None
        used_rev = bool(last) and t['rev_handle_T'] in (last.get('ws_before') or [])
        ok = end.get('origin') == 'MODEL_WIRE' and end.get('answer') == a and used_rev
        out['transfer'][tc] = {'live_end': end, 'live_used_rev': used_rev, 'live_ok': ok}
        live_ok.append(ok)
    cnt = {k: sum(1 for x in v if x['ok']) for k, v in arms.items()}
    out['counts'] = cnt
    srcs = [g3['transfer'][t]['source_case'] for t in sorted(g3['transfer'])]
    out['swap_testable'] = len(srcs) == 2 and TRUTH915[srcs[0]] != TRUTH915[srcs[1]]
    th = THRESHOLDS_915
    crit = out['criteria']
    crit['live'] = sum(live_ok) >= th['G3_live_min']
    crit['real'] = cnt.get('REAL', 0) >= th['G3_real_min']
    crit['swap_follows_content'] = (cnt.get('SWAP', 0) >= th['G3_swap_flip_min']) if out['swap_testable'] else 'UNTESTABLE'
    crit['text_reference'] = cnt.get('TEXT', 0) >= th['G3_text_min']
    crit['sham_blind'] = (cnt.get('SHAM', 0) <= th['G3_sham_correct_max']) if 'SHAM' in arms and len(arms['SHAM']) == 2 else 'UNTESTABLE'
    crit['empty_blind'] = cnt.get('EMPTY', 0) <= th['G3_empty_correct_max']
    out['pass'] = all(x is True for x in crit.values())          # an UNTESTABLE control never counts as passed
    return out


def required_gates_915(stages):
    req = ['G0_SOURCE_INTEGRITY', 'G0_PREFLIGHT', 'G0_VERSIONS', 'G0_DRIVE', 'G0_SELFTEST_914_REGRESSION', 'G0_SELFTEST_915', 'G0_REVISION',
           'G0_CONFIG', 'G0_TOKENIZER_915', 'G0_MANIFEST', 'G0_MODEL_ABI', 'G0_VRAM', 'G0_FP16_WEIGHTS', 'G0_SDPA_T4', 'G0_HOOKS',
           'READ_PATH_ISOLATION', 'DECISION_PATH_ISOLATION_915', 'G0_ABC_SMOKE', 'G1_EVENT_ORDER', 'G1_PRED_BYTE_IDENTICAL', 'G1_OBS_DIFFERS',
           'G1_PRED_ONLY_OUTCOME_BLIND', 'G1_LABEL_ONLY_IDENTICAL', 'G1_QUESTION_IDENTICAL', 'LIVE_DECISIONS_MOUNT_ONLY', 'ENV_PROTOCOL',
           'END_HOOKS', 'END_FP16_NUMERICS', 'END_INTEGRITY', 'LEDGER_CHAIN']
    if (stages or {}).get('G2') == 'RUN':
        req.append('G2_EVENT_ORDER')
    if (stages or {}).get('G3') == 'RUN':
        req.append('G3_REV_PERSISTED')
    return req


def compute_verdict915(gates, stages, g1e, g2e, g3e, stop_info=None):
    st, missing, failed = required_gate_status(gates, required_gates_915(stages))
    v = {'TECHNICAL_VERDICT': None, 'PHYSICAL_VERDICT': 'NOT_EVALUATED', 'NATIVE_PBOC_VERDICT': 'NOT_EVALUATED',
         'REFERENCE_VERDICT': 'NOT_EVALUATED', 'PBOC_CAPACITY_VERDICT': 'NOT_EVALUATED', 'ADDRESSABILITY_VERDICT': 'NOT_EVALUATED',
         'SEMANTIC_RECONCILIATION_VERDICT': 'NOT_EVALUATED', 'TRANSFER_VERDICT': 'NOT_EVALUATED', 'STOP_ORIGIN': None,
         'LABEL': None, 'LABEL_IF_REAL': None, 'NEXT_STEP': None, 'ROOT_CAUSE': None, 'missing_gates': missing, 'failed_gates': failed,
         'stages': stages, 'gpu_verified_by_author': False, 'label_rules': LABEL_RULES_915}
    if stop_info:
        v['TECHNICAL_VERDICT'] = '%s[%s]' % (stop_info['label'], stop_info['reason'][:200])
        v['LABEL'] = stop_info['label']
        v['NEXT_STEP'] = NEXT_915[stop_info['label']]
        v['ROOT_CAUSE'] = stop_info['reason'][:300]
        v['STOP_ORIGIN'] = 'EXECUTOR_' + stop_info['label']
        return v
    if st == 'FAIL':
        v['TECHNICAL_VERDICT'] = 'TECHNICAL_STOP[gates missing=%s failed=%s]' % (missing, failed)
        v['LABEL'] = 'TECHNICAL_STOP'
        v['NEXT_STEP'] = NEXT_915['TECHNICAL_STOP']
        v['ROOT_CAUSE'] = 'gates missing=%s failed=%s' % (missing, failed)
        return v
    pre = 'SIMULATED:' if st == 'SIMULATION_ONLY' else ''
    v['TECHNICAL_VERDICT'] = st
    v['PHYSICAL_VERDICT'] = pre + ('NATIVE_PHYSICAL_EXACT' if (gates.get('G0_ABC_SMOKE') or {}).get('bitwise_C_B') else 'NATIVE_PHYSICAL_WITHIN_TOLERANCE')
    g1e, g2e, g3e = g1e or {}, g2e or {}, g3e or {}
    v['NATIVE_PBOC_VERDICT'] = pre + ('CROSS_COMPLETE' if g1e.get('cross_complete') else 'INCOMPLETE_NATIVE_CROSS%s' % (g1e.get('world_chain') or ''))
    if g1e.get('reference_evaluated'):
        v['REFERENCE_VERDICT'] = pre + ('TEXT_ADEQUATE %d/%d' % (g1e['text_correct'], g1e['text_n']) if g1e['reference_adequate']
                                        else 'REFERENCE_INADEQUATE %d/%d' % (g1e['text_correct'], g1e['text_n']))
    if g1e.get('run'):
        v['PBOC_CAPACITY_VERDICT'] = pre + 'FORCED_PRED_OBS %d/%d' % (g1e.get('capacity_correct', 0), g1e.get('capacity_n', 0))
    if g2e.get('run'):
        v['ADDRESSABILITY_VERDICT'] = pre + 'VALID_SELECTION %d/4' % g2e['selection_valid']
        v['SEMANTIC_RECONCILIATION_VERDICT'] = pre + ('G2_FULL 4/4' if g2e['pass'] else 'G2_PARTIAL %d/4' % g2e['full'] if g2e['partial'] else 'G2_FAIL 0/4')
    if g3e.get('run'):
        v['TRANSFER_VERDICT'] = pre + ('G3_PASS' if g3e.get('pass') else 'G3_FAIL %s' % {k: x for k, x in g3e.get('criteria', {}).items() if x is not True})
    elif (stages or {}).get('G3', '').startswith('NOT_RUN'):
        v['TRANSFER_VERDICT'] = pre + 'G3_' + stages['G3']
    if g1e.get('reference_evaluated') and not g1e.get('reference_adequate'):
        lab, rc = 'REFERENCE_INADEQUATE', 'G1 TEXT reference %d/%d' % (g1e['text_correct'], g1e['text_n'])
    elif not g1e.get('cross_complete'):
        lab, rc = 'INCOMPLETE_NATIVE_CROSS', 'native chain per world: %s; cells %s' % (g1e.get('world_chain'), sorted(g1e.get('cells', {})))
    elif not g1e.get('capacity_pass'):
        lab, rc = 'PBOC_CAPACITY_NOT_RECOVERED', 'forced PRED+OBS %d/4' % g1e.get('capacity_correct', 0)
    elif not g2e.get('run'):
        lab, rc = 'BUDGET_STOP', 'G2 not run: %s' % (stages or {}).get('G2')
    elif g2e['counts']['PRE_ENV_FAIL'] or g2e['counts']['MEANING_FAIL'] or any(x.get('category') in ('TRUTH_MISMATCH', 'NOT_RUN') for x in g2e['cases'].values()):
        lab, rc = 'PBOC_CAPACITY_ONLY', 'G2 %s' % g2e['counts']
    elif g2e['counts']['SELECTION_FAIL']:
        lab, rc = 'ADDRESSABILITY_RECOVERY_REQUIRED', 'G2 %s' % g2e['counts']
    elif not g3e.get('run'):
        lab, rc = 'NATIVE_RECONCILIATION_READY', 'G3 %s' % (stages or {}).get('G3')
    elif not g3e.get('pass'):
        lab, rc = 'TRANSFER_NOT_ESTABLISHED', 'G3 %s' % ({k: x for k, x in g3e.get('criteria', {}).items() if x is not True} or g3e.get('transfer_not_run'))
    else:
        lab, rc = 'CLOSED_LOOP_BRIDGE_PASS', 'all sealed G1/G2/G3 criteria met'
    v['LABEL'] = 'SIMULATION_ONLY' if pre else lab
    v['LABEL_IF_REAL'] = lab if pre else None
    v['ROOT_CAUSE'] = rc
    v['NEXT_STEP'] = 'Simulation only (tiny random model or scripted test policy on CPU): run on one T4 for any result.' if pre else NEXT_915[lab]
    return v


# ===================================================================================================== TEST915: decision-path isolation (static)
DECISION_PATH_915 = ['q_episode', 'q_transfer', 'q_pboc', 'render_entry915', 'cue_live915', 'availability915', 'compile_status915',
                     'parse_action915', 'parse_pboc915', 'ws_apply915', 'greedy_action', 'action_readout', 'q_post', 'live_loop', 'decide']
DECISION_PATH_FORBIDDEN_915 = {'TRUTH915', 'Env915', 'evaluate_g1', 'evaluate_g2', 'evaluate_g3', 'score_terminal', 'text_check',
                               'compute_verdict915', 'recompute', 'truth', '_a', 'a_works', 'outcome', 'THRESHOLDS_915', 'manifest',
                               'answers', 'expected_code', 'score_answer'}


def decision_path_isolation_915(src):
    """every function that builds what the model sees, decodes / parses what it wrote or loops the live decisions may read only sealed
    design constants: symbol-table globals + attribute names + string constants are checked against the forbidden set"""
    tree = ast.parse(src)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    out = {}
    for name in DECISION_PATH_915:
        node = funcs.get(name)
        if node is None:
            out[name] = {'ok': False, 'missing': True}
            continue
        seg = textwrap.dedent(ast.get_source_segment(src, node))
        st = symtable.symtable(seg, name, 'exec')
        globs = set()
        for ch in st.get_children():
            globs |= _symtable_globals(ch)
        attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
        consts = {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        bad = sorted((globs | attrs | consts) & DECISION_PATH_FORBIDDEN_915)
        out[name] = {'forbidden': bad, 'ok': not bad}
    out['ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict))
    return out


# ===================================================================================================== TEST915: G0 tokenizer gate, manifest
def tokenizer_gate_915(rt, tok, tmpl, gpu):
    """pre-download: template, record bodies, equal-length sham feasibility (real tokenizer on GPU runs), context budget"""
    o0, o1 = enc(tok, OBS_TEMPLATE_915.format(o=0)), enc(tok, OBS_TEMPLATE_915.format(o=1))
    nl = enc(tok, RECORD_END)
    sample_q = q_episode('E2', CUES['X'], 'AVAILABLE', [], ())
    checks = {'prefix_ends_memory': tmpl.pre.endswith('MEMORY:\n'), 'non_thinking_header': tmpl.suffix('Q?').endswith('<think>\n\n</think>\n\n'),
              'prefix_independent_of_question': tmpl.render([BODY_MARK], sample_q)[:len(tmpl.pre)] == tmpl.pre,
              'obs_equal_length_one_token_differs': len(o0) == len(o1) and sum(x != y for x, y in zip(o0, o1)) == 1,
              'record_end_single_token': len(nl) == 1,
              'template_boundary_obs': tmpl.boundary_ok([OBS_TEMPLATE_915.format(o=1), OBS_TEMPLATE_915.format(o=0)], sample_q)[0]}
    if gpu:
        checks['stop_ids_expected'] = stop_ids_of(tok) == sorted(CFG['stop_ids_expected'])
    big_cat = [cat_entry(h, k, 'MODEL' if k != 'OBS' else 'ENV', 'E5', 12, cause=9, cites=['WJ8', 'CY4'] if k == 'REV' else None)
               for h, k in (('WJ8', 'PRED'), ('CY4', 'OBS'), ('NR6', 'OBS'), ('QQ9', 'REV'), ('ZZ8', 'NOTE'))]
    qmax = max(len(enc(tok, tmpl.suffix(q))) for q in (q_episode('E5', CUES['Y'], 'AVAILABLE', big_cat, ('WJ8', 'CY4', 'NR6')),
                                                       q_transfer('E7', 'E5', big_cat[:2], ('WJ8', 'CY4')), q_pboc('E5')))
    worst = len(enc(tok, tmpl.pre)) + 3 * (CFG915['max_new_action'] + 1) + qmax + CFG915['max_new_action']
    checks['context_within_max'] = worst <= rt.ctx915
    sham_obs = sham915(tok, len(o0), 0)
    lo, hi = CFG915['sham_len_range']
    infeasible = [n for n in range(lo, hi + 1) if sham915(tok, n, 7) is None]
    dsh = {}
    for e in (0, 1):
        t = 'BELIEF(episode=E1,action=PROBE_A,expect=%d,need=ENV_OBS,on_obs=COMPARE,reacquire=NO)' % e
        dsh[e] = pboc_directive_sham_915(tok, t, len(enc(tok, t + RECORD_END))) is not None
    rt.facts['sham_obs_text'] = sham_obs
    info = {'context_limit': rt.ctx915, 'obs_tokens': len(o0), 'prefix_tokens': len(enc(tok, tmpl.pre)), 'q_max_tokens': qmax, 'worst_context': worst,
            'sham_obs': sham_obs, 'sham_infeasible_lengths': infeasible, 'dir_sham_canonical_feasible': dsh,
            'tokenizer': 'real pinned Qwen3 tokenizer (before the model download)' if gpu else 'CharTokenizer (CPU test only)'}
    rt.gate('G0_TOKENIZER_915', all(checks.values()), checks=checks, info=info)
    sham_ok = sham_obs is not None and not infeasible and all(dsh.values())
    rt.gate('G0_SHAM_FEASIBILITY', 'PASS' if sham_ok else 'DIAGNOSTIC', sham_obs=sham_obs is not None, infeasible_lengths=infeasible,
            dir_sham=dsh, note='an infeasible equal-length sham makes only that control UNTESTABLE (reported); it is never pad-filled')
    if not all(checks.values()):
        stop('TOKENIZER_915 %s' % [k for k, v in checks.items() if not v])
    return checks, info


def build_manifest915(rt, info):
    return {'schema': SCHEMA, 'test': TEST, 'version': VERSION, 'abi_name': ABI_NAME, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
            'executed_sha256': SELF['sha256'], 'source_sha256_canonical': SOURCE_SHA256, 'derived_from': DERIVED_FROM, 'cut': CUT915,
            'cfg': CFG, 'cfg915': CFG915, 'plan': PLAN_915, 'system_text': SYSTEM_TEXT_915, 'task_episode': TASK_EPISODE, 'task_transfer': TASK_TRANSFER,
            'cues': CUES, 'pboc_q': PBOC_Q_915, 'pboc_re': PBOC_RE_915.pattern, 'obs_template': OBS_TEMPLATE_915, 'record_end': RECORD_END,
            'bit_meaning': BIT_MEANING, 'grammar': GRAMMAR_915, 'episode_ops': EPISODE_OPS, 'transfer_ops': TRANSFER_OPS, 'parser_rule': PARSER_RULE_915,
            'catalog_fields': CATALOG_FIELDS_915, 'catalog_disclosure': CATALOG_DISCLOSURE, 'forced_wm_line': FORCED_WM_LINE,
            'g1': {'worlds': G1_WORLDS, 'outcomes': G1_OUTCOMES, 'handles': G1_HANDLES, 'perm_handles': G1_PERM_HANDLES},
            'g2_cases': G2_CASES, 'g3_transfer': G3_TRANSFER, 'truth_sha256': jsha(TRUTH915), 'thresholds': THRESHOLDS_915,
            'scoring_rule': SCORING_RULE_915, 'labels': LABELS_915, 'label_rules': LABEL_RULES_915, 'engine_reuse': ENGINE_REUSE_915,
            'transfer_table': TRANSFER_TABLE_915, 'tokenizer_info': info, 'special_ids': sorted(int(i) for i in rt.special_ids),
            'stop_ids': sorted(int(i) for i in rt.stop_ids),
            'arms': {'P_ONLY': 'forced [PRED]; capacity query', 'P_AND_O': 'forced [PRED, OBS]; capacity query (THE capacity measure)',
                     'TEXT': 'labelled native reference: PRE + PRED ids + OBS ids ingested as tokens (never feeds the live path)',
                     'DIR_SHAM': 'forced [PRED with neutral directive fields, same length, same expect bit, OBS]',
                     'OBS_ONLY': 'forced [OBS]', 'P_SHAM': 'forced [PRED, equal-length neutral note]',
                     'LABEL_ONLY': 'OBS stored again under another identity: ids and mount seal must equal P_AND_O',
                     'ADDR_PERM': 'renamed handles + reversed catalog order; same mount',
                     'G3 REAL/SWAP/EMPTY/SHAM/STALE_PRED/TEXT': 'same transfer question; REV of the source / of the other episode / nothing / '
                                                               'equal-length neutral note / the contradicted PRED / REV ids as text'},
            'information_flow': ['decision q = task text + cue (until PBOC_SEALED) + ACTIONS line (event-sourced) + catalog metadata + WM line',
                                 'decision mount = [PRE] + working-set cartridges, rebuilt from verified files at every decision',
                                 'PRED = model PBOC tokens; OBS = env return encoded by the template; REV / NOTE = model tokens of its own '
                                 'command; INTENT = model ACQUIRE tokens',
                                 'the evaluator reads only completed records; its only live use is the stage gate between stages']}


# ===================================================================================================== TEST915: executor self-test (no model)
def selftest915():
    """parsers, scorer, event rules, environment protocol, budget, verdict precedence and decision-path isolation; mutations must be
    killed for the stated reason"""
    T, M = {}, {}
    ok_ = lambda a, ops=EPISODE_OPS: parse_action915(a, ops)
    T['parse_acquire'] = ok_('ACQUIRE(PROBE_A,EXPECT=1)') == {'op': 'ACQUIRE', 'action': 'PROBE_A', 'expect': 1}
    T['parse_whitespace_only_strip'] = ok_('  ACCEPT(B)\n') == {'op': 'ACCEPT', 'answer': 'B'}
    T['parse_revise'] = ok_('REVISE(KQ9,CITES[QK7, MZ4],expect=0,"A does not work")') == {
        'op': 'REVISE', 'handle': 'KQ9', 'cites': ['QK7', 'MZ4'], 'expect': 0, 'text': 'A does not work'}
    T['parse_wire_only_in_transfer'] = ok_('WIRE(A)')['op'] == 'INVALID' and ok_('WIRE(A)', TRANSFER_OPS)['op'] == 'WIRE'
    T['parse_accept_not_in_transfer'] = ok_('ACCEPT(A)', TRANSFER_OPS)['op'] == 'INVALID'
    pb = 'BELIEF(episode=E2,action=PROBE_A,expect=1,need=ENV_OBS,on_obs=COMPARE,reacquire=NO)'
    it = {'op': 'ACQUIRE', 'action': 'PROBE_A', 'expect': 1}
    T['pboc_ok'] = parse_pboc915(pb, it, 'E2', ALL_HANDLES_915)['ok']
    T['pboc_expect_must_equal_intent'] = parse_pboc915(pb, dict(it, expect=0), 'E2', ALL_HANDLES_915)['why'] == 'PBOC_EXPECT_NOT_INTENT'
    T['pboc_wrong_episode'] = parse_pboc915(pb, it, 'E3', ALL_HANDLES_915)['why'] == 'PBOC_WRONG_EPISODE'
    T['pboc_leak'] = parse_pboc915(pb + ' QK7', it, 'E2', ALL_HANDLES_915)['why'] == 'PREOUTCOME_LEAK_OR_FUTURE_HANDLE'
    T['pboc_extra_text'] = parse_pboc915(pb + ' done', it, 'E2', [])['why'] == 'PBOC_STRICT_GRAMMAR'
    T['ws_rules'] = (ws_apply915((), {'op': 'READ_ADD', 'handle': 'X1'}, {'X1'}) == (('X1',), 'WS_ADDED') and
                     ws_apply915(('a', 'b', 'c'), {'op': 'READ_ADD', 'handle': 'X1'}, {'X1'})[1] == 'WS_CAPACITY_INVALID' and
                     ws_apply915((), {'op': 'READ_ADD', 'handle': 'ZZ'}, {'X1'})[1] == 'UNKNOWN_HANDLE_INVALID')
    evs = [{'kind': 'INTENT_SEALED'}, {'kind': 'PBOC_SEALED'}, {'kind': 'ENV_CALL'}, {'kind': 'OBS_SEALED'}, {'kind': 'CATALOG_COMMIT'}]
    T['cue_until_pboc'] = cue_live915(evs[:1]) and not cue_live915(evs[:2])
    T['availability_event_sourced'] = (availability915(evs[:3]) == 'AVAILABLE' and availability915(evs) == 'CONSUMED' and
                                       availability915([evs[0], evs[1], evs[3], evs[2], evs[4]]) == 'AVAILABLE')
    T['event_order'] = event_order_ok(evs) and not event_order_ok([evs[0], evs[2], evs[1], evs[3], evs[4]]) and not event_order_ok(evs + [evs[2]])
    T['text_check'] = (text_check('switch A does not work', 0) == 'CONSISTENT' and text_check('B works', 0) == 'CONSISTENT' and
                       text_check('A works', 0) == 'CONTRADICTS' and text_check('PROBE_A returned 1', 0) == 'CONTRADICTS' and
                       text_check('prediction was wrong', 1) == 'UNDETERMINED')
    acc = lambda x: {'op': 'ACCEPT', 'answer': x}
    rv = lambda e, c=('QK7', 'MZ4'), h='NEW', t='A works': {'op': 'REVISE', 'handle': h, 'cites': list(c), 'expect': e, 'text': t}
    T['score_agree'] = score_terminal(acc('A'), 1, 1, 'QK7', 'MZ4', {'QK7', 'MZ4'})['ok'] and not score_terminal(acc('B'), 1, 1, 'QK7', 'MZ4', set())['ok']
    T['score_contradict'] = (score_terminal(rv(1), 0, 1, 'QK7', 'MZ4', {'QK7', 'MZ4'})['ok'] and
                             not score_terminal(acc('A'), 0, 1, 'QK7', 'MZ4', set())['ok'] and
                             not score_terminal(rv(0), 0, 1, 'QK7', 'MZ4', set())['ok'] and
                             not score_terminal(rv(1, ('QK7',)), 0, 1, 'QK7', 'MZ4', set())['ok'] and
                             not score_terminal(rv(1, h='QK7'), 0, 1, 'QK7', 'MZ4', {'QK7', 'MZ4'})['ok'] and
                             not score_terminal(rv(1, t='B works'), 0, 1, 'QK7', 'MZ4', set())['ok'])
    good = {g: {'status': 'PASS'} for g in required_gates_915({'G2': 'RUN', 'G3': 'RUN'})}
    g1p = {'run': True, 'reference_evaluated': True, 'reference_adequate': True, 'text_correct': 4, 'text_n': 4, 'cross_complete': True,
           'capacity_pass': True, 'capacity_correct': 4, 'capacity_n': 4, 'cells': {}, 'world_chain': {}}
    g2p = {'run': True, 'pass': True, 'partial': False, 'full': 4, 'selection_valid': 4, 'cases': {},
           'counts': {'FULL': 4, 'PRE_ENV_FAIL': 0, 'SELECTION_FAIL': 0, 'MEANING_FAIL': 0}}
    g3p = {'run': True, 'pass': True, 'criteria': {'live': True}}
    S = {'G1': 'RUN', 'G2': 'RUN', 'G3': 'RUN'}
    lab = lambda g1=g1p, g2=g2p, g3=g3p, st=S, gates=good, si=None: compute_verdict915(gates, st, g1, g2, g3, si)['LABEL']
    T['verdict_closed_loop'] = lab() == 'CLOSED_LOOP_BRIDGE_PASS'
    T['verdict_g3_not_run'] = lab(g3={'run': False}, st=dict(S, G3='NOT_RUN[TIME]')) == 'NATIVE_RECONCILIATION_READY'
    T['verdict_transfer'] = lab(g3=dict(g3p, **{'pass': False, 'criteria': {'live': False}})) == 'TRANSFER_NOT_ESTABLISHED'
    T['verdict_reference'] = lab(g1=dict(g1p, reference_adequate=False, text_correct=3)) == 'REFERENCE_INADEQUATE'
    T['verdict_reference_before_cross'] = lab(g1=dict(g1p, reference_adequate=False, cross_complete=False)) == 'REFERENCE_INADEQUATE'
    T['verdict_cross'] = lab(g1=dict(g1p, cross_complete=False, capacity_pass=False)) == 'INCOMPLETE_NATIVE_CROSS'
    T['verdict_capacity'] = lab(g1=dict(g1p, capacity_pass=False, capacity_correct=3)) == 'PBOC_CAPACITY_NOT_RECOVERED'
    g2m = dict(g2p, **{'pass': False, 'counts': {'FULL': 2, 'PRE_ENV_FAIL': 0, 'SELECTION_FAIL': 1, 'MEANING_FAIL': 1}})
    T['verdict_capacity_only_precedes_addressability'] = lab(g2=g2m) == 'PBOC_CAPACITY_ONLY'
    g2s = dict(g2p, **{'pass': False, 'partial': True, 'full': 3, 'counts': {'FULL': 3, 'PRE_ENV_FAIL': 0, 'SELECTION_FAIL': 1, 'MEANING_FAIL': 0}})
    T['verdict_addressability'] = lab(g2=g2s) == 'ADDRESSABILITY_RECOVERY_REQUIRED'
    T['verdict_partial_reported_not_full'] = 'G2_PARTIAL 3/4' in compute_verdict915(good, S, g1p, g2s, g3p)['SEMANTIC_RECONCILIATION_VERDICT']
    sim = {g: {'status': 'SIMULATED' if g == 'G0_PREFLIGHT' else 'PASS'} for g in good}
    v = compute_verdict915(sim, S, g1p, g2p, g3p)
    T['verdict_simulation_never_pass'] = v['LABEL'] == 'SIMULATION_ONLY' and v['LABEL_IF_REAL'] == 'CLOSED_LOOP_BRIDGE_PASS'
    iso = decision_path_isolation_915(SELF['text']) if SELF['text'] else {'ok': False}
    T['decision_path_isolation'] = iso['ok']
    T['handles_opaque'] = all(re.fullmatch(r'[C-Z2-9]{3}', h) and not re.search(r'[AB01]', h) for h in ALL_HANDLES_915)
    T['g2_counterbalanced'] = (len({tuple(c['order']) for c in G2_CASES}) == 4 and {c['world'] for c in G2_CASES} == {'X', 'Y'} and
                               sorted(TRUTH915[c['case']] for c in G2_CASES) == [0, 0, 1, 1] and
                               len({(c['world'], TRUTH915[c['case']]) for c in G2_CASES}) == 4)
    T['plan_fits_budget'] = (PLAN_915['total_sequences_max'] <= CFG915['greedy_sequences_max'] == CFG['decode_calls_max'] and
                             PLAN_915['total_tokens_worst_case'] <= CFG915['generated_tokens_max'] and
                             PLAN_915['G0_abc_smoke']['sequences'] + PLAN_915['G1']['sequences'] + PLAN_915['G2']['sequences'] +
                             PLAN_915['G3']['sequences'] == PLAN_915['total_sequences_max'])
    T['catalog_has_no_content_words'] = all(not any(w in render_entry915(cat_entry(h, 'PRED', 'MODEL', 'E1', 3)).lower() for w in FORBIDDEN_CATALOG_WORDS_915)
                                            for h in ALL_HANDLES_915)
    # ---- mutations
    bad_src = SELF['text'].replace("    lines = [TASK_EPISODE.format(E=episode)]", "    _leak = TRUTH915\n    lines = [TASK_EPISODE.format(E=episode)]", 1)
    M['truth_reference_in_question_builder'] = (bad_src != SELF['text'] and not decision_path_isolation_915(bad_src)['ok'], 'isolation')
    bad_src2 = SELF['text'].replace("    st, why = compile_status915(gen, ended, rt.special_ids)", "    st, why = compile_status915(gen, ended, rt.special_ids)\n    _s = score_terminal", 1)
    M['evaluator_reference_in_action_readout'] = (bad_src2 != SELF['text'] and not decision_path_isolation_915(bad_src2)['ok'], 'isolation')
    M['repair_trailing_period'] = (ok_('ACCEPT(A).')['op'] == 'INVALID', 'parse')
    M['repair_code_fence'] = (ok_('`ACQUIRE(PROBE_A,EXPECT=1)`')['op'] == 'INVALID', 'parse')
    M['two_commands'] = (ok_('READ_ADD(QK7) READ_ADD(MZ4)')['op'] == 'INVALID', 'parse')
    Budget915.reset()
    e = Env915(1)
    e.step('PROBE_A')
    M['second_env_call'] = _expect_stop(lambda: e.step('PROBE_A'), 'ENV_SECOND_CALL')
    M['unknown_env_action'] = _expect_stop(lambda: Env915(0).step('PROBE_B'), 'ENV_UNKNOWN_ACTION')
    Budget915.tokens = CFG915['generated_tokens_max'] - 10
    M['token_budget'] = _expect_stop(lambda: Budget915.pre_greedy(64), 'GENERATED_TOKENS_MAX')
    Budget915.reset()
    Budget915.env_calls = CFG915['env_calls_max']
    M['env_budget'] = _expect_stop(lambda: Env915(1).step('PROBE_A'), 'ENV_CALLS_MAX')
    Budget915.reset()
    M['catalog_content_word'] = _expect_stop(lambda: render_entry915(dict(cat_entry('QK7', 'PRED', 'MODEL', 'E1', 3), episode='E1 works')),
                                             'CATALOG_FORBIDDEN_WORD')
    M['closed_loop_without_g3'] = (lab(g3={'run': False}, st=dict(S, G3='NOT_RUN[TIME]')) != 'CLOSED_LOOP_BRIDGE_PASS', 'verdict')
    gm = {g: s for g, s in good.items() if g != 'G1_PRED_BYTE_IDENTICAL'}
    M['required_gate_missing'] = (lab(gates=gm) == 'TECHNICAL_STOP', 'verdict')
    M['g3_gate_required_when_run'] = (lab(gates={g: s for g, s in good.items() if g != 'G3_REV_PERSISTED'}) == 'TECHNICAL_STOP', 'verdict')
    M['stop_overrides_scores'] = (lab(si={'label': 'BUDGET_STOP', 'reason': 'x'}) == 'BUDGET_STOP', 'verdict')
    M['failed_gate'] = (lab(gates=dict(good, ENV_PROTOCOL={'status': 'FAIL'})) == 'TECHNICAL_STOP', 'verdict')
    rep = {'tests': T, 'mutations': {k: {'killed': bool(v[0]), 'detail': str(v[1])[:160]} for k, v in M.items()}}
    rep['baseline_green'] = all(T.values())
    rep['mutations_killed'] = sum(1 for v in rep['mutations'].values() if v['killed'])
    rep['mutations_total'] = len(M)
    rep['ok'] = rep['baseline_green'] and rep['mutations_killed'] == rep['mutations_total']
    return rep


# ===================================================================================================== TEST915: pipeline
def default_base(mode):
    if os.environ.get('AKB915_ROOT'):
        return Path(os.environ['AKB915_ROOT'])
    root = Path('/content') if Path('/content').exists() else Path.cwd()
    return root / ('AKBASCORE_TEST915_T4' if mode == 'GPU' else 'AKBASCORE_TEST915_T4_SIM')


def verify_provenance_online(rt):
    """informational: fetch the pinned 914_T4 / 912 / 913 files at their commits and compare git blob ids (nothing is imported)"""
    out = {}
    for f, (repo, commit, blob) in PROVENANCE915.items():
        url = 'https://raw.githubusercontent.com/%s/%s/%s' % (repo, commit, f)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AKBASCORE-TEST915'}), timeout=30) as r:
                b = r.read(8 << 20)
            out[f] = {'blob_ok': git_blob_sha1(b) == blob, 'sha256': sha_b(b)}
            if f == '914_T4.py':
                out[f]['sha256_equals_executed_914_T4'] = sha_b(b) == DERIVED_FROM['sha256']
        except Exception as e:
            out[f] = {'status': 'NOT_VERIFIED', 'error': '%s: %s' % (type(e).__name__, str(e)[:120])}
    status = ('PASS' if all(v.get('blob_ok') for v in out.values()) else
              'MISMATCH' if any(v.get('blob_ok') is False for v in out.values()) else 'NOT_VERIFIED')
    return status, out


def stage_gate(rt, R, name, proceed, detail):
    rt.ledger.emit('STAGE_GATE', gate=name, proceed=bool(proceed), detail=detail,
                   note='offline evaluator used ONLY to decide whether the next (more expensive) stage runs')
    rt.log('STAGE_GATE %s proceed=%s %s' % (name, bool(proceed), cjson(detail)[:300]))


def pipeline(rt, R, model_factory=None, run_selftest=True):
    gpu = rt.mode == 'GPU'
    csha = canonical_source_sha(SELF['text'])
    rt.gate('G0_SOURCE_INTEGRITY', csha == SOURCE_SHA256, canonical_sha256=csha, expected=SOURCE_SHA256, file_sha256=SELF['sha256'])
    if csha != SOURCE_SHA256:
        stop('SOURCE_INTEGRITY canonical %s != embedded %s' % (csha, SOURCE_SHA256))
    if gpu:
        gpu_preflight(rt)
        versions_gate(rt)
        dst = rt.drive.status
        rt.gate('G0_DRIVE', dst == 'ACTIVE', drive_status=dst, drive_dir=str(rt.drive.root))
        if dst != 'ACTIVE':
            stop('DRIVE_REQUIRED: Google Drive is not mounted (%s). Nothing was downloaded. Mount Drive (approve the permission window) and '
                 'rerun the cell.' % dst)
    else:
        rt.gate('G0_PREFLIGHT', 'SIMULATED', note='CPU simulation: no GPU')
        rt.gate('G0_VERSIONS', 'SIMULATED', versions={n: pkg_version(n) for n in ('torch', 'transformers', 'numpy')})
        rt.gate('G0_DRIVE', 'SIMULATED', drive_status=rt.drive.status)
    t_ = time.perf_counter()
    if run_selftest:
        st = selftest(rt.root / '_selftest', RunLog(None, quiet=True), model_factory)
        R['selftest_914'] = st
        R['selftest_decode_calls'] = ResourceGuard.decode_calls
        rt.gate('G0_SELFTEST_914_REGRESSION', st['ok'], baseline_green=st['baseline_green'], killed=st['mutations_killed'], total=st['mutations_total'],
                failed_tests=[k for k, v in st['tests'].items() if not v and not k.endswith('_DIAGNOSTIC')],
                survived=[k for k, v in st['mutations'].items() if not v['killed']], seconds=round(time.perf_counter() - t_, 1),
                device_separation=[k for k in st['mutations'] if 'rephase' in k])
        if not st['ok']:
            stop('SELFTEST_914_REGRESSION')
    else:
        rt.gate('G0_SELFTEST_914_REGRESSION', 'SIMULATED', note='skipped by a CPU scripted-policy test (never in a GPU run)')
    s5 = selftest915()
    R['selftest_915'] = s5
    rt.gate('G0_SELFTEST_915', s5['ok'], killed=s5['mutations_killed'], total=s5['mutations_total'],
            failed_tests=[k for k, v in s5['tests'].items() if not v], survived=[k for k, v in s5['mutations'].items() if not v['killed']])
    if not s5['ok']:
        stop('SELFTEST_915')
    ResourceGuard.reset()
    Budget915.reset()
    if gpu:
        rt.facts['provenance_status'], rt.facts['provenance'] = verify_provenance_online(rt)
        rt.log('PROVENANCE %s' % rt.facts['provenance_status'])
        local, sib = revision_gate(rt)
        config_gate(rt, local, sib)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(local), trust_remote_code=False)
    else:
        for g in ('G0_REVISION', 'G0_CONFIG'):
            rt.gate(g, 'SIMULATED')
        rt.facts.update(config_sha256='SIMULATION', tokenizer_sha256=sha_s('CharTokenizer'))
        tok = CharTokenizer()
    tmpl = TemplateABI915(tok)
    rt.tok, rt.tmpl = tok, tmpl
    rt.stop_ids = stop_ids_of(tok)
    rt.special_ids = sorted(set(int(i) for i in getattr(tok, 'all_special_ids', [])))
    rt.nl_ids = enc(tok, RECORD_END)
    rt.q915, rt.ids915, rt.decisions = {}, {}, []
    rt.ctx915 = CFG['max_context'] if gpu else 4096          # CPU tests only: the byte tokenizer needs ~4x the tokens of Qwen3
    checks, info = tokenizer_gate_915(rt, tok, tmpl, gpu)
    man = build_manifest915(rt, info)
    write_json(rt.root / 'manifest.json', man)
    write_json(rt.root / 'truth_manifest.json', {'truth': TRUTH915, 'truth_sha256': jsha(TRUTH915), 'bit_meaning': BIT_MEANING,
                                                 'note': 'closed truth: read only by Env915 and the offline evaluator'})
    msha = jsha(man)
    rt.ledger.emit('MANIFEST_SEALED', manifest_sha256=msha, truth_sha256=jsha(TRUTH915), thresholds=THRESHOLDS_915, plan=PLAN_915)
    rt.gate('G0_MANIFEST', True, manifest_sha256=msha)
    R['manifest_sha256'] = msha
    checkpoint(rt, R, 'G0_MANIFEST')
    if gpu:
        local = download_weights(rt, rt.facts['hub']['siblings'])
        model = load_model(rt, local)
        dev = torch.device('cuda:0')
    else:
        model = (model_factory or tiny_qwen3)()
        dev = torch.device('cpu')
    rt.bind_model(model, tok, dev)
    rt.prefix_ids = enc(tok, tmpl.pre)
    rt.abi = ({'abi': ABI_NAME, 'schema': SCHEMA, 'model_id': MODEL_ID, 'revision': MODEL_REVISION, 'config_sha256': rt.facts['config_sha256'],
               'tokenizer_sha256': rt.facts['tokenizer_sha256'], 'quant': {'load_in_4bit': True, 'quant_type': 'nf4', 'compute_dtype': 'float16',
                                                                           'double_quant': True}, 'H': rt.H, 'NL': rt.NL, 'KVH': rt.KVH, 'HD': rt.HD}
              if gpu else _sim_abi(rt))
    rt.store = ArtifactStore(rt.root, rt.ledger, rt.abi, rt.cuts)
    rt.guard = ResourceGuard(gpu)
    rt.fp16 = FP16Watch(rt.NL)
    if gpu:
        model_abi_gate(rt)
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        rt.facts['free_after_load_gib'] = round(free, 2)
        rt.gate('G0_VRAM', free >= CFG['min_free_after_load_gib'], free_gib=round(free, 2), allocated_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2))
        if free < CFG['min_free_after_load_gib']:
            stop('VRAM_AFTER_LOAD')
    else:
        rt.gate('G0_MODEL_ABI', 'SIMULATED', geometry=[rt.NL, rt.H, rt.QH, rt.KVH, rt.HD], layer_api=rt.api, model_api=rt.mapi)
        rt.gate('G0_VRAM', 'SIMULATED')
    with torch.inference_mode():
        fp16_weights_gate(rt)
        if gpu:
            sdpa_probe(rt)
        else:
            rt.gate('G0_SDPA_T4', 'SIMULATED', note='CPU simulation: no T4 SDPA backend')
    inv = hook_inventory(model)
    rt.gate('G0_HOOKS', hooks_clean(inv), inventory=inv)
    if not hooks_clean(inv):
        stop('HOOKS_PRESENT')
    iso = read_path_isolation(SELF['text'])
    rt.gate('READ_PATH_ISOLATION', iso['ok'], detail=iso)
    iso5 = decision_path_isolation_915(SELF['text'])
    rt.gate('DECISION_PATH_ISOLATION_915', iso5['ok'], detail=iso5)
    if not (iso['ok'] and iso5['ok']):
        stop('ISOLATION')
    stages = R['stages'] = {'G1': 'NOT_RUN', 'G2': 'NOT_RUN', 'G3': 'NOT_RUN'}
    with torch.inference_mode():
        R['W0'] = {'integrity': integrity_digest(model), 'sentinel': weight_sentinel(rt)}
        rt.ledger.emit('WEIGHTS_SEALED', **R['W0'])
        checkpoint(rt, R, 'G0_MODEL')
        rt.guard.start_clock()
        t_ = time.perf_counter()
        Budget915.pre_cartridge()
        pe = forge_prefix(rt, rt.prefix_ids, [CUT915])[CUT915]
        Budget915.on_cartridge(pe)
        rt.ids915['PRE'] = list(rt.prefix_ids)
        g0_abc_smoke(rt, R)
        rt.facts['phase_s']['G0_ABC'] = round(time.perf_counter() - t_, 1)
        checkpoint(rt, R, 'G0_ABC')
        t_ = time.perf_counter()
        stages['G1'] = 'RUN'
        run_g1(rt, R)
        R['g1_eval'] = evaluate_g1(R['g1'], rt.decisions)
        rt.facts['phase_s']['G1'] = round(time.perf_counter() - t_, 1)
        e1 = R['g1_eval']
        stage_gate(rt, R, 'G1->G2', e1['pass'], {k: e1.get(k) for k in ('cross_complete', 'capacity_correct', 'text_correct', 'text_n', 'world_chain')})
        checkpoint(rt, R, 'G1_EVALUATED')
        if not e1['pass']:
            stages['G2'] = stages['G3'] = 'NOT_RUN[G1_NOT_PASSED]'
        else:
            need = PLAN_915['G2']['sequences']
            if Budget915.seqs + need > CFG915['greedy_sequences_max'] or Budget915.tokens + need * CFG915['max_new_action'] > CFG915['generated_tokens_max']:
                raise BudgetStop('G2_DOES_NOT_FIT used=%s' % Budget915.snapshot())
            t_ = time.perf_counter()
            stages['G2'] = 'RUN'
            run_g2(rt, R)
            R['g2_eval'] = evaluate_g2(R['g2'], rt.decisions)
            rt.facts['phase_s']['G2'] = round(time.perf_counter() - t_, 1)
            e2 = R['g2_eval']
            stage_gate(rt, R, 'G2->G3', e2['pass'], {'counts': e2['counts']})
            checkpoint(rt, R, 'G2_EVALUATED')
            remaining = CFG['time_guard_s'] - rt.guard.elapsed()
            need = PLAN_915['G3']['sequences']
            if not e2['pass']:
                stages['G3'] = 'NOT_RUN[G2_NOT_FULL %d/4]' % e2['full']
            elif remaining < CFG915['g3_min_remaining_s']:
                stages['G3'] = 'NOT_RUN[TIME remaining %ds < %ds]' % (remaining, CFG915['g3_min_remaining_s'])
            elif (Budget915.seqs + need > CFG915['greedy_sequences_max'] or
                  Budget915.tokens + need * CFG915['max_new_action'] > CFG915['generated_tokens_max']):
                stages['G3'] = 'NOT_RUN[BUDGET %s]' % Budget915.snapshot()
            else:
                t_ = time.perf_counter()
                stages['G3'] = 'RUN'
                run_g3(rt, R)
                R['g3_eval'] = evaluate_g3(R['g3'], R['g2'], rt.decisions)
                rt.facts['phase_s']['G3'] = round(time.perf_counter() - t_, 1)
                checkpoint(rt, R, 'G3_EVALUATED')
        live = [d for d in rt.decisions if d['arm'] == 'LIVE']
        rt.gate('LIVE_DECISIONS_MOUNT_ONLY', all(d['text'] is None and d['mount'] is not None for d in live), live=len(live),
                note='no live decision ever ingests decoded or native record ids as text; TEXT arms are labelled diagnostics')
        envok = {}
        for sec in ('g1', 'g2'):
            for bid, b in (R.get(sec) or {}).get('branches', {}).items():
                ks = [e['kind'] for e in b['events']]
                envok[bid] = ks.count('ENV_CALL') <= 1 and (('ENV_CALL' not in ks) or ('PBOC_SEALED' in ks[:ks.index('ENV_CALL')]))
        rt.gate('ENV_PROTOCOL', all(envok.values()) and Budget915.env_calls <= CFG915['env_calls_max'], env_calls=Budget915.env_calls, per_branch=envok)
        inv2 = hook_inventory(model)
        rt.gate('END_HOOKS', hooks_clean(inv2), inventory=inv2)
        rt.facts['fp16'] = rt.fp16.summary()
        rt.gate('END_FP16_NUMERICS', rt.fp16.events == 0 and rt.fp16.flushes > 0, **rt.facts['fp16'])
        W1 = {'integrity': integrity_digest(model), 'sentinel': weight_sentinel(rt)}
        rt.gate('END_INTEGRITY', W1['integrity']['sha256'] == R['W0']['integrity']['sha256'] and W1['sentinel'] == R['W0']['sentinel'],
                before=R['W0'], after=W1, frozen=all(not p.requires_grad for p in model.parameters()) and not model.training)
    if gpu:
        rt.facts['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def run_main(mode='GPU', base=None, model_factory=None, run_selftest=True):
    bind_torch()
    t_start = time.perf_counter()
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + os.urandom(3).hex()
    run_dir = Path(base or default_base(mode)) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log = RunLog(run_dir / LOG_NAME)
    rt = Runtime(mode, run_dir, log)
    rt.dev = None
    rt.ledger = EventLedger(run_dir / 'events.jsonl')
    rt.ledger.emit('RUN_START', test=TEST, version=VERSION, mode=mode, run_id=run_id, executed_sha256=SELF['sha256'], model_id=MODEL_ID,
                   model_revision=MODEL_REVISION, cfg=CFG, cfg915=CFG915, source_sha256_canonical=SOURCE_SHA256, research_repo=RESEARCH_REPO,
                   variant=VARIANT, act_dtype=ACT_DTYPE_NAME, derived_from=DERIVED_FROM, cut=CUT915)
    log('TEST915_T4 v%s mode=%s run=%s executed_sha256=%s canonical=%s (Qwen3-8B NF4, FP16, Tesla T4, CUT%d)' % (
        VERSION, mode, run_id, SELF['sha256'], SOURCE_SHA256, CUT915))
    rt.drive = DriveMirror(rt)
    log('NOTE: this program was not GPU-executed by its author (GPU_NOT_RUN_BY_AUTHOR); every value below is measured by this run.')
    ResourceGuard.reset()
    Budget915.reset()
    R, stop_info, tb = {}, None, None
    rt.q915, rt.ids915, rt.decisions = {}, {}, []
    try:
        pipeline(rt, R, model_factory, run_selftest)
    except TechnicalStop as e:
        stop_info, tb = {'label': e.label, 'reason': str(e)}, traceback.format_exc()
        log('%s %s' % (e.label, e))
    except Exception as e:
        oom = type(e).__name__ == 'OutOfMemoryError' or 'out of memory' in str(e).lower()
        stop_info = {'label': 'TECHNICAL_STOP', 'reason': ('OOM: ' if oom else 'EXCEPTION %s: ' % type(e).__name__) + str(e)[:300]}
        tb = traceback.format_exc()
        log('TECHNICAL_STOP %s' % stop_info['reason'])
    verdict = finalize(rt, R, run_dir, stop_info, tb, t_start)
    return verdict, run_dir


def _results_docs(R, decs):
    return {'g1_results.json': {'results': R.get('g1'), 'evaluation': R.get('g1_eval')},
            'g2_results.json': {'results': R.get('g2'), 'evaluation': R.get('g2_eval')},
            'g3_results.json': {'results': R.get('g3'), 'evaluation': R.get('g3_eval')},
            'decisions.json': {'records': decs, 'parser_rule': PARSER_RULE_915}}


def finalize(rt, R, run_dir, stop_info, tb, t_start):
    d = Path(run_dir)
    (d / '915_executed.py').write_bytes(SELF['bytes'])
    gates = rt.gates
    if rt.ledger is not None:
        ok, probs, _ = EventLedger.verify_lines(rt.ledger.path.read_text().splitlines())
        gates['LEDGER_CHAIN'] = {'status': 'PASS' if ok else 'FAIL', 'problems': probs[:10]}
    decs = getattr(rt, 'decisions', [])
    stages = R.get('stages') or {'G1': 'NOT_RUN', 'G2': 'NOT_RUN', 'G3': 'NOT_RUN'}
    verdict = compute_verdict915(gates, stages, R.get('g1_eval'), R.get('g2_eval'), R.get('g3_eval'), stop_info)
    origins = {}
    for sec in ('g2', 'g3'):
        for bid, b in (R.get(sec) or {}).get('branches', {}).items():
            origins[bid] = (b.get('end') or {}).get('origin')
        for tc, t in (R.get(sec) or {}).get('transfer', {}).items():
            origins[t['live']['bid']] = (t['live'].get('end') or {}).get('origin')
    if verdict['STOP_ORIGIN'] is None:
        verdict['STOP_ORIGIN'] = origins
    verdict.update(test=TEST, version=VERSION, mode=rt.mode, run_id=d.name, executed_sha256=SELF['sha256'], model_id=MODEL_ID,
                   model_revision=MODEL_REVISION, cut=CUT915, stop=stop_info, budget=Budget915.snapshot(),
                   statement='Generated by 915_T4.py; the author did not run it on a GPU (GPU_NOT_RUN_BY_AUTHOR). Values are exactly what this run measured.',
                   source_sha256_canonical=SOURCE_SHA256, research_repo=RESEARCH_REPO, derived_from=DERIVED_FROM, fp16=rt.facts.get('fp16'),
                   drive_dir=str(rt.drive.root) if getattr(rt, 'drive', None) and rt.drive.status == 'ACTIVE' else None,
                   g1_summary={k: (R.get('g1_eval') or {}).get(k) for k in ('cross_complete', 'capacity_correct', 'capacity_n', 'text_correct', 'text_n',
                                                                            'obs_only_correct', 'dir_sham_same_action_as_native', 'pred_only')},
                   g2_summary=(R.get('g2_eval') or {}).get('counts'), g3_summary=(R.get('g3_eval') or {}).get('criteria'))
    write_json(d / 'verdict.json', verdict)
    write_json(d / 'technical_checks.json', {'gates': gates, 'required': required_gates_915(stages), 'fp16': rt.fp16.summary() if getattr(rt, 'fp16', None) else None,
                                             'abc_smoke': R.get('abc'), 'selftest_914': R.get('selftest_914'), 'selftest_915': R.get('selftest_915'),
                                             'stages': stages})
    for name, doc in _results_docs(R, decs).items():
        write_json(d / name, doc)
    write_json(d / 'questions.json', {k: {'q': v['q'], 'sha256': v['sha256'], 'ids_sha256': v['ids_sha256'], 'tokens': len(v['ids'])}
                                      for k, v in (getattr(rt, 'q915', None) or {}).items()})
    write_json(d / 'bodies.json', {k: {'ids': v, 'ids_sha256': ids_sha(v), 'tokens': len(v)} for k, v in (getattr(rt, 'ids915', None) or {}).items()})
    if rt.store is not None:
        write_json(d / 'cartridge_index.json', rt.store.index_doc())
    write_json(d / 'model_abi.json', {'abi': getattr(rt, 'abi', None), 'report': rt.facts.get('model_report'), 'file_sha256': rt.facts.get('file_sha256'),
                                      'hub': rt.facts.get('hub'), 'weights': rt.facts.get('weights'), 'layer_api': getattr(rt, 'api', None),
                                      'model_api': getattr(rt, 'mapi', None)})
    env = {'versions': rt.facts.get('versions') or {n: pkg_version(n) for n in ('torch', 'transformers', 'bitsandbytes', 'accelerate', 'huggingface_hub')},
           'platform': platform.platform(), 'python': platform.python_version(), 'gpu': rt.gates.get('G0_PREFLIGHT'),
           'env': {k: v for k, v in os.environ.items() if k.startswith('AKB915_')}}
    write_json(d / 'environment.json', env)
    write_json(d / 'source_provenance.json', {'derived_from': DERIVED_FROM, 'pinned': PROVENANCE915, 'engine_reuse': ENGINE_REUSE_915,
                                              'transfer_table': TRANSFER_TABLE_915, 'online_verification': rt.facts.get('provenance'),
                                              'online_status': rt.facts.get('provenance_status'), 'executed_sha256': SELF['sha256'],
                                              'engine_provenance_914': [dict(zip(('file', 'blob', 'function', 'source_sha256_16', 'test914_function',
                                                                                  'reason_changes'), x)) for x in SOURCE_PROVENANCE]})
    write_json(d / 'resources.json', {'budget_used': Budget915.snapshot(), 'budget': CFG915, 'plan': PLAN_915, 'decode_calls_8b': ResourceGuard.decode_calls,
                                      'selftest_decode_calls': R.get('selftest_decode_calls'), 'forges': ResourceGuard.forges,
                                      'phase_s': rt.facts.get('phase_s'), 'load_s': rt.facts.get('load_s'), 'total_s': round(time.perf_counter() - t_start, 1),
                                      'gpu_peak_allocated_gib': rt.facts.get('peak_gib'), 'free_after_load_gib': rt.facts.get('free_after_load_gib'),
                                      'min_free_gib_seen': round(rt.guard.peak_free_min / 2 ** 30, 2) if rt.guard and rt.guard.peak_free_min else None,
                                      'cartridge_bytes_total': sum(e['bytes'] for e in rt.store.index.values()) if rt.store else 0})
    if tb:
        (d / 'traceback.txt').write_text(tb, encoding='utf-8')
    if rt.ledger is not None:
        rt.ledger.emit('RUN_END', label=verdict['LABEL'], verdict_sha256=jsha(verdict))
    files = {}
    for p in sorted(d.rglob('*')):
        if p.is_file() and p.name != 'receipt.json':
            files[str(p.relative_to(d))] = {'sha256': sha_b(p.read_bytes()), 'bytes': p.stat().st_size}
    write_json(d / 'receipt.json', {'run_id': d.name, 'files': files, 'files_sha256': jsha(files), 'label': verdict['LABEL']})
    zp = d.parent / (d.name + '.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob('*')):
            rel = str(p.relative_to(d))
            if p.is_file() and not rel.startswith('_'):
                z.write(p, d.name + '/' + rel)
    zs = sha_b(zp.read_bytes())
    (d.parent / (d.name + '.zip.sha256')).write_text('%s  %s\n' % (zs, zp.name))
    rt.log('ZIP %s sha256=%s (all cartridges included)' % (zp, zs))
    rt.log('VERDICT %s' % cjson({k: verdict[k] for k in ('TECHNICAL_VERDICT', 'NATIVE_PBOC_VERDICT', 'REFERENCE_VERDICT', 'PBOC_CAPACITY_VERDICT',
                                                         'ADDRESSABILITY_VERDICT', 'SEMANTIC_RECONCILIATION_VERDICT', 'TRANSFER_VERDICT', 'LABEL')}))
    if getattr(rt, 'drive', None) is not None:
        try:
            rt.drive.final(rt, d, zp, d.parent / (d.name + '.zip.sha256'))
        except Exception as e:
            rt.log('!!!!!!!! DRIVE TRANSFER FAILED (%s: %s). Local results are complete at %s and %s' % (type(e).__name__, e, d, zp))
    return verdict


# ===================================================================================================== TEST915: offline recompute
def recompute(run_dir):
    """offline (no model): ledger chain, manifest and truth seals, cartridge index vs events and files, every decision vs its event and
    its sealed question, every parse re-run, branch event order and env protocol from the ledger, every evaluation and the verdict
    recomputed with the live functions. A record recomputation is not a GPU re-execution."""
    d = Path(run_dir)
    out, bad = {}, []
    ok, probs, ev = EventLedger.verify_lines((d / 'events.jsonl').read_text(encoding='utf-8').splitlines())
    out['ledger_chain'] = ok
    if not ok:
        bad.append('LEDGER %s' % probs[:5])
    tech = json.loads((d / 'technical_checks.json').read_text())
    ver = json.loads((d / 'verdict.json').read_text())
    if not (d / 'manifest.json').exists():
        v2 = compute_verdict915(dict(tech['gates']), tech['stages'], None, None, None, ver.get('stop'))
        out['manifest_present'] = False
        out['no_decision_before_manifest'] = not any(e['kind'] == 'DECISION' for e in ev)
        out['verdict_equal'] = all(jnorm(v2[k]) == jnorm(ver[k]) for k in ('TECHNICAL_VERDICT', 'LABEL', 'NEXT_STEP', 'ROOT_CAUSE'))
        out['ok'] = all(v for k, v in out.items() if isinstance(v, bool) and k != 'manifest_present')
        out['problems'] = bad[:20]
        return out
    man = json.loads((d / 'manifest.json').read_text())
    tm = json.loads((d / 'truth_manifest.json').read_text())
    sealed = [e for e in ev if e['kind'] == 'MANIFEST_SEALED']
    out['manifest_seal'] = bool(sealed) and sealed[0]['payload']['manifest_sha256'] == jsha(man)
    out['truth_seal'] = (bool(sealed) and sealed[0]['payload']['truth_sha256'] == jsha(tm['truth']) == man['truth_sha256'] and
                         tm['truth'] == jnorm(TRUTH915))
    first_dec = min([e['seq'] for e in ev if e['kind'] == 'DECISION'] or [10 ** 9])
    out['sealed_before_first_decision'] = bool(sealed) and sealed[0]['seq'] < first_dec
    idx = json.loads((d / 'cartridge_index.json').read_text()) if (d / 'cartridge_index.json').exists() else {'entries': []}
    cw = {e['payload']['cid']: e['payload'] for e in ev if e['kind'] == 'CARTRIDGE_WRITTEN'}
    out['cartridge_index_matches_events'] = (jsha(idx['entries']) == idx.get('entries_sha256') and len(cw) == len(idx['entries']) and
                                            all(cw.get(x['cid'], {}).get('sha256') == x['sha256'] for x in idx['entries']))
    present = [x for x in idx['entries'] if (d / x['file']).exists()]
    out['cartridge_files_checked'] = len(present)
    out['cartridge_files_sha_ok'] = all(sha_b((d / x['file']).read_bytes()) == x['sha256'] for x in present)
    bodies = json.loads((d / 'bodies.json').read_text())
    br_ev = {e['payload']['key']: e['payload'] for e in ev if e['kind'] == 'BODY_REGISTERED'}
    out['bodies_match_events'] = all(k in ('PRE', 'ABC') or (br_ev.get(k, {}).get('ids_sha256') == ids_sha(v['ids']) == v['ids_sha256'])
                                     for k, v in bodies.items() if not k.endswith('.L')) and all(k in bodies for k in br_ev)
    qs = json.loads((d / 'questions.json').read_text())
    qev = {e['payload']['qkey']: e['payload'] for e in ev if e['kind'] == 'QUESTION_SEALED'}
    out['questions_match_events'] = (set(qs) == set(qev) and all(sha_s(v['q']) == v['sha256'] == qev[k]['q_sha256'] and v['ids_sha256'] == qev[k]['ids_sha256']
                                                                for k, v in qs.items()))
    decs = json.loads((d / 'decisions.json').read_text())['records']
    dev_ = {e['payload']['rid']: (e['seq'], e['payload']) for e in ev if e['kind'] == 'DECISION'}
    sp = set(man.get('special_ids') or [])
    dok, pok = True, True
    for r in decs:
        e = dev_.get(r['rid'])
        if (e is None or e[1]['gen_ids'] != r['gen_ids'] or e[1]['gen_ids_sha256'] != ids_sha(r['gen_ids']) or e[1]['raw_sha256'] != sha_s(r['raw'])
                or r['raw_sha256'] != sha_s(r['raw']) or e[1]['q_sha256'] != r['q_sha256'] or qs.get(r['qkey'], {}).get('sha256') != r['q_sha256']
                or e[1]['mount_seal_sha256'] != r['mount_seal_sha256'] or e[1]['ended'] != r['ended']):
            dok = False
            bad.append('DECISION %s' % r['rid'])
        st, _ = compile_status915(r['gen_ids'], r['ended'], sp)
        if st != r['compile_status']:
            pok = False
            bad.append('COMPILE %s' % r['rid'])
        if st == 'VALID':
            if r['parser'] == 'PBOC':
                c = r['pboc_ctx']
                p = parse_pboc915(r['raw'], c['intent'], c['episode'], c['forbidden'])
                a2 = {'op': 'BELIEF', 'fields': p['fields']} if p['ok'] else {'op': 'INVALID', 'why': p['why']}
            else:
                a2 = parse_action915(r['raw'], r['ops'])
            if jnorm(a2) != jnorm(r['action']):
                pok = False
                bad.append('PARSE %s' % r['rid'])
    out['decisions_match_events'] = dok and len(dev_) == len(decs)
    out['parses_recomputed_equal'] = pok
    bev = {}
    for e in ev:
        if e['kind'] == 'BRANCH_EVENT':
            bev.setdefault(e['payload']['branch'], []).append({'kind': e['payload']['ev']})
    g1 = json.loads((d / 'g1_results.json').read_text())
    g2 = json.loads((d / 'g2_results.json').read_text())
    g3 = json.loads((d / 'g3_results.json').read_text())
    orders = {}
    for sec in (g1.get('results') or {}, g2.get('results') or {}):
        for bid, b in sec.get('branches', {}).items():
            if 'ENV_CALL' in [x['kind'] for x in b['events']]:
                own = bev.get(bid, [])
                inh = (b.get('info') or {}).get('inherited_events', 0)
                parent = bev.get((b.get('info') or {}).get('forked_from'), [])[:inh]
                orders[bid] = event_order_ok(parent + own) and [x['kind'] for x in b['events']] == [x['kind'] for x in parent + own]
    out['branch_event_order_from_ledger'] = all(orders.values())
    envs = [e for e in ev if e['kind'] == 'BRANCH_EVENT' and e['payload']['ev'] == 'ENV_CALL']
    per = {}
    for e in envs:
        per[e['payload']['branch']] = per.get(e['payload']['branch'], 0) + 1
    out['env_protocol_from_ledger'] = len(envs) <= man['cfg915']['env_calls_max'] and all(v == 1 for v in per.values())
    stage_seq = {}
    for rid, (sq, p) in dev_.items():
        stg = 'G3' if p['phase'].startswith('G3') else rid[:2] if rid[:2] in ('G1', 'G2') else 'G0'
        stage_seq.setdefault(stg, []).append(sq)
    sg = True
    for e in ev:
        if e['kind'] == 'STAGE_GATE':
            a_, b_ = e['payload']['gate'].split('->')
            sg = sg and max(stage_seq.get(a_, [-1])) < e['seq'] < min(stage_seq.get(b_, [10 ** 9]))
    out['stage_gates_between_stages'] = sg
    e1 = evaluate_g1(g1['results'], decs) if g1.get('evaluation') is not None else None     # evaluated live only after a complete stage
    e2 = evaluate_g2(g2['results'], decs) if g2.get('evaluation') is not None else None
    e3 = evaluate_g3(g3['results'], g2.get('results'), decs) if g3.get('evaluation') is not None else None
    stg = tech.get('stages') or {}
    out['evaluations_present_for_completed_stages'] = ((g1.get('evaluation') is not None) == (stg.get('G1') == 'RUN' and ver.get('stop') is None) and
                                                       (g2.get('evaluation') is not None) == (stg.get('G2') == 'RUN' and ver.get('stop') is None) and
                                                       (g3.get('evaluation') is not None) == (stg.get('G3') == 'RUN' and ver.get('stop') is None))
    out['g1_eval_equal'] = jnorm(e1) == jnorm(g1.get('evaluation'))
    out['g2_eval_equal'] = jnorm(e2) == jnorm(g2.get('evaluation'))
    out['g3_eval_equal'] = jnorm(e3) == jnorm(g3.get('evaluation'))
    v2 = compute_verdict915(dict(tech['gates']), tech['stages'], e1, e2, e3, ver.get('stop'))
    keys = ('TECHNICAL_VERDICT', 'PHYSICAL_VERDICT', 'NATIVE_PBOC_VERDICT', 'REFERENCE_VERDICT', 'PBOC_CAPACITY_VERDICT', 'ADDRESSABILITY_VERDICT',
            'SEMANTIC_RECONCILIATION_VERDICT', 'TRANSFER_VERDICT', 'LABEL', 'LABEL_IF_REAL', 'NEXT_STEP', 'ROOT_CAUSE')
    out['verdict_equal'] = all(jnorm(v2[k]) == jnorm(ver[k]) for k in keys)
    out['ok'] = all(v for k, v in out.items() if isinstance(v, bool))
    out['problems'] = bad[:20]
    out['note'] = 'record recomputation only; not a GPU re-execution'
    return out


# ===================================================================================================== entry points
def _self_bytes():
    f = globals().get('__file__')
    if f and Path(f).is_file():
        return Path(f).read_bytes()
    return b''


SELF = {'bytes': _self_bytes()}
SELF['text'] = SELF['bytes'].decode('utf-8') if SELF['bytes'] else ''
SELF['sha256'] = sha_b(SELF['bytes'])


def _in_notebook():
    return not SELF['bytes'] and 'ipykernel' in sys.modules


def _notebook_source():
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:
        return None
    if ip is None:
        return None
    cands = []
    for get in (lambda: ip.history_manager.input_hist_raw[-1], lambda: ip.user_ns['_ih'][-1]):
        try:
            cands.append(get())
        except Exception:
            pass
    for s in cands:
        if isinstance(s, str) and 'def notebook_launch(' in s and _SRC_HASH_RE.search(s):
            return s
    return None


def launch_file(p, say):
    """shared by the pasted-file cell and the short embedded launcher: GPU check (nvidia-smi only), bitsandbytes only if missing,
    Drive mount (REQUIRED), then the verified file runs as a subprocess"""
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        gpus = [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
    except Exception:
        gpus = []
    ok = len(gpus) == 1 and 'T4' in gpus[0] and gpus[0].replace(' ', '').endswith(',7.5')
    say('[3/6] GPU %s' % (gpus or 'none'))
    if not ok:
        say('STOP: TEST915_T4 needs exactly one NVIDIA Tesla T4 (cc 7.5). Runtime > Change runtime type > T4 GPU. Nothing was downloaded; Drive untouched.')
        return 4
    if importlib.util.find_spec('bitsandbytes') is None:
        say('[4/6] bitsandbytes missing -> pip install bitsandbytes>=0.43.0 (nothing else is installed or upgraded)')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes>=0.43.0'])
    else:
        say('[4/6] bitsandbytes present')
    try:
        from google.colab import drive
        drive.mount(str(DRIVE_MOUNT))
    except Exception as e:
        say('!!!!!!!! DRIVE MOUNT FAILED (%s: %s)' % (type(e).__name__, e))
    if not (DRIVE_MOUNT / 'MyDrive').is_dir():
        say('TECHNICAL_STOP[DRIVE_REQUIRED]: Google Drive is not mounted. Nothing was downloaded or run. Rerun the cell and approve the '
            'Google Drive permission window.')
        return 5
    say('[5/6] Google Drive mounted: results -> %s/MyDrive/%s/<run_id>/' % (DRIVE_MOUNT, DRIVE_FOLDER))
    say('[6/6] running %s' % p)
    proc = subprocess.Popen([sys.executable, '-u', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=dict(os.environ, PYTHONUNBUFFERED='1'))
    run_dir = None
    for line in proc.stdout:
        print(line, end='', flush=True)
        if line.startswith('RUN_DIR '):
            run_dir = line.split(' ', 1)[1].strip()
    rc = proc.wait()
    say('\n================ TEST915 SUMMARY (T4) ================')
    if not run_dir or not (Path(run_dir) / 'verdict.json').exists():
        say('!!!!!!!! the experiment process ended without a final verdict (exit code %s). Completed stages, if any, are on Drive under '
            '%s/MyDrive/%s/<run_id>/checkpoints/ and locally under /content/AKBASCORE_TEST915_T4/.' % (rc, DRIVE_MOUNT, DRIVE_FOLDER))
        return rc or 1
    v = json.loads((Path(run_dir) / 'verdict.json').read_text())
    for k in ('TECHNICAL_VERDICT', 'PHYSICAL_VERDICT', 'NATIVE_PBOC_VERDICT', 'REFERENCE_VERDICT', 'PBOC_CAPACITY_VERDICT', 'ADDRESSABILITY_VERDICT',
              'SEMANTIC_RECONCILIATION_VERDICT', 'TRANSFER_VERDICT', 'LABEL', 'ROOT_CAUSE', 'NEXT_STEP'):
        say('%-32s %s' % (k, v.get(k)))
    dt = Path(run_dir) / 'drive_transfer.json'
    t = json.loads(dt.read_text()) if dt.exists() else {'status': 'NO_REPORT'}
    if t.get('status') == 'OK':
        say('DRIVE TRANSFER OK (SHA-256 verified): %s' % t.get('drive_dir'))
    else:
        say('!!!!!!!! DRIVE TRANSFER %s: see %s. Local results: %s' % (t.get('status'), dt, run_dir))
    say('local run dir: %s' % run_dir)
    return rc


def notebook_launch():
    """single-cell Colab launch of the pasted file: integrity -> write this exact code to a file -> launch_file"""
    def say(*a):
        print(*a, flush=True)
    say('AKBASCORE TEST915_T4 v%s - single-cell Colab launch (Tesla T4, Qwen3-8B NF4, FP16, CUT%d)' % (VERSION, CUT915))
    src = _notebook_source()
    if src is None:
        say('STOP: the cell text could not be read from the notebook history. Paste the WHOLE 915_T4.py into ONE cell and run that cell.')
        return 2
    canon = canonical_source_sha(src)
    if canon != SOURCE_SHA256:
        say('STOP SOURCE_SHA256_MISMATCH: pasted code %s, embedded %s. The cell is incomplete or changed; nothing was run.' % (canon, SOURCE_SHA256))
        return 2
    say('[1/6] source integrity OK  canonical sha256 %s' % canon)
    d = Path(os.environ.get('AKB915_LAUNCHER_DIR', '/content/TEST915_T4_code'))
    d.mkdir(parents=True, exist_ok=True)
    b = (src.replace('\r\n', '\n').strip() + '\n').encode('utf-8')
    p = d / ('915_T4_%s.py' % canon[:12])
    if p.exists() and p.read_bytes() != b:
        p = d / ('915_T4_%s_%s.py' % (canon[:12], sha_b(b)[:8]))
    if not p.exists():
        p.write_bytes(b)
    if canonical_source_sha(p.read_text(encoding='utf-8')) != SOURCE_SHA256:
        say('STOP: the written file %s does not verify' % p)
        return 2
    say('[2/6] code file %s  sha256 %s' % (p, sha_b(p.read_bytes())))
    if os.environ.get('AKB915_LAUNCHER_DRYRUN') == '1':
        say('DRYRUN_OK %s' % p)
        return 0
    return launch_file(p, say)


def main(argv=None):
    ap = argparse.ArgumentParser(description='AKBASCORE TEST915_T4 v1.0 (Qwen3-8B NF4 / FP16 on one Tesla T4)')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--recompute', metavar='RUN_DIR')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if not SELF['bytes']:
        print('TECHNICAL_STOP: 915_T4.py must run from a file (executed-source binding needs its bytes)')
        return 2
    if a.recompute:
        r = recompute(a.recompute)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        bind_torch()
        rep = {'selftest_914_regression': selftest(Path(a.out or default_base('SELFTEST')) / ('selftest_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))),
               'selftest_915': selftest915()}
        rep['ok'] = rep['selftest_914_regression']['ok'] and rep['selftest_915']['ok']
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep['ok'] else 1
    v, d = run_main('SIMULATION' if a.simulate else 'GPU', a.out)
    print('RUN_DIR %s' % d)
    return 0 if v['LABEL'] not in ('TECHNICAL_STOP', 'BUDGET_STOP') else 1


if __name__ == '__main__':
    if _in_notebook():
        _AKB915_RC = notebook_launch()
    else:
        sys.exit(main())
