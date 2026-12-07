#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AKBASCORE TEST914_T4 v1.0 - Silicon Hippocampus physical memory engine on ONE NVIDIA Tesla T4 (16 GB, cc 7.5),
Qwen/Qwen3-8B NF4 double-quant, FP16 activations and KV cache, FP32 RoPE tables.

Derived from 914.py of ceceli33/titan-cognitive-core-v4 (commit d9c9a0a, sha256 741a98ae...47f8; the L4 / Qwen3-14B / BF16 build).
914.py is unchanged. Experiment logic G0..G5, explicit split engine, thresholds and calibration rules are the same; this file
changes the hardware, the model, the numeric format (BF16 -> FP16 everywhere) and adds FP16 overflow / NaN / Inf guards.

STATUS OF THIS FILE: written and CPU-tested by its author (static checks, CPU self-test, numpy fake-torch toy-Qwen3 simulation in
FP16 and mutation tests). It has NOT been executed on a GPU by its author. Nothing in this file is GPU-verified.

COLAB (the intended use): Runtime > Change runtime type > T4 GPU, paste this WHOLE file into ONE cell and run it. Nothing else is
needed. The cell checks its own canonical SHA-256 (SOURCE_SHA256), checks the GPU (nvidia-smi, no download, no Drive), installs
bitsandbytes only if missing, mounts Google Drive (approve the Google permission window), writes itself to /content/TEST914_T4_code/
and runs there as a subprocess. Every completed phase is checkpointed to Drive, the final results (ZIP with all cartridges included)
are copied to /content/drive/MyDrive/AKBASCORE_TEST914_T4/<run_id>/ and every copied file is read back and SHA-256-verified; a Drive
failure is reported in a banner and in drive_transfer.json, never hidden.

  python 914_T4.py                 full experiment G0..G5 on one T4 (outputs: /content/AKBASCORE_TEST914_T4/<run_id>/)
  python 914_T4.py --selftest      engine / store / ledger / evaluator self-test with mutation tests (no model download)
  python 914_T4.py --simulate      CPU-only end-to-end run of G1..G5 on a tiny random Qwen3 (SIMULATION_ONLY, never a scientific result)
  python 914_T4.py --recompute DIR offline recomputation of every count, selection and verdict from the files of one run

Principles: frozen model (eval, inference_mode, requires_grad False, weight integrity digest before/after); no training, LoRA, RAG,
embedding search, oracle, logit bias or answer correction; no hooks and no method swap (explicit split engine over the model's own
decoder layers); raw text only for forging cartridges and for the labelled TEXT reference; SHA-256 on tensors, files, index, manifest
and ledger; append-only cartridges and a hash-chained event ledger; observation (scoring) never enters the read path.
"""
import os, sys, re, json, time, math, hashlib, platform, traceback, zipfile, argparse, random, inspect, ast, symtable
import textwrap, struct, weakref, gc, subprocess, importlib.util, urllib.request
from pathlib import Path

if 'ipykernel' in sys.modules and '__file__' not in globals():
    print('TEST914: cell loaded. If no "TEST914 SUMMARY" or "STOP" line appears at the end, the cell was pasted incompletely.', flush=True)

torch = None                      # bound by bind_torch(); the module imports nothing heavy at import time

TEST = '914_T4'
VARIANT = 'T4'
VERSION = '1.0'
SCHEMA = 'AKBASCORE_TEST914_T4_SCHEMA_1'
ABI_NAME = 'AKBASCORE_QWEN3_8B_NF4_FP16_T4_V1'          # new ABI: cartridges of 914.py (14B/BF16) are refused
MODEL_ID = 'Qwen/Qwen3-8B'
# Real Hugging Face commit of Qwen/Qwen3-8B (repository "Files and versions" page, latest commit b968826 "Create LICENSE").
# It is re-verified at run time with huggingface_hub (model_info(revision=...).sha must equal it) and every download uses it.
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
ACT_DTYPE_NAME = 'float16'                         # activations, KV cache, cartridge tensors (RoPE tables and rephase math: FP32)
FP16_MAX = 65504.0
DERIVED_FROM = {'repo': 'ceceli33/titan-cognitive-core-v4', 'commit': 'd9c9a0ae932a01e4d6722ccc020c3072602c1a27', 'file': '914.py',
                'git_blob': 'bde2b5b906d17cbdee0ba0e2bfeda2a6d3ed3a46',
                'sha256': '741a98ae34eea21384ba5616f5191fb2e2f9165533b6917139ab3e697b7947f8',
                'canonical_sha256': 'ef09929361218a2d2b9b14196797e1b64dd38b0c6934d48f3c80a8bb259c4872'}


def act_dtype():
    return torch.float16
REPO = 'ceceli33/titan-cognitive-core-v3'
REPO_COMMIT = 'f7812bdcb5b89349ed678f764eab8c28d988678c'          # historical v3 sources (read-only; hashes unchanged)
RESEARCH_REPO = 'ceceli33/titan-cognitive-core-v4'                  # current research repository (recorded only; nothing is pushed)
# Canonical SHA-256 of this file: computed with the hex of the next line replaced by 64 zeros, CRLF -> LF, leading and trailing
# whitespace stripped (Colab adds a blank first line to a pasted cell) plus one final newline. It lets a pasted Colab cell verify
# that it is complete and unchanged.
SOURCE_SHA256 = '273efe5e9b4a3029322b22d152e002f89692ffeef44bf67d71558310b55e3daa'
_SRC_HASH_RE = re.compile(r"^SOURCE_SHA256 = '[0-9a-f]{64}'", re.M)
DRIVE_MOUNT = Path('/content/drive')
DRIVE_FOLDER = 'AKBASCORE_TEST914_T4'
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
    'time_guard_s': 90 * 60,                       # counted from the end of model load (download/load time is recorded separately)
    'calib_readouts_max': 144,
    'decode_calls_max': 320,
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


def forge_split(rt, design, split, cuts):
    for p in [x for x in design['public']['pairs'] if x['split'] == split]:
        for x in ('XA', 'XB', 'S'):
            forge_independent(rt, '%s.%s' % (p['pid'], x), design['public']['segments']['%s.%s' % (p['pid'], x)]['ids'], cuts,
                              'SHAM' if x == 'S' else 'WORLD')


def run_specs(rt, specs, cut, out):
    """readouts are appended as they happen, so a stopped run still reports every completed readout"""
    for s in specs:
        s2 = dict(s)
        if s2['cut'] == 'SEL':
            s2['cut'] = cut
        out.append(readout(rt, s2))
    return out


def g5_smoke(rt, design, cut, R):
    pub = design['public']
    seg = pub['segments']
    forge_independent(rt, 'D5', seg['D5']['ids'], [cut], 'SMOKE')
    recs = R['smoke_records'] = []
    for s in pub['smoke']:
        for r in ('X', 'Y'):
            forge_independent(rt, '%s.%s' % (s['sid'], r), seg['%s.%s' % (s['sid'], r)]['ids'], [cut], 'SMOKE')
        mem = Memory(rt)
        gen, first = greedy_answer(rt, mem, s['selection_ids'], 'G5')
        del mem
        dec = rt.tok.decode(gen, skip_special_tokens=True)
        rec = {'sid': s['sid'], 'selection_ids_sha256': ids_sha(s['selection_ids']), 'selection_gen_ids': gen, 'selection_decoded': dec,
               'selection_first_logits': logits_summary(first)}
        rt.ledger.emit('SELECTION', sid=s['sid'], gen_ids=gen, gen_ids_sha256=ids_sha(gen), decoded_sha256=sha_s(dec))
        st, hs, why = parse_selection(dec, list(s['handles']))
        rec['parse'] = st
        if st == 'OK':
            spec = {'rid': 'SMOKE/%s/ANSWER' % s['sid'], 'phase': 'G5', 'arm': 'SMOKE', 'cut': cut, 'mount': ['PRE'] + [s['handles'][h] for h in hs],
                    'text': None, 'suffix': suffix_key(s['q'])}
            a = readout(rt, spec)
            rec.update(answer_rid=a['rid'], answer_gen_ids=a['gen_ids'], answer_decoded=a['decoded'], answer_mount=a['mount'],
                       answer_mount_seal_sha256=a['mount_seal_sha256'], answer_event_seq=a['event_seq'])
        else:
            rec['answer_status'] = 'NOT_RUN_FORMAT_FAIL'
        rt.log('SMOKE %s select=%r parse=%s' % (s['sid'], dec[:60], st))
        recs.append(rec)
    rt.gate('G5_EXECUTED', len(recs) == len(pub['smoke']) == 4, cases=len(recs))
    return recs


def experiment(rt, design, plan, cases, R):
    pub = design['public']
    seg = pub['segments']
    t_ = time.perf_counter()
    forge_prefix(rt, rt.prefix_ids, rt.cuts)
    forge_independent(rt, 'D', seg['D']['ids'], rt.cuts, 'DISTRACTOR')
    tech = g1_native_equality(rt, design, R)
    rt.facts['phase_s']['G1'] = round(time.perf_counter() - t_, 1)
    c0 = next(c for c in rt.cuts if tech[str(c)])
    st_ok, mr_ok, ch_ok, g3 = g3_store_and_child(rt, design, c0, R, 'first_valid_cut')
    rt.gate('G3_STORE', st_ok, cut=c0, **{k: v for k, v in g3.items() if isinstance(v, bool)}, refusals=g3['store_refusals'])
    rt.gate('G3_MOUNT_REPEAT', mr_ok, cut=c0)
    rt.gate('G3_CHILD', ch_ok, cut=c0)
    if not (st_ok and mr_ok and ch_ok):
        stop('G3')
    checkpoint(rt, R, 'G1_G3')
    t_ = time.perf_counter()
    forge_split(rt, design, 'CAL', rt.cuts)
    g2_rope_abi(rt, design, R)
    rt.ledger.emit('CALIBRATION_BEGIN', readouts=len([s for s in plan if s['phase'] in ('CALIB', 'CALIB_TEXT')]))
    order = {c: i for i, c in enumerate(rt.cuts)}
    cal_specs = sorted([s for s in plan if s['phase'] == 'CALIB'], key=lambda s: order[s['cut']]) + [s for s in plan if s['phase'] == 'CALIB_TEXT']
    R['calibration_records'] = []
    run_specs(rt, cal_specs, None, R['calibration_records'])
    rt.facts['phase_s']['G2'] = round(time.perf_counter() - t_, 1)
    cal = evaluate_calibration(design, cases, R['calibration_records'], rt.cuts)
    rt.ledger.emit('CALIBRATION_EVALUATED', per_cut=cal['per_cut'], text=cal['TEXT'])
    sel, why = select_cut(cal, tech, rt.cuts)
    R['calibration'] = cal
    R['selection'] = why
    rt.ledger.emit('CUT_SELECTED', cut=sel, why=why)
    rt.gate('G2_CUT_SELECTED', sel is not None, selected=sel, rule=SELECTION_RULE, why=why, per_cut=cal['per_cut'])
    if sel is None:
        stop('NO_CUT_SELECTED')
    rt.log('CUT_SELECTED %s %s' % (sel, cjson(why)))
    checkpoint(rt, R, 'G2_CALIBRATION')
    if sel == c0:
        rt.gate('G3_SELECTED_CUT', st_ok and mr_ok and ch_ok, cut=sel, same_as_first=True)
    else:
        a, b, c, _ = g3_store_and_child(rt, design, sel, R, 'selected_cut')
        rt.gate('G3_SELECTED_CUT', a and b and c, cut=sel, same_as_first=False)
        if not (a and b and c):
            stop('G3_SELECTED_CUT')
    t_ = time.perf_counter()
    forge_split(rt, design, 'HELD', [sel])
    for p in [x for x in pub['pairs'] if x['split'] == 'HELD']:
        for d in ('A', 'B'):
            rt.store.relabel_copy(cid_of('%s.X%s' % (p['pid'], d), sel), cid_of('%s.X%s.L' % (p['pid'], d), sel), 'LBL.%s.%s' % (p['pid'], d), 'LABEL_ONLY')
    rt.ledger.emit('HELDOUT_BEGIN', cut=sel)
    held_specs = [s for s in plan if s['phase'] == 'HELD']
    R['heldout_records'] = []
    run_specs(rt, held_specs, sel, R['heldout_records'])
    rt.gate('G4_EXECUTED', len(R['heldout_records']) == len(held_specs) == 80, readouts=len(R['heldout_records']))
    held = evaluate_heldout(design, cases, R['heldout_records'])
    rt.ledger.emit('HELDOUT_EVALUATED', counts=held['counts'], paired=held['paired_both_correct'], label_only_identical=held['label_only_identical'])
    R['heldout'] = held
    rt.gate('G4_LABEL_ONLY_IDENTICAL', held['label_only_identical'], detail=held['label_only'])
    rt.facts['phase_s']['G4'] = round(time.perf_counter() - t_, 1)
    checkpoint(rt, R, 'G4_HELDOUT')
    t_ = time.perf_counter()
    g5_smoke(rt, design, sel, R)
    R['smoke'] = evaluate_smoke(design, R['smoke_records'])
    rt.ledger.emit('SMOKE_EVALUATED', verdict=R['smoke']['verdict'])
    rt.facts['phase_s']['G5'] = round(time.perf_counter() - t_, 1)
    checkpoint(rt, R, 'G5_SMOKE')
    f = R['g1']['fixtures']
    R['physical'] = {'selected_cut': sel, 'exact': all(x['C'][str(sel)]['bitwise'] for x in f),
                     'per_fixture_bitwise': {x['fid']: x['C'][str(sel)]['bitwise'] for x in f}}
    return sel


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


# ===================================================================================================== outputs, recompute, main
def default_base(mode):
    if os.environ.get('AKB914_ROOT'):
        return Path(os.environ['AKB914_ROOT'])
    root = Path('/content') if Path('/content').exists() else Path.cwd()
    return root / ('AKBASCORE_TEST914_T4' if mode == 'GPU' else 'AKBASCORE_TEST914_T4_SIM')


def verify_provenance_online(rt):
    """optional: fetch the six pinned files from GitHub at the pinned commit, check git blob ids and function segment hashes.
    Informational only (914 imports nothing from them); a mismatch is reported loudly, never silently updated."""
    out = {}
    for f, blob in PROVENANCE_FILES.items():
        url = 'https://raw.githubusercontent.com/%s/%s/%s' % (REPO, REPO_COMMIT, f)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'AKBASCORE-TEST914'}), timeout=30) as r:
                b = r.read(8 << 20)
            src = b.decode('utf-8')
            segs = {n.name: sha_s(ast.get_source_segment(src, n))[:16] for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            exp = {x[2]: x[3] for x in SOURCE_PROVENANCE if x[0] == f}
            out[f] = {'blob_ok': git_blob_sha1(b) == blob, 'segments_ok': {k: segs.get(k) == v for k, v in exp.items()}}
        except Exception as e:
            out[f] = {'status': 'NOT_VERIFIED', 'error': '%s: %s' % (type(e).__name__, str(e)[:120])}
    status = ('PASS' if all(v.get('blob_ok') and all(v['segments_ok'].values()) for v in out.values() if 'blob_ok' in v) and all('blob_ok' in v for v in out.values())
              else 'MISMATCH' if any(v.get('blob_ok') is False or (v.get('segments_ok') and not all(v['segments_ok'].values())) for v in out.values()) else 'NOT_VERIFIED')
    return status, out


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
        for n in ('events.jsonl', 'TEST914.log'):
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
                    and rel not in ('drive_transfer.json', 'TEST914.log')):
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
        lr = self.put_file(d / 'TEST914.log', 'TEST914.log')            # the log is copied last so that it contains the banner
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


def finalize(rt, R, run_dir, stop_info, tb, design, t_start):
    d = Path(run_dir)
    (d / '914_executed.py').write_bytes(SELF['bytes'])
    gates = rt.gates
    if rt.ledger is not None:
        ok, probs, _ = EventLedger.verify_lines(rt.ledger.path.read_text().splitlines())
        gates['LEDGER_CHAIN'] = {'status': 'PASS' if ok else 'FAIL', 'problems': probs[:10]}
    held = R.get('heldout') or {}
    smoke = R.get('smoke') or {'verdict': 'NOT_RUN'}
    verdict = compute_verdict(gates, held, smoke, R.get('physical', {}), stop_info)
    verdict.update(test=TEST, version=VERSION, mode=rt.mode, run_id=d.name, executed_sha256=SELF['sha256'], model_id=MODEL_ID,
                   model_revision=MODEL_REVISION, selected_cut=R.get('selection', {}).get('selected'), stop=stop_info,
                   heldout_counts=held.get('counts'), paired_both_correct=held.get('paired_both_correct'), smoke=smoke.get('verdict'),
                   statement='Generated by 914.py; the author did not run it on a GPU. Values are exactly what this run measured.',
                   source_sha256_canonical=SOURCE_SHA256, research_repo=RESEARCH_REPO, variant=VARIANT, act_dtype=ACT_DTYPE_NAME,
                   derived_from=DERIVED_FROM, fp16=rt.facts.get('fp16'),
                   drive_dir=str(rt.drive.root) if getattr(rt, 'drive', None) and rt.drive.status == 'ACTIVE' else None)
    write_json(d / 'verdict.json', verdict)
    write_json(d / 'technical_checks.json', {'gates': gates, 'fp16': rt.fp16.summary() if getattr(rt, 'fp16', None) else None, 'g1': R.get('g1'), 'g2_rope': R.get('g2_rope'), 'g3': R.get('g3'),
                                             'cut_technical': (R.get('g1') or {}).get('cut_technical'), 'physical': R.get('physical'),
                                             'selftest': R.get('selftest')})
    write_json(d / 'calibration.json', {'records': R.get('calibration_records', []), 'evaluation': R.get('calibration'), 'selection': R.get('selection'),
                                        'rule': SELECTION_RULE})
    write_json(d / 'heldout_results.json', {'records': R.get('heldout_records', []), 'evaluation': held})
    write_json(d / 'smoke_results.json', {'records': R.get('smoke_records', []), 'evaluation': R.get('smoke')})
    if rt.store is not None:
        write_json(d / 'cartridge_index.json', rt.store.index_doc())
    write_json(d / 'model_abi.json', {'abi': getattr(rt, 'abi', None), 'report': rt.facts.get('model_report'), 'file_sha256': rt.facts.get('file_sha256'),
                                      'hub': rt.facts.get('hub'), 'weights': rt.facts.get('weights'), 'layer_api': getattr(rt, 'api', None),
                                      'model_api': getattr(rt, 'mapi', None)})
    env = {'versions': rt.facts.get('versions') or {n: pkg_version(n) for n in ('torch', 'transformers', 'bitsandbytes', 'accelerate', 'huggingface_hub')},
           'platform': platform.platform(), 'python': platform.python_version(), 'gpu': rt.gates.get('G0_PREFLIGHT'),
           'env': {k: v for k, v in os.environ.items() if k.startswith('AKB914_')}}
    try:
        env['torch_backends'] = {'tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32), 'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32)}
    except Exception:
        pass
    write_json(d / 'environment.json', env)
    write_json(d / 'source_provenance.json', {'repo': REPO, 'commit': REPO_COMMIT, 'research_repo': RESEARCH_REPO, 'derived_from': DERIVED_FROM, 'table': [dict(zip(('file', 'blob', 'function', 'source_sha256_16',
                                                                                                    'test914_function', 'reason_changes'), x)) for x in SOURCE_PROVENANCE],
                                              'online_verification': rt.facts.get('provenance'), 'executed_sha256': SELF['sha256'],
                                              'note': 'no historical code is imported or executed by 914.py; new ABI, so AST equality is never claimed'})
    write_json(d / 'resources.json', {'decode_calls': ResourceGuard.decode_calls, 'calib_readouts': ResourceGuard.calib_readouts, 'forges': ResourceGuard.forges,
                                      'budget': {k: CFG[k] for k in ('decode_calls_max', 'calib_readouts_max', 'time_guard_s')},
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
        if p.is_file() and p.name not in ('receipt.json',) and not p.name.endswith('.zip') and not p.name.endswith('.zip.sha256'):
            files[str(p.relative_to(d))] = {'sha256': sha_b(p.read_bytes()), 'bytes': p.stat().st_size}
    write_json(d / 'receipt.json', {'run_id': d.name, 'files': files, 'files_sha256': jsha(files), 'label': verdict['LABEL']})
    zp = d.parent / (d.name + '.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob('*')):
            rel = str(p.relative_to(d))
            if p.is_file() and (os.environ.get('AKB914_ZIP_CARTRIDGES', '1') == '1' or not rel.startswith('cartridges')) and not rel.startswith('_'):
                z.write(p, d.name + '/' + rel)
    zs = sha_b(zp.read_bytes())
    (d.parent / (d.name + '.zip.sha256')).write_text('%s  %s\n' % (zs, zp.name))
    rt.log('ZIP %s sha256=%s' % (zp, zs))
    rt.log('VERDICT %s' % cjson({k: verdict[k] for k in ('TECHNICAL_VERDICT', 'PHYSICAL_VERDICT', 'SEMANTIC_VERDICT', 'SELECTION_SMOKE_VERDICT', 'LABEL', 'NEXT_STEP')}))
    if getattr(rt, 'drive', None) is not None:
        try:
            rt.drive.final(rt, d, zp, d.parent / (d.name + '.zip.sha256'))
        except Exception as e:
            rt.log('!!!!!!!! DRIVE TRANSFER FAILED (%s: %s). Local results are complete at %s and %s' % (type(e).__name__, e, d, zp))
    return verdict


def pipeline(rt, R, model_factory=None):
    gpu = rt.mode == 'GPU'
    csha = canonical_source_sha(SELF['text'])
    rt.gate('G0_SOURCE_INTEGRITY', csha == SOURCE_SHA256, canonical_sha256=csha, expected=SOURCE_SHA256, file_sha256=SELF['sha256'])
    if csha != SOURCE_SHA256:
        stop('SOURCE_INTEGRITY canonical %s != embedded %s' % (csha, SOURCE_SHA256))
    if gpu:
        gpu_preflight(rt)
        versions_gate(rt)
    else:
        rt.gate('G0_PREFLIGHT', 'SIMULATED', note='CPU simulation: no GPU')
        rt.gate('G0_VERSIONS', 'SIMULATED', versions={n: pkg_version(n) for n in ('torch', 'transformers', 'numpy')})
    t_ = time.perf_counter()
    st = selftest(rt.root / '_selftest', RunLog(None, quiet=True), model_factory)
    R['selftest'] = st
    rt.gate('G0_SELFTEST', st['ok'], baseline_green=st['baseline_green'], killed=st['mutations_killed'], total=st['mutations_total'],
            failed_tests=[k for k, v in st['tests'].items() if not v and not k.endswith('_DIAGNOSTIC')],
            survived=[k for k, v in st['mutations'].items() if not v['killed']], seconds=round(time.perf_counter() - t_, 1))
    if not st['ok']:
        stop('SELFTEST')
    ResourceGuard.reset()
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
    tmpl = TemplateABI(tok)
    stop_ids = stop_ids_of(tok)
    design = make_design(tok, tmpl)
    rt.tok = tok
    checks, info = validate_design(rt, tok, tmpl, design)
    if gpu:
        checks['stop_ids_expected'] = stop_ids == sorted(CFG['stop_ids_expected'])
    rt.gate('G0_TOKENIZER', all(checks.values()), checks=checks, info=info, stop_ids=stop_ids, prefix_text_sha256=sha_s(tmpl.pre),
            generation_header=tmpl.suffix('Q?')[-24:])
    if not all(checks.values()):
        stop('TOKENIZER_OR_DESIGN %s' % [k for k, v in checks.items() if not v])
    plan, cases = build_plan(design, CFG['cut_candidates'])
    man = build_manifest(rt, design, plan, cases)
    write_json(rt.root / 'manifest.json', man)
    msha = jsha(man)
    rt.ledger.emit('MANIFEST_SEALED', manifest_sha256=msha, plan_readouts=len(plan), cases=len(cases))
    rt.gate('G0_MANIFEST', True, manifest_sha256=msha, plan_readouts=len(plan))
    checkpoint(rt, R, 'G0_MANIFEST')
    R['manifest_sha256'] = msha
    if gpu:
        local = download_weights(rt, rt.facts['hub']['siblings'])
        model = load_model(rt, local)
        dev = torch.device('cuda:0')
    else:
        model = (model_factory or tiny_qwen3)()
        dev = torch.device('cpu')
    rt.bind_model(model, tok, dev)
    rt.stop_ids = stop_ids
    rt.prefix_ids = design['public']['segments']['PRE']['ids']
    rt.design_public = design['public']
    if 'answers' in rt.design_public:
        stop('ANSWERS_REACHABLE_FROM_READ_PATH')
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
    if not iso['ok']:
        stop('READ_PATH_ISOLATION')
    with torch.inference_mode():
        R['W0'] = {'integrity': integrity_digest(model), 'sentinel': weight_sentinel(rt)}
        rt.ledger.emit('WEIGHTS_SEALED', **R['W0'])
        checkpoint(rt, R, 'G0_MODEL')
        rt.guard.start_clock()
        experiment(rt, design, plan, cases, R)
        inv2 = hook_inventory(model)
        rt.gate('END_HOOKS', hooks_clean(inv2), inventory=inv2)
        rt.facts['fp16'] = rt.fp16.summary()
        rt.gate('END_FP16_NUMERICS', rt.fp16.events == 0 and rt.fp16.flushes > 0, **rt.facts['fp16'])
        if rt.facts['fp16']['warn']:
            rt.log('WARNING FP16 headroom %.3f (max|h| %.1f at layer %s): close to the FP16 limit; reported, thresholds unchanged'
                   % (rt.facts['fp16']['headroom'], rt.facts['fp16']['max_abs'], rt.facts['fp16']['worst_layer']))
        W1 = {'integrity': integrity_digest(model), 'sentinel': weight_sentinel(rt)}
        rt.gate('END_INTEGRITY', W1['integrity']['sha256'] == R['W0']['integrity']['sha256'] and W1['sentinel'] == R['W0']['sentinel'],
                before=R['W0'], after=W1, frozen=all(not p.requires_grad for p in model.parameters()) and not model.training)
    if gpu:
        rt.facts['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def run_main(mode='GPU', base=None, model_factory=None):
    bind_torch()
    t_start = time.perf_counter()
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + os.urandom(3).hex()
    run_dir = Path(base or default_base(mode)) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log = RunLog(run_dir / 'TEST914.log')
    rt = Runtime(mode, run_dir, log)
    rt.dev = None
    rt.ledger = EventLedger(run_dir / 'events.jsonl')
    rt.ledger.emit('RUN_START', test=TEST, version=VERSION, mode=mode, run_id=run_id, executed_sha256=SELF['sha256'], model_id=MODEL_ID,
                   model_revision=MODEL_REVISION, cfg=CFG, source_sha256_canonical=SOURCE_SHA256, research_repo=RESEARCH_REPO,
                   variant=VARIANT, act_dtype=ACT_DTYPE_NAME, derived_from=DERIVED_FROM)
    log('TEST914_T4 v%s mode=%s run=%s executed_sha256=%s canonical=%s (Qwen3-8B NF4, FP16, Tesla T4)' % (VERSION, mode, run_id, SELF['sha256'], SOURCE_SHA256))
    rt.drive = DriveMirror(rt)
    log('NOTE: this program was not GPU-executed by its author; every value below is measured by this run.')
    ResourceGuard.reset()
    R, stop_info, tb = {}, None, None
    try:
        pipeline(rt, R, model_factory)
    except TechnicalStop as e:
        stop_info, tb = {'label': e.label, 'reason': str(e)}, traceback.format_exc()
        log('%s %s' % (e.label, e))
    except Exception as e:
        oom = type(e).__name__ == 'OutOfMemoryError' or 'out of memory' in str(e).lower()
        stop_info = {'label': 'TECHNICAL_STOP', 'reason': ('OOM: ' if oom else 'EXCEPTION %s: ' % type(e).__name__) + str(e)[:300]}
        tb = traceback.format_exc()
        log('TECHNICAL_STOP %s' % stop_info['reason'])
    verdict = finalize(rt, R, run_dir, stop_info, tb, None, t_start)
    return verdict, run_dir


def recompute(run_dir):
    """offline: ledger chain, manifest seal, cartridge index vs events (and file SHA-256 when present), every readout vs its event,
    then every count, the CUT selection and the verdict recomputed with the same functions as the live run"""
    d = Path(run_dir)
    out, bad = {}, []
    lines = (d / 'events.jsonl').read_text(encoding='utf-8').splitlines()
    ok, probs, ev = EventLedger.verify_lines(lines)
    out['ledger_chain'] = ok
    if not ok:
        bad.append('LEDGER %s' % probs[:5])
    man = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
    sealed = [e for e in ev if e['kind'] == 'MANIFEST_SEALED']
    out['manifest_seal'] = bool(sealed) and sealed[0]['payload']['manifest_sha256'] == jsha(man)
    design, cases = man['design'], man['cases']
    cuts = man['cfg']['cut_candidates']
    idx = json.loads((d / 'cartridge_index.json').read_text()) if (d / 'cartridge_index.json').exists() else {'entries': []}
    cw = {e['payload']['cid']: e['payload'] for e in ev if e['kind'] == 'CARTRIDGE_WRITTEN'}
    out['cartridge_index_matches_events'] = (jsha(idx['entries']) == idx.get('entries_sha256') and
                                            all(cw.get(x['cid'], {}).get('sha256') == x['sha256'] for x in idx['entries']) and len(cw) == len(idx['entries']))
    present = [x for x in idx['entries'] if (d / x['file']).exists()]
    out['cartridge_files_checked'] = len(present)
    out['cartridge_files_sha_ok'] = all(sha_b((d / x['file']).read_bytes()) == x['sha256'] for x in present)
    cal = json.loads((d / 'calibration.json').read_text())
    held = json.loads((d / 'heldout_results.json').read_text())
    smoke = json.loads((d / 'smoke_results.json').read_text())
    tech = json.loads((d / 'technical_checks.json').read_text())
    ver = json.loads((d / 'verdict.json').read_text())
    rd = {e['payload']['rid']: (e['seq'], e['payload']) for e in ev if e['kind'] == 'READOUT'}
    recs = cal['records'] + held['records']
    rec_ok = True
    sfx = design['public']['suffixes']
    for r in recs + [{'rid': x['answer_rid'], 'gen_ids': x['answer_gen_ids'], 'decoded': x['answer_decoded']} for x in smoke['records'] if 'answer_rid' in x]:
        e = rd.get(r['rid'])
        if (e is None or e[1]['gen_ids'] != r['gen_ids'] or e[1]['gen_ids_sha256'] != ids_sha(r['gen_ids']) or e[1]['decoded_sha256'] != sha_s(r['decoded'])):
            rec_ok = False
            bad.append('READOUT %s' % r['rid'])
        if 'suffix' in r and ids_sha(sfx[r['suffix']]['ids']) != r['suffix_ids_sha256']:
            rec_ok = False
            bad.append('SUFFIX %s' % r['rid'])
    out['readouts_match_events'] = rec_ok and len(rd) == len(recs) + sum(1 for x in smoke['records'] if 'answer_rid' in x)
    seq = {e['kind']: e['seq'] for e in ev if e['kind'] in ('CALIBRATION_EVALUATED', 'CUT_SELECTED', 'HELDOUT_EVALUATED')}
    cal_seqs = [rd[r['rid']][0] for r in cal['records'] if r['rid'] in rd]
    held_seqs = [rd[r['rid']][0] for r in held['records'] if r['rid'] in rd]
    o1 = ('CALIBRATION_EVALUATED' not in seq and 'CUT_SELECTED' not in seq and not held_seqs) or \
         ('CALIBRATION_EVALUATED' in seq and (not cal_seqs or max(cal_seqs) < seq['CALIBRATION_EVALUATED']))
    o2 = (not held_seqs) or ('CUT_SELECTED' in seq and min(held_seqs) > seq['CUT_SELECTED'] and
                             ('HELDOUT_EVALUATED' not in seq or max(held_seqs) < seq['HELDOUT_EVALUATED']))
    out['observation_after_readouts'] = bool(o1 and o2)
    if cal.get('evaluation'):
        cal2 = evaluate_calibration(design, cases, cal['records'], cuts)
        out['calibration_equal'] = jnorm(cal2) == jnorm(cal['evaluation'])
        sel2, why2 = select_cut(cal2, tech['cut_technical'] or {}, cuts)
        out['selection_equal'] = jnorm(why2) == jnorm(cal['selection'])
    h2 = evaluate_heldout(design, cases, held['records']) if held.get('evaluation') else {}
    if held.get('evaluation'):
        out['heldout_equal'] = jnorm(h2) == jnorm(held['evaluation'])
    s2 = evaluate_smoke(design, smoke['records']) if smoke.get('evaluation') else {'verdict': 'NOT_RUN'}
    if smoke.get('evaluation'):
        out['smoke_equal'] = jnorm(s2) == jnorm(smoke['evaluation'])
    gates = dict(tech['gates'])
    v2 = compute_verdict(gates, h2, s2, tech.get('physical') or {}, ver.get('stop'))
    keys = ('TECHNICAL_VERDICT', 'PHYSICAL_VERDICT', 'SEMANTIC_VERDICT', 'SELECTION_SMOKE_VERDICT', 'LABEL', 'NEXT_STEP')
    out['verdict_equal'] = all(v2[k] == ver[k] for k in keys)
    out['ok'] = all(v for k, v in out.items() if isinstance(v, bool))
    out['problems'] = bad[:20]
    return out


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


def notebook_launch():
    """single-cell Colab launch: integrity -> GPU (nvidia-smi only, no CUDA context, no download, no Drive) -> bitsandbytes only if
    missing -> Drive mount -> write this exact code to a file -> run it as a subprocess -> print verdict and Drive transfer status"""
    def say(*a):
        print(*a, flush=True)
    say('AKBASCORE TEST914_T4 v%s - single-cell Colab launch (Tesla T4, Qwen3-8B NF4, FP16)' % VERSION)
    src = _notebook_source()
    if src is None:
        say('STOP: the cell text could not be read from the notebook history. Paste the WHOLE 914.py into ONE cell and run that cell.')
        return 2
    canon = canonical_source_sha(src)
    if canon != SOURCE_SHA256:
        say('STOP SOURCE_SHA256_MISMATCH: pasted code %s, embedded %s. The cell is incomplete or changed; nothing was run.' % (canon, SOURCE_SHA256))
        return 2
    say('[1/6] source integrity OK  canonical sha256 %s' % canon)
    d = Path(os.environ.get('AKB914_LAUNCHER_DIR', '/content/TEST914_T4_code'))
    d.mkdir(parents=True, exist_ok=True)
    b = (src.replace('\r\n', '\n').strip() + '\n').encode('utf-8')
    p = d / ('914_T4_%s.py' % canon[:12])
    if p.exists() and p.read_bytes() != b:
        p = d / ('914_T4_%s_%s.py' % (canon[:12], sha_b(b)[:8]))
    if not p.exists():
        p.write_bytes(b)
    if canonical_source_sha(p.read_text(encoding='utf-8')) != SOURCE_SHA256:
        say('STOP: the written file %s does not verify' % p)
        return 2
    say('[2/6] code file %s  sha256 %s' % (p, sha_b(p.read_bytes())))
    if os.environ.get('AKB914_LAUNCHER_DRYRUN') == '1':
        say('DRYRUN_OK %s' % p)
        return 0
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], capture_output=True, text=True, timeout=60)
        gpus = [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
    except Exception:
        gpus = []
    ok = len(gpus) == 1 and 'T4' in gpus[0] and gpus[0].replace(' ', '').endswith(',7.5')
    say('[3/6] GPU %s' % (gpus or 'none'))
    if not ok:
        say('STOP: TEST914_T4 needs exactly one NVIDIA Tesla T4 (cc 7.5). Runtime > Change runtime type > T4 GPU. Nothing was downloaded; Drive untouched.')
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
        say('!!!!!!!! DRIVE MOUNT FAILED (%s: %s). The experiment still runs; results will be ONLY local.' % (type(e).__name__, e))
    mounted = (DRIVE_MOUNT / 'MyDrive').is_dir()
    say('[5/6] Google Drive %s' % ('mounted: results -> %s/MyDrive/%s/<run_id>/' % (DRIVE_MOUNT, DRIVE_FOLDER) if mounted else 'NOT MOUNTED'))
    say('[6/6] running %s' % p)
    proc = subprocess.Popen([sys.executable, '-u', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=dict(os.environ, PYTHONUNBUFFERED='1'))
    run_dir = None
    for line in proc.stdout:
        print(line, end='', flush=True)
        if line.startswith('RUN_DIR '):
            run_dir = line.split(' ', 1)[1].strip()
    rc = proc.wait()
    say('\n================ TEST914 SUMMARY (T4) ================')
    if not run_dir or not (Path(run_dir) / 'verdict.json').exists():
        say('!!!!!!!! the experiment process ended without a final verdict (exit code %s). Completed phases, if any, are on Drive under '
            '%s/MyDrive/%s/<run_id>/checkpoints/ and locally under /content/AKBASCORE_TEST914_T4/.' % (rc, DRIVE_MOUNT, DRIVE_FOLDER))
        return rc or 1
    v = json.loads((Path(run_dir) / 'verdict.json').read_text())
    for k in ('TECHNICAL_VERDICT', 'PHYSICAL_VERDICT', 'SEMANTIC_VERDICT', 'SELECTION_SMOKE_VERDICT', 'LABEL', 'NEXT_STEP', 'selected_cut'):
        say('%-24s %s' % (k, v.get(k)))
    dt = Path(run_dir) / 'drive_transfer.json'
    t = json.loads(dt.read_text()) if dt.exists() else {'status': 'NO_REPORT'}
    if t.get('status') == 'OK':
        say('DRIVE TRANSFER OK (SHA-256 verified): %s' % t.get('drive_dir'))
    else:
        say('!!!!!!!! DRIVE TRANSFER %s: see %s. Local results: %s' % (t.get('status'), dt, run_dir))
    say('local run dir: %s' % run_dir)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description='AKBASCORE TEST914_T4 v1.0 (Qwen3-8B NF4 / FP16 on one Tesla T4)')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--recompute', metavar='RUN_DIR')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if not SELF['bytes']:
        print('TECHNICAL_STOP: 914.py must run from a file (executed-source binding needs its bytes)')
        return 2
    if a.recompute:
        r = recompute(a.recompute)
        print(json.dumps(r, indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        bind_torch()
        rep = selftest(Path(a.out or default_base('SELFTEST')) / ('selftest_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())))
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep['ok'] else 1
    v, d = run_main('SIMULATION' if a.simulate else 'GPU', a.out)
    print('RUN_DIR %s' % d)
    return 0 if v['LABEL'] not in ('TECHNICAL_STOP', 'BUDGET_STOP') else 1


if __name__ == '__main__':
    if _in_notebook():
        _AKB914_RC = notebook_launch()
    else:
        sys.exit(main())
