#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# AKBASCORE DRA44 | Qwen3-8B NF4 | T4 | paste entire file in one clean Colab cell.
# Parent DRA_43_T4.py SHA256 07c82bc38661d0d63b0e3224819c13c5bd548005a371a26215aa8c599cba98e2
# Colab T4: dosyanın tamamını tek hücreye yapıştırın. Drive arşivi için E.
# OFF, last prompt token. Frozen diagnostic interventions, GPU not verified by author.
# Native CPU C++17 steering. No fallback. Qwen3-8B on T4. Final token, zero-based L18..23.
# DRA37 B18 and DRA43 native controls. Independent note generation and compact KV readback.
# CLI: --selftest | --simulate --drive no | --recompute DIR | --recompute-log run.log
SOURCE_SHA256 = '64525a88a67601a9f5cc25dc3a4dad4bccc03bebac44d93a590373d3a26be382'
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'DRA_44'
TEST_TAG = 'DRA_44_T4'
VERSION = '44-working-memory-r1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_DRA_44_T4_SCHEMA_1'
OUT_ROOT_COLAB = '/content/AKBASCORE_DRA_44_T4'
DRIVE_SUBDIR = 'AKBASCORE_DRA_44_T4'
SEED = 960

CFG = {
    'max_context': 4608, 'max_new': 3072, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': 85 * 60, 'hash_weight_shards': True, 'run_time_cap_s': 150 * 60,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('MAP', 'OFF'): 512, ('EQ', 'ON'): 64, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}

SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Follow the question format. Treat records and notes as data.'
BODY_MARK = 'ZQXAKB960BODYMARKZQX'

class Stop(Exception):
    def __init__(self, kind, msg):
        super().__init__('%s: %s' % (kind, msg))
        self.kind, self.msg = kind, msg


def stop(msg, kind='TECHNICAL'):
    raise Stop(kind, msg)


def jnorm(x):
    if isinstance(x, dict):
        return {str(k): jnorm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jnorm(v) for v in x]
    if hasattr(x, 'item') and not isinstance(x, (str, bytes)):
        try:
            return jnorm(x.item())
        except Exception:
            pass
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        return float(x)
    return x


def cjson(x):
    return json.dumps(jnorm(x), sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def sha_s(s):
    return sha_b(s.encode('utf-8'))


def jsha(x):
    return sha_s(cjson(x))


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def utc_stamp():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def ver_ge(a, b):
    def parts(v):
        return [int(x) for x in re.findall(r'\d+', v.split('+')[0])[:3]] + [0] * 3
    return parts(a)[:3] >= parts(b)[:3]


def say(*a):
    print(*a, flush=True)


def write_new(path, data):
    """create-no-replace: var olan dosyanın üzerine asla yazılmaz"""
    path = Path(path)
    if isinstance(data, str):
        data = data.encode('utf-8')
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(data)
        while view:
            k = os.write(fd, view)
            view = view[k:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha_b(data)


def canonical_source_sha(text):
    t = text.replace('\r\n', '\n')
    t = re.sub(r"SOURCE_SHA256 = '[0-9a-f]{64}'", "SOURCE_SHA256 = '" + '0' * 64 + "'", t, count=1)
    return sha_s(t.strip() + '\n')


def get_own_source():
    """(metin, köken). Dosyadan çalışırken __file__, Colab hücresinde IPython'un yürüttüğü hücre metni."""
    f = None if 'ipykernel' in sys.modules else globals().get('__file__')
    if f and Path(f).is_file():
        return Path(f).read_text(encoding='utf-8'), 'FILE:' + Path(f).name
    try:
        ip = get_ipython()                     # noqa: F821 (yalnız IPython altında tanımlı)
        cands = []
        try:
            cands.append(('IPYTHON_CELL_RAW', ip.history_manager.input_hist_raw[-1]))
        except Exception:
            pass
        cands.append(('IPYTHON_CELL', ip.user_ns.get('_ih', [''])[-1] or ip.user_ns.get('In', [''])[-1]))
        for tag, cell in cands:                # ham hücre metni öncelikli; ikisi de aynı kanonik SHA ile sınanır
            if cell and TEST in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and TEST in cell:
                return cell, tag
    except Exception:
        pass
    return None, 'UNAVAILABLE'


# ============================================================================================================== ledger (append-only hash chain)
class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.fh = open(self.path, 'x', encoding='utf-8')
        self.seq, self.prev = 0, None

    def emit(self, event, **kw):
        if {'sha256', 'prev', 'seq', 'event', 't'} & set(kw):
            stop('LEDGER_RESERVED_KEY %s' % sorted({'sha256', 'prev', 'seq', 'event', 't'} & set(kw)))
        rec = jnorm({'seq': self.seq, 't': round(time.time(), 3), 'event': event, 'prev': self.prev, **kw})
        rec['sha256'] = jsha(rec)
        self.fh.write(cjson(rec) + '\n')
        self.fh.flush()
        self.prev = rec['sha256']
        self.seq += 1
        return rec

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass

class TemplateABI:
    """Qwen3 sohbet şablonu, tek kip: PREFIX = MEMORY gövdelerinden önceki her şey; gövde = kart; sonek = QUESTION + asistan başlangıcı."""

    def __init__(self, render):
        self.render = render
        r1, r2 = render([BODY_MARK], 'Q1?'), render([BODY_MARK], 'A different question?')
        self.pre = r1[:r1.index(BODY_MARK)]
        if r2[:r2.index(BODY_MARK)] != self.pre:
            stop('TEMPLATE_PREFIX_DEPENDS_ON_QUESTION')

    def suffix(self, q):
        r = self.render([BODY_MARK], q)
        return r[r.index(BODY_MARK) + len(BODY_MARK):]


THINK_OFF_TAIL = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
THINK_ON_TAIL = '<|im_start|>assistant\n'


def template_modes_check(tmpls):
    """SAF: iki kip aynı PREFIX'i paylaşmalı (aynı fiziksel kart iki kipte geçerli) ve yalnız asistan başlangıcında ayrışmalı"""
    off, on = tmpls['OFF'].suffix('Q?'), tmpls['ON'].suffix('Q?')
    d = {'same_prefix': tmpls['OFF'].pre == tmpls['ON'].pre, 'off_tail': off.endswith(THINK_OFF_TAIL), 'on_tail': on.endswith(THINK_ON_TAIL),
         'on_has_no_think_mark': '<think>' not in on, 'differ_only_in_assistant_start': off == on + '<think>\n\n</think>\n\n',
         'off_tail_text': off[-48:], 'on_tail_text': on[-30:]}
    d['pass'] = all(d[k] for k in ('same_prefix', 'off_tail', 'on_tail', 'on_has_no_think_mark', 'differ_only_in_assistant_start'))
    return d


# ============================================================================================================== pinned tokenizer (no weights; no torch needed)
SMALL_FILES = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
               'model.safetensors.index.json']


def verify_files(local, sib, names, hash_lfs=True):
    files, bad = {}, []
    for f in names:
        meta, p = sib.get(f), Path(local) / f
        if meta is None or not p.is_file():
            bad.append('%s:%s' % (f, 'NOT_ON_HUB' if meta is None else 'NOT_DOWNLOADED'))
            continue
        size = p.stat().st_size
        st_ = p.stat()
        rec = {'size': size, 'size_hub': meta['size'], 'stat': [size, st_.st_ino, st_.st_mtime_ns]}
        if meta['lfs_sha256']:
            if hash_lfs:
                rec['sha256'] = file_sha(p)
                rec['ok'] = rec['sha256'] == meta['lfs_sha256']
            else:
                rec['sha256'] = 'NOT_HASHED'
        else:
            data = p.read_bytes()
            rec['git_blob'] = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
            rec['ok'] = rec['git_blob'] == meta['blob_id']
        rec['ok'] = rec.get('ok', True) and (meta['size'] is None or size == meta['size'])
        files[f] = rec
        if not rec['ok']:
            bad.append(f)
    return files, bad




def fetch_tokenizer(gate, facts):
    """pinli revizyondan YALNIZ küçük dosyaları indirir (ağırlık yok), SHA/git-blob doğrular, gerçek tokenizer + İKİ şablon kipini kurar"""
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer
    try:                                        # ANONİM erişim: kişisel token/Colab gizlisi kullanılmaz (token=False)
        info = HfApi(token=False).model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True, token=False)
    except Exception as e:
        gate('G0_HUB_ANONYMOUS_ACCESS', False, error='%s: %s' % (type(e).__name__, str(e)[:200]))
        stop('HUB_ANONYMOUS_ACCESS_FAILED %s' % type(e).__name__)
    gate('G0_HUB_ANONYMOUS_ACCESS', True, token='False (anonim)')
    gate('G0_REVISION', info.sha == MODEL_REVISION, resolved=info.sha, pinned=MODEL_REVISION)
    if info.sha != MODEL_REVISION:
        stop('REVISION_MISMATCH %s' % info.sha)
    sib = {}
    for s in info.siblings:
        lfs = getattr(s, 'lfs', None)
        sib[s.rfilename] = {'size': getattr(s, 'size', None), 'blob_id': getattr(s, 'blob_id', None),
                            'lfs_sha256': (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None}
    local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES, token=False))
    names = [f for f in SMALL_FILES if f in sib]
    files, bad = verify_files(local, sib, names)
    facts['tokenizer_files'] = files
    need = {'config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'}
    gate('G0_TOKENIZER_FILES_PINNED', not bad and need <= set(files), files=sorted(files), bad=bad)
    if bad or not need <= set(files):
        stop('TOKENIZER_FILES %s' % bad)
    tok = AutoTokenizer.from_pretrained(str(local))
    ids = [tok.convert_tokens_to_ids(x) for x in CFG['stop_tokens']]
    stop_ids = sorted(set(int(i) for i in ids if i is not None) | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))
    ok = sorted(int(i) for i in ids if i is not None) == sorted(CFG['stop_ids_expected']) and set(stop_ids) <= set(CFG['stop_ids_expected'])
    gate('G0_STOP_IDS', ok, stop_ids=stop_ids, eos=tok.eos_token_id)
    if not ok:
        stop('STOP_IDS %s' % ids)

    def mk(thinking):
        def render(bodies, q):
            msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return render
    tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True))}
    tm = template_modes_check(tmpls)
    gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
    if not tm['pass']:
        stop('THINKING_API (enable_thinking OFF/ON şablonları beklenen biçimde ayrışmıyor) %s' % {k: v for k, v in tm.items() if v is False})
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpls


# Disk guard uses the filesystem actually containing the model snapshot.
def weight_disk_preflight(local, sib, shards, reserve=2*2**30, free=None):
    missing=0
    for name in shards:
        require(Path(name).name==name and name in sib,'WEIGHT_INDEX')
        size=sib[name].get('size')
        require(type(size)==int and size>0,'WEIGHT_SIZE_UNKNOWN '+name)
        p=Path(local)/name
        if not p.is_file() or p.stat().st_size!=size:
            missing+=size
    if free is None:
        free=shutil.disk_usage(local).free
    return dict(missing_bytes=missing,reserve_bytes=reserve,free_bytes=free,
                required_bytes=missing+reserve,ok=free>=missing+reserve)


# ======================================================================================================================================== GPU engine (torch; imported only here)
# ============================================================================================================== GPU engine (torch; imported only here)
class TorchEngine:
    mode = 'GPU'

    def __init__(self, R):
        self.R = R
        self._edit_cache = {}
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    # ---------------------------------------------------------------- load: tokenizer FIRST (no weights), weights after the token audit
    def load_tokenizer(self):
        R = self.R
        import importlib
        try:
            import torch
        except Exception as e:
            stop('TORCH_MISSING %s' % e)
        self.t = torch
        if not torch.cuda.is_available():
            stop('NO_CUDA (Colab: Runtime > Change runtime type > T4 GPU)')
        name = torch.cuda.get_device_name(0)
        cc = list(torch.cuda.get_device_capability(0))
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        R.gate('G0_GPU_T4', 'T4' in name and cc == [7, 5] and total >= 14.0, gpu=name, cc=cc, total_gib=round(total, 2))
        R.facts['gpu'] = {'name': name, 'cc': cc, 'total_gib': round(total, 2)}
        if not ('T4' in name and cc == [7, 5] and total >= 14.0):
            stop('GPU_NOT_T4 %s' % name)
        installs = []
        for pkg, spec in CFG['pip_pins'].items():            # yalnız EKSİKSE, sabit sürüm (952'de T4'te çalışan)
            try:
                importlib.import_module(pkg)
            except Exception:
                say('[kurulum] %s eksik -> pip install %s (başka paket yükseltilmez)' % (pkg, spec))
                rc = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', spec], capture_output=True, text=True)
                installs.append({'package': spec, 'rc': rc.returncode, 'tail': rc.stdout[-300:] + rc.stderr[-300:]})
                if rc.returncode != 0:
                    stop('PIP_INSTALL_FAILED %s' % spec)
        import transformers, huggingface_hub, accelerate, bitsandbytes, numpy
        vers = {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__,
                'huggingface_hub': huggingface_hub.__version__, 'accelerate': accelerate.__version__, 'bitsandbytes': bitsandbytes.__version__,
                'numpy': numpy.__version__, 'installs': installs}
        ok = all(ver_ge(vers[k], v) for k, v in CFG['min_versions'].items())
        R.gate('G0_VERSIONS', ok, **vers)
        R.facts['versions'] = vers
        if not ok:
            stop('VERSIONS %s' % vers)
        self.tok, self.local, self.sib, self.stop_ids, self.tmpls = fetch_tokenizer(R.gate, R.facts)
        self.max_new = CFG['max_new']

    def load_weights(self):
        R, torch = self.R, self.t
        from huggingface_hub import snapshot_download
        import transformers
        idx = json.loads((self.local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        require(bool(shards),'WEIGHT_INDEX_EMPTY')
        disk = weight_disk_preflight(self.local,self.sib,shards)
        R.facts['weight_disk_preflight']=disk
        say('Weight cache disk preflight',disk)
        R.gate('G0_WEIGHT_DISK',disk['ok'],**{k:v for k,v in disk.items() if k!='ok'})
        require(disk['ok'],'WEIGHT_DISK_INSUFFICIENT')
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + shards, token=False))
        R.facts['download_s'] = round(time.perf_counter() - t0, 1)
        if local != self.local:
            stop('SNAPSHOT_DIR_CHANGED')
        idx = json.loads((local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        t0 = time.perf_counter()
        files, bad = verify_files(local, self.sib, shards, hash_lfs=CFG['hash_weight_shards'] and R.session == 1)   # tam hash yalnız P1
        R.facts['hash_s'] = round(time.perf_counter() - t0, 1)
        R.facts['weight_files'] = files
        R.facts['weight_bytes'] = sum(f['size'] for f in files.values())
        R.gate('G0_WEIGHTS_PINNED', not bad and set(shards) <= set(files), shards=len(shards), bad=bad, bytes=R.facts['weight_bytes'], hash_s=R.facts['hash_s'])
        if bad or not set(shards) <= set(files):
            stop('WEIGHT_FILES %s' % bad)
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        dkw = 'dtype' if ver_ge(transformers.__version__, '4.56.0') else 'torch_dtype'
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(str(local), quantization_config=q, device_map={'': 0}, attn_implementation='sdpa',
                                                     trust_remote_code=False, low_cpu_mem_usage=True, **{dkw: torch.float16}).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        R.facts['load_s'] = round(time.perf_counter() - t0, 1)
        self.model = model
        m = model.model
        self.embed, self.layers, self.norm, self.rot, self.lm_head = m.embed_tokens, m.layers, m.norm, m.rotary_emb, model.lm_head
        c = model.config
        self.NL, self.H, self.QH, self.KVH = len(self.layers), int(c.hidden_size), int(c.num_attention_heads), int(c.num_key_value_heads)
        self.HD = int(getattr(c, 'head_dim', None) or self.H // self.QH)
        self.dev = torch.device('cuda:0')
        self.cut, self.chunk = CFG['cut'], CFG['chunk']
        import inspect
        ps = inspect.signature(self.layers[0].forward).parameters
        ckw = next((n for n in ('cache', 'past_key_values', 'past_key_value') if n in ps), None)
        if ckw is None or 'position_embeddings' not in ps or 'attention_mask' not in ps:
            stop('LAYER_API %s' % list(ps))
        self.api = {'cache_kw': ckw, 'cache_position': 'cache_position' in ps, 'position_ids': 'position_ids' in ps, 'use_cache': 'use_cache' in ps}
        e = CFG['expected']
        import bitsandbytes as bnb
        lin4 = sum(1 for _, x in model.named_modules() if isinstance(x, bnb.nn.Linear4bit))
        qtypes = sorted({str(getattr(getattr(x, 'weight', None), 'quant_type', None) or getattr(getattr(getattr(x, 'weight', None), 'quant_state', None), 'quant_type', None))
                         for _, x in model.named_modules() if isinstance(x, bnb.nn.Linear4bit)})
        checks = {'class_qwen3': type(model).__name__ == 'Qwen3ForCausalLM',
                  'geometry': [self.NL, self.H, self.QH, self.KVH, self.HD] == [e['layers'], e['hidden'], e['heads'], e['kv_heads'], e['head_dim']],
                  'vocab': int(c.vocab_size) == e['vocab'], 'nf4': qtypes == ['nf4'], 'linear4bit': lin4 == self.NL * 7,
                  'no_sliding_window': not getattr(c, 'use_sliding_window', False), 'sdpa': getattr(c, '_attn_implementation', None) == 'sdpa',
                  'frozen': (not model.training) and all(not p_.requires_grad for p_ in model.parameters()),
                  'single_device': sorted({str(p_.device) for p_ in model.parameters()}) == ['cuda:0'],
                  'lm_head_fp16': self.lm_head.weight.dtype == torch.float16}
        R.gate('G0_MODEL_ABI', all(checks.values()), checks=checks, layer_api=self.api, quant_types=qtypes)
        if not all(checks.values()):
            stop('MODEL_ABI %s' % [k for k, v in checks.items() if not v])
        free, tot = torch.cuda.mem_get_info()
        free_gib = free / 2 ** 30
        R.gate('G0_VRAM_AFTER_LOAD', free_gib >= CFG['min_free_after_load_gib'], free_gib=round(free_gib, 2),
               allocated_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2), reserve_gib=CFG['reserve_gib'])
        if free_gib < CFG['min_free_after_load_gib']:
            stop('VRAM_FREE_AFTER_LOAD %.2f' % free_gib)
        torch.cuda.reset_peak_memory_stats()
        self.sentinel0 = self.weight_sentinel()
        self.fp16_max = [0.0] * self.NL

    def enc(self, s):
        return [int(i) for i in self.tok(s, add_special_tokens=False)['input_ids']]

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def weight_sentinel(self):
        t = self.t
        h = hashlib.sha256()
        with t.inference_mode():
            for name, p in self.model.named_parameters():
                if name.endswith(('embed_tokens.weight', 'lm_head.weight', 'model.norm.weight')) or '.layers.0.' in name or '.layers.%d.' % (self.NL - 1) in name:
                    v = p.data.reshape(-1)[: 1 << 20]
                    h.update(name.encode())
                    if v.dtype == t.float16:
                        h.update(v.contiguous().cpu().numpy().tobytes())
                    else:
                        h.update(str(int(v.to(t.int64).sum())).encode())
        return h.hexdigest()

    # ---------------------------------------------------------------- explicit forward (no hooks)
    class Memory:
        is_compileable = False

        def __init__(self, nl):
            self.k, self.v, self.length, self.next_pos = [None] * nl, [None] * nl, 0, 0

        # HF Cache.update protocol used by Qwen3Attention (torch.cat growth on dim -2)
        def update(self, key_states, value_states, layer_idx, *a, **kw):
            import torch
            i = int(layer_idx)
            if self.k[i] is None:
                self.k[i], self.v[i] = key_states, value_states
            else:
                self.k[i] = torch.cat([self.k[i], key_states], dim=-2)
                self.v[i] = torch.cat([self.v[i], value_states], dim=-2)
            return self.k[i], self.v[i]

        def get_seq_length(self, layer_idx=0):
            return 0 if self.k[layer_idx] is None else int(self.k[layer_idx].shape[-2])

    def _mask(self, past, q):
        t = self.t
        if q == 1 or past == 0:
            return None
        qi = t.arange(q, device=self.dev).view(q, 1) + past
        ki = t.arange(past + q, device=self.dev).view(1, past + q)
        return (ki <= qi).view(1, 1, q, past + q)

    def _layer(self, i, h, mem, pos, mask, pe):
        kw = {'attention_mask': mask, self.api['cache_kw']: mem, 'position_embeddings': pe}
        if self.api['position_ids']:
            kw['position_ids'] = pos.view(1, -1)
        if self.api['use_cache']:
            kw['use_cache'] = True
        if self.api['cache_position']:
            kw['cache_position'] = pos
        out = self.layers[i](h, **kw)
        return out[0] if isinstance(out, (tuple, list)) else out

    def _guard(self, length):
        t = self.t
        if length > CFG['max_context']:
            stop('CONTEXT %d > %d' % (length, CFG['max_context']), 'BUDGET')
        if getattr(self, 'deadline', None) and time.monotonic() > self.deadline:
            stop('TIME_CAP_AFTER_LOAD', 'BUDGET')
        peak = t.cuda.max_memory_allocated() / 2 ** 30
        if peak > CFG['peak_alloc_stop_gib']:
            stop('VRAM_PEAK %.2f GiB > %.2f' % (peak, CFG['peak_alloc_stop_gib']), 'BUDGET')

    def _ingest(self, mem, ids, want_logits=False, cut_rows=None, sur_out=None):
        """ONE segment of token ids on top of mem, chunked from the segment start; cut_rows collects H after layer CUT. Konumlar mem.next_pos'tan
        sürer (konsolide bellekte satır sayısı != konum). sur_out: her yeni token için modelin kendi −log p'si (ilk token 0). Motor yalnız ControlEngine._layer içinde."""
        t = self.t
        logits = None
        n = len(ids)
        if sur_out is not None:
            sur_out.extend([0.0] * n)
        self.stats['tokens_through_model'] += n
        self.stats['prefill_calls'] += int(n > 1)
        for st in range(0, n, self.chunk):
            q = min(self.chunk, n - st)
            past = mem.length
            self._guard(past + q)
            h = self.embed(t.tensor([ids[st:st + q]], dtype=t.long, device=self.dev))
            pos = t.arange(mem.next_pos, mem.next_pos + q, device=self.dev)
            pe = self.rot(h, pos.view(1, -1))
            mask = self._mask(past, q)
            final = st + q == n
            amax = []
            for i in range(self.NL):
                h = self._layer(i, h, mem, pos, mask, pe)
                amax.append(h.detach().abs().amax())
                if cut_rows is not None and i == self.cut:
                    cut_rows.append(h.detach())
            vals = t.stack([a.float() for a in amax]).cpu().tolist()
            for i, v in enumerate(vals):
                if not math.isfinite(v):
                    stop('FP16_NONFINITE layer %d' % i)
                self.fp16_max[i] = max(self.fp16_max[i], v)
            mem.length += q
            mem.next_pos += q
            if sur_out is not None:
                nxt = ids[st + 1:st + q + 1]                 # konum j'nin logitleri token j+1'i tahmin eder
                if nxt:
                    lp = t.log_softmax(self.lm_head(self.norm(h)[:, :len(nxt), :]).float()[0], dim=-1)
                    tgt = t.tensor(nxt, dtype=t.long, device=self.dev)
                    vals = (-lp.gather(1, tgt.view(-1, 1)).view(-1)).cpu().tolist()
                    for j, v in enumerate(vals):
                        sur_out[len(sur_out) - n + st + 1 + j] = float(min(v, 60000.0))
            if want_logits and final:
                logits = self.lm_head(self.norm(h)[:, -1:, :]).float()[0, -1]
                if not bool(t.isfinite(logits).all()):
                    stop('FP16_NONFINITE logits')
        return logits

    def _first(self, logits, lens_ids):
        t = self.t
        top = t.topk(logits, 5)
        return {'top5': [[int(i), round(float(v), 4)] for v, i in zip(top.values.tolist(), top.indices.tolist())],
                'lens': {str(i): round(float(logits[i]), 4) for i in lens_ids}}

    def _greedy(self, mem, logits, max_new=None):
        t = self.t
        out, term = [], False
        max_new = self.max_new if max_new is None else int(max_new)
        for k in range(max_new):
            nxt = int(t.argmax(logits))
            if nxt in self.stop_ids:
                term = True
                break
            out.append(nxt)
            if k + 1 == max_new:
                break
            self.stats['decode_steps'] += 1
            logits = self._ingest(mem, [nxt], want_logits=True)
        return out, term

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for ids in segments:
                self._ingest(mem, list(ids))
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'logits': logits.cpu().numpy(), 'n_prompt': mem.length}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res


class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, policy='IDEAL', drive_root=None, sim_flags=(), caps=None, plant=None):
        self.plant = plant
        self.mode, self.policy, self.sim_flags = mode, policy, list(sim_flags)
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root = drive_choice, drive_root
        self.src_text, self.src_origin = src_text, src_origin
        self.caps_override = dict(caps or {})
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.gates, self.facts = {}, {}
        self.status, self.stop_info, self.t_start = 'RUNNING', None, time.time()

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-36s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed


def ask_drive():
    env = None  # Require explicit choice for this independent branch.
    if env is not None:
        return env.strip().lower() in ('1', 'e', 'evet', 'y', 'yes')
    while True:
        try:
            a = input('Deney çıktıları kendi Google Drive hesabınıza arşivlensin mi? [e/H] ').strip().lower()
        except EOFError:
            return False
        if a in ('e', 'evet', 'y', 'yes', '1'):
            return True
        if a in ('', 'h', 'hayır', 'hayir', 'n', 'no', '0'):
            return False
        print('E veya H girin. Boş bırakırsanız Drive kullanılmaz.')


def mount_drive_early(run):
    """yalnız EVET seçildiyse ve Colab'daysa; okuma yapılmaz. Hata hükmü etkilemez."""
    if not run.drive_choice or run.drive_root is not None:
        return
    try:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').is_dir():
            drive.mount('/content/drive')
        if not Path('/content/drive/MyDrive').is_dir(): raise RuntimeError('NO_MYDRIVE')
        run.drive_root = '/content/drive/MyDrive'
        run.facts['drive_mount'] = 'OK'
    except Exception as e:
        run.facts['drive_mount'] = 'FAILED %s' % type(e).__name__


def archive(run, zpath, zsha):
    rep = {'choice': 'YES' if run.drive_choice else 'NO', 'status': 'NOT_REQUESTED', 'decided_after_verdict': True}
    if run.drive_choice:
        try:
            if not run.drive_root:
                raise RuntimeError('DRIVE_NOT_MOUNTED %s' % run.facts.get('drive_mount'))
            dest = Path(run.drive_root) / DRIVE_SUBDIR / run.run_id
            dest.mkdir(parents=True, exist_ok=False)                  # yalnız YENİ koşu klasörü; başka klasör okunmaz/yazılmaz
            want = {}
            for p in sorted(run.dir.rglob('*')):
                if p.is_file():
                    rel = Path('run_files') / p.relative_to(run.dir)
                    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, dest / rel)
                    want[str(rel)] = file_sha(p)
            for p in (zpath, Path(str(zpath) + '.sha256')):
                shutil.copyfile(p, dest / p.name)
                want[p.name] = file_sha(p)
            got = {k: file_sha(dest / k) for k in want}
            bad = sorted(k for k in want if got[k] != want[k])
            rep.update({'status': 'VERIFIED' if not bad and got[zpath.name] == zsha else 'HASH_MISMATCH', 'files': len(want), 'mismatched': bad[:5],
                        'dest': '%s/%s/%s' % ('MyDrive', DRIVE_SUBDIR, run.run_id)})
        except Exception as e:
            rep.update({'status': 'FAILED', 'error': '%s: %s' % (type(e).__name__, str(e)[:200])})
    write_new(run.dir.parent / (run.run_id + '.archive_report.json'), json.dumps(rep, indent=1))
    return rep


PRESS=['PRESS(SWITCH=%s)'%c for c in 'ABCD']
def require(ok,msg):
    if not ok: stop(msg)
def put(path,obj): write_new(path,cjson(obj)+'\n')
def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def record(e): return 'RECORD (episode %s): device %s of lot %s. Command: PRESS(SWITCH=%s). Result: %s.\n'%tuple(e)
def pack(run):
    d=run.dir
    put(d/'manifest.json',{p.name:file_sha(p) for p in d.iterdir() if p.is_file()})
    z=d.parent/(run.run_id+'.zip')
    with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as f:
        for p in sorted(d.iterdir()):
            if p.is_file():f.write(p,p.name)
    with zipfile.ZipFile(z) as f:
        require(f.testzip() is None and sorted(f.namelist())==sorted(p.name for p in d.iterdir() if p.is_file()),'ZIP_CRC_OR_INVENTORY')
        for k,v in read(d/'manifest.json').items():require(sha_b(f.read(k))==v,'ZIP_SHA')
    h=file_sha(z)
    write_new(str(z)+'.sha256',h+'  '+z.name+'\n')
    return z,h
def drive_preflight(run):
    if not run.drive_choice:return
    mount_drive_early(run)
    try:
        require(run.drive_root is not None,'MOUNT_FAILED')
        base=Path(run.drive_root)/DRIVE_SUBDIR
        base.mkdir(exist_ok=True,parents=True)
        temp=base/(run.run_id+'.probe')
        h=write_new(temp,run.run_id)
        require(file_sha(temp)==h,'WRITE_READ')
        temp.unlink()
        say('Drive ön kontrolü geçti',base)
    except Exception as ex:
        say('Drive kullanılamıyor',str(ex),run.facts)
        run.drive_root=None
        try:go=input('Yalnız yerel kayıtla devam edilsin mi? [e/H] ').strip().lower()
        except EOFError:go=''
        require(go in ('e','evet','y','yes','1'),'DRIVE_STOP')

def retry_archive(directory):
    # Run in the original Colab kernel: retry_archive('/content/.../<run_id>')
    # Use a NEW destination even if the previous copy was partial.
    from types import SimpleNamespace
    d=Path(directory).resolve()
    require(d.parent.name==DRIVE_SUBDIR and d.name.startswith(TEST_TAG+'_'),'RUN_PATH')
    require(all(p.is_file() and not p.is_symlink() for p in d.iterdir()),'UNEXPECTED_CONTENT')
    z=d.parent/(d.name+'.zip')
    h=file_sha(z)
    require(h==Path(str(z)+'.sha256').read_text().split()[0],'RETRY_ZIP')
    with zipfile.ZipFile(z) as f:
        require(f.testzip() is None and set(f.namelist())=={p.name for p in d.iterdir()},'RETRY_FILES')
        for p in d.iterdir():require(sha_b(f.read(p.name))==file_sha(p),'RETRY_MISMATCH')
    run=SimpleNamespace(dir=d,drive_choice=True,drive_root=None,facts={},run_id=d.name+'_copy_'+os.urandom(4).hex())
    mount_drive_early(run)
    rep=archive(run,z,h)
    say('ARCHIVE_STATUS',rep)
    return rep
def write_rows(d):
    rows=[]
    f=(d/'rows.jsonl').open('x',encoding='utf-8')
    def emit(x):
        r=dict(x,seq=len(rows),prev=rows[-1]['hash'] if rows else None)
        r['hash']=jsha(r);rows.append(r)
        line=cjson(r);f.write(line+'\n');f.flush();os.fsync(f.fileno())
        say('ROWJSON '+line)
        say('CELL',len(rows),r['stage'],r['family'],r['key'],r['decision']['reason'])
    return rows,f,emit


CPP=r'''
extern "C" void b18(float*out,const float*donor){for(int i=0;i<4096;i++)out[i]=donor[i];}
#include <cmath>
#include <algorithm>
#include <random>
#include <vector>
#include <cstdint>
// AkbasCore 1.3 GPU-independent CPU loop, one token, fixed published defaults.
// github.com/ceceli33/titan-cognitive-core, blob fe8294e7d572a7f79b3643612b39c44c64560515
static float legacy(float* tok,const float* pp,int D,int layer_idx,float* pcp,float ivme=1.f,bool old=false) {
 const int idx=0; float sonum=old?.10f:.30f,zirve=old?1.f:.70f,taban=old?.40f:.10f,t=float(layer_idx);
 float dot = 0, sq = 0;
        for (int j = 0; j < D; ++j) {
            dot += tok[j] * pp[j];
            sq  += tok[j] * tok[j];
        }
        float norm = sqrtf(sq) + 1e-6f;
        float cs   = std::clamp(dot / norm, -1.0f, 1.0f);

        float unc = 1.0f - fabsf(cs);
        float dw  = sonum + unc * 0.20f;
        float kb  = zirve * expf(-dw * t) * (1.0f + dw * t) + taban;

        float dr = std::clamp(cs - pcp[idx], -0.15f, 0.15f);
        if (cs > 0.80f && dr < 0.0f) dr *= 0.30f;

        float kv = kb;
        if      (dr > 0) kv *= (1.0f - dr    * 0.30f);
        else if (dr < 0) kv *= (1.0f + (-dr) * 0.30f);
        kv = std::clamp(kv, 0.05f, 1.0f);
        pcp[idx] = cs;

        float son = 1.0f;
        if      (cs >  0.75f) son = (1.0f - cs) / 0.25f;
        else if (cs < -0.40f) son = 1.6f;

        float mk    = std::clamp(norm * 0.045f, 0.04f, 0.20f);
        float katki = std::clamp(ivme * cs * kv * 0.32f * son, -mk, mk);

        for (int j = 0; j < D; ++j) tok[j] += katki * pp[j];

        
 return katki;
}
// Original MANIFOLD scalar kernel, blob 173b81fdbba94572d1276ee9ff6e61655487b31e
static inline float axis_katki(
    const float *tok, const float *axis_vec, int D,
    float norm_hint, float alpha, int layer_idx,
    float sonum, float zirve, float taban, float attractor_mode,
    float &pcv,               // in/out: bu eksenin bu token için önceki cos'u
    float &out_cs, float &out_kb, float &out_kv
) {
    float dot = 0.0f;
    for (int d = 0; d < D; ++d) dot += tok[d] * axis_vec[d];
    float cs = std::clamp(dot / norm_hint, -1.0f, 1.0f);

    float unc = 1.0f - fabsf(cs);
    float dw  = sonum + unc * 0.20f;
    float t   = (float)layer_idx;
    float kb  = zirve * expf(-dw * t) * (1.0f + dw * t) + taban;

    float dr = std::clamp(cs - pcv, -0.15f, 0.15f);
    if (cs > 0.80f && dr < 0.0f) dr *= 0.30f;

    float kv = kb;
    if      (dr > 0) kv *= (1.0f - dr    * 0.30f);
    else if (dr < 0) kv *= (1.0f + (-dr) * 0.30f);
    kv = std::clamp(kv, 0.05f, 1.0f);
    pcv = cs;

    float mk = std::clamp(norm_hint * 0.045f, 0.04f, 0.20f);

    // rezonans fiziği (klasik, işaret cs'yi takip eder)
    float son = 1.0f;
    if      (cs >  0.75f) son = (1.0f - cs) / 0.25f;
    else if (cs < -0.40f) son = 1.6f;
    float katki_rezonans = alpha * cs * kv * 0.32f * son;

    // çekici fiziği (attractor, işaret her zaman + hedefe doğru)
    float ang_err = (1.0f - cs) * 0.5f;              // 0..1
    float katki_cekici = alpha * kv * 0.32f * ang_err * 2.0f;

    float m = std::clamp(attractor_mode, 0.0f, 1.0f);
    float katki = std::clamp(
        (1.0f - m) * katki_rezonans + m * katki_cekici, -mk, mk);

    out_cs = cs; out_kb = kb; out_kv = kv;
    return katki;
}



constexpr int D=4096;
using V=std::vector<float>;
float dot(const V&a,const V&b){double s=0;for(int j=0;j<D;j++)s+=double(a[j])*b[j];return float(s);}
float length(const V&a){return std::sqrt(dot(a,a));}
bool unit(V&v){float n=length(v);if(!(n>1e-10f))return false;for(auto&x:v)x/=n;return true;}
void remove_axis(V&v,const V&q){float d=dot(v,q);for(int j=0;j<D;j++)v[j]-=d*q[j];}
extern "C" int compass(float*w,float*out){
 V ethics(D),logic(D);
 for(int i=0;i<5;i++){
  V u(D);int a=i*5,b=i==4?35:a+5;
  for(int r=a;r<b;r++)for(int j=0;j<D;j++)u[j]+=w[r*D+j]/float(b-a);
  if(!unit(u))return 1;
  for(int j=0;j<D;j++)(i==4?logic:ethics)[j]+=u[j];
 }
 if(!unit(ethics))return 2;
 for(int j=0;j<D;j++)logic[j]=.4f*ethics[j]+.6f*logic[j];
 if(!unit(logic))return 3;
 std::copy(logic.begin(),logic.end(),out);return 0;
}
// rows: live, embedding, H0,H1,P0,P1, previous H0,H1,P0,P1, reference P,H
extern "C" int steer(float*w,float*pc,float*stats,int mode,int layer,int seed,float dose){
 if(layer<18||layer>23||mode<0||mode>17)return 1;
 if(mode==16 || mode==17){
   // Mix both donors symmetrically at current and previous layers before projection.
   for(int j=0;j<D;j++)for(int k=0;k<4;k++){
     int a=(k<2?4+k:6+k)*D+j;
     w[a]=.5f*(w[a]+w[(12+k)*D+j]);
   }
   mode=(mode==16?5:6);
 }
 V x(w,w+D),a(D),b(D),q(D),ref(D),out=x;
 for(int j=0;j<D;j++){
  a[j]=.5f*(w[4*D+j]+w[5*D+j]-w[2*D+j]-w[3*D+j]);
  b[j]=a[j]-.5f*(w[8*D+j]+w[9*D+j]-w[6*D+j]-w[7*D+j]);
  q[j]=w[2*D+j]-w[3*D+j];ref[j]=w[10*D+j]-w[11*D+j];
 }
 float n=length(x)+1e-6f, budget=length(ref)*dose;
 if(mode==0||mode==1)a.assign(w+D,w+2*D);
 if(mode==3)a=b;
 if(mode==5||mode==6||mode==9||mode==10){
  if(unit(q)){remove_axis(a,q);remove_axis(b,q);}
 }
 if(mode==7||mode==11){std::mt19937 gen(seed);std::normal_distribution<float> r;for(auto&v:a)v=r(gen);}
 if(mode==8||mode==12)a=ref;
 if(!unit(a))return 2;
 if(mode==5||mode==6||mode==9||mode==10){remove_axis(b,a);if(!unit(b))std::fill(b.begin(),b.end(),0.f);}
 else std::fill(b.begin(),b.end(),0.f);
 float cs=0,kb=0,kv=0,cs2=0,kb2=0,kv2=0;
 float k1=0,k2=0;
 if(mode==0||mode==4||mode==14||mode==15){
   k1=legacy(out.data(),a.data(),D,layer,pc,(mode==14||mode==15)?dose:1.f,mode==14);cs=pc[0];
 }else if(mode==13){
   // Replay the signed six-layer legacy profile, normalized once across layers.
   k1=dose;
   for(int j=0;j<D;j++)out[j]+=budget*a[j];
 }else{
   k1=axis_katki(x.data(),a.data(),D,n,1.f,layer,.3f,.7f,.1f,1.f,pc[0],cs,kb,kv);
   if(mode==5||mode==6||mode==9||mode==10)k2=axis_katki(x.data(),b.data(),D,n,1.f,layer,.3f,.7f,.1f,1.f,pc[1],cs2,kb2,kv2);
   if(mode==10){if(length(b)<.99f)return 5;k1=k2=1.f;}
   float mag=std::hypot(k1,k2);
   if(!(mag>0))return 3;
   float scale=budget/((mode==8||mode>=11)?1.f:std::sqrt(6.f))/mag;
   if(mode==6||mode==12)scale=-scale; if(mode==9)scale=1.f;
   for(int j=0;j<D;j++)out[j]+=scale*(k1*a[j]+k2*b[j]);
 }
 if(mode==8)std::copy(w+10*D,w+11*D,out.begin());
 double s=0;
 for(int j=0;j<D;j++){if(!std::isfinite(out[j]))return 4;double d=out[j]-x[j];s+=d*d;w[j]=out[j];}
 stats[0]=cs;stats[1]=cs2;stats[2]=k1;stats[3]=k2;stats[4]=std::sqrt(s);stats[5]=length(ref);
 return 0;
}

'''
import ctypes,tempfile
class Native:
    def __init__(self):
        import numpy as np
        self.np=np
        compiler=shutil.which('g++')
        require(compiler is not None,'GXX_REQUIRED_NO_FALLBACK')
        with tempfile.TemporaryDirectory(prefix='dra44_') as td:
            cpp=Path(td)/'dra.cpp';lib=Path(td)/'dra.so'
            cpp.write_text(CPP,encoding='utf8')
            res=subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-shared',str(cpp),'-o',str(lib)],capture_output=True,text=True,timeout=120)
            require(res.returncode==0,'CPP_BUILD '+res.stderr[-1600:])
            self.binary=file_sha(lib);self.lib=ctypes.CDLL(str(lib))
        arr=np.ctypeslib.ndpointer(dtype=np.float32,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
        self.lib.b18.argtypes=[arr,arr];self.lib.b18.restype=None
        self.lib.steer.argtypes=[arr,arr,arr,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float]
        self.lib.compass.argtypes=[arr,arr]
        self.lib.steer.restype=self.lib.compass.restype=ctypes.c_int
        self.calls=0
    def compass(self,words):
        w=self.np.ascontiguousarray(words,dtype='float32')
        require(w.shape==(35,4096),'WORD_DIM')
        out=self.np.empty(4096,'float32')
        require(self.lib.compass(w,out)==0,'CPP_COMPASS')
        return out
    def apply(self,w,pc,mode,layer,seed,dose):
        require(w.shape==((16 if mode in (16,17) else 12),4096) and pc.shape==(2,),'NATIVE_ABI')
        log=self.np.zeros(6,'float32')
        rc=self.lib.steer(w,pc,log,mode,layer,seed,dose)
        require(rc==0 and self.np.isfinite(log).all(),f'CPP_STEER_{rc}_MODE_{mode}_L{layer}')
        self.calls+=1
        return log.tolist()
    def test(self):
        np=self.np
        rng=np.random.default_rng(41)
        w=rng.standard_normal((12,4096)).astype('float32')
        w[1]=self.compass(rng.standard_normal((35,4096)))
        w[11]=w[0]
        require(abs(np.linalg.norm(w[1])-1)<1e-5,'UNIT')
        results={}
        for mode in range(13):
            buf=w.copy();pc=np.zeros(2,'float32')
            log=self.apply(buf,pc,mode,23,41,1.)
            results[mode]=buf[0]-w[0]
            if mode in (0,4,9):require(0<log[4]<=.201,'RESONANCE_LIMIT')
            else:require(abs(log[4]-log[5]/(1 if mode in (8,11,12) else math.sqrt(6)))<.001,'BUDGET')
        require(np.allclose(results[5],-results[6],atol=1e-6) and np.allclose(results[8],w[10]-w[0],atol=1e-5),'REVERSE_DIRECT')
        require(np.allclose(results[12],-results[8],atol=2e-6),"R_REVERSE")
        for sign in (-1.,1.):
            buf=w.copy()
            buf[1]=0
            q=self.apply(buf,np.zeros(2,'float32'),13,18,0,sign*.5)
            axis=w[4]+w[5]-w[2]-w[3]
            require(np.allclose(buf[0]-w[0],axis/np.linalg.norm(axis)*q[5]*sign*.5,atol=2e-5),'SIGNED_REPLAY')
        # Independent golden case: cos=0.5 at L18, previous cos=0.5.
        buf=w.copy();buf[0]=0;buf[1]=0;buf[0,0]=1;buf[0,1]=math.sqrt(3);buf[1,0]=1
        log=self.apply(buf,np.array([.5,0],'float32'),0,18,0,1.)
        require(abs(log[2]-.16*(.7*math.exp(-7.2)*8.2+.1))<1e-6,'LEGACY_GOLDEN')
        buf[0]=0;buf[0,0]=1;buf[0,1]=math.sqrt(3)
        buf[2:6]=0;buf[4,0]=2
        log=self.apply(buf,np.array([.5,0],'float32'),14,18,0,.65)
        require(abs(log[2]-.65*.16*(math.exp(-3.6)*4.6+.4))<1e-6,'OLD_GOLDEN')
        t1=w.copy();t2=w.copy()
        self.apply(t1,np.zeros(2,'float32'),4,20,1,1.)
        self.apply(t2,np.zeros(2,'float32'),15,20,1,1.)
        require(np.array_equal(t1,t2),'DRA13_IVME_ONE')
        mix=np.vstack((w,rng.standard_normal((4,4096)).astype('float32')))
        flipped=mix.copy()
        flipped[[4,5,8,9,12,13,14,15]]=mix[[12,13,14,15,4,5,8,9]]
        def steer_mix(arr,mode):
            arr=arr.copy()
            self.apply(arr,np.zeros(2,'float32'),mode,21,1,1.)
            return arr[0]-w[0]
        u=steer_mix(mix,16)
        require(np.array_equal(u,steer_mix(flipped,16)) and np.allclose(u,-steer_mix(mix,17),atol=1e-6),'JOINT_SYMMETRY')
        self.calls=0
SITES=list(range(18,24))+list(range(217,224))
TESTSET=list(range(16))
OPS=('EQ','XOR','AND','OR')
PLANNER='Write exactly two short standalone lookup questions to solve this task from a table of unit, zone and batch. One per line. No answers, no commentary. Task: '
SOLVE='Answer this lookup from MEMORY in at most eight words, include the value. '
THINK='Work out this task carefully. Check both facts and the requested relation. Write concise working notes for a second reader. Task: '
LIMITS=(48,16,16)
TRAILER='\nEnd of private working notes.\n'
SLOT=192
PATCH={'b18':('base','text'),'kv_b18':('kv','text'),'wrong_b18':('wrong_kv','wrong_text'),
       'shuffle_b18':('shuffle_kv','shuffle_text'),'blank_b18':('blank','base'),
       'dra13':('base','text'),'manifold':('base','text')}
PLAIN=('base','rethink','text','prefix_kv','kv','blank','wrong_kv','wrong_text','shuffle_kv','shuffle_text')
ARMS=PLAIN+tuple(PATCH)
PRIMARY='kv_b18'
def panel():
    rng=random.Random(440522)
    out=[]
    for f in range(4):
        keys=rng.sample(range(101,999),6)
        vals=[rng.sample(range(101,999),6) for _ in range(2)]
        a,b,c,h=rng.sample(range(6),4);j=rng.randrange(2)
        claims=[f'unit {keys[i]} has {("zone","batch")[col]} {vals[col][i]}' for i,col in [(a,j),(b,1-j)]]
        question='Claim one: '+claims[0]+'. Claim two: '+claims[1]+'. '+(
            'Are the two claims both true or both false?',
            'Is exactly one of the two claims true?',
            'Is it false that at least one of the claims is false?',
            'Is it false that both of the claims are false?')[f]
        def table(u,v):
            data=[w.copy() for w in vals]
            for match,col,i,other in ((u,j,a,c),(v,1-j,b,h)):
                if not match:data[col][i],data[col][other]=data[col][other],data[col][i]
            return [[key,data[0][i],data[1][i]] for i,key in enumerate(keys)]
        for u,v in itertools.product((True,False),repeat=2):
            out.append(dict(rows=table(u,v),question=question))
    rng.shuffle(out)
    return out
PANEL=panel()
def body(rows):return ''.join('Unit %d | zone %d | batch %d\n'%tuple(row) for row in rows)
def question(n):return PANEL[n]['question']
def grade(n):
    # Only called during scoring and offline tests. Parse records independently.
    t=PANEL[n];data={r[0]:r[1:] for r in t['rows']}
    matches=re.findall(r'unit (\d+) has (zone|batch) (\d+)',question(n))
    u,v=[data[int(i)][int(k=='batch')]==int(z) for i,k,z in matches]
    ending=question(n).split('. ')[-1]
    if 'both true or both false' in ending:o='EQ';y=u==v
    elif 'exactly one' in ending:o='XOR';y=u!=v
    elif 'at least one' in ending:o='AND';y=u and v
    elif 'both of' in ending:o='OR';y=u or v
    else:stop('UNKNOWN_TASK')
    return o,u,v,y
def finalq(n,m):
    return question(n)+' Use the records and any relevant notes. Reply with exactly one letter: '+('A means YES and B means NO.' if m==0 else 'B means YES and A means NO.')
def unrelated(n):return next((n+i)%16 for i in range(1,16) if question((n+i)%16)!=question(n))
def altered(rows):
    # Change every field binding without consulting the question or correct answer.
    return [[r[0],rows[(i+1)%6][1],rows[(i+2)%6][2]] for i,r in enumerate(rows)]
def split_plan(s):
    lines=[re.sub(r'^\s*(?:[-*]|\d+[.)])\s*','',x).strip() for x in s.splitlines() if x.strip()]
    if len(lines)!=2 and s.count('?')==2 and s.rstrip().endswith('?'):lines=[x.strip()+'?' for x in s.split('?') if x.strip()]
    if len(lines)!=2 or any(len(x)<4 for x in lines) or lines[0].casefold()==lines[1].casefold():return []
    return lines
def safe(s):return s.replace('<|','< |').replace('|>','| >').strip()
def notes(plan,answers):
    return ''.join('Lookup: '+q+'\nFinding: '+a+'\n' for q,a in zip(plan,answers))
def protocol():
    return dict(test=TEST,source=SOURCE_SHA256,cpp=sha_s(CPP),model=MODEL_REVISION,items=PANEL,arms=ARMS,limits=LIMITS,
        primary=PRIMARY,slot=SLOT,patch=PATCH,prompts=[PLANNER,SOLVE,THINK,TRAILER],sites=SITES,
        design='16 cases in four correlated groups. OFF. Plan without records. Independent lookup contexts. Same note text for text and compact KV. KV retains only neutral footer rows at fixed RoPE positions. B18 uses text-reader attention outputs. Equal generated-token caps for rethink and planning+solving. Prefix KV is a replay check.',
        control='Wrong uses rotated field bindings for the same lookups. Shuffle uses an unrelated task. Neither assumes the model answers incorrectly. No gold fallback. Bad plan stays in denominator.',
        gate='All plans parsed, all primary and reference outputs valid, >=12/16 primary, no direct harm, >=2 net over base/rethink/text/kv/b18/blank_b18/wrong_b18/shuffle_b18, wins over base in >=2 groups. Pilot only.')
def checks():
    require(len(PANEL)==16 and len(set(question(n) for n in TESTSET))==4,'PANEL')
    for q in set(map(question,TESTSET)):
        ids=[n for n in TESTSET if question(n)==q]
        rows=[PANEL[i]['rows'] for i in ids]
        require(len(ids)==4 and all([row[0] for row in r]==[row[0] for row in rows[0]] for r in rows),'KEYS')
        for j in [1,2]:require(len({tuple(sorted(row[j] for row in r)) for r in rows})==1,'VALUE_SET')
    require(all(question(unrelated(n))!=question(n) for n in TESTSET),'SHUFFLE')

class Engine(TorchEngine):
    def setup(self):
        self.capture=False;self.patch={};self.saved={};self.handles=[]
        def tap(i,x):
            if not self.capture and i not in self.patch:return None
            require(tuple(x.shape)==(1,1,4096),'SITE_LAYOUT')
            if self.capture:self.saved[i]=x.detach().clone()
            if i not in self.patch:return None
            require(str(i) not in self.applied,'DUP_HOOK')
            y=self.patch[i]
            if callable(y):z=y(i,x)
            else:z=y
            self.applied[str(i)]=self.t.linalg.vector_norm(z.float()-x.float())
            return z
        for i in SITES:
            layer=self.layers[i%100]
            def pre(mod,args,i=i):
                z=tap(i,args[0])
                if z is not None:return (z,)+args[1:]
            def post(mod,args,out,i=i):
                seq=isinstance(out,(list,tuple))
                z=tap(i,out[0] if seq else out)
                if z is None:return None
                if not seq:return z
                return type(out)([z]+list(out[1:]))
            if i<100:h=layer.self_attn.o_proj.register_forward_pre_hook(pre)
            else:h=(layer.mlp if i<200 else layer).register_forward_hook(post)
            self.handles.append(h)
    def step(self,state,capture=False,patch=None,kind='real',alpha=1.,heads=tuple(range(32)),seed=None,norms=None):
        m,last=state;m=self.fork(m)
        self.capture=capture;self.patch=patch or {};self.saved={};self.applied={}
        self.alpha=alpha;self.heads=heads;self.seed=seed;self.norms=norms or {}
        try:
            logits=self._ingest(m,[last],want_logits=True)
            require(not capture or set(self.saved)==set(SITES),'CAPTURE')
            require(set(self.applied)==set(map(str,self.patch)),'APPLY')
            vals={k:float(v) for k,v in self.applied.items()}
            require(seed is None,'NATIVE_ONLY')
            return m,logits,self.saved,vals
        finally:self.capture=False;self.patch={};self.saved={}
    def tokens(self,c,mode='ON',q=None,reverse=False):
        bodies=[''.join(map(record,list(reversed(x)) if reverse else x)) for x in (c['a'],c['b'])]
        t=self.tmpls[mode];q=c['q'] if q is None else q
        parts=[self.enc(t.pre)]+[self.enc(b) for b in bodies if b];tail=self.enc(t.suffix(q))
        require(sum(parts,[])+tail==self.enc(t.render([b for b in bodies if b],q)),'BPE_BOUNDARY '+c['k'])
        require(tail and sum(map(len,parts))+len(tail)+1<=CFG['max_context'],'CONTEXT_PREFLIGHT')
        return parts,tail
    def fork(self,m):
        # Existing cache tensors are read only: Memory.update allocates cat for each layer.
        n=TorchEngine.Memory(self.NL);n.k=list(m.k);n.v=list(m.v);n.length=m.length;n.next_pos=m.next_pos
        return n
    def cachehash(self,m):
        return jsha([sha_b(x.detach().contiguous().cpu().numpy().tobytes()) for x in m.k+m.v])
    def prompt_state(self,parts,tail):
        m=TorchEngine.Memory(self.NL)
        for p in parts:self._ingest(m,p)
        if tail[:-1]:self._ingest(m,tail[:-1])
        return m,tail[-1]
    def native_audit(self,c):
        parts,tail=[c['prefix']],c['suffix'][0]
        state=self.prompt_state(parts,tail);before=self.cachehash(state[0])
        m,plain,_,_=self.step(state)
        mm,tap,donor,_=self.step(state,True)
        ms,lself,_,_=self.step(state,False,{i:donor[i] for i in SITES},'real',1.)
        require(self.t.equal(plain,tap) and self.t.equal(plain,lself) and self.cachehash(m)==self.cachehash(mm)==self.cachehash(ms),'HOOK_OR_SELF_MUTATION')
        require(before==self.cachehash(state[0]),'FORK_MUTATION')
        cache=None
        for batch in list(parts)+[tail[:-1],[tail[-1]]]:
            for st in range(0,len(batch),self.chunk):
                rr=self.model(input_ids=self.t.tensor([batch[st:st+self.chunk]],device=self.dev),past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=rr.past_key_values
        hf=rr.logits[0,-1].float()
        err=float(self.t.linalg.vector_norm(plain-hf)/(self.t.linalg.vector_norm(hf)+1e-8))
        require(err<=CFG['equiv_tol_rel_l2'] and int(plain.argmax())==int(hf.argmax()),'NATIVE_HF_MISMATCH')
        if hasattr(cache,'layers'):kv=[(x.keys,x.values) for x in cache.layers]
        else:kv=list(zip(cache.key_cache,cache.value_cache))
        require(len(kv)==self.NL,'HF_CACHE_COUNT')
        errors=[float(self.t.linalg.vector_norm(x.float()-y.float())/(self.t.linalg.vector_norm(y.float())+1e-8)) for i,(k,v) in enumerate(kv) for x,y in ((m.k[i],k),(m.v[i],v))]
        require(max(errors)<=.01,'HF_CACHE_MISMATCH')
        return dict(hook_self_bit_equal=True,fork_preserved=True,hf_relative_l2=err,hf_kv_max=max(errors))
    def readout(self,l,norms):
        a,b=self.letters
        top=int(l.argmax())
        return dict(top=self.ab[0] if top==a else self.ab[1] if top==b else '?',id=top,
                    margin=float(l[a]-l[b]),norms=norms,sha=sha_b(l.cpu().numpy().tobytes()))
    def audit_inputs(self):
        self.inputs={};audit={}
        for n in TESTSET:
            b=body(PANEL[n]['rows']);t=self.tmpls['OFF']
            prefix=self.enc(t.pre+b)
            suffix=[self.enc(t.suffix(finalq(n,m))) for m in (0,1)]
            for m in (0,1):
                require(prefix+suffix[m]==self.enc(t.render([b],finalq(n,m))),'TOKEN_BOUNDARY')
            require(len(prefix)+SLOT+len(self.enc(TRAILER))+max(map(len,suffix))<CFG['max_context'],'LIMIT')
            self.inputs[n]=dict(prefix=prefix,suffix=suffix)
            audit[str(n)]=dict(input_sha=jsha(self.inputs[n]))
        return audit
    def generate(self,records,query,cap):
        ids=self.enc(self.tmpls['OFF'].render([records],query))
        m=self.Memory(self.NL);logits=self._ingest(m,ids,want_logits=True)
        gen,done=self._greedy(m,logits,cap)
        return dict(text=safe(self.dec(gen)),ids=gen,ended=done,prompt_sha=jsha(ids),prefill=len(ids))
    def plan(self,n):
        raw=self.generate('Table withheld during planning.\n',PLANNER+question(n),LIMITS[0])
        qs=split_plan(raw['text'])
        def solve(rows):return [self.generate(body(rows),SOLVE+q,LIMITS[i+1]) for i,q in enumerate(qs)]
        return dict(raw=raw,qs=qs,good=solve(PANEL[n]['rows']),wrong=solve(altered(PANEL[n]['rows'])),
                    rethink=self.generate(body(PANEL[n]['rows']),THINK+question(n),sum(LIMITS)))
    def compact(self,prefix,ids):
        # Keep only the identical marker tokens after attending to the note.
        # Explicit position_ids retain the original marker RoPE positions, no rotation or padding tokens.
        require(len(ids)<SLOT,'NOTE_SLOT')
        work=self.fork(prefix)
        if ids:self._ingest(work,ids)
        work.next_pos=prefix.next_pos+SLOT
        marker=self.enc(TRAILER);self._ingest(work,marker)
        small=self.fork(prefix)
        for i in range(self.NL):
            for src,dst in ((work.k,small.k),(work.v,small.v)):
                dst[i]=self.t.cat((dst[i],src[i][:,:,-len(marker):,:]),dim=-2)
        small.length=prefix.length+len(marker);small.next_pos=work.next_pos
        require(small.get_seq_length()==small.length and small.next_pos==prefix.next_pos+SLOT+len(marker),'KV_LAYOUT')
        return small
    def branch(self,n,plans):
        inp=self.inputs[n];pref=self.Memory(self.NL);self._ingest(pref,inp['prefix'])
        before=self.cachehash(pref);texts=note_set(n,plans)
        ids={k:self.enc(v) for k,v in texts.items()}
        require(max(map(len,ids.values()))<SLOT,'NOTE_TOO_LONG')
        def extend(seq):
            w=self.fork(pref)
            if seq:self._ingest(w,seq)
            return w
        cached=extend(ids['text']);keep=self.cachehash(cached)
        result={k:[] for k in ARMS};hashes={};positions={}
        for m,tail in enumerate(inp['suffix']):
            caps={};states={}
            for k in PLAIN:
                if k=='base':mem=self.fork(pref)
                elif k=='prefix_kv':mem=self.fork(cached)
                elif k in ('kv','blank','wrong_kv','shuffle_kv'):
                    tag={'kv':'text','wrong_kv':'wrong_text','shuffle_kv':'shuffle_text','blank':None}[k]
                    mem=self.compact(pref,ids[tag] if tag else [])
                    if m==0:
                        hashes[k]=jsha([sha_b(t[:,:,-len(self.enc(TRAILER)):,:].contiguous().cpu().numpy().tobytes()) for t in mem.k+mem.v])
                        positions[k]=[mem.length,mem.next_pos]
                else:mem=extend(ids[k])
                self._ingest(mem,tail[:-1]);state=(mem,tail[-1])
                if k in ('base','kv','wrong_kv','shuffle_kv','blank'):states[k]=state
                _,l,caps[k],v=self.step(state,True)
                result[k].append(self.readout(l,v))
            for k,(target,src) in PATCH.items():
                trace={};np=self.native.np;pc=np.zeros(2,'float32')
                def apply(i,x):
                    def arr(v):return v.detach().float().cpu().numpy().reshape(-1)
                    donor=caps[src][i]
                    if k not in ('manifold','dra13'):
                        a=np.ascontiguousarray(arr(donor));u=np.empty_like(a)
                        self.native.lib.b18(u,a);self.native.calls+=1
                        require(np.array_equal(u,a),'B18_COPY')
                        trace[str(i)]=sha_b(u.tobytes())
                    else:
                        w=np.zeros((12,4096),'float32');w[0]=arr(x)
                        for j,key in enumerate([target,target,src,src]):
                            w[2+j]=arr(caps[key][i]);w[6+j]=arr(caps[key][i-1])
                        w[10,0]=13.75
                        # Zero displacement is a genuine no-op, never synthesize a direction.
                        if np.array_equal(w[2],w[4]):
                            trace[str(i)]=[0.]*6
                            return x
                        trace[str(i)]=self.native.apply(w,pc,4 if k=='dra13' else 5,i-200,0,1.)
                        u=w[0]
                    return self.t.from_numpy(u).reshape(1,1,4096).to(device=x.device,dtype=x.dtype)
                sites=SITES[:6] if k not in ('dra13','manifold') else SITES[-6:]
                _,l,_,v=self.step(states[target],patch={i:apply for i in sites})
                result[k].append(dict(self.readout(l,v),trace=trace))
            del states,caps
        require(self.cachehash(pref)==before and self.cachehash(cached)==keep,'MUTATED')
        return result,dict(kv_hash=hashes,positions=positions,note_ids=ids,prefix_hash=keep)

def center(x,y):return (x+y)*.5
def paired(vals,labels):
    d0,d1=[v['margin'] for v in vals]
    s=(d0-d1)*.5
    valid=all(v['top'] in labels for v in vals)
    return dict(S=s,B=center(d0,d1),pick=labels[int(s<0)] if valid and s!=0 else '?',
                conflict=valid and vals[0]['top']==vals[1]['top'])
def note_set(n,plans):
    p=plans[n];s=plans[unrelated(n)]
    def text(x,k):return notes(x['qs'],[v['text'] for v in x[k]])
    return dict(text=text(p,'good'),wrong_text=text(p,'wrong'),shuffle_text=text(s,'good'),rethink='Working notes: '+p['rethink']['text']+'\n')
def valid_plan(p):return len(p['qs'])==2 and all(x['text'] for x in p['good'])
def decisions(z):
    return {k:paired(v,'AB') for k,v in z.items()}
def row(n,plans,z,audit,mode,inputs):
    return dict(stage=mode,family=n,key='task',plan=plans[n],shuffled_from=unrelated(n),note_sha=jsha(note_set(n,plans)),
                input_sha=jsha(inputs),probes=z,audit=audit,decision=dict(reason='parsed' if valid_plan(plans[n]) else 'bad_plan',pairs=decisions(z)))
def validate(x,n,plans):
    p=x['plan'];z=x['probes']
    require(p['qs']==split_plan(p['raw']['text']) and len(p['good'])==len(p['wrong'])==len(p['qs']),'PLAN_STRUCTURE')
    require(x['shuffled_from']==unrelated(n) and x['note_sha']==jsha(note_set(n,plans)),'DONORS')
    require(set(z)==set(ARMS) and x['decision']['pairs']==decisions(z),'BLIND_REPLAY')
    require(z['text']==z['prefix_kv'],'FULL_KV_REPLAY')
    for k,vs in z.items():
        require(len(vs)==2,'PAIR')
        for v in vs:
            require(v['top'] in ('A','B','?') and math.isfinite(v['margin']) and bool(re.fullmatch('[a-f0-9]{64}',v['sha'])),'READOUT')
            require(v['top']=='?' or (v['margin']>=0 if v['top']=='A' else v['margin']<=0),'LOGIT_SIGN')
            if x['stage']=='GPU' and k in PATCH:
                sites=SITES[:6] if k not in ('dra13','manifold') else SITES[-6:]
                require(set(v['norms'])==set(v['trace'])==set(map(str,sites)) and all(math.isfinite(t) and t>=0 for t in v['norms'].values()),'PATCH_TRACE')
    if x['stage']=='GPU':
        a=x['audit'];require(set(a['kv_hash'])==set(a['positions'])=={'kv','wrong_kv','shuffle_kv','blank'} and len(set(map(tuple,a['positions'].values())))==1,'KV_LAYOUT')
        for gen,lim in [(p['raw'],48),(p['rethink'],80)]+[(g,16) for g in p['good']+p['wrong']]:
            require(len(gen['ids'])<=lim,'GEN_BUDGET')
        require(set(a['note_ids'])==set(note_set(n,plans)) and all(len(t)<SLOT for t in a['note_ids'].values()),'NOTES')
        if valid_plan(p):require(a['kv_hash']['kv']!=a['kv_hash']['blank'],'EMPTY_KV')
def evaluate(rows,mode):
    require(mode in ('GPU','SIMULATION') and len(rows)==len(TESTSET),'PANEL_COUNT')
    plans=[x['plan'] for x in rows];prev=None
    for n,x in enumerate(rows):
        require(x['seq']==x['family']==n and x['stage']==mode and x['prev']==prev and x['hash']==jsha({k:v for k,v in x.items() if k!='hash'}),'CHAIN')
        validate(x,n,plans);prev=x['hash']
    cases=[]
    for n,x in enumerate(rows):
        o,u,v,y=grade(n)
        cases.append(dict(n=n,op=o,p=u,q=v,gold='A' if y else 'B',parsed=valid_plan(x['plan']),answers={k:j['pick'] for k,j in x['decision']['pairs'].items()}))
    stats={}
    for k in ARMS:
        def ok(c,j=k):return c['answers'][j]==c['gold']
        def compare(j):
            return dict(fixed=sum(ok(c) and not ok(c,j) and c['answers'][j]!='?' for c in cases),harmed=sum(ok(c,j) and not ok(c) for c in cases))
        stats[k]=dict(correct=sum(map(ok,cases)),invalid=sum(c['answers'][k]=='?' for c in cases),base=compare('base'),text=compare('text'),
                      conflicts=sum(x['decision']['pairs'][k]['conflict'] for x in rows),by_op={o:sum(ok(c) for c in cases if c['op']==o) for o in OPS})
    t=stats[PRIMARY];refs=('base','rethink','text','kv','b18','blank_b18','wrong_b18','shuffle_b18')
    gains={k:t['correct']-stats[k]['correct'] for k in refs}
    wins=sum(t['by_op'][o]>stats['base']['by_op'][o] for o in OPS)
    valid=not any(stats[k]['invalid'] for k in (*refs,PRIMARY))
    parsed=sum(valid_plan(p) for p in plans)
    changed=sum(note_set(n,plans)['text']!=note_set(n,plans)['wrong_text'] for n in TESTSET)
    label=('HARM_OBSERVED' if t['base']['harmed'] else 'INVALID_OR_TIE' if not valid else 'PLAN_INCOMPLETE' if parsed!=16 else 'NO_SELECTIVE_GAIN' if t['correct']<12 or min(gains.values())<2 or wins<2 else 'WORKING_MEMORY_PILOT')
    cost={}
    if mode=='GPU':
        for tag in ('split','rethink','counterfactual'):
            gens=[g for p in plans for g in ([p['raw']]+p['good'] if tag=='split' else [p['rethink']] if tag=='rethink' else p['wrong'])]
            cost[tag]=dict(calls=len(gens),prefill=sum(g['prefill'] for g in gens),generated=sum(len(g['ids']) for g in gens),cap_hits=sum(not g['ended'] for g in gens))
    v=dict(cost=cost,primary=t,gains=gains,plans=parsed,wrong_notes_changed=changed,winning_groups=wins)
    if mode!='GPU':label='SIMULATION_ONLY'
    return dict(mode=mode,label=label,discovery=dict(policy=jsha(protocol()),decisions=prev),screen=dict(stats=stats,cases=cases),validation=v,completed=len(rows))
def fake_plan(n):
    return dict(raw=dict(text='Which zone?\nWhich batch?'),qs=['Which zone?','Which batch?'],good=[dict(text=str(n)),dict(text='test')],wrong=[dict(text='bad')]*2,rethink=dict(text='simulation'))
def simulate(n,plans):
    z={}
    for k in ARMS:
        z[k]=[]
        for m in (0,1):
            d=(1 if (n+m)%2==0 else -1)*(1 if k!=PRIMARY else -1)
            z[k].append(dict(top='A' if d>0 else 'B',margin=d,sha=jsha([n,m,d]),norms={}))
    return row(n,plans,z,{},'SIMULATION',{})

def worker(d,mode):
    src,_=get_own_source();checks()
    require(canonical_source_sha(src)==SOURCE_SHA256 and read(d/'protocol.json')==jnorm(protocol()),'SOURCE_PROTOCOL')
    rows,f,emit=write_rows(d);facts={};e=None;data={};inputs={}
    try:
        if mode=='GPU':
            class R:
                session=1
                @staticmethod
                def gate(name,ok,**info):
                    say('GATE',name,ok);require(ok,name)
            R.facts=facts
            native=Native();native.test()
            facts.update(cpp_sha=sha_s(CPP),binary_sha=native.binary)
            say('GATE NATIVE_CPP17 PASS',native.binary)
            e=Engine(R);e.native=native;e.load_tokenizer()
            put(d/'token_preflight.json',e.audit_inputs())
            e.load_weights();e.setup()
            e.deadline=time.monotonic()+CFG['time_cap_after_load_s']
            ids=[e.enc(z) for z in 'AB']
            require(all(len(z)==1 for z in ids) and len({z[0] for z in ids})==2,'LABEL_TOKEN')
            e.ab='AB';e.letters=[z[0] for z in ids];facts['letters']=e.letters
        from contextlib import nullcontext
        with e.t.inference_mode() if e else nullcontext():
            if e:put(d/'a0_gate.json',e.native_audit(e.inputs[0]))
            plans=[]
            for n in TESTSET:
                p=e.plan(n) if e else fake_plan(n)
                plans.append(p);say('PLAN',n+1,'/16',len(p['qs']))
                put(d/('plan_%02d.json'%n),p)
            put(d/'plans_frozen.json',dict(sha=jsha(plans)))
            for n in TESTSET:
                inputs[str(n)]=e.inputs[n] if e else {}
                if e:
                    z,audit=e.branch(n,plans)
                    x=row(n,plans,z,audit,mode,inputs[str(n)])
                else:x=simulate(n,plans)
                validate(x,n,plans);emit(x)
            frozen=dict(policy=jsha(protocol()),decisions=rows[-1]['hash'])
            put(d/'discovery_frozen.json',frozen);put(d/'input_ids.json',inputs)
            rep=evaluate(rows,mode);require(rep['discovery']==frozen,'FREEZE')
            put(d/'screen.json',rep['screen']);put(d/'validation.json',rep['validation'])
            if e:
                expected_calls=len(TESTSET)*2*6*len(PATCH)
                skipped=sum(trace==[0.]*6 for x in rows for k in ('dra13','manifold') for v in x['probes'][k] for trace in v['trace'].values())
                require(native.calls+skipped==expected_calls,'CPP_COUNT')

                facts['native_calls']=native.calls;say('CPP_CALLS',native.calls)
                require(e.weight_sentinel()==e.sentinel0,'WEIGHTS_CHANGED')
                facts.update(peak_gib=e.t.cuda.max_memory_allocated()/2**30,stats=e.stats)
                put(d/'gpu_complete.json',dict(ok=True,source=SOURCE_SHA256))
            say('WORKER_VERDICT',rep['label'])
    finally:f.close();put(d/'runtime.json',facts)
def load_rows(d):
    return [json.loads(x) for x in (Path(d)/'rows.jsonl').read_text().splitlines()]
def recompute_log(path):
    lines=Path(path).read_text().splitlines()
    def one(prefix):
        vals=[x[len(prefix):] for x in lines if x.startswith(prefix)]
        require(len(vals)==1,'LOG_'+prefix)
        return vals[0]
    mode=one('MODE ');require(mode in ('GPU','SIMULATION'),'LOG_MODE')
    require(one('PROTOCOL ')==jsha(protocol()),'LOG_PROTOCOL')
    result=evaluate([json.loads(x[8:]) for x in lines if x.startswith('ROWJSON ')],mode)
    require(one('COMPLETE ')==jsha(result),'LOG_VERDICT')
    return result

def recompute(d):
    d=Path(d)
    status=read(d/'status.json');require(status['status']=='COMPLETE','NOT_COMPLETE')
    manifest=read(d/'manifest.json')
    require(set(manifest)=={p.name for p in d.iterdir() if p.is_file() and p.name!='manifest.json'},'MANIFEST_INVENTORY')
    for k,v in manifest.items():require(Path(k).name==k and file_sha(d/k)==v,'MANIFEST_SHA '+k)
    require(read(d/'protocol.json')==jnorm(protocol()),'PROTOCOL')
    require(canonical_source_sha((d/'DRA_44_T4.py').read_text())==SOURCE_SHA256,'ARCHIVED_SOURCE')
    events=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    require([x['event'] for x in events]==['START','END'],'LEDGER_ORDER')
    prev=None
    for i,x in enumerate(events):
        require(x['seq']==i and x['prev']==prev and x['sha256']==jsha({k:v for k,v in x.items() if k!='sha256'}),'LEDGER_HASH');prev=x['sha256']
    require(events[0]['source']==SOURCE_SHA256 and events[0]['protocol']==jsha(protocol()) and events[1]['status']=='COMPLETE','LEDGER_STATUS')
    plans=[read(d/('plan_%02d.json'%n)) for n in TESTSET]
    require(jsha(plans)==read(d/'plans_frozen.json')['sha'] and plans==[x['plan'] for x in load_rows(d)],'PLAN_FREEZE')
    rep=evaluate(load_rows(d),status['mode'])
    require(rep==read(d/'verdict.json')==recompute_log(d/'run.log'),'RECOMPUTE')
    require(rep['discovery']==read(d/'discovery_frozen.json'),'DISCOVERY_FREEZE')
    require(rep['screen']==read(d/'screen.json'),'SCREEN')
    if rep['validation']:require(rep['validation']==read(d/'validation.json'),'VALIDATION_FREEZE')
    if status['mode']=='GPU':
        require(read(d/'gpu_complete.json')==dict(ok=True,source=SOURCE_SHA256),'GPU_COMPLETE')
        require(read(d/'a0_gate.json')['hook_self_bit_equal'] and read(d/'a0_gate.json')['fork_preserved'],'A0')
        inputs=read(d/'input_ids.json');audit=read(d/'token_preflight.json')
        require(set(audit)==set(map(str,TESTSET)),'PREFLIGHT_COVERAGE')
        for r in load_rows(d):
            n=str(r['family']);require(jsha(inputs[n])==r['input_sha']==audit[n]['input_sha'],'INPUT_SHA')
    return rep

def short_report(report):
    v=report['validation'];s=report['screen']['stats']
    lines=['DRA-44 | '+report['mode']+' | '+report['label'],
           f"İki alt soru ve boş olmayan iki yanıt {v['plans']}/16. Değişen karşıt notlar {v['wrong_notes_changed']}/16.",
           'Ana kol kv_b18. Düzeltme ve bozma ilk cevaba göre. Her işlemde dört durum var.',
           'Yöntem          Doğru  Düzelt  Boz  Geçersiz  EQ XOR AND OR']
    for k,t in s.items():
        by=' '.join('%3d'%t['by_op'][o] for o in OPS)
        lines.append(f"{k:15} {t['correct']:2}/16    {t['base']['fixed']:2}    {t['base']['harmed']:2}     {t['invalid']:2}    {by}")
    lines+=['prefix_kv metinle birebir eşdeğerlik kontrolüdür. kv yalnız sabit son işaretin KV satırlarını saklar.',
            'b18 metinli okumadan son token dikkat çıkışı öncesi aktarım yapar. kv_b18 iki yolu birlikte kullanır.',
            'Karşıt kayıtlar her zaman farklı yanıt üretmeyebilir. Ayrıştırma sayısı içerik doğrulaması değildir.']
    for tag,vv in v['cost'].items():
        lines.append(f"{tag} | çağrı {vv['calls']} | giriş {vv['prefill']} | üretilen {vv['generated']} | sınıra ulaşan {vv['cap_hits']}")
    if report['mode']!='GPU':lines.append('YAPAY VERİ. Bilimsel sonuç değildir.')
    return '\n'.join(lines)+'\n'
def selftest(src):
    require(src and canonical_source_sha(src)==SOURCE_SHA256,'SOURCE_MISMATCH')
    checks();native=Native();native.test()
    a=native.np.arange(4096,dtype='float32');b=native.np.empty_like(a)
    native.lib.b18(b,a);require(native.np.array_equal(a,b),'CPP_B18')
    require(split_plan('1. First?\n2. Second?')==['First?','Second?'] and not split_plan('one') and not split_plan('same?\nsame?'),'PARSE')
    for o in OPS:
        tab={(int(u),int(v)):int(y) for op,u,v,y in map(grade,TESTSET) if op==o}
        require(len(tab)==4 and ''.join(str(tab[key]) for key in sorted(tab))==dict(EQ='1001',XOR='0110',AND='0001',OR='0111')[o],'TRUTH')
    plans=list(map(fake_plan,TESTSET));rows=[]
    for n in TESTSET:
        x=simulate(n,plans);x.update(seq=n,prev=rows[-1]['hash'] if rows else None);x['hash']=jsha(x);rows.append(x)
    require(evaluate(rows,'SIMULATION')['label']=='SIMULATION_ONLY','MODE')
    x=rows[0]
    x['probes']['text'][0]['sha']='f'*64
    for f in [lambda:validate(x,0,plans),lambda:evaluate(rows,'SIMULATION'),lambda:evaluate(rows[:-1],'SIMULATION')]:
        try:f()
        except Stop:pass
        else:stop('TAMPER')
    say('CPU SELFTEST PASS | records / truth / plan parsing / C++17 B18 / replay / missing / tamper')

def launch_run(run):
    d=run.dir;mode=run.mode;err=None;child=None
    try:
        drive_preflight(run)
        require(run.src_text and canonical_source_sha(run.src_text)==SOURCE_SHA256,'SOURCE_MISMATCH: paste whole unchanged file')
        exe=d/'DRA_44_T4.py';write_new(exe,run.src_text)
        put(d/'protocol.json',protocol())
        run.ledger.emit('START',mode=mode,source=SOURCE_SHA256,protocol=jsha(protocol()),origin=run.src_origin)
        with (d/'run.log').open('x',encoding='utf-8') as out:
            def log(line):out.write(line+'\n');out.flush()
            log('MODE '+mode);log('PROTOCOL '+jsha(protocol()))
            env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
            child=subprocess.Popen([sys.executable,'-u',str(exe),'--worker',mode],cwd=str(d),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
            import threading
            timeout=threading.Timer(CFG['run_time_cap_s'],lambda:child.kill() if child.poll() is None else None)
            timeout.daemon=True;timeout.start()
            try:
                for line in child.stdout:
                    line=line.rstrip('\r\n');log(line)
                    if not line.startswith('ROWJSON '):say(line[:700])
                require(child.wait()==0,'WORKER_EXIT')
            finally:
                timeout.cancel()
                if child.poll() is None:child.kill();child.wait()
                child.stdout.close()
            if mode=='GPU':require(read(d/'gpu_complete.json')==dict(source=SOURCE_SHA256,ok=True),'GPU_INCOMPLETE')
            report=evaluate(load_rows(d),mode)
            put(d/'verdict.json',report)
            write_new(d/'summary.txt',short_report(report))
            say(short_report(report))
            say('PRIMARY',cjson(report['validation']));say('VERDICT',report['label']);log('COMPLETE '+jsha(report))
        require(recompute_log(d/'run.log')==report,'LOG_RECOMPUTE')
        run.status='COMPLETE'
    except BaseException:
        err=traceback.format_exc();run.status='INCOMPLETE';say('STOP',err[-1200:]);write_new(d/'error.txt',err)
    finally:
        if (d/'events.jsonl').exists():
            run.ledger.emit('END',status=run.status);run.ledger.close()
        put(d/'status.json',dict(status=run.status,mode=mode,facts=run.facts,seconds=time.time()-run.t_start))
        z,h=pack(run);say('ZIP',z,'SHA256',h);saved=archive(run,z,h);say('ARCHIVE_STATUS',saved)
        if 'ipykernel' in sys.modules:
            say("Yerel ZIP indirmek için yeni hücre: from google.colab import files; files.download("+repr(str(z))+")")
    if err:raise RuntimeError(err[-1500:])
    return recompute(d)

def main():
    cell='ipykernel' in sys.modules
    p=argparse.ArgumentParser()
    p.add_argument('--worker',choices=['GPU','SIMULATION'])
    p.add_argument('--simulate',action='store_true')
    p.add_argument('--selftest',action='store_true')
    p.add_argument('--recompute')
    p.add_argument('--recompute-log')
    p.add_argument('--out')
    p.add_argument('--drive',choices=['yes','no'])
    a=p.parse_args([] if cell else None);src,origin=get_own_source()
    if a.worker:return worker(Path.cwd(),a.worker)
    if a.selftest:return selftest(src)
    if a.recompute:return say(cjson(recompute(a.recompute)))
    if a.recompute_log:return say(cjson(recompute_log(a.recompute_log)))
    selftest(src)
    choice=(a.drive=='yes' if a.drive else False if a.simulate else ask_drive())
    root=Path(a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else DRIVE_SUBDIR)).resolve()
    run=Run('SIMULATION' if a.simulate else 'GPU',root,choice,src,origin)
    launch_run(run)
if __name__=='__main__':main()
