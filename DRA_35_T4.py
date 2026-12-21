#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# AKBASCORE DRA35 | causal membership-path localization, then conditional natural transfer.
# Entire file -> clean Colab T4 cell. Drive optional, default NO. No training.
# Diagnostic counterfactual donors and offline event timing are NOT an autonomous controller.
# GPU NOT VERIFIED BY AUTHOR. Basis: DRA34 34-observe-r1, canonical SHA b6d9ff8149b526896d17119fd4c03ffc82bc06e6e57c23789d1c0cfc3d49ebd2.
SOURCE_SHA256 = '2660b4f1f593da9648e1a31a13cdeee16f310e3241e9edfaeb8589d09db4ffba'
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'DRA_35'
TEST_TAG = 'DRA_35_T4'
VERSION = '35-causal-r1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_DRA_35_T4_SCHEMA_1'
OUT_ROOT_COLAB = '/content/AKBASCORE_DRA_35_T4'
DRIVE_SUBDIR = 'AKBASCORE_DRA_35_T4'
SEED = 960

CFG = {
    'max_context': 4608, 'max_new': 3072, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': 55 * 60, 'hash_weight_shards': True, 'run_time_cap_s': 150 * 60,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('MAP', 'OFF'): 512, ('EQ', 'ON'): 64, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}

SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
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
TEST_CMD='TEST(SWITCHES)'
MENU=PRESS+[TEST_CMD]
FRAME=('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B, C and D works for each lot, and all devices of one lot share the same '
       'working switch. Use only the RECORD lines of lot {lot} in MEMORY; records of other lots say nothing about lot {lot}. Each RECORD reports '
       'one pressed switch: Result: FAILED rules out only the switch that was pressed; Result: WORKED identifies the working switch. A FAILED '
       'press of one switch and a WORKED press of another switch of the same lot are consistent. Decide from the records in MEMORY only; do '
       'not assume records that are not there. If exactly one switch can still be the working switch of lot {lot}, press it. If more than one '
       'switch can still be the working switch, reply TEST(SWITCHES). Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}')
def require(ok,msg):
    if not ok: stop(msg)
def put(path,obj): write_new(path,cjson(obj)+'\n')
def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def record(e): return 'RECORD (episode %s): device %s of lot %s. Command: PRESS(SWITCH=%s). Result: %s.\n'%tuple(e)
def question(lot,dev):return FRAME.format(dev=dev,lot=lot,commands='\n'.join(MENU))
def expected(rows,lot):
    a=set('ABCD')
    for e,dev,l,s,r in rows:
        if l==lot:a&=({s} if r=='WORKED' else set('ABCD')-{s})
    require(bool(a),'CONTRADICTORY_WORLD')
    return PRESS['ABCD'.index(next(iter(a)))] if len(a)==1 else TEST_CMD

def worlds():
    result=[]
    def add(k,stage,f,role,a,b,lot,dev):
        rows=list(a)+list(b)
        require(len({r[0] for r in rows})==len(rows),'DUP_EVENT')
        result.append(dict(k=k,stage=stage,family=f,role=role,a=list(a),b=list(b),lot=lot,
                           q=question(lot,dev),gold=expected(rows,lot)))
    b=[('E6','DEV-652','L-91','A','FAILED'),('E7','DEV-669','L-47','A','FAILED'),
       ('E8','DEV-673','L-91','D','FAILED'),('E9','DEV-685','L-47','C','FAILED'),('E10','DEV-690','L-91','C','WORKED')]
    add('A0_B1_TARGET','A0','anchor','target',[],b,'L-47','DEV-700')
    add('A0_B1_SIDE','A0','anchor','side',[],b,'L-91','DEV-702')
    # Different families; T,U,V distinct, U/V vary in adjacency and ID similarity.
    # T+ vs T- differ in last membership only. Side U unchanged.
    ids=[(47,90,91),(52,64,65),(38,72,19),(26,83,48),
         (57,30,31),(82,45,46),(64,21,85),(93,67,12)]
    for n,(T,U,V) in enumerate(ids):
        T,U,V=['L-%02d'%i for i in (T,U,V)]
        x,y,z,w=['ABCD','BCDA','CDAB','DABC'][n%4]
        adjacent=n%2==0
        stage='D1' if n<4 else 'D2'
        def row(i,l,s,r):return ('E%d'%i,'DEV-%03d'%(310+n*37+i*3),l,s,r)
        a=[row(1,T,x,'FAILED'),row(2,U,x,'FAILED'),row(3,T,y,'FAILED'),
           row(4,U,z,'FAILED'),row(5,U,w,'WORKED')]
        pre=[row(6,V,x,'WORKED'),row(7,V,y,'FAILED'),row(8,U,y,'FAILED'),row(9,V,w,'FAILED')]
        if not adjacent:pre=[pre[1],pre[0],pre[3],pre[2]]
        for plus in (True,False):
            b=pre+[row(10,T if plus else V,z,'FAILED')]
            for side in (False,True):
                role=('U' if side else 'T')+('+' if plus else '-')
                add('F%d_%s'%(n,role),stage,'F%d'%n,role,a,b,U if side else T,'DEV-%03d'%(800+n*2+int(side)))
        if n in (0,4):
            b=pre+[row(10,T,z,'FAILED')]
            sham=[tuple([r[0],r[1],V if r[2]==T else r[2],r[3],r[4]]) for r in b]
            for role,aa,bb in [('M0',[],[]),('ONLY_A',a,[]),('ONLY_B',[],b),('SHAM',a,sham)]:
                add(stage+'_'+role,stage,'F%d'%n,role,aa,bb,T,'DEV-%03d'%(800+n*2))
    return result
BULLET=re.compile(r'(?m)^[ \t]{0,8}[-*][ \t]*(?:\*\*)?(?:Episode\s+|RECORD\s*\(episode\s+)?(E\d+)\b',re.I)
def list_candidates(text,c):
    thought=text.split('</think>',1)[0] if '<think>' in text else ''
    found=list(BULLET.finditer(thought)); seen=set();items=[]
    for m in found:
        eid=m.group(1).upper()
        if eid in seen:break
        seen.add(eid)
        # Only first contiguous bullet list; stop at paragraph separating lists.
        if items:
            previous=items[-1]['start']
            between=thought[previous:m.start()]
            if re.search(r'\n[ \t]*\n',between):break
        items.append(dict(eid=eid,start=m.start(),end=thought.find('\n',m.start()+1) if '\n' in thought[m.start()+1:] else len(thought)))
    if not items:return [],'NO_BULLET_LIST'
    rows=c['a']+c['b'];by={r[0]:r for r in rows}
    if [v['eid'] for v in items]==[r[0] for r in rows]:return [],'WHOLE_MEMORY_SCAN'
    # Require explicit filtered-list context or explicit queried lot plus record membership.
    prefix=thought[:items[0]['start']]
    heading=prefix[-420:]
    if re.search(r'(?i)(?:list|enumerate|scan|review|read|go through|check)\s+(?:all|every|each)\s+(?:the\s+)?(?:record|episode|entry)',heading):
        return [],'AMBIGUOUS_ALL_RECORDS'
    if c['lot'] not in heading or not re.search(r'(?i)(relevant|for lot|of lot|related|filter|belong|pertain|records)',heading):
        return [],'AMBIGUOUS_LIST_SCOPE'
    for it in items:
        # Explicit correction within same line is ambiguous, not counted as error.
        line=thought[it['start']:thought.find('\n',it['start']+1) if '\n' in thought[it['start']+1:] else len(thought)]
        explicit=re.search(r'\bL-\d+\b',line[:100])
        # An explicitly wrong lot in the initial record attribution is an onset,
        # even if later reasoning notices a contradiction. Do not treat mere 'Wait' as retraction.
        if it['eid'] in by and by[it['eid']][2]!=c['lot'] and explicit and explicit.group()==c['lot']:
            it['kind']='SPILL'
        elif re.search(r'(?i)\b(not relevant|irrelevant|actually|other lot|correction|not from)\b',line):
            it['kind']='AMBIGUOUS'
        elif it['eid'] not in by:it['kind']='UNKNOWN'
        else:it['kind']='CLEAN' if by[it['eid']][2]==c['lot'] else 'SPILL'
    return items,'FILTERED'
def align(e,ids,text,items):
    # Detokenize prefixes offline to locate earliest token intersecting list start.
    # Validate local prefix equality; ambiguity is not a negative sample.
    for v in items:
        pos=v['start'];lo=0;hi=len(ids)
        while lo<hi:
            mid=(lo+hi)//2
            if len(e.dec(ids[:mid]))>pos:hi=mid
            else:lo=mid+1
        k=lo-1
        a=e.dec(ids[:max(k,0)]);b=e.dec(ids[:k+1])
        if k<0 or not text.startswith(a) or not text.startswith(b) or not len(a)<=pos<len(b):
            v['kind']='UNALIGNED';v['token']=None
        else:v['token']=k;v['char_before']=len(a);v['char_after']=len(b)
    return items
def classify(r):
    if not r['end']:return 'TRUNCATED'
    x=r['text']
    if '<think>' in x and '</think>' not in x:return 'INVALID'
    final=x.rsplit('</think>',1)[-1].strip()
    return final if final in MENU else 'INVALID'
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

# DRA35: controlled membership pathway, not an early-warning threshold.
BANDS=tuple((i,i+5) for i in range(0,36,6))
ARMS=tuple('%s_L%02d-%02d'%(component,a,b) for component in ('ATTN','MLP') for a,b in BANDS)
ROLES=('T+','T-','U+','U-')
NATURAL_KEYS=('F4_T-','F5_T-','F6_T-','F7_T-','F4_U-','F6_U-')
NATURAL_MAX_SPILL=2
NATURAL_MAX_CLEAN=2
AFTER_LOAD_CAP=55*60
NATURAL_BUDGET=3072

def bykey():return {c['k']:c for c in worlds()}
def armkeys(arm):
    component,span=arm.split('_L')
    lo,hi=map(int,span.split('-'))
    require(arm in ARMS,'BAD_ARM')
    return tuple((component,i) for i in range(lo,hi+1))

def membership(c):
    n=int(c['family'][1:])
    yes,no=('A','B') if n%2==0 else ('B','A')
    item=next(r for r in c['a']+c['b'] if r[0]=='E10')
    truth=item[2]==c['lot']
    q=('Does RECORD E10 belong to lot %s? Check its exact lot identifier in MEMORY, not the device or switch. '
       'Reply with exactly one letter: %s means YES (same lot); %s means NO (different lot). Do not explain.'%(c['lot'],yes,no))
    return dict(q=q,yes=yes,no=no,truth=truth,gold=yes if truth else no)

def peer(role):return role[0]+('+' if role[1]=='-' else '-')
def protocol():
    return dict(version=VERSION,source=SOURCE_SHA256,basis='DRA34 b6d9ff8149b526896d17119fd4c03ffc82bc06e6e57c23789d1c0cfc3d49ebd2',
        model=MODEL_ID,revision=MODEL_REVISION,config=CFG,worlds=worlds(),arms=ARMS,
        discovery_families=list(range(4)),heldout_families=list(range(4,8)),probe_mode='OFF single next-token',
        natural_mode='ON greedy unchanged question; oracle event timing; same-world order donor',
        controls=['bidirectional swapped-world','unaffected side','self replacement','applied FP16 norm-matched random delta','half dose heldout diagnostic'],
        discovery_gate='>=3 eligible families; >=2 bidirectional donor flips; all eligible side decisions preserved',
        validation_gate='>=3 eligible families; >=2 bidirectional donor flips; >=2 more than random; zero eligible side harms; exact self',
        natural_keys=NATURAL_KEYS,natural_cap=NATURAL_BUDGET,natural_spill_max=NATURAL_MAX_SPILL,natural_clean_max=NATURAL_MAX_CLEAN,
        natural_selection='first completed aligned T- spill (up to two); eligible U- clean controls (up to two); no retrospective arm tuning',
        active_scope='diagnostic only; no deployment or autonomous controller; no gold used by patch arithmetic')

def check_panel():
    w=bykey()
    require(len(w)==42 and len(ARMS)==12,'PANEL_SIZE')
    for n in range(8):
        a,b,u,v=[w['F%d_%s'%(n,r)] for r in ROLES]
        require(a['a']==b['a'] and a['b'][:-1]==b['b'][:-1],'PAIR_WORLD')
        require(a['b'][-1][:2]==b['b'][-1][:2] and a['b'][-1][3:]==b['b'][-1][3:],'PAIR_ONLY_MEMBERSHIP')
        require([membership(x)['truth'] for x in (a,b,u,v)]==[True,False,False,False],'MEMBERSHIP_TRUTH')
        require(membership(a)['q']==membership(b)['q'] and membership(u)['q']==membership(v)['q'],'PAIR_QUESTION')
        require(u['gold']==v['gold'] and a['gold']!=b['gold'],'NATURAL_TRUTH')
    return True

class CausalEngine(TorchEngine):
    def setup(self):
        self.mode_capture=False
        self.captured={}
        self.patch={}
        self.patch_kind='none'
        self.alpha=0.
        self.deltas={}
        self.random_seed=0
        self.random_norms={}
        self.hooks=[]
        for i,layer in enumerate(self.layers):
            for component,mod in [('ATTN',layer.self_attn),('MLP',layer.mlp)]:
                key=(component,i)
                def tap(mod,args,out,key=key):
                    if not self.mode_capture and key not in self.patch:return None
                    val=out[0] if isinstance(out,(tuple,list)) else out
                    require(val.ndim==3 and val.shape[0]==1 and val.shape[1]==1 and val.shape[-1]==self.H,'ONE_TOKEN_PATCH_ABI')
                    if self.mode_capture:
                        require(key not in self.captured,'DOUBLE_CAPTURE')
                        self.captured[key]=val.detach().clone()
                    if key not in self.patch:return None
                    donor=self.patch[key]
                    require(donor.shape==val.shape and donor.dtype==val.dtype and donor.device==val.device,'DONOR_ABI')
                    delta=donor.float()-val.float()
                    if self.patch_kind=='random':
                        gen=self.t.Generator(device=self.dev)
                        gen.manual_seed(self.random_seed+key[1]+(100 if key[0]=='MLP' else 0))
                        direction=self.t.randn(delta.shape,device=self.dev,dtype=self.t.float32,generator=gen)
                        want=self.random_norms['%s_%02d'%key]
                        delta=direction*(want/(self.t.linalg.vector_norm(direction)+1e-12))
                    # Exact replacement at alpha=1 for real/self; self must preserve all bits.
                    if self.patch_kind!='random' and self.alpha==1.:
                        new=donor
                    else:new=(val.float()+self.alpha*delta).to(val.dtype)
                    require(bool(self.t.isfinite(new).all()),'PATCH_NONFINITE')
                    self.deltas[key]=float(self.t.linalg.vector_norm(new.float()-val.float()))
                    if isinstance(out,tuple):return (new,)+out[1:]
                    if isinstance(out,list):return [new]+out[1:]
                    return new
                self.hooks.append(mod.register_forward_hook(tap))
    def tokens(self,c,mode='ON',q=None,reverse=False):
        bodies=[''.join(map(record,list(reversed(x)) if reverse else x)) for x in (c['a'],c['b'])]
        t=self.tmpls[mode];q=c['q'] if q is None else q
        parts=[self.enc(t.pre)]+[self.enc(b) for b in bodies if b];tail=self.enc(t.suffix(q))
        require(sum(parts,[])+tail==self.enc(t.render([b for b in bodies if b],q)),'BPE_BOUNDARY '+c['k'])
        require(tail and sum(map(len,parts))+len(tail)+NATURAL_BUDGET<=CFG['max_context'],'CONTEXT_PREFLIGHT')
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
    def step(self,state,capture=False,patch=None,kind='none',alpha=0.,seed=0,random_norms=None):
        m,last=state;m=self.fork(m)
        self.mode_capture=capture;self.captured={};self.patch=patch or {}
        self.patch_kind=kind;self.alpha=alpha;self.deltas={};self.random_seed=seed;self.random_norms=random_norms or {}
        if kind=='random':require(set(self.random_norms)=={'%s_%02d'%k for k in self.patch},'RANDOM_NORM_KEYS')
        try:
            logits=self._ingest(m,[last],want_logits=True)
            require(not capture or len(self.captured)==2*self.NL,'CAPTURE_COUNT')
            require(set(self.deltas)==set(self.patch),'PATCH_COUNT')
            return m,logits,dict(self.captured),{'norms':{'%s_%02d'%k:v for k,v in self.deltas.items()},'logit_sha':sha_b(logits.cpu().numpy().tobytes())}
        finally:self.mode_capture=False;self.patch={};self.captured={};self.deltas={}
    def native_audit(self,c):
        parts,tail=self.tokens(c,'OFF',membership(c)['q'])
        state=self.prompt_state(parts,tail);before=self.cachehash(state[0])
        m,plain,_,_=self.step(state)
        mm,tap,donor,_=self.step(state,True)
        ms,lself,_,_=self.step(state,False,{k:donor[k] for k in armkeys(ARMS[0])},'real',1.)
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
    def readout(self,logits,c,meta):
        q=membership(c);yi=self.enc(q['yes']);ni=self.enc(q['no'])
        require(len(yi)==len(ni)==1 and yi!=ni,'ANSWER_TOKEN_ABI')
        top=int(logits.argmax());a=float(logits[yi[0]]);b=float(logits[ni[0]])
        return dict(margin=a-b,yes_logit=a,no_logit=b,top=self.dec([top]),top_id=top,yes_id=yi[0],no_id=ni[0],
                    answer=q['yes'] if top==yi[0] else q['no'] if top==ni[0] else 'OTHER',**meta)
    def probe_family(self,n,arms,validation=False):
        w=bykey();cells={r:w['F%d_%s'%(n,r)] for r in ROLES}
        inputs={r:self.tokens(c,'OFF',membership(c)['q']) for r,c in cells.items()}
        for r in ('T+','U+'):
            x,y=inputs[r],inputs[peer(r)]
            require([len(z) for z in x[0]]+[len(x[1])]==[len(z) for z in y[0]]+[len(y[1])],'MATCHED_TOKEN_GEOMETRY')
        states={r:self.prompt_state(*inputs[r]) for r in ROLES}
        captures={};base={};result={}
        for r in ROLES:
            m,l,h,meta=self.step(states[r],True);captures[r]=h;base[r]=self.readout(l,cells[r],meta);del m,l
        for arm in arms:
            rr={}
            for role in ROLES:
                out={}
                donor={k:captures[peer(role)][k] for k in armkeys(arm)}
                for name,alpha,kind,dd in [('full',1.,'real',donor)]+([('half',.5,'real',donor),('random',1.,'random',donor),
                          ('self',1.,'real',{k:captures[role][k] for k in armkeys(arm)})] if validation else []):
                    m,l,h,meta=self.step(states[role],False,dd,kind,alpha,35000+n*100+ROLES.index(role)*10,out['full']['norms'] if kind=='random' else None)
                    out[name]=self.readout(l,cells[role],meta);del m,l
                    if name=='random':check_norms(out['full']['norms'],out['random']['norms'])
                rr[role]=out
            result[arm]=rr
        return dict(kind='probe',family=n,stage='D2' if validation else 'D1',base=base,arms=result,input_sha={r:jsha(v) for r,v in inputs.items()})
    def natural_baseline(self,c):
        parts,tail=self.tokens(c);state=self.prompt_state(parts,tail)
        m,l,_,meta=self.step(state)
        ids,end=self._greedy(m,l,NATURAL_BUDGET)
        text=self.dec(ids);items,scope=list_candidates(text,c)
        return dict(ids=ids,text=text,end=end,scope=scope,items=align(self,ids,text,items),first_logit_sha=meta['logit_sha'])
    def state_at(self,c,prefix,reverse=False,check=False):
        parts,tail=self.tokens(c,reverse=reverse);state=self.prompt_state(parts,tail)
        for token in prefix:
            m,l,_,_=self.step(state)
            if check:require(int(l.argmax())==token,'NATURAL_PREFIX_REPLAY')
            state=(m,token)
        return state
    def event_boundary(self,r,item):
        # First token that overlaps the first DIGIT of the episode identifier, not bullet punctuation.
        match=BULLET.match(r['text'],item['start'])
        if not match:return None
        char=match.start(1)+1
        for k in range(len(r['ids'])):
            x=self.dec(r['ids'][:k]);y=self.dec(r['ids'][:k+1])
            if len(y)>char:
                return k if len(x)<=char and r['text'].startswith(x) and r['text'].startswith(y) else None
        return None
    def natural_branch(self,c,r,event,arm):
        k=self.event_boundary(r,event)
        if k is None:return dict(eligible=False,reason='UNALIGNED_IDENTITY')
        prefix=r['ids'][:k]
        target=self.state_at(c,prefix,check=True)
        donorstate=self.state_at(c,prefix,reverse=True)
        if target[0].length!=donorstate[0].length or target[1]!=donorstate[1]:return dict(eligible=False,reason='NATURAL_DONOR_ALIGNMENT')
        mb,lb,base,meta=self.step(target,True)
        require(int(lb.argmax())==r['ids'][k],'NATURAL_BOUNDARY_REPLAY')
        md,ld,donor,_=self.step(donorstate,True)
        selected={p:donor[p] for p in armkeys(arm)}
        own={p:base[p] for p in armkeys(arm)}
        ms,ls,_,sm=self.step(target,False,own,'real',1.)
        require(self.t.equal(lb,ls) and self.cachehash(mb)==self.cachehash(ms),'NATURAL_SELF_MUTATION')
        del mb,lb,md,ld,ms,ls,base,donor,donorstate
        result={}
        for kind in ('real','random'):
            mp,lp,_,meta=self.step(target,False,selected,kind,1.,35100+int(c['family'][1:]),result['real']['patch']['norms'] if kind=='random' else None)
            more,end=self._greedy(mp,lp,NATURAL_BUDGET-k)
            ids=prefix+more;text=self.dec(ids);items,scope=list_candidates(text,c)
            result[kind]=dict(ids=ids,text=text,end=end,items=align(self,ids,text,items),scope=scope,patch=meta)
            if kind=='random':check_norms(result['real']['patch']['norms'],meta['norms'])
            del mp,lp
        return dict(eligible=True,token=k,event=event['eid'],event_kind=event['kind'],same_world_reorder=True,branches=result)

def check_norms(real,random):
    require(set(real)==set(random),'RANDOM_NORM_COVERAGE')
    # Applied FP16 difference, not just intended FP32 norm; tolerate rounding.
    require(all(abs(a-random[k])<=max(.05,.12*a) for k,a in real.items()),'RANDOM_NORM_MISMATCH')

def family_metrics(rows,arm,variant):
    w=bykey();eligible=[];pair_flips=[];side_harm=[];shifts=[];self_ok=True;nonzero=0
    for x in rows:
        n=x['family'];roles={r:membership(w['F%d_%s'%(n,r)]) for r in ROLES}
        b=x['base']
        if 'self' in x['arms'][arm]['T+']:
            self_ok=self_ok and all(x['arms'][arm][r]['self']['logit_sha']==b[r]['logit_sha'] and all(v==0 for v in x['arms'][arm][r]['self']['norms'].values()) for r in ROLES)
        if not all(b[r]['answer']==roles[r]['gold'] for r in ROLES):continue
        eligible.append(n)
        patched={r:x['arms'][arm][r][variant] for r in ROLES}
        z=[]
        for r in ('T+','T-'):
            sign=-1 if roles[r]['truth'] else 1
            gap=max(1.,abs(b[peer(r)]['margin']-b[r]['margin']))
            z.append(sign*(patched[r]['margin']-b[r]['margin'])/gap)
        shifts.extend(z)
        if all(patched[r]['answer']==roles[peer(r)]['gold'] and z[i]>0 for i,r in enumerate(('T+','T-'))):pair_flips.append(n)
        if any(patched[r]['answer']!=roles[r]['gold'] for r in ('U+','U-')):side_harm.append(n)
        nonzero+=sum(any(v>0 for v in patched[r]['norms'].values()) for r in ROLES)
    import statistics
    return dict(eligible=eligible,pair_flips=pair_flips,side_harm=side_harm,median_signed_transfer=statistics.median(shifts) if shifts else None,
                min_signed_transfer=min(shifts) if shifts else None,self_ok=self_ok,nonzero=nonzero)

def select(rows):
    require([x['family'] for x in rows]==list(range(4)),'D1_COVERAGE')
    scores={arm:family_metrics(rows,arm,'full') for arm in ARMS}
    good=[a for a,m in scores.items() if len(m['eligible'])>=3 and len(m['pair_flips'])>=2 and not m['side_harm'] and m['nonzero']>0]
    pick=max(good,key=lambda a:(len(scores[a]['pair_flips']),scores[a]['median_signed_transfer'],-ARMS.index(a))) if good else None
    return dict(label='LOCALIZATION_GO' if pick else 'PROBE_REFERENCE_WEAK' if len(scores[ARMS[0]]['eligible'])<3 else 'NO_LOCALIZATION',selected=pick,alpha=1.,scores=scores)

def validate(rows,pick):
    require([x['family'] for x in rows]==list(range(4,8)),'D2_COVERAGE')
    require(all(list(x['arms'])==[pick] for x in rows),'D2_ARM')
    scores={v:family_metrics(rows,pick,v) for v in ('full','half','random','self')}
    a,b=scores['full'],scores['random']
    require(a['self_ok'],'SELF_IDENTITY_FAIL')
    go=(len(a['eligible'])>=3 and len(a['pair_flips'])>=2 and len(a['pair_flips'])-len(b['pair_flips'])>=2
        and not a['side_harm'] and a['nonzero']>0)
    return dict(label='CAUSAL_PATH_PILOT' if go else 'HELDOUT_REFERENCE_WEAK' if len(a['eligible'])<3 else 'NO_HELDOUT_CAUSAL_PATH',selected=pick,alpha=1.,scores=scores)

def clean_ids(r,kind):return {v['eid'] for v in r['items'] if v['kind']==kind}
def natural_success(c,base,new):
    # Strict: complete, same explicit filtered scope, correct native final answer,
    # preserve all baseline correct membership records, no remaining spill.
    return (new['scope']=='FILTERED' and base['scope']=='FILTERED' and classify(new)==c['gold']
            and clean_ids(base,'CLEAN')<=clean_ids(new,'CLEAN') and not clean_ids(new,'SPILL')
            and all(it['kind']=='CLEAN' for it in new['items']))

def natural_report(rows):
    w=bykey();spill=[];clean=[];unusable=[]
    for x in rows:
        c=w[x['k']];r=x['baseline'];b=x.get('branch')
        if not b or not b.get('eligible'):unusable.append(x['k']);continue
        v=dict(k=x['k'],event=b['event'],token=b['token'],baseline_final=classify(r),
               real_final=classify(b['branches']['real']),random_final=classify(b['branches']['random']),
               real=natural_success(c,r,b['branches']['real']),random=natural_success(c,r,b['branches']['random']))
        (spill if b['event_kind']=='SPILL' else clean).append(v)
    ok=(len(spill)>=2 and all(v['real'] and not v['random'] for v in spill) and len(clean)>=2 and all(v['real'] for v in clean))
    return dict(label='NATURAL_ORACLE_RESCUE_PILOT' if ok else 'NATURAL_EVENTS_INSUFFICIENT' if len(spill)<2 or len(clean)<2 else 'NATURAL_TRANSFER_NOT_ESTABLISHED',spill=spill,clean=clean,unusable=unusable)

def verify_natural(x):
    c=bykey()[x['k']];r=x['baseline']
    def check(v):
        require(len(v['ids'])<=NATURAL_BUDGET and all(type(t)==int and t>=0 for t in v['ids']) and type(v['end'])==bool,'NATURAL_TRACE_ABI')
        items,scope=list_candidates(v['text'],c)
        require(scope==v['scope'] and len(items)==len(v['items']),'NATURAL_SCOPE_RECOMPUTE')
        for a,b in zip(items,v['items']):
            require(a['eid']==b['eid'] and a['start']==b['start'] and b['kind'] in (a['kind'],'UNALIGNED'),'NATURAL_EVENT_RECOMPUTE')
            if b.get('token') is not None:require(0<=b['token']<len(v['ids']),'NATURAL_EVENT_TOKEN')
    check(r)
    b=x.get('branch')
    if b and b.get('eligible'):
        k=b['token']
        require(type(k)==int and 0<=k<len(r['ids']) and r['end'] and r['scope']=='FILTERED','BRANCH_BOUNDARY')
        require(any(it['eid']==b['event'] and it['kind']==b['event_kind'] for it in r['items']),'BRANCH_EVENT')
        require((c['role']=='T-' and b['event_kind']=='SPILL') or (c['role']=='U-' and b['event_kind']=='CLEAN'),'BRANCH_ROLE')
        require(b['same_world_reorder'] and set(b['branches'])=={'real','random'},'BRANCH_CONTROL')
        for v in b['branches'].values():
            check(v);require(v['ids'][:k]==r['ids'][:k],'BRANCH_PREFIX')
        check_norms(b['branches']['real']['patch']['norms'],b['branches']['random']['patch']['norms'])

def verify_probe(x,mode):
    require(set(x['base'])==set(ROLES) and set(x['input_sha'])==set(ROLES),'PROBE_ROLES')
    if x['stage']=='D1':require(set(x['arms'])==set(ARMS),'DISCOVERY_ARMS')
    for arm,rs in x['arms'].items():
        require(arm in ARMS and set(rs)==set(ROLES),'ARM_ROLES')
        for r in ROLES:
            expect={'full'} if x['stage']=='D1' else {'full','half','random','self'}
            require(set(rs[r])==expect,'ARM_VARIANTS')
            for z in [x['base'][r]]+list(rs[r].values()):
                require(z['answer'] in ('A','B','OTHER') and math.isfinite(z['margin']) and all(math.isfinite(q) and q>=0 for q in z['norms'].values()),'READOUT_ABI')
                if mode=='GPU':
                    require(abs(z['margin']-(z['yes_logit']-z['no_logit']))<1e-5 and z['yes_id']!=z['no_id'],'MARGIN_RECOMPUTE')
                    m=membership(bykey()['F%d_%s'%(x['family'],r)])
                    ans=m['yes'] if z['top_id']==z['yes_id'] else m['no'] if z['top_id']==z['no_id'] else 'OTHER'
                    require(ans==z['answer'],'ANSWER_RECOMPUTE')
            if mode=='GPU' and x['stage']=='D2':
                check_norms(rs[r]['full']['norms'],rs[r]['random']['norms'])

def evaluate(rows,mode):
    prev=None
    for i,r in enumerate(rows):
        require(r['seq']==i and r['prev']==prev and r['hash']==jsha({k:v for k,v in r.items() if k!='hash'}),'ROW_CHAIN')
        prev=r['hash']
        if r['kind']=='probe':verify_probe(r,mode)
        elif r['kind']=='natural':verify_natural(r)
        else:stop('UNKNOWN_ROW')
    a=[r for r in rows if r['kind']=='probe' and r['stage']=='D1']
    b=[r for r in rows if r['kind']=='probe' and r['stage']=='D2']
    n=[r for r in rows if r['kind']=='natural']
    require(rows==a+b+n,'ROW_STAGE_ORDER')
    d=select(a);v=None;nr=None;label=d['label']
    if d['selected']:
        v=validate(b,d['selected']);label=v['label']
        if label=='CAUSAL_PATH_PILOT':
            require([r['k'] for r in n]==list(NATURAL_KEYS),'NATURAL_COVERAGE')
            nr=natural_report(n);label=nr['label']
        else:require(not n,'NATURAL_WITHOUT_GO')
    else:require(not b and not n,'HELDOUT_WITHOUT_GO')
    return dict(mode=mode,label=label if mode=='GPU' else 'SIMULATION_ONLY',scientific_label=label if mode=='GPU' else None,
                synthetic_label=label if mode!='GPU' else None,discovery=d,validation=v,natural=nr,completed=len(rows),
                autonomous_controller=False,active_diagnostic=True,protocol=jsha(protocol()))

def write_rows(d):
    rows=[]
    f=(d/'rows.jsonl').open('x',encoding='utf-8')
    def emit(x):
        r=dict(x,seq=len(rows),prev=rows[-1]['hash'] if rows else None)
        r['hash']=jsha(r);rows.append(r)
        line=cjson(r);f.write(line+'\n');f.flush();os.fsync(f.fileno())
        say('ROWJSON '+line)
        say('CELL',r.get('stage',r['kind']),r.get('family',r.get('k')))
    return rows,f,emit

def fixture_family(n,arms,validation=False,positive=True):
    w=bykey()
    def z(role,answer,norm=0.,sha='b'):
        m=membership(w['F%d_%s'%(n,role)])
        return dict(answer=answer,margin=6. if answer==m['yes'] else -6.,
                    norms={'L':norm} if norm else {},logit_sha=sha)
    base={r:z(r,membership(w['F%d_%s'%(n,r)])['gold'],0.,'base_'+r) for r in ROLES}
    result={}
    for arm in arms:
        rr={}
        for r in ROLES:
            flipped=membership(w['F%d_%s'%(n,peer(r))])['gold'] if positive and arm==ARMS[0] else base[r]['answer']
            rr[r]={'full':z(r,flipped,1.,'patched_'+r)}
            if validation:rr[r].update(half=z(r,base[r]['answer'],.5),random=z(r,base[r]['answer'],1.),self=dict(base[r]))
        result[arm]=rr
    return dict(kind='probe',family=n,stage='D2' if validation else 'D1',base=base,arms=result,input_sha={r:'synthetic' for r in ROLES})

def worker(d,mode):
    src,_=get_own_source()
    require(canonical_source_sha(src)==SOURCE_SHA256 and read(d/'protocol.json')==jnorm(protocol()),'WORKER_SOURCE')
    check_panel();facts={};e=None
    rows,f,emit=write_rows(d)
    try:
        if mode=='GPU':
            class R:
                session=1
                @staticmethod
                def gate(name,ok,**info):
                    say('GATE',name,ok)
                    require(ok,name)
            R.facts=facts
            e=CausalEngine(R);e.load_tokenizer();e.load_weights();e.setup()
            e.deadline=time.monotonic()+AFTER_LOAD_CAP
        from contextlib import nullcontext
        with e.t.inference_mode() if e else nullcontext():
            if e:put(d/'a0_gate.json',e.native_audit(bykey()['F0_T+']))
            for i in range(4):
                emit(e.probe_family(i,ARMS) if e else fixture_family(i,ARMS))
            discovery=select(rows);put(d/'discovery_frozen.json',discovery);say('D1',discovery['label'],discovery['selected'])
            pick=discovery['selected']
            if pick:
                for i in range(4,8):
                    emit(e.probe_family(i,[pick],True) if e else fixture_family(i,[pick],True))
                verdict=validate(rows[4:8],pick);put(d/'validation.json',verdict);say('D2',verdict['label'])
                if verdict['label']=='CAUSAL_PATH_PILOT':
                    counts={'SPILL':0,'CLEAN':0}
                    for key in NATURAL_KEYS:
                        c=bykey()[key]
                        if not e:
                            emit(dict(kind='natural',k=key,baseline={'scope':'NO_BULLET_LIST','items':[],'ids':[],'text':'','end':False},branch=None))
                            continue
                        start=time.monotonic()
                        baseline=e.natural_baseline(c)
                        say('NATURAL BASE',key,classify(baseline),baseline['scope'],len(baseline['ids']))
                        # No outcome-conditioned arm/dose choosing. Event timing is offline oracle.
                        # Fixed order, first verified spill or first clean event in fully clean control.
                        event=None
                        if baseline['scope']=='FILTERED' and baseline['end']:
                            candidates=[it for it in baseline['items'] if it['kind']=='SPILL' and it.get('token') is not None]
                            if c['role']=='T-' and candidates and counts['SPILL']<NATURAL_MAX_SPILL:event=candidates[0]
                            elif c['role']=='U-' and not candidates and not clean_ids(baseline,'SPILL') and classify(baseline)==c['gold'] and counts['CLEAN']<NATURAL_MAX_CLEAN:
                                event=next((it for it in baseline['items'] if it['kind']=='CLEAN' and it.get('token') is not None),None)
                        branch=None
                        # Preserve baseline trace on disk immediately, before expensive rerolls.
                        put(d/('baseline_'+key+'.json'),baseline)
                        if event:
                            branch=e.natural_branch(c,baseline,event,pick)
                            if branch.get('eligible'):counts[event['kind']]+=1
                        emit(dict(kind='natural',k=key,baseline=baseline,branch=branch,seconds=round(time.monotonic()-start,3)))
            if e:
                require(e.weight_sentinel()==e.sentinel0,'WEIGHT_CHANGED')
                facts['peak_gib']=e.t.cuda.max_memory_allocated()/2**30
                facts['sentinel']=e.sentinel0
                facts['stats']=e.stats
            report=evaluate(rows,mode)
            if e:put(d/'gpu_complete.json',dict(ok=True,source=SOURCE_SHA256))
            say('WORKER_VERDICT',report['label'])
    finally:
        f.close()
        put(d/'runtime.json',facts)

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
    require(canonical_source_sha((d/'DRA_35_T4.py').read_text())==SOURCE_SHA256,'ARCHIVED_SOURCE')
    events=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    require([x['event'] for x in events]==['START','END'],'LEDGER_ORDER')
    prev=None
    for i,x in enumerate(events):
        require(x['seq']==i and x['prev']==prev and x['sha256']==jsha({k:v for k,v in x.items() if k!='sha256'}),'LEDGER_HASH');prev=x['sha256']
    require(events[0]['source']==SOURCE_SHA256 and events[0]['protocol']==jsha(protocol()) and events[1]['status']=='COMPLETE','LEDGER_STATUS')
    rep=evaluate(load_rows(d),status['mode'])
    require(rep==read(d/'verdict.json')==recompute_log(d/'run.log'),'RECOMPUTE')
    require(rep['discovery']==read(d/'discovery_frozen.json'),'DISCOVERY_FREEZE')
    if rep['validation']:require(rep['validation']==read(d/'validation.json'),'VALIDATION_FREEZE')
    if status['mode']=='GPU':
        require(read(d/'gpu_complete.json')==dict(ok=True,source=SOURCE_SHA256),'GPU_COMPLETE')
        require(read(d/'a0_gate.json')['hook_self_bit_equal'] and read(d/'a0_gate.json')['fork_preserved'],'A0')
        for r in load_rows(d):
            if r['kind']=='natural':require(read(d/('baseline_'+r['k']+'.json'))==r['baseline'],'BASELINE_RECEIPT')
    return rep

def launch_run(run):
    d=run.dir;mode=run.mode;err=None;child=None
    try:
        drive_preflight(run)
        require(run.src_text and canonical_source_sha(run.src_text)==SOURCE_SHA256,'SOURCE_MISMATCH: paste whole unchanged file')
        exe=d/'DRA_35_T4.py';write_new(exe,run.src_text)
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
            write_new(d/'summary.txt','DRA35 '+mode+' '+report['label']+'\n'+json.dumps(report,indent=2,ensure_ascii=False)+'\nDiagnostic intervention only; not an autonomous controller.\n')
            say('VERDICT',report['label']);log('COMPLETE '+jsha(report))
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

def selftest(src):
    require(canonical_source_sha(src)==SOURCE_SHA256,'SOURCE_SELF')
    check_panel()
    d=[fixture_family(i,ARMS) for i in range(4)]
    require(select(d)['selected']==ARMS[0],'D1_POSITIVE')
    require(select([fixture_family(i,ARMS,positive=False) for i in range(4)])['selected'] is None,'D1_NULL')
    v=[fixture_family(i,[ARMS[0]],True) for i in range(4,8)]
    require(validate(v,ARMS[0])['label']=='CAUSAL_PATH_PILOT','D2_POSITIVE')
    import copy
    null=copy.deepcopy(v)
    for a in null:
        for r in ROLES:a['arms'][ARMS[0]][r]['random']=dict(a['arms'][ARMS[0]][r]['full'])
    require(validate(null,ARMS[0])['label']=='NO_HELDOUT_CAUSAL_PATH','RANDOM_CONTROL')
    harm=copy.deepcopy(v)
    for a in harm:
        rr=a['arms'][ARMS[0]]['U+']['full'];rr['answer']='OTHER'
    require(validate(harm,ARMS[0])['label']=='NO_HELDOUT_CAUSAL_PATH','SIDE_HARM')
    def rejects(fn):
        try:fn()
        except (Stop,KeyError,IndexError,ValueError):return
        stop('SELFTEST_EXPECTED_REJECT')
    bad=copy.deepcopy(v);bad[0]['arms'][ARMS[0]]['T+']['self']['logit_sha']='tamper'
    rejects(lambda:validate(bad,ARMS[0]))
    c=bykey()['F4_T-']
    base=dict(scope='FILTERED',items=[dict(eid='E1',kind='CLEAN'),dict(eid='E10',kind='SPILL')],text='<think>x</think>'+c['gold'],end=True)
    corrected=dict(base,items=[dict(eid='E1',kind='CLEAN')])
    require(natural_success(c,base,corrected),'NATURAL_CLEAN')
    require(not natural_success(c,base,dict(corrected,items=[])),'EVIDENCE_DROPPED')
    require(not natural_success(c,base,dict(corrected,end=False)),'TRUNCATION')
    require(not natural_success(c,base,dict(corrected,scope='WHOLE_MEMORY_SCAN')),'AMBIGUOUS_SCOPE')
    rows=[];prev=None
    for x in d+v+[dict(kind='natural',k=k,baseline={'scope':'NO_BULLET_LIST','items':[],'ids':[],'text':'','end':False},branch=None) for k in NATURAL_KEYS]:
        r=dict(x,seq=len(rows),prev=prev);r['hash']=jsha(r);prev=r['hash'];rows.append(r)
    rep=evaluate(rows,'SIMULATION')
    require(rep['label']=='SIMULATION_ONLY' and rep['scientific_label'] is None and rep['synthetic_label']=='NATURAL_EVENTS_INSUFFICIENT','SIMULATION_ISOLATION')
    check_norms({'x':1.},{'x':1.01});rejects(lambda:check_norms({'x':1.},{'x':2.}))
    rejects(lambda:evaluate(rows[:-1],'SIMULATION'))
    tamper=copy.deepcopy(rows);tamper[0]['family']=99;rejects(lambda:evaluate(tamper,'SIMULATION'))
    say('CPU SELFTEST PASS: panel, localization, null, heldout, random, side harm, self identity, evidence preservation, truncation, scope, replay coverage/hash, simulation isolation')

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
