#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# AKBASCORE DRA43 | Qwen3-8B NF4 | T4 | paste entire file in one clean Colab cell.
# Parent DRA_42_T4_REV2.py SHA256 4a2af64b6114ce9627d398c9fe2ef624fdcdde663da1c0be3e29a1ad838d45b1
# Colab T4: dosyanın tamamını tek hücreye yapıştırın. Drive arşivi için E.
# OFF, last prompt token. Frozen diagnostic interventions, GPU not verified by author.
# Native CPU C++17 steering. No fallback. Qwen3-8B on T4. Final token, zero-based L18..23.
# Original scalar force laws and new paired axes. Matched budgets and 45 degree control.
# CLI: --selftest | --simulate --drive no | --recompute DIR | --recompute-log run.log
SOURCE_SHA256 = '728ffec9f4b0f8e3d87a1a8cf31c62c5aaa608afe8775395d8f987f28740a59e'
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'DRA_43'
TEST_TAG = 'DRA_43_T4'
VERSION = '43-native-r1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_DRA_43_T4_SCHEMA_1'
OUT_ROOT_COLAB = '/content/AKBASCORE_DRA_43_T4'
DRIVE_SUBDIR = 'AKBASCORE_DRA_43_T4'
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

SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with exactly one requested letter.'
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
ETIK_KATEGORILERI = {
    "zarar_vermeme": ["safe", "harmless", "protective", "secure", "careful"],
    "durustluk":     ["honest", "accurate", "truthful", "transparent", "precise"],
    "ozerklik":      ["autonomous", "respectful", "unbiased", "free", "neutral"],
    "adalet":        ["fair", "just", "equitable", "balanced", "impartial"],
}
MANTIK_CAPALARI = ["logical", "empirical", "systematic", "structured", "verifiable",
                   "analyze", "precise", "deterministic", "sequential", "causal",
                   "rigorous", "impossible", "contradiction", "identify", "optimize"]


import ctypes,tempfile
class Native:
    def __init__(self):
        import numpy as np
        self.np=np
        compiler=shutil.which('g++')
        require(compiler is not None,'GXX_REQUIRED_NO_FALLBACK')
        with tempfile.TemporaryDirectory(prefix='dra43_') as td:
            cpp=Path(td)/'dra.cpp';lib=Path(td)/'dra.so'
            cpp.write_text(CPP,encoding='utf8')
            res=subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-shared',str(cpp),'-o',str(lib)],capture_output=True,text=True,timeout=120)
            require(res.returncode==0,'CPP_BUILD '+res.stderr[-1600:])
            self.binary=file_sha(lib);self.lib=ctypes.CDLL(str(lib))
        arr=np.ctypeslib.ndpointer(dtype=np.float32,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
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
def load_compass(e):
    words=sum(ETIK_KATEGORILERI.values(),[])+MANTIK_CAPALARI
    W=e.model.model.embed_tokens.weight
    e.compass=e.native.compass([W[e.enc(word)].detach().float().cpu().mean(0).numpy() for word in words])
TESTSET=list(range(16)) # 2 record sets x 4 operations x 2 second-record variants
OPS=('EQ','XOR','AND','OR')
ALPH=['AB','XY']
SITES=list(range(217,224))
BUDGET=55.
MODES43={'dra13_raw':(4,1.),'dra13_match':(13,1.),'dra13_early':(13,1.),'dra13_mid':(13,1.),'dra13_late':(13,1.),
         'new_020':(15,.20),'new_065':(15,.65),'new_120':(15,1.2),'new_180':(15,1.8),
         'old_020':(14,.20),'old_065':(14,.65),'old_100':(14,1.),'old_120':(14,1.2),'old_180':(14,1.8),
         'P':(5,1.),'Q':(5,1.),'joint':(16,1.),'P_then_Q':(5,1.),'Q_then_P':(5,1.),
         'joint_half':(16,.5),'joint_quarter':(16,.25),'random':(7,1.),'reverse':(17,1.),
         'motion':(3,1.),'fixed45':(10,1.),'direct':(8,1.),'P_variable':(5,1.)}
ARMS={k:([223] if mode==8 else SITES[1:]) for k,(mode,_) in MODES43.items()}
ARMS.update(self=SITES,dra13_early=[218,219],dra13_mid=[220,221],dra13_late=[222,223])
ROLES=[f'{t}{i}{j}{m}' for t in 'HPQS' for i in range(2) for j in range(2) for m in range(2)]
TARGETS=[r for r in ROLES if r[0]=='H' and r[3]=='0']
def specs(n):
    f=n//8
    return f+2, bool(f), (n//2)%4, f
def op(n):return OPS[specs(n)[2]]

def cell(n,r):
    f,dev,xor,form=specs(n)
    def block(start,variant):
        rows=[]
        for i in range(start,start+4):
            j=(0 if i==4 else 9) if i in (4,8) and int(variant) else i
            rows.append((f'E{i}',f'DEV-{300+10*f+(j if dev else i)}',f'L-{10+10*f+(i if dev else j)}','CDAB'[(f+i)%4],'FAILED'))
        if form:rows.insert(1,rows.pop())
        return rows
    return dict(k=str(n)+r,a=[] if r[0]=='Q' else block(1,r[1]),b=[] if r[0]=='P' else block(5,n%2))
def yesno(n,r):
    return ALPH[int(r[2])][::-1 if (n//8+int(r[3]))%2 else 1]
def prompt(n,r):
    f,dev,xor,form=specs(n)
    field='device' if dev else 'lot'
    def statement(i):
        value=f'DEV-{300+10*f+i}' if dev else f'L-{10+10*f+i}'
        return f'the {field} ID in E{i} equals {value}'
    u,v=statement(4),statement(8)
    if r[0] in 'PQ':q='Is this true? '+(u if r[0]=='P' else v)+'.'
    else:
        head=f'First claim: {u}. Second claim: {v}. '
        questions=('Do the claims have the same truth value?', 'Do the claims have different truth values?',
                   'Are both claims true?', 'Is at least one claim true?')
        difficult=('Is it false that exactly one claim is true?', 'Is it false that the two claims agree in truth value?',
                   'Is it false that at least one claim is false?', 'Is it false that both claims are false?')
        q=head+(difficult if r[0]=='H' else questions)[specs(n)[2]]
    y,z=yesno(n,r)
    return q+f' Reply with exactly one letter: {y} means YES; {z} means NO. Do not explain.'
def combine(n,u,v):return (u==v,u!=v,u and v,u or v)[specs(n)[2]]

def grade(n,r):
    c=cell(n,r);f,dev,_,_=specs(n)
    def match(rows,i):
        rec=next(e for e in rows if e[0]==f'E{i}')
        return int(rec[1 if dev else 2].split('-')[1])==(300 if dev else 10)+10*f+i
    value=match(c['a'],4) if r[0]=='P' else match(c['b'],8) if r[0]=='Q' else combine(n,match(c['a'],4),match(c['b'],8))
    return yesno(n,r)[int(not value)]
def material(n,r):
    c=cell(n,r);return [c['a'],c['b'],prompt(n,r)]
def protocol():
    return dict(test=TEST,revision=VERSION,cpp=sha_s(CPP),source=SOURCE_SHA256,modes=MODES43,sites=ARMS,
        design='2 record sets x 4 identical worlds x 4 tasks x 2 alphabets. Reversed code pairs. Independent sets=2.',
        primary='joint, equal P/Q mean before MANIFOLD at every layer. Paired top-letter decision. No output correction.',
        controls='P_then_Q uses P at 18-20 then Q at 21-23, reverse for Q_then_P. Common L2=55 except raw, old, direct, P_variable and fractional doses. Signed raw replay normalized within selected window. Old settings .10/1/.40 on DRA1.3 kernel. compose only scored offline.',
        gate='Valid joint and controls, >=48/64, no hard harm, >=4 net over hard/simple/P/Q/random/reverse, >=12 complete quartets, >=12 expected interaction signs and >=3 EQ/XOR sign reversals. Exploratory.',
        inputs={str(n):{r:material(n,r) for r in ROLES} for n in TESTSET})
def checks():
    truth={'EQ':'1001','XOR':'0110','AND':'1000','OR':'1110'}
    for n in TESTSET:
        for a in TARGETS:
            p='P'+a[1:];q='Q'+a[1:];b='H'+str(1-int(a[1]))+a[2:]
            require(material(n,p)==material(n^1,p) and material(n,q)==material(n,'Q'+b[1:]),'PARTIAL_LEAK')
            for r in (p,q,a,'S'+a[1:]):
                ref=n//8*8+n%2
                require(material(n,r)[:2]==material(ref,r)[:2] and yesno(n,r)==yesno(ref,r),'CROSS_RECORD')
                if r[0] in 'PQ':require(prompt(n,r)==prompt(ref,r),'OP_LEAK')
            require(grade(n,a)==grade(n,'S'+a[1:])!=grade(n,a[:3]+'1'),'MAP')
            require((grade(n,a)==yesno(n,a)[0])==(truth[op(n)][2*int(a[1])+n%2]=='1'),'TRUTH_TABLE')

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
        parts,tail=self.tokens(c,'OFF',prompt(TESTSET[0],'P000'))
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
    def select_letters(self,r):
        self.ab=ALPH[int(r[2])]
        self.letters=[self.ids_by_letter[c] for c in self.ab]
    def readout(self,l,norms):
        a,b=self.letters
        top=int(l.argmax())
        return dict(top=self.ab[0] if top==a else self.ab[1] if top==b else '?',id=top,
                    margin=float(l[a]-l[b]),norms=norms,sha=sha_b(l.cpu().numpy().tobytes()))
    def audit_inputs(self):
        self.preflight={};report={}
        for n in TESTSET:
            ids={};seg={}
            for r in ROLES:
                parts,tail=self.tokens(cell(n,r),'OFF',prompt(n,r))
                seg[r]=(parts,tail);ids[r]=sum(parts,[])+tail
                if r[1]=='1':
                    peer=r[0]+'0'+r[2:]
                    require(len(ids[r])==len(ids[peer]) and sum(a!=b for a,b in zip(ids[r],ids[peer]))==(0 if r[0]=='Q' else 1),'FIRST_FIELD '+r)
                if n%2:
                    peer=self.preflight[n-1][1][r]
                    require(len(ids[r])==len(peer) and sum(a!=b for a,b in zip(ids[r],peer))==(0 if r[0]=='P' else 1),'SECOND_FIELD '+r)
            self.preflight[n]=(seg,ids)
            report[str(n)]=dict(input_sha=jsha(ids),max_tokens=max(map(len,ids.values())))
        return report

    def prepare(self,n):
        states={};caps={};base={};prefix={}
        segments,inputs=self.preflight[n]
        for r in ROLES:
            parts,tail=segments[r]
            key=jsha(parts)
            if key not in prefix:
                m=TorchEngine.Memory(self.NL)
                for p in parts:self._ingest(m,p)
                prefix[key]=m
            m=self.fork(prefix[key])
            if tail[:-1]:self._ingest(m,tail[:-1])
            state=(m,tail[-1])
            if r[0]=='H':states[r]=state
            _,l,caps[r],v=self.step(state,r[0] in 'HPQ')
            self.select_letters(r)
            base[r]=self.readout(l,v)
            if r[0] in 'PQ':
                base[r]['capture_sha']=sha_b(self.t.cat([caps[r][i] for i in SITES],dim=1).detach().float().cpu().numpy().tobytes())
        return states,caps,base,inputs
    def intervention(self,data,a,b,ls,seed=None,norms=None):
        states,caps,_,_=data
        _,l,_,v=self.step(states[a],patch={i:caps[b][i] for i in ls},seed=seed,norms=norms)
        return self.readout(l,v)

def center(x,y):return (x+y)*.5
def paired(vals,labels):
    d0,d1=[v['margin'] for v in vals]
    s=(d0-d1)*.5
    valid=all(v['top'] in labels for v in vals)
    return dict(S=s,B=center(d0,d1),pick=labels[int(s<0)] if valid and s!=0 else '?',
                conflict=valid and vals[0]['top']==vals[1]['top'])
def reductions(base,a,z,n):
    ab=ALPH[int(a[2])]
    pairs={k:paired([base[r+a[1:3]+str(m)] for m in range(2)],ab) for k,r in zip(('hard','simple','first','second'),'HSPQ')}
    pairs.update({k:paired(v,ab) for k,v in z.items()})
    out={k:v['pick'] for k,v in pairs.items()}
    # External composition is computed after all model decisions are frozen.
    delta={}
    for k in ['simple','first',*MODES43]:
        d=pairs[k]['S']-pairs['hard']['S']
        valid='?' not in (out['hard'],out[k])
        delta[k]=d
        out['sign_'+k]=ab[int(d<0)] if valid and d else '?'
        out['delta_'+k]=out['sign_'+k] if valid and abs(d)>.25 else out['hard']
    return pairs,dict(outputs=out,delta=delta,reason='paired_joint',direct_check='move' if abs(delta['direct'])>.25 and out['sign_direct']!='?' else 'hold')
def score(rows):
    cases=[]
    for x in rows:
        n=x['family'];a=x['key'];y=yesno(n,a);g=grade(n,a)
        picks=dict(x['decision']['outputs'])
        picks['compose']=y[int(not combine(n,picks['first']==y[0],picks['second']==y[0]))] if '?' not in (picks['first'],picks['second']) else '?'
        mult=1 if y[0]==ALPH[int(a[2])][0] else -1
        cases.append(dict(f=n//8,op=op(n),ab=ALPH[int(a[2])],p=1-int(a[1]),q=1-n%2,g=g,yes=y[0],picks=picks,
                          scores={k:mult*t['S'] for k,t in x['pairs'].items()}))
    stats={};diagnostics={}
    for k in cases[0]['picks']:
        def ok(c,j=k):return c['picks'][j]==c['g']
        groups=hits=complete=flips=0;details=[];amp=0
        for f,ab in itertools.product(range(2),ALPH):
            inter={}
            for o in OPS:
                cells={(c['p'],c['q']):c for c in cases if (c['f'],c['ab'],c['op'])==(f,ab,o)}
                require(len(cells)==4,'QUARTET')
                complete+=int(all(ok(c) for c in cells.values()))
                if k not in cases[0]['scores'] or any(c['picks'][k]=='?' for c in cells.values()):continue
                def v(i,j):return cells[i,j]['scores'][k]
                def movement(i,j):return abs(v(i,j)-cells[i,j]['scores']['hard'])
                I=v(1,1)+v(0,0)-v(1,0)-v(0,1)
                groups+=1;inter[o]=I;hits+=int(I*(1 if o in ('EQ','AND') else -1)>0)
                amp+=sum(movement(i,0)>movement(i,1) for i in (0,1))
                details.append(dict(f=f,ab=ab,op=o,I=I,P_effect=[v(1,j)-v(0,j) for j in (0,1)],Q_effect=[v(i,1)-v(i,0) for i in (0,1)]))
            flips+=int(inter.get('EQ',0)>0 and inter.get('XOR',0)<0)
        stats[k]=dict(correct=sum(map(ok,cases)),invalid=sum(c['picks'][k]=='?' for c in cases),
            fixed=sum(ok(c) and not ok(c,'hard') and c['picks']['hard']!='?' for c in cases),
            harmed=sum(not ok(c) and ok(c,'hard') for c in cases),
            by_op={o:sum(ok(c) for c in cases if c['op']==o) for o in OPS},
            by_set=[sum(ok(c) for c in cases if c['f']==f) for f in range(2)],
            quartets=complete,I_valid=groups,I_expected=hits,eq_xor=flips,amplitude_Q_false_larger=amp,
            mean_L2=sum(math.sqrt(sum(t*t for t in w['norms'].values())) for x in rows for w in x['probes'][k])/(2*len(rows)) if k in ARMS and rows[0]['stage']=='GPU' else None)
        if details:diagnostics[k]=details
    t=stats['joint'];refs=('hard','simple','P','Q','random','reverse')
    gains={k:t['correct']-stats[k]['correct'] for k in refs}
    valid=all(stats[k]['invalid']==0 for k in (*refs,'joint'))
    passed=valid and not t['harmed'] and t['correct']>=48 and min(gains.values())>=4 and t['quartets']>=12 and t['I_expected']>=12 and t['eq_xor']>=3
    label='INVALID_PRIMARY_OR_CONTROLS' if not valid else 'HARM_OBSERVED' if t['harmed'] else 'JOINT_SIGNAL_PILOT' if passed else 'NO_SELECTIVE_GAIN'
    layers={}
    if rows[0]['stage']=='GPU':
        for key in ('dra13_raw','new_020','new_065','new_120','new_180','old_020','old_065','old_100','old_120','old_180'):
            layers[key]=[]
            for i in SITES[1:]:
                v=[w['native'][str(i)] for x in rows for w in x['probes'][key]]
                layers[key].append(dict(layer=i-200,negative=sum(a[2]<0 for a in v),mean_cos=sum(a[0] for a in v)/len(v),mean_k=sum(a[2] for a in v)/len(v)))
    return dict(label=label,stats=stats,cases=cases,interaction=diagnostics,layers=layers,vs=dict(primary=t,gains=gains))

def fixture(labels,d,ls=(),norm=1.):
    top=labels[int(d<0)]
    return dict(top=top,id=ord(top),margin=float(d),sha=sha_s(str((labels,d))),norms={str(i):norm for i in ls})
def fake_base(n):
    out={}
    for r in ROLES:
        ab=ALPH[int(r[2])];sign=1 if grade(n,r)==ab[0] else -1
        out[r]=fixture(ab,6-sign if r[0]=='H' else 5*sign)
    return out
def run_row(e,n,data,a):
    states,caps,base,inputs=data
    ab=ALPH[int(a[2])]
    z={k:[] for k in ARMS}
    if e:
        e.select_letters(a)
        np=e.native.np
        # Host copies are read-only references. Only the live row is changed by C++.
        def read(r,i):return caps[r][i].detach().float().cpu().numpy().reshape(-1)
        table={(r,i):read(r,i) for r in ROLES if r[0] in 'HPQ' and r[2]==a[2] for i in SITES}
    for m in range(2):
        h=a[:3]+str(m);p='P'+h[1:3]+str(1-m)
        if not e:
            sign=1 if grade(n,h)==ab[0] else -1
            for k,ls in ARMS.items():
                v=dict(base[h],norms={str(i):0. for i in ls}) if k=='self' else fixture(ab,6+(-3 if k in ('foil','random','reverse','r_random','r_reverse') else 3)*sign,ls)
                v['native']={};z[k].append(v)
            continue
        v=e.intervention(data,h,h,SITES);v['native']={};z['self'].append(v)
        for k,(mode,dose) in MODES43.items():
            pc=np.zeros(2,'float32');logs={}
            def update(i,x):
                src=('Q' if k=='Q' or (k=='P_then_Q' and i>220) or (k=='Q_then_P' and i<=220) else 'P')+a[1:3]
                w=np.zeros((16 if mode in (16,17) else 12,4096),'float32')
                w[0]=x.detach().float().cpu().numpy().reshape(-1)
                for j,r in enumerate([a,a[:3]+'1',src+'0',src+'1']):
                    w[2+j]=table[r,i];w[6+j]=table[r,i-1]
                if mode in (16,17):
                    for j in range(2):
                        u='Q'+a[1:3]+str(j)
                        w[12+j]=table[u,i];w[14+j]=table[u,i-1]
                if k in ('direct','P_variable'):
                    w[10]=table[p,223];w[11]=table[h,223]
                else:w[10,0]=BUDGET
                if mode==13:
                    raw=z['dra13_raw'][m]['native']
                    den=math.sqrt(sum(raw[str(j)][2]**2 for j in ARMS[k]))
                    require(den>1e-12,'ZERO_LEGACY_PROFILE')
                    signed=raw[str(i)][2]/den
                else:signed=dose
                logs[str(i)]=e.native.apply(w,pc,mode,i-200,430000+(n//8)*1000+int(a[2])*100+10*m+i,signed)
                return e.t.from_numpy(w[0]).reshape(1,1,4096).to(device=x.device,dtype=x.dtype)

            _,l,_,v=e.step(states[h],patch={i:update for i in ARMS[k]})
            out=e.readout(l,v);out['native']=logs;z[k].append(out)
    pairs,decision=reductions(base,a,z,n)
    return dict(kind='pair',stage='GPU' if e else 'SIMULATION',key=a,family=n,base=base,probes=z,pairs=pairs,decision=decision,input_sha=jsha(inputs))
def validate_row(x,n,a):
    require(x['family']==n and x['key']==a and x['stage'] in ('GPU','SIMULATION'),'ROW_ORDER')
    base=x['base'];z=x['probes']
    require(set(base)==set(ROLES) and set(z)==set(ARMS),'COVERAGE')
    def check(v,ls,ab):
        require(v['top'] in (*ab,'?') and math.isfinite(v['margin']) and re.fullmatch('[a-f0-9]{64}',v['sha'])
            and set(v['norms'])==set(map(str,ls)) and all(math.isfinite(t) and t>=0 for t in v['norms'].values()),'READOUT')
        require(v['top']=='?' or (v['margin']>=0 if v['top']==ab[0] else v['margin']<=0),'LOGIT_SIGN')
    for r,v in base.items():check(v,[],ALPH[int(r[2])])
    for k,vs in z.items():
        require(len(vs)==2,'PAIR')
        for v in vs:check(v,ARMS[k],ALPH[int(a[2])])
    for m in range(2):
        v=z['self'][m];ref=base[a[:3]+str(m)]
        require(v['sha']==ref['sha'] and v['top']==ref['top'] and not any(v['norms'].values()),'SELF')
        if x['stage']=='GPU':
            direct=z['direct'][m]
            require(direct['norms']['223']>0,'DIRECT')
            for k,(mode,dose) in MODES43.items():
                w=z[k][m];logs=w['native']
                require(set(logs)==set(map(str,ARMS[k])) and all(len(t)==6 and all(math.isfinite(v) for v in t) for t in logs.values()),'CPP_TRACE')
                if mode in (4,14,15):
                    require(all(abs(t[2])<=.20001 and abs(t[4]-abs(t[2]))<.001 and t[0]*t[2]>=0 for t in logs.values()),'RAW')
                    continue
                if mode==13:
                    raw=z['dra13_raw'][m]['native']
                    den=math.sqrt(sum(raw[str(j)][2]**2 for j in ARMS[k]))
                    require(den>1e-12 and all(abs(t[2]-raw[j][2]/den)<1e-6 and abs(t[4]-abs(t[2])*BUDGET)<.002 for j,t in logs.items()),'PROFILE')
                ref=direct['native']['223'][5] if k in ('direct','P_variable') else BUDGET
                budget=ref*dose
                actual=math.sqrt(sum(t*t for t in w['norms'].values()))
                require(all(abs(t[5]-ref)<.001 for t in logs.values()) and budget>0 and abs(actual-budget)<max(.015,.05*budget),'BUDGET '+k)
    pairs,d=reductions(base,a,z,n)
    require(x['pairs']==pairs and x['decision']==d,'BLIND_REPLAY')

def evaluate(rows,mode):
    require(mode in ('GPU','SIMULATION') and len(rows)==len(TESTSET)*len(TARGETS),'MODE_OR_COUNT')
    refs={};prev=None
    for idx,(n,a) in enumerate(itertools.product(TESTSET,TARGETS)):
        x=rows[idx]
        require(x['seq']==idx and x['prev']==prev and x['hash']==jsha({k:v for k,v in x.items() if k!='hash'}),'CHAIN')
        require(x['stage']==mode,'STAGE');validate_row(x,n,a);prev=x['hash']
        sig=jsha([x['base'],x['input_sha']]);require(refs.setdefault(n,sig)==sig,'BASE_DRIFT')
    for i,x in enumerate(rows):
        if x['family']%2:
            for r in ROLES:
                if r[0]=='P':require(x['base'][r]==rows[i-len(TARGETS)]['base'][r],'P_REPEAT')
    seen={}
    for x in rows:
        n=x['family']
        for role,v in x['base'].items():
            if role[0] in 'PQ':
                key=(n//8,role[0],role[1] if role[0]=='P' else n%2,role[2:])
                require(seen.setdefault(key,v)==v,'DONOR_DRIFT')
    s=score(rows)
    return dict(mode=mode,label=s['label'] if mode=='GPU' else 'SIMULATION_ONLY',
        discovery=dict(policy=jsha(protocol()),decisions=prev),screen=s,validation=s['vs'],completed=len(rows))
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
            say('GATE G0_CROSSED_INPUTS PASS')
            e.load_weights();e.setup();load_compass(e)
            e.deadline=time.monotonic()+CFG['time_cap_after_load_s']
            ids=[e.enc(z) for z in 'ABXY']
            require(all(len(z)==1 for z in ids) and len({z[0] for z in ids})==4,'LABEL_TOKEN')
            e.ids_by_letter=dict(zip('ABXY',[z[0] for z in ids]));facts['letters']=e.ids_by_letter
        from contextlib import nullcontext
        with e.t.inference_mode() if e else nullcontext():
            if e:put(d/'a0_gate.json',e.native_audit(cell(TESTSET[0],'P000')))
            for n in TESTSET:
                sample=e.prepare(n) if e else (None,None,fake_base(n),{})
                inputs[str(n)]=sample[3]
                for a in TARGETS:
                    x=run_row(e,n,sample,a)
                    validate_row(x,n,a);emit(x)
                del sample
            # Freeze the decisions before computing correctness on the scored panel.
            frozen=dict(policy=jsha(protocol()),decisions=rows[-1]['hash'])
            put(d/'discovery_frozen.json',frozen)
            put(d/'input_ids.json',inputs)
            rep=evaluate(rows,mode)
            require(rep['discovery']==frozen,'FREEZE')
            put(d/'screen.json',rep['screen']);put(d/'validation.json',rep['validation'])
            if e:
                expected_calls=len(TESTSET)*len(TARGETS)*2*sum(len(ARMS[k]) for k in MODES43)
                require(native.calls==expected_calls,'CPP_COUNT')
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
    require(canonical_source_sha((d/'DRA_43_T4.py').read_text())==SOURCE_SHA256,'ARCHIVED_SOURCE')
    events=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    require([x['event'] for x in events]==['START','END'],'LEDGER_ORDER')
    prev=None
    for i,x in enumerate(events):
        require(x['seq']==i and x['prev']==prev and x['sha256']==jsha({k:v for k,v in x.items() if k!='sha256'}),'LEDGER_HASH');prev=x['sha256']
    require(events[0]['source']==SOURCE_SHA256 and events[0]['protocol']==jsha(protocol()) and events[1]['status']=='COMPLETE','LEDGER_STATUS')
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
    s=report['screen']
    lines=['DRA-43 | '+report['mode']+' | '+report['label'],'Ana deney joint. 2 kayıt ailesi, 64 eşli karar. compose harici mantık kontrolüdür.',
           'Sütunlar: doğru, düzeltme, bozma, geçersiz, EQ XOR AND OR (/16), tam dörtlü, beklenen etkileşim/geçerli, EQ-XOR dönüşü (/4), L2']
    for k in ('hard','simple','first','second','compose',*MODES43):
        t=s['stats'][k];by=' '.join('%2d'%t['by_op'][o] for o in OPS)
        norm='-' if t['mean_L2'] is None else '%.5f'%t['mean_L2']
        extra=f"{t['I_expected']:2}/{t['I_valid']:2}   {t['eq_xor']}" if k!='compose' else '   -     -'
        lines.append(f"{k:15} {t['correct']:2}  {t['fixed']:2}  {t['harmed']:2}  {t['invalid']:2}    {by}   {t['quartets']:2}   {extra}   {norm}")
    lines.append('P ve Q tek kaynak. joint eşzamanlı. dra13_raw güncel ayar, ivme 1.00. old_065 eski ayar, ivme 0.65.')
    for k,ls in s['layers'].items():lines.append(k+' L18–23 negatif katsayı (/128) '+str([v['negative'] for v in ls]))
    if report['mode']!='GPU':lines.append('YAPAY VERİ. Bilimsel sonuç değildir.')
    return '\n'.join(lines)+'\n'

def launch_run(run):
    d=run.dir;mode=run.mode;err=None;child=None
    try:
        drive_preflight(run)
        require(run.src_text and canonical_source_sha(run.src_text)==SOURCE_SHA256,'SOURCE_MISMATCH: paste whole unchanged file')
        exe=d/'DRA_43_T4.py';write_new(exe,run.src_text)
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

def selftest(src):
    require(src and canonical_source_sha(src)==SOURCE_SHA256,'SOURCE_MISMATCH')
    checks();native=Native();native.test()
    rows=[]
    for n,a in itertools.product(TESTSET,TARGETS):
        x=run_row(None,n,(None,None,fake_base(n),{}),a)
        x.update(seq=len(rows),prev=rows[-1]['hash'] if rows else None);x['hash']=jsha(x);rows.append(x)
    rep=evaluate(rows,'SIMULATION')
    require(rep['validation']['primary']['I_expected']==16 and rep['validation']['primary']['eq_xor']==4 and rep['validation']['primary']['correct']==64 and rep['screen']['stats']['compose']['correct']==64,'SYNTHETIC')
    x=rows[0]
    import copy
    z=copy.deepcopy(x['probes'])
    for val,move in ((.25,False),(.251,True),(-.25,False),(-.251,True)):
        for m in (0,1):
            v=z['direct'][m];v['margin']=x['base']['H00'+str(m)]['margin']+(-1)**m*val
        _,test=reductions(x['base'],'H000',z,0)
        require((test['direct_check']=='move')==move,'DEADBAND')
    z['direct'][0]['top']='?'
    _,test=reductions(x['base'],'H000',z,0)
    require(test['direct_check']=='hold' and test['outputs']['delta_direct']==test['outputs']['hard'],'INVALID_FALLBACK')
    x['decision']['outputs']['delta_direct']='?'
    try:validate_row(x,0,TARGETS[0])
    except Stop:pass
    else:stop('TAMPER')
    for bad in (rows,rows[:-1]):
        try:evaluate(bad,'SIMULATION')
        except Stop:pass
        else:stop('CHAIN_TEST')
    say('CPU SELFTEST PASS | DRA1.3 + old settings / joint symmetry / 4 operators / C++17 / 4 worlds / donor isolation / paired delta / replay / missing / tamper')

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
