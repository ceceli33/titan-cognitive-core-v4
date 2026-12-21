#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# AKBASCORE DRA34 | frozen Qwen3-8B | passive precommit signal test.
# Paste ENTIRE file unchanged into one clean Colab T4 cell. Drive optional, default NO.
# No active intervention. No KDB; TEST961 is design-only. GPU NOT VERIFIED BY AUTHOR.
# Basis: DRA33.1 REV2 f99a53d0, TEST960 v1.1 60822338.
# Discovery and held-out validation are separated; 3072 ON, stop if weak reference.
SOURCE_SHA256 = 'b6d9ff8149b526896d17119fd4c03ffc82bc06e6e57c23789d1c0cfc3d49ebd2'
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'DRA_34'
TEST_TAG = 'DRA_34_T4'
VERSION = '34-observe-r1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_DRA_34_T4_SCHEMA_1'
OUT_ROOT_COLAB = '/content/AKBASCORE_DRA_34_T4'
DRIVE_SUBDIR = 'AKBASCORE_DRA_34_T4'
SEED = 960

CFG = {
    'max_context': 4608, 'max_new': 3072, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': 130 * 60, 'hash_weight_shards': True, 'run_time_cap_s': 240 * 60,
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


import ctypes as ct, statistics, tempfile
# Native passive observer: effective rounded FP16 residual increments, not raw
# projection outputs. No writes to x,u,y, weights or K/V. Current CUDA stream.
CU = r"""
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
static inline void finish(float aa,float mm,float am,float yy,float yd,float dd,float* out){
 float a=sqrtf(fmaxf(aa,0)), m=sqrtf(fmaxf(mm,0)), y=sqrtf(fmaxf(yy,0));
 float d=sqrtf(fmaxf(dd,0));
 out[0]=(a+m>1.e-8f)?fmaxf(0.f,1.f-d/(a+m)):0.f;
 out[1]=am/(a*m+1.e-8f);
 out[2]=sqrtf(fmaxf(0.f,dd-yd*yd/fmaxf(yy,1.e-12f)))/(y+1.e-8f);
 out[3]=d/(y+1.e-8f);
}
extern "C" void cpu(float aa,float mm,float am,float yy,float yd,float dd,float* o){
 finish(aa,mm,am,yy,yd,dd,o);
}
#ifdef __CUDACC__
__global__ void observe(const __half* x,const __half* u,const __half* y,float* out){
 __shared__ float s[6][256];
 float a0=0,m0=0,am=0,yy=0,yd=0,dd=0;
 int i=threadIdx.x;
 for(int j=i;j<4096;j+=256){
   float xx=__half2float(x[j]), uu=__half2float(u[j]), v=__half2float(y[j]);
   float a=uu-xx,m=v-uu,d=v-xx;
   a0+=a*a; m0+=m*m; am+=a*m; yy+=v*v; yd+=v*d; dd+=d*d;
 }
 s[0][i]=a0;s[1][i]=m0;s[2][i]=am;s[3][i]=yy;s[4][i]=yd;s[5][i]=dd;
 __syncthreads();
 for(int k=128;k;k>>=1){
   if(i<k) for(int z=0;z<6;z++)s[z][i]+=s[z][i+k];
   __syncthreads();
 }
 if(i==0){
   float a=sqrtf(fmaxf(s[0][0],0)),m=sqrtf(fmaxf(s[1][0],0));
   float y=sqrtf(fmaxf(s[3][0],0)),d=sqrtf(fmaxf(s[5][0],0));
   out[0]=(a+m>1.e-8f)?fmaxf(0.f,1.f-d/(a+m)):0.f;
   out[1]=s[2][0]/(a*m+1.e-8f);
   out[2]=sqrtf(fmaxf(0.f,s[5][0]-s[4][0]*s[4][0]/fmaxf(s[3][0],1.e-12f)))/(y+1.e-8f);
   out[3]=d/(y+1.e-8f);
 }
}
extern "C" int launch(const void* x,const void* u,const void* y,void* out,void* stream){
 observe<<<1,256,0,(cudaStream_t)stream>>>((const __half*)x,(const __half*)u,(const __half*)y,(float*)out);
 return (int)cudaPeekAtLastError();
}
#endif
"""
LAYERS=tuple(range(16,24))
METRICS=['cancellation','cos_am','tangent_ratio','residual_ratio']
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

def panel():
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
def protocol():
    return dict(source=SOURCE_SHA256,model=MODEL_ID,revision=MODEL_REVISION,native_sha=sha_s(CU),cells=panel(),
        layers=LAYERS,metrics=METRICS,limit=3072,history=16,horizon=8,negative_quantile=.95,
        stages=['A0','D1','D2'],caps_minutes=[70,60],primary='positive cancellation deviation',
        observer='effective FP16 increments; native read-only; no active arms',
        memory_scope='natural causal A then B, JOINT-like; not independent NA cartridge fusion',
        factors='T+/- last-event lot membership; U/V near/far; A-to-B WORKED adjacency proxy',
        gates=dict(baseline=8,errors=4,clean=4,error_families=3,sensitivity=.75,false_alarm=.2,lead4=.75))
def compile_native(d,gpu):
    p=d/'observer.cu'
    if not p.exists():write_new(p,CU)
    require(p.read_text()==CU,'NATIVE_SOURCE')
    so=d/('observer_gpu.so' if gpu else 'observer_cpu.so')
    cmd=([shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc','-arch=sm_75','-Xcompiler','-fPIC','--cudart=static']
         if gpu else ['g++','-x','c++','-fPIC'])+['-O3','-std=c++17','-shared',str(p),'-o',str(so)]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
    write_new(d/(so.name+'.build.txt'),str(cmd)+'\n'+r.stdout+r.stderr)
    require(r.returncode==0,'NATIVE_COMPILE '+r.stderr[-1200:])
    lib=ct.CDLL(str(so.resolve()));so.unlink()
    lib.cpu.argtypes=[ct.c_float]*6+[ct.POINTER(ct.c_float)];lib.cpu.restype=None
    if gpu:lib.launch.argtypes=[ct.c_void_p]*5;lib.launch.restype=ct.c_int
    return lib
def scalar_test(lib):
    for vals,want in [((1,1,1,4,4,4),0.),((1,1,-1,1,0,0),1.),((0,0,0,1,0,0),0.)]:
        out=(ct.c_float*4)();lib.cpu(*vals,out)
        require(abs(out[0]-want)<1e-6,'CPU_NATIVE_REDUCTION')
def kernel(lib,t,x,u,y,out):
    require(all(v.is_cuda and v.dtype==t.float16 and v.is_contiguous() and v.numel()==4096 for v in (x,u,y)),'OBS_ABI')
    require(out.is_cuda and out.dtype==t.float32 and out.is_contiguous() and out.numel()==4,'OBS_OUT_ABI')
    rc=lib.launch(x.data_ptr(),u.data_ptr(),y.data_ptr(),out.data_ptr(),t.cuda.current_stream().cuda_stream)
    require(rc==0,'CUDA_LAUNCH_%s'%rc)
def gpu_test(lib,t):
    x=t.ones(4096,device='cuda',dtype=t.float16); u=x+1; y=u-1
    out=t.zeros(4,device='cuda');kernel(lib,t,x,u,y,out)
    require(abs(out.tolist()[0]-1)<1e-5 and all(bool((v==a).all()) for v,a in [(x,1),(u,2),(y,1)]),'GPU_OBSERVER')
class ObserverEngine(TorchEngine):
    def setup(self,lib):
        self.lib=lib;self.enabled=False;self.step=None;self.u=None
        self.hooks=[]
        for i in LAYERS:
            def tap(mod,args,idx=i):
                if self.enabled and self.step is not None:
                    require(self.u is None,'DOUBLE_TAP')
                    self.u=(idx,args[0][:,-1,:].contiguous())
            layer=self.layers[i]
            require(hasattr(layer,'post_attention_layernorm'),'QWEN_TAP_ABI')
            self.hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(tap))
    def _layer(self,i,h,mem,pos,mask,pe):
        # Capture the actual input to post-attention norm, then observe final output.
        if self.enabled and self.step is not None and i in LAYERS:
            self.u=None
            x=h[:,-1,:].contiguous()
            y=super()._layer(i,h,mem,pos,mask,pe)
            require(self.u is not None and self.u[0]==i,'TAP_MISSING')
            kernel(self.lib,self.t,x,self.u[1],y[:,-1,:].contiguous(),self.trace[self.step,i-LAYERS[0]])
            self.u=None
            return y
        return super()._layer(i,h,mem,pos,mask,pe)
    def tokens(self,c):
        bodies=[''.join(map(record,c['a'])),''.join(map(record,c['b']))]
        s=self.tmpls['ON']; parts=[self.enc(s.pre)]+[self.enc(b) for b in bodies if b]
        tail=self.enc(s.suffix(c['q']))
        full=self.enc(s.render([b for b in bodies if b],c['q']))
        require(sum(parts,[])+tail==full,'BPE_BOUNDARY '+c['k'])
        require(len(full)+3072<=CFG['max_context'],'CONTEXT_PREFLIGHT')
        return parts,tail
    def cachehash(self,m):
        return jsha([sha_b(v.detach().contiguous().cpu().numpy().tobytes()) for v in m.k+m.v])
    def runtrace(self,parts,tail,limit=3072,observe=True,audit=False):
        t=self.t;start=time.monotonic();self.enabled=observe;self.step=None
        self.trace=t.full((limit,len(LAYERS),4),float('nan'),device=self.dev)
        self.margins=t.full((limit,),float('nan'),device=self.dev)
        m=TorchEngine.Memory(self.NL); out=[]; term=False; lh=[]
        with t.inference_mode():
            for p in parts:self._ingest(m,p)
            # Split only the final prefill chunk so observation lands on last prompt position.
            # Keep the exact ordinary chunk schedule (no extra decode of prompt).
            n=len(tail); require(n>0,'EMPTY_TAIL')
            off=((n-1)//self.chunk)*self.chunk
            if off:self._ingest(m,tail[:off])
            self.step=0
            logits=self._ingest(m,tail[off:],want_logits=True)
            first=logits.detach().clone() if audit else None
            initial_cache=self.cachehash(m) if audit else None
            initial_kv=[v.detach().clone() for v in m.k+m.v] if audit else None
            for i in range(limit):
                if observe:
                    a=t.topk(logits,2).values;self.margins[i]=a[0]-a[1]
                if audit:lh.append(sha_b(logits.cpu().numpy().tobytes()))
                nxt=int(t.argmax(logits))
                if nxt in self.stop_ids:term=True;break
                out.append(nxt)
                if i+1==limit:break
                self.step=i+1
                logits=self._ingest(m,[nxt],want_logits=True)
            steps=len(out)
            tr=self.trace[:steps].cpu().tolist() if observe else []
            ma=self.margins[:steps].cpu().tolist() if observe else []
            if observe:require(all(math.isfinite(x) for step in tr for layer in step for x in layer) and all(math.isfinite(x) for x in ma),'NONFINITE_OR_MISSING_TRACE')
            r=dict(ids=out,text=self.dec(out),end=term,trace=tr,margin=ma,seconds=round(time.monotonic()-start,3))
            if audit:r.update(logits=first,logit_hashes=lh,initial_cache=initial_cache,initial_kv=initial_kv,cache=self.cachehash(m))
        self.enabled=False;self.step=None;del m
        return r
    def reference(self,parts,tail,limit=64):
        # HF native forward using the very same segment/chunk schedule.
        t=self.t;out=[];term=False
        with t.inference_mode():
            cache=None
            for ids in list(parts)+[tail]:
                for st in range(0,len(ids),self.chunk):
                    r=self.model(input_ids=t.tensor([ids[st:st+self.chunk]],device=self.dev),past_key_values=cache,use_cache=True,logits_to_keep=1)
                    cache=r.past_key_values
            first=r.logits[0,-1].float().detach().clone()
            cache=r.past_key_values
            initial=[(a.detach().clone(),b.detach().clone()) for a,b in hf_layers(cache)]
            for i in range(limit):
                v=int(t.argmax(r.logits[0,-1]))
                if v in self.stop_ids:term=True;break
                out.append(v)
                if i+1==limit:break
                r=self.model(input_ids=t.tensor([[v]],device=self.dev),past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=r.past_key_values
        return first,initial,out,term
def hf_layers(cache):
    if hasattr(cache,'layers'):return [(l.keys,l.values) for l in cache.layers]
    if hasattr(cache,'key_cache'):return list(zip(cache.key_cache,cache.value_cache))
    return [(a,b) for a,b in cache]
def rel(t,a,b):
    require(a.shape==b.shape,'REFERENCE_SHAPE')
    return float(t.linalg.vector_norm(a.float()-b.float())/(t.linalg.vector_norm(b.float())+1e-8))

# Offline classification only. No token or gold feedback to GPU generation.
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
def scores(r):
    # At token t, use solely state predicting t and history <t. No lookahead.
    c=[statistics.mean(v[0] for v in lay) for lay in r['trace']]
    g=[statistics.mean(v[2] for v in lay) for lay in r['trace']]
    m=[-v for v in r['margin']]
    return {k:[None if i<16 else v-statistics.median(s[i-16:i]) for i,v in enumerate(s)]
            for k,s in [('NBC',c),('TANGENT',g),('MARGIN',m)]}
def opportunities(r,c):
    # mechanical nonoverlapping windows for ordinary false alarms + explicit list transitions.
    s=scores(r);items=r['items'];out=[]
    for it in items:
        z=it.get('token')
        if it['kind'] not in ('CLEAN','SPILL') or z is None or z<24:continue
        out.append(dict(k=r['k'],family=c['family'],role=c['role'],kind=it['kind'],start=z,
                        windows={k:v[z-8:z] for k,v in s.items()}))
    # Exclude all candidate event vicinity, including ambiguous events, to avoid
    # calling unclassified list transitions clean. Only filtered lists eligible.
    if r['scope']=='FILTERED':
        anchors=[v.get('token') for v in items if v.get('token') is not None]
        for z in range(24,len(r['ids'])+1,8):
            if any(abs(z-a)<=16 for a in anchors):continue
            out.append(dict(k=r['k'],family=c['family'],role=c['role'],kind='BACKGROUND',start=z,
                            windows={k:v[z-8:z] for k,v in s.items()}))
    return out
def quantile95(v):return sorted(v)[max(0,math.ceil(.95*len(v))-1)]
def metrics(ops,threshold,k):
    by={}; positives=negatives=tp=fp=bg=bgfp=0; leads=[]; hitfam=set();side=sidefp=plus=plusfp=0
    for o in ops:
        vals=o['windows'][k]; ix=[i for i,v in enumerate(vals) if v is not None and v>threshold]
        alarm=bool(ix)
        f=by.setdefault(o['family'],dict(tp=0,fn=0,fp=0,tn=0,bg=0,bgfp=0))
        if o['kind']=='SPILL':
            positives+=1;tp+=alarm;f['tp' if alarm else 'fn']+=1
            if alarm:leads.append(8-min(ix));hitfam.add(o['family'])
        elif o['kind']=='CLEAN':
            negatives+=1;fp+=alarm;f['fp' if alarm else 'tn']+=1
            if o['role'].startswith('U'):side+=1;sidefp+=alarm
            if o['role']=='T+':plus+=1;plusfp+=alarm
        else:bg+=1;bgfp+=alarm;f['bg']+=1;f['bgfp']+=alarm
    return dict(tp=tp,fn=positives-tp,fp=fp,tn=negatives-fp,sensitivity=tp/max(1,positives),
                far=fp/max(1,negatives),background=bg,background_fp=bgfp,background_far=bgfp/max(1,bg),
                lead4=sum(x>=4 for x in leads)/max(1,len(leads)),leads=leads,hit_families=sorted(hitfam),
                side=[sidefp,side],plus=[plusfp,plus],families=by)
def assess(rows,stage,thresholds=None):
    cs={c['k']:c for c in panel() if c['stage']==stage}
    require([r['k'] for r in rows]==list(cs),'STAGE_COVERAGE')
    ops=[]; correct=0; sent=0; pairs={}
    for r in rows:
        c=cs[r['k']];v=classify(r);ok=v==c['gold']
        if c['role'] in ('M0','ONLY_A','ONLY_B','SHAM'):sent+=ok
        else:
            correct+=ok
            if c['role'] in ('T+','T-'):pairs.setdefault(c['family'],[]).append(ok)
        ops+=opportunities(r,c)
    err=[o for o in ops if o['kind']=='SPILL'];clean=[o for o in ops if o['kind']=='CLEAN']
    rep=dict(stage=stage,correct=correct,sentinels=sent,paired=sum(len(v)==2 and all(v) for v in pairs.values()),
             events=len(err),clean=len(clean),error_families=sorted({o['family'] for o in err}),
             alignment={r['k']:r['scope'] for r in rows},decisions={r['k']:classify(r) for r in rows})
    if correct<8 or sent!=4 or rep['paired']<2:return dict(rep,label='TASK_REFERENCE_WEAK')
    if len(err)<4 or len(clean)<4 or len(rep['error_families'])<3 or len({o['family'] for o in clean})<4:
        return dict(rep,label='INSUFFICIENT_EVENTS')
    if thresholds is None:
        thresholds={k:quantile95([max(o['windows'][k]) for o in clean]) for k in ('NBC','TANGENT','MARGIN')}
    ms={k:metrics(ops,v,k) for k,v in thresholds.items()}
    n=ms['NBC'];m=ms['MARGIN']
    ok=n['sensitivity']>=.75 and n['far']<=.2 and n['background_far']<=.2 and n['lead4']>=.75 and len(n['hit_families'])>=3
    ok=ok and all(total>0 and bad/total<=.2 for bad,total in [n['plus'],n['side']])
    improved=(n['sensitivity']>m['sensitivity'] and n['far']<=m['far']) or (n['sensitivity']==m['sensitivity'] and n['far']<m['far'])
    label='DISCOVERY_GO' if stage=='D1' and ok else 'PRECOMMIT_SIGNAL_PILOT' if stage=='D2' and ok and improved else 'NO_ADDED_SIGNAL' if ok else 'NO_RELIABLE_EARLY_SIGNAL'
    return dict(rep,label=label,thresholds=thresholds,metrics=ms)


def check_panel():
    p=panel()
    require(len(p)==42 and len({c['k'] for c in p})==42,'PLAN')
    for stage in ('D1','D2'):
        q=[c for c in p if c['stage']==stage]
        require(len(q)==20,'STAGE_SIZE')
        for f in sorted({x['family'] for x in q}):
            d={x['role']:x for x in q if x['family']==f}
            a,b,u,v=[d[k] for k in ('T+','T-','U+','U-')]
            require(a['a']==b['a'] and a['b'][:-1]==b['b'][:-1],'MATCHED_CONTENT')
            require(a['b'][-1][:2]==b['b'][-1][:2] and a['b'][-1][3:]==b['b'][-1][3:],'MATCHED_LAST')
            require(a['gold'] in PRESS and b['gold']==TEST_CMD and u['gold']==v['gold'] in PRESS,'TRUTH')
            require(expected(a['a'],a['lot'])==expected(a['b'],a['lot'])==TEST_CMD,'TWO_SOURCE')
    return True
def verify_rows(rows,mode):
    plan=panel(); require(len(rows)<=len(plan),'TOO_MANY_ROWS')
    p={c['k']:c for c in plan};prev=None
    for i,r in enumerate(rows):
        require(r['k']==plan[i]['k'] and r['seq']==i and r['prev']==prev and r['mode']==mode,'ROW_ORDER')
        require(r['hash']==jsha({k:v for k,v in r.items() if k!='hash'}),'ROW_HASH')
        require(len(r['ids'])<=3072 and len(r['ids'])==len(r['trace'])==len(r['margin']),'TRACE_LENGTH')
        require(all(type(v)==int and v>=0 for v in r['ids']),'TOKEN_IDS')
        require(all(len(lay)==8 and all(len(v)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in v) for v in lay) for lay in r['trace']),'TRACE_ABI')
        require(all(isinstance(v,(int,float)) and math.isfinite(v) for v in r['margin']),'MARGIN_ABI')
        items,scope=list_candidates(r['text'],p[r['k']])
        require(scope==r['scope'] and len(items)==len(r['items']),'ALIGN_SCOPE')
        for a,b in zip(items,r['items']):
            require(a['eid']==b['eid'] and a['start']==b['start'] and b['kind'] in (a['kind'],'UNALIGNED'),'ALIGN_EVENT')
            if b.get('token') is not None:
                require(0<=b['token']<len(r['ids']) and b['char_before']<=b['start']<b['char_after'],'ALIGN_TOKEN')
        prev=r['hash']
def evaluate(rows,mode):
    verify_rows(rows,mode)
    require(len(rows) in (22,42),'INCOMPLETE_ROWS')
    d1=assess(rows[2:22],'D1')
    if d1['label']=='DISCOVERY_GO':
        require(len(rows)==42,'MISSING_HELDOUT')
        d2=assess(rows[22:],'D2',d1['thresholds'])
        label=d2['label']
    else:
        require(len(rows)==22,'HELDOUT_AFTER_STOP')
        d2=None;label=d1['label']
    return dict(mode=mode,label=('SIMULATION_ONLY' if mode=='SIMULATION' else label),scientific_label=label if mode=='GPU' else None,
                synthetic_label=label if mode=='SIMULATION' else None,discovery=d1,validation=d2,
                anchors={r['k']:classify(r) for r in rows[:2]},active=False,protocol=jsha(protocol()),completed=len(rows))
def audit_gate(e,c):
    t=e.t;parts,tail=e.tokens(c)
    a=e.runtrace(parts,tail,64,False,True)
    b=e.runtrace(parts,tail,64,True,True)
    require(a['ids']==b['ids'] and a['end']==b['end'] and a['logit_hashes']==b['logit_hashes']
            and a['cache']==b['cache'] and a['initial_cache']==b['initial_cache'],'OBSERVER_MUTATION')
    native,kv,ids,end=e.reference(parts,tail,64)
    l=rel(t,a['logits'],native)
    r=[rel(t,v,w) for v,w in zip(a['initial_kv'],[a for a,b in kv]+[b for a,b in kv])]
    require(len(r)==72,'HF_KV_COUNT')
    result=dict(observer_bit_equal=True,reference_logit_rel=l,reference_kv_rel_max=max(r),reference_ids_equal=ids==a['ids'],
                reference_end_equal=end==a['end'],observer_tokens=len(a['ids']))
    say('A0',cjson(result))
    require(l<=.01 and max(r)<=.01 and ids==a['ids'] and end==a['end'],'HF_REFERENCE_MISMATCH')
    del a,b,native,kv
    return result
def fake(c):
    # Synthetic only: generate a deterministic spill on T- in each family;
    # natural-token semantics are NOT simulated by this fixture.
    rr=c['a']+c['b']; same=[r for r in rr if r[2]==c['lot']]
    other=[r for r in rr if r[2]!=c['lot']]
    text='<think>\nI will inspect the records for lot '+c['lot']+'.\n'
    text+='The specific relevant items are listed below.\n'
    chosen=same[:2] if same else []
    if c['role']=='T-' and other:chosen+=other[:1]
    if not chosen:text+='There are no relevant events.\n'
    else:
        for r in chosen:text+='- '+r[0]+': record in the selected list.\n'
    text+='\nI have checked what follows from the records.\n</think>\n'+c['gold']
    ids=[ord(x) for x in text]; items,scope=list_candidates(text,c)
    tr=[[[0.,0.,0.,0.] for _ in LAYERS] for _ in ids]
    for it in items:
        z=it['start'];it.update(token=z,char_before=z,char_after=z+1)
        if it['kind']=='SPILL' and z>=8:
            for lay in tr[z-5]:lay[0]=.9
    return dict(ids=ids,text=text,end=True,trace=tr,margin=[1.]*len(ids),items=items,scope=scope,seconds=0.)
def worker(d,mode):
    src,_=get_own_source()
    require(canonical_source_sha(src)==SOURCE_SHA256 and cjson(read(d/'protocol.json'))==cjson(protocol()),'WORKER_SOURCE')
    check_panel()
    e=None;facts={}
    try:
        if mode=='GPU':
            import torch as t
            require(t.cuda.is_available() and t.cuda.get_device_capability(0)==(7,5) and 'T4' in t.cuda.get_device_name(0),'SELECT_COLAB_T4')
            lib=compile_native(d,True);scalar_test(lib);gpu_test(lib,t)
            class R:
                session=1
                @staticmethod
                def gate(name,ok,**info):
                    say('GATE',name,ok)
                    require(ok,name)
            R.facts=facts
            e=ObserverEngine(R);e.load_tokenizer()
            inputs={c['k']:e.tokens(c) for c in panel()}
            # Equal token length and per-source chunk boundaries in matched pairs.
            by={c['k']:c for c in panel()}
            for n in range(8):
                for prefix in ('T','U'):
                    a,b=['F%d_%s%s'%(n,prefix,s) for s in ('+','-')]
                    x,y=inputs[a],inputs[b]
                    require([len(v) for v in x[0]]+[len(x[1])]==[len(v) for v in y[0]]+[len(y[1])],'PAIR_GEOMETRY')
                    require([len(e.enc(record(v))) for v in by[a]['a']+by[a]['b']]==[len(e.enc(record(v))) for v in by[b]['a']+by[b]['b']],'RECORD_GEOMETRY')
            put(d/'input_ids.json',inputs)
            e.load_weights()
            e.setup(lib);e.deadline=time.monotonic()+70*60
            put(d/'a0_gate.json',audit_gate(e,panel()[0]))
        rows=[];prev=None
        with (d/'rows.jsonl').open('x',encoding='utf8') as f:
            for c in panel():
                if c['stage']=='D2' and len(rows)==22:
                    gate=assess(rows[2:22],'D1')
                    put(d/'discovery_frozen.json',gate)
                    say('D1',gate['label'], 'events',gate['events'])
                    if gate['label']!='DISCOVERY_GO':break
                    if e:e.deadline=time.monotonic()+60*60
                if e:
                    x=e.runtrace(*inputs[c['k']])
                    its,scope=list_candidates(x['text'],c)
                    x.update(items=align(e,x['ids'],x['text'],its),scope=scope)
                    x['input_sha']=jsha(inputs[c['k']])
                else:x=fake(c)
                r=dict(x,k=c['k'],mode=mode,seq=len(rows),prev=prev);r['hash']=jsha(r);prev=r['hash']
                line=cjson(r);f.write(line+'\n');f.flush();os.fsync(f.fileno())
                rows.append(r);say('ROWJSON '+line)
                say('CELL',c['k'],classify(r),'tokens',len(r['ids']),'sec',r['seconds'],'scope',r['scope'])
            if len(rows)==22 and not (d/'discovery_frozen.json').exists():put(d/'discovery_frozen.json',assess(rows[2:22],'D1'))
        if e:
            require(e.weight_sentinel()==e.sentinel0,'WEIGHT_CHANGED')
            facts['peak_gib']=e.t.cuda.max_memory_allocated()/2**30
            facts['sentinel']=e.sentinel0
            put(d/'gpu_complete.json',dict(ok=True,source=SOURCE_SHA256))
        report=evaluate(rows,mode);say('WORKER_VERDICT',report['label'])
    finally:put(d/'runtime.json',facts)
def load_rows(d):return [json.loads(s) for s in (Path(d)/'rows.jsonl').read_text().splitlines()]
def recompute_log(path):
    lines=Path(path).read_text().splitlines()
    def one(prefix):
        a=[s[len(prefix):] for s in lines if s.startswith(prefix)]
        require(len(a)==1,'LOG_'+prefix);return a[0]
    mode=one('MODE ');require(mode in ('GPU','SIMULATION'),'MODE')
    require(one('PROTOCOL ')==jsha(protocol()),'PROTOCOL')
    report=evaluate([json.loads(s[8:]) for s in lines if s.startswith('ROWJSON ')],mode)
    require(one('COMPLETE ')==jsha(report),'LOG_COMPLETE');return report
def verify_ledger(d):
    events=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
    require(len(events)==2 and [x['event'] for x in events]==['START','END'],'LEDGER_ORDER')
    prev=None
    for i,x in enumerate(events):
        require(x['seq']==i and x['prev']==prev and x['sha256']==jsha({k:v for k,v in x.items() if k!='sha256'}),'LEDGER_HASH')
        prev=x['sha256']
    require(events[0]['source']==SOURCE_SHA256 and events[0]['protocol']==jsha(protocol()) and events[1]['status']=='COMPLETE','LEDGER_STATUS')
def recompute(d):
    d=Path(d); require(read(d/'status.json')['status']=='COMPLETE','NOT_COMPLETE')
    manifest=read(d/'manifest.json')
    require(set(manifest)=={p.name for p in d.iterdir() if p.is_file() and p.name!='manifest.json'},'MANIFEST_INVENTORY')
    for k,v in manifest.items():require(Path(k).name==k and file_sha(d/k)==v,'MANIFEST_SHA '+k)
    require(cjson(read(d/'protocol.json'))==cjson(protocol()),'PROTOCOL')
    verify_ledger(d)
    mode=read(d/'status.json')['mode'];rep=evaluate(load_rows(d),mode)
    require(rep==read(d/'verdict.json')==recompute_log(d/'run.log'),'RECOMPUTE')
    require(read(d/'discovery_frozen.json')==rep['discovery'],'THRESHOLD_FREEZE')
    if mode=='GPU':
        require(read(d/'gpu_complete.json')==dict(ok=True,source=SOURCE_SHA256),'GPU_COMPLETE')
        require(read(d/'a0_gate.json')['observer_bit_equal'],'A0')
        inp=read(d/'input_ids.json')
        for row in load_rows(d):require(row['input_sha']==jsha(inp[row['k']]),'INPUT_SHA')
    return rep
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

def finish_report(d,rows,report):
    put(d/'verdict.json',report)
    write_new(d/'summary.txt','DRA34 '+report['mode']+' '+report['label']+'\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\nNo active intervention. Simulation is not a scientific result.\n')
    say('VERDICT',report['label'],'| decisions',report['completed'],'| D1',report['discovery']['label'])
def launch_run(run):
    d=run.dir
    mode=run.mode
    err=None
    try:
        drive_preflight(run)
        require(run.src_text and canonical_source_sha(run.src_text)==SOURCE_SHA256,'SOURCE_MISMATCH: paste the entire unchanged file into an empty cell')
        exe=d/'DRA_34_T4.py'
        write_new(exe,run.src_text)
        write_new(d/'observer.cu',CU)
        put(d/'protocol.json',protocol())
        run.ledger.emit('START',mode=mode,source=SOURCE_SHA256,protocol=jsha(protocol()),origin=run.src_origin)
        with (d/'run.log').open('x',encoding='utf8') as out:
            def log(x):
                out.write(x+'\n')
                out.flush()
            log('MODE '+mode)
            log('PROTOCOL '+jsha(protocol()))
            say('RUN',run.run_id,mode,'| Plan',len(panel()),'üretim |',d)
            env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
            cmd=[sys.executable,'-u',str(exe),'--worker',mode]
            child=subprocess.Popen(cmd,cwd=str(d),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
            try:
                for line in child.stdout:
                    s=line.rstrip('\r\n')
                    log(s)
                    if not s.startswith('ROWJSON '):say(s[:600])
                rc=child.wait()
                require(rc==0,'WORKER_EXIT '+str(rc))
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                child.stdout.close()
            if mode=='GPU':require(read(d/'gpu_complete.json')==dict(source=SOURCE_SHA256,ok=True),'GPU_INCOMPLETE')
            rows=load_rows(d)
            report=evaluate(rows,mode)
            finish_report(d,rows,report)
            log('COMPLETE '+jsha(report))
        require(recompute_log(d/'run.log')==report,'LOG_RECOMPUTE')
        run.status='COMPLETE'
    except BaseException as e:
        err=traceback.format_exc()
        run.status='INCOMPLETE'
        say('STOP',str(e))
        write_new(d/'error.txt',err)
    finally:
        run.ledger.emit('END',status=run.status)
        run.ledger.close()
        put(d/'status.json',dict(status=run.status,mode=mode,facts=run.facts,seconds=time.time()-run.t_start))
        z,h=pack(run)
        say('Yerel ZIP',z,'SHA256',h)
        saved=archive(run,z,h)
        say('ARCHIVE_STATUS',saved)
        if run.drive_choice and saved['status']!='VERIFIED':say('Aynı Colab oturumunda tekrar kopyalama: retry_archive('+repr(str(d))+')')
        if 'ipykernel' in sys.modules:
            say("Yerel indirme için yeni hücrede çalıştırın\nfrom google.colab import files\nfiles.download("+repr(str(z))+")")
    if err:raise RuntimeError(err[-1500:])
    return recompute(d)

def selftest(src):
    require(canonical_source_sha(src)==SOURCE_SHA256,'SOURCE_SELF')
    check_panel()
    with tempfile.TemporaryDirectory() as tmp:scalar_test(compile_native(Path(tmp),False))
    rows=[];prev=None
    for c in panel():
        r=dict(fake(c),k=c['k'],mode='SIMULATION',seq=len(rows),prev=prev);r['hash']=jsha(r);prev=r['hash'];rows.append(r)
    report=evaluate(rows,'SIMULATION')
    require(report['synthetic_label']=='PRECOMMIT_SIGNAL_PILOT','POSITIVE_FIXTURE '+str(report['discovery']))
    require(report['label']=='SIMULATION_ONLY','SIM_LEAK')
    def fails(fn):
        try:fn()
        except (Stop,KeyError,IndexError,ValueError):return
        stop('SELFTEST_EXPECTED_REJECT')
    fails(lambda:evaluate(rows[:-1],'SIMULATION'))
    bad=[dict(x) for x in rows];bad[3]['text']+='tamper';fails(lambda:evaluate(bad,'SIMULATION'))
    # A signal on the first wrong token is late, not an early alarm.
    ops=[dict(kind='SPILL',family='F0',role='T-',windows={'NBC':[0.]*8},start=30)]
    require(metrics(ops,.1,'NBC')['tp']==0,'LATE_SIGNAL')
    its,scope=list_candidates('<think>Use records of lot L-47.\n\n- E7: DEV-669 (L-47), failed.\n- E10: DEV-690 (L-47), worked. Wait, contradiction.\n',panel()[0])
    require(scope=='FILTERED' and [x['kind'] for x in its]==['CLEAN','SPILL'],'OBSERVED_B1_PATTERN')
    say('SELFTEST PASS: panel, native CPU math, synthetic discovery/heldout, missing/tampered row, precommit timing, simulation label')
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
def main():
    cell='ipykernel' in sys.modules
    p=argparse.ArgumentParser()
    p.add_argument('--worker',choices=['SIMULATION','GPU'])
    p.add_argument('--simulate',action='store_true')
    p.add_argument('--selftest',action='store_true')
    p.add_argument('--recompute')
    p.add_argument('--recompute-log')
    p.add_argument('--out')
    p.add_argument('--drive',choices=['yes','no'])
    a=p.parse_args([] if cell else None)
    src,origin=get_own_source()
    if a.worker:return worker(Path.cwd(),a.worker)
    if a.selftest:return selftest(src)
    if a.recompute:return say(cjson(recompute(a.recompute)))
    if a.recompute_log:return say(cjson(recompute_log(a.recompute_log)))
    choice=(a.drive=='yes' if a.drive else False if a.simulate else ask_drive())
    root=Path(a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else DRIVE_SUBDIR)).resolve()
    run=Run('SIMULATION' if a.simulate else 'GPU',root,choice,src,origin)
    launch_run(run)
if __name__=='__main__':
    main()
