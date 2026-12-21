#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# AKBASCORE DRA37 | Qwen3-8B NF4 | T4 | paste entire file in one clean Colab cell.
# Parent DRA_36_T4_REV2.py SHA256 2435570537d2203a0e7e6db1457fad7d17112a30a6db266cc9830c68fadbbbf6
# Colab T4: dosyanın tamamını tek hücreye yapıştırın. Drive arşivi için E.
# OFF, last prompt token. Frozen diagnostic interventions, GPU not verified by author.
# Fixed primary blocks. Exploratory path clamps restore clean recipient values.
# Site numbers (zero based): i attention o_proj input, 100+i MLP output, 200+i layer output.
# CLI: --selftest | --simulate --drive no | --recompute DIR | --recompute-log run.log
SOURCE_SHA256 = 'c06cd1084cac89837e26a39d476374984706e523eef9e4a41ac89d8b4df955a1'
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'DRA_37'
TEST_TAG = 'DRA_37_T4'
VERSION = '37-fixed-r1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_DRA_37_T4_SCHEMA_1'
OUT_ROOT_COLAB = '/content/AKBASCORE_DRA_37_T4'
DRIVE_SUBDIR = 'AKBASCORE_DRA_37_T4'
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
         (58,32,33),(81,43,44),(63,23,87),(95,68,14),
         (24,76,77),(86,51,13),(39,62,63),(57,84,29)]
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
def membership(c,flip=0):
    n=int(c['family'][1:])
    yes,no=('A','B') if (n+flip)%2==0 else ('B','A')
    item=next(r for r in c['a']+c['b'] if r[0]=='E10')
    truth=item[2]==c['lot']
    q=('Does RECORD E10 belong to lot %s? Check its exact lot identifier in MEMORY, not the device or switch. '
       'Reply with exactly one letter: %s means YES (same lot); %s means NO (different lot). Do not explain.'%(c['lot'],yes,no))
    return dict(q=q,yes=yes,no=no,truth=truth,gold=yes if truth else no)

def write_rows(d):
    rows=[]
    f=(d/'rows.jsonl').open('x',encoding='utf-8')
    def emit(x):
        r=dict(x,seq=len(rows),prev=rows[-1]['hash'] if rows else None)
        r['hash']=jsha(r);rows.append(r)
        line=cjson(r);f.write(line+'\n');f.flush();os.fsync(f.fileno())
        say('ROWJSON '+line)
        say('CELL',len(rows),r['stage'],r['family'],r['key'],r['dose'])
    return rows,f,emit


import statistics
LAYERS=tuple(range(18,30))
BLOCKS={'B18':list(range(18,24)),'B24':list(range(24,30)),'B12':list(LAYERS)}
TRAIN=[]  # no adaptive search
TESTSET=[8,9,10,11]
PRIMARY=list(BLOCKS)
# Each entry gives (donor sites, recipient sites held at their unperturbed values).
EARLY=BLOCKS['B18']
ARMS={k:(v,[]) for k,v in BLOCKS.items()}
ARMS.update({
    'drop23':(EARLY[:-1],[]), 'A23':([23],[]), 'A24':([24],[]),
    'M23':([123],[]), 'M24':([124],[]), 'R23':([223],[]), 'R24':([224],[]),
    'hold_M23':(EARLY,[123]), 'hold_A24':(EARLY,[24]), 'hold_M24':(EARLY,[124]),
    'hold_A24_29':(EARLY,list(range(24,30))),
    'hold_M24_29':(EARLY,list(range(124,130))),
    'hold_AM24_29':(EARLY,list(range(24,30))+list(range(124,130))),
    'hold_AM30_35':(EARLY,list(range(30,36))+list(range(130,136))),
    'hold_R23':(EARLY,[223]),
    'relay_A':(list(range(24,30)),[]), 'relay_M':(list(range(124,130)),[]),
    'relay_AM':(list(range(24,30))+list(range(124,130)),[])
})
SITES=sorted({i for a,b in ARMS.values() for i in a+b})
T=['T+0','T-0','T+1','T-1']
U=[r.replace('T','U') for r in T]
DOSES=[100,50,75,25]
WORLDS=worlds()
def cell(n,r):return next(c for c in WORLDS if c['k']=='F%d_%s'%(n,r[:2]))
def code(n,r):return membership(cell(n,r),int(r[2]))
def other(r,cond):
    return r[0]+(r[1] if cond in ('map','self') else ('+' if r[1]=='-' else '-'))+str(int(r[2])^int(cond in ('cross','map','random')))
def protocol():
    return dict(source=SOURCE_SHA256,model=MODEL_ID,revision=MODEL_REVISION,config=CFG,
        test=TESTSET,arms=ARMS,primary=PRIMARY,doses=DOSES,position='last prompt, OFF',
        sites='i attention o_proj input, 100+i MLP out, 200+i residual after layer, zero based',
        paths='hold: early donor then clamp listed sites to recipient; relay: replay only listed sites captured during early intervention into clean recipient',
        design='same: opposite membership; cross: opposite membership and code; map: same membership opposite code',
        input_gate='same token count; changed E10 lot field only; all differing tokens overlap that field; offset audit before weights',
        inputs={str(n):{r:[cell(n,r),code(n,r)] for r in T+U} for n in TRAIN+TESTSET},
        gate='>=3/4 joint complete families, 4/4 baseline, self identical, zero side damage, <=1 random flip per contrast per block; full dose primary')
def checks():
    for n in TRAIN+TESTSET:
        for r in T+U:
            a=cell(n,r);b=cell(n,other(r,'same'))
            assert a['a']==b['a'] and a['b'][:-1]==b['b'][:-1] and a['b'][-1][2]!=b['b'][-1][2]
            assert code(n,r)['gold']!=code(n,other(r,'map'))['gold']
            assert (code(n,r)['gold']==code(n,other(r,'cross'))['gold'])==(r in T)
            assert code(n,r)['q']==code(n,other(r,'same'))['q']
    require(len(TESTSET)==4 and len(set(TESTSET))==4,'FAMILIES')
    for a,b in ARMS.values():
        require(len(a+b)==len(set(a+b)) and all(18<=i%100<36 for i in a+b),'SITE_SET')
def lot_span(text,event):
    line=record(event)
    require(text.count(line)==1,'E10_RECORD_NOT_UNIQUE')
    # Locate the exact lot value inside the unique complete E10 record.
    prefix='RECORD (episode %s): device %s of lot '%(event[0],event[1])
    require(line.startswith(prefix+event[2]+'. Command:'),'LOT_FIELD_FORMAT')
    start=text.index(line)+len(prefix)
    return start,start+len(event[2])

def audit_lot_pair(text_a,text_b,event_a,event_b,ids_a,ids_b,offset_a,offset_b):
    require(event_a[0]==event_b[0]=='E10' and event_a[:2]==event_b[:2] and event_a[3:]==event_b[3:] and event_a[2]!=event_b[2],'E10_FIELD_ONLY')
    a,z=lot_span(text_a,event_a);b,w=lot_span(text_b,event_b)
    require((a,z)==(b,w) and text_a[:a]==text_b[:b] and text_a[z:]==text_b[w:],'LOT_TEXT_ONLY')
    require(len(ids_a)==len(ids_b)==len(offset_a)==len(offset_b),'PAIR_TOKEN_GEOMETRY')
    changed=[i for i,(x,y) in enumerate(zip(ids_a,ids_b)) if x!=y]
    require(bool(changed),'LOT_NO_TOKEN_CHANGE')
    overlaps=lambda off:off[0]<z and off[1]>a
    for i,(oa,ob) in enumerate(zip(offset_a,offset_b)):
        hit_a,hit_b=overlaps(oa),overlaps(ob)
        if i in changed:
            require(hit_a and hit_b,'LOT_TOKEN_OUTSIDE_FIELD')
        if not (hit_a or hit_b):
            require(tuple(oa)==tuple(ob),'LOT_OFFSET_DRIFT')
    return dict(span=[a,z],changed_count=len(changed),changed_positions=changed,
                changed_a=[ids_a[i] for i in changed],changed_b=[ids_b[i] for i in changed],
                offsets_a=[list(offset_a[i]) for i in changed],offsets_b=[list(offset_b[i]) for i in changed])

def blend(x,y,a):return y if a==1 else x+a*(y-x)
def edit(x,y,heads,alpha,t,seed=None,want=None):
    z=x.clone()
    idx=list(heads)
    a=x.reshape(32,128)[idx].float()
    b=y.reshape(32,128)[idx].float()
    if seed is None:new=blend(a,b,alpha)
    else:
        gen=t.Generator(device=x.device);gen.manual_seed(seed)
        d=t.randn(a.shape,device=x.device,generator=gen,dtype=t.float32)
        new=a+d*(want/(t.linalg.vector_norm(d)+1e-12))
    z.reshape(32,128)[idx]=new.to(x.dtype)
    return z

class Engine(TorchEngine):
    def setup(self):
        self.capture=False;self.patch={};self.saved={};self.handles=[]
        def tap(i,x):
            if not self.capture and i not in self.patch:return None
            require(tuple(x.shape)==(1,1,4096),'SITE_LAYOUT')
            if self.capture:self.saved[i]=x.detach().clone()
            if i not in self.patch:return None
            require(str(i) not in self.applied,'DUP_HOOK')
            z=edit(x.contiguous(),self.patch[i],self.heads,self.alpha,self.t,
                   None if self.seed is None else self.seed+i,self.norms.get(str(i)))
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
            if seed is not None:matchnorm(vals,norms)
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
        parts,tail=self.tokens(c,'OFF',membership(c)['q'])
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
        return dict(top='A' if top==a else 'B' if top==b else '?',id=top,
                    margin=float(l[a]-l[b]),norms=norms,sha=sha_b(l.cpu().numpy().tobytes()))
    def audit_inputs(self):
        self.preflight={};report={}
        require(getattr(self.tok,'is_fast',False),'TOKENIZER_FAST_OFFSETS_REQUIRED')
        for n in TRAIN+TESTSET:
            all_ids={};texts={};offsets={};events={};segments={}
            for r in T+U:
                c=cell(n,r);q=code(n,r)['q']
                parts,tail=self.tokens(c,'OFF',q)
                segments[r]=(parts,tail);all_ids[r]=sum(parts,[])+tail
                bodies=[''.join(map(record,x)) for x in (c['a'],c['b']) if x]
                texts[r]=self.tmpls['OFF'].render(bodies,q)
                enc=self.tok(texts[r],add_special_tokens=False,return_offsets_mapping=True)
                require(list(enc['input_ids'])==all_ids[r],'OFFSET_ENCODING_DRIFT')
                offsets[r]=enc['offset_mapping'];events[r]=next(x for x in c['a']+c['b'] if x[0]=='E10')
            require(len({len(x) for x in all_ids.values()})==1,'GEOMETRY_FAMILY_%d'%n)
            # Same-map plus/minus pairs: check both question roles and both answer maps.
            pairs={}
            for r in ('T+0','T+1','U+0','U+1'):
                peer=other(r,'same')
                try:
                    pairs[r]=audit_lot_pair(texts[r],texts[peer],events[r],events[peer],
                                            all_ids[r],all_ids[peer],offsets[r],offsets[peer])
                except Stop as exc:
                    stop('FAMILY %d ROLE %s: %s'%(n,r,exc))
            report[str(n)]={'token_count':len(all_ids['T+0']),'pairs':pairs,'input_sha':jsha(all_ids)}
            self.preflight[n]=(segments,all_ids)
            say('LOT_PREFLIGHT',n,'length',len(all_ids['T+0']),'changed',[v['changed_count'] for v in pairs.values()])
        return report
    def prepare(self,n):
        states={};caps={};base={}
        segments,inputs=self.preflight[n]
        for r in T+U:
            parts,tail=segments[r]
            states[r]=self.prompt_state(parts,tail)
            m,l,caps[r],v=self.step(states[r],True)
            base[r]=self.readout(l,v)
        return states,caps,base,inputs
    def intervention(self,data,n,r,cond,key,dose,norms):
        states,caps,_,_=data
        a,b=ARMS[key]
        donor=caps[other(r,cond)]
        if key.startswith('relay_'):
            donor=self.relays[(cond,r)]
        patch={i:donor[i] for i in a}
        patch.update({i:caps[r][i] for i in b})
        seed=3700000+n*10000+(T+U).index(r)*1000+300*RANDOM.index(cond) if cond in RANDOM else None
        capture=key=='B18' and dose==100 and cond in MAIN
        _,l,saved,v=self.step(states[r],capture=capture,patch=patch,alpha=dose/100,seed=seed,norms=norms)
        if capture:self.relays[cond,r]=saved
        return self.readout(l,v)

def matchnorm(x,y):
    require(set(x)==set(y) and all(abs(x[k]-v)<=max(.015,.10*v) for k,v in y.items()),'RANDOM_NORM')
def opposite(a):return {'A':'B','B':'A'}[a]
def valid(n,base):return all(base[r]['top']==code(n,r)['gold'] for r in T+U)
MAIN=['same','cross','map']
RANDOM=['random_'+k for k in MAIN]
def conditions(key,dose):
    return MAIN+(['self']+RANDOM if key in PRIMARY and dose==100 else [])
def roles(cond):
    # U has unchanged membership. Reversing its code would change the expected letter.
    return T+U if cond in ('same','self') else T
def fixture(n,r,cond='base',dose=100,style='member',key=''):
    letter=code(n,r)['gold']
    late=key in ('B24','B12') or style=='letter'
    flip=cond in ('same','map' if late else 'cross')
    if style=='null' or key in ('hold_R23','hold_AM24_29') or dose<75:flip=False
    if flip and r in T:letter=opposite(letter)
    norms={str(i):float(cond!='self') for i in sum(ARMS[key],[])} if key else {}
    return dict(top=letter,id=ord(letter),margin=4. if letter=='A' else -4.,sha=sha_s(letter),norms=norms)

def run_arm(e,data,n,key,ls,hs,dose,stage,style):
    b=data[2];values={}
    for cond in conditions(key,dose):
        values[cond]={}
        for r in roles(cond):
            norms=values[cond[7:]][r]['norms'] if cond in RANDOM else None
            values[cond][r]=e.intervention(data,n,r,cond,key,dose,norms) if e else fixture(n,r,cond,dose,style,key)
    return dict(kind='arm',stage=stage,family=n,key=key,sites=ls,dose=dose,base=b,values=values,input_sha=jsha(data[3]))

def validate_row(x,n,k,ls,hs,dose,stage):
    require((x['family'],x['key'],x['sites'],x['dose'],x['stage'])==(n,k,ls,dose,stage),'ARM_SCHEDULE')
    v=x['values'];b=x['base']
    require(set(b)==set(T+U) and set(v)==set(conditions(k,dose)),'CONTROL_COVERAGE')
    for cond,vals in [('base',b)]+list(v.items()):
        require(set(vals)==set(T+U if cond=='base' else roles(cond)),'ROLES')
        for r,z in vals.items():
            require(z['top'] in ('A','B','?') and math.isfinite(z['margin']) and
                set(z['norms'])==set(map(str,ls if cond!='base' else [])) and
                all(math.isfinite(a) and a>=0 for a in z['norms'].values()) and
                re.fullmatch('[a-f0-9]{64}',z['sha']),'READOUT')
            if cond=='self':require(z['sha']==b[r]['sha'] and not any(z['norms'].values()),'SELF_REPLAY')
            if k=='hold_R23':require(z['sha']==b[r]['sha'],'RESIDUAL_RESET')
            if cond in RANDOM:matchnorm(z['norms'],v[cond[7:]][r]['norms'])

def score(rows):
    good=[x for x in rows if valid(x['family'],x['base'])]
    out=dict(eligible=[x['family'] for x in good],membership=[],letter=[],side_damage=[],contrasts={})
    for x in rows:
        if any(x['values']['same'][r]['top']!=x['base'][r]['top'] for r in U):out['side_damage'].append(x['family'])
    for cond in rows[0]['values']:
        if cond=='self':continue
        delta=[];flips=unknown=0;complete=[]
        for x in good:
            count=0
            for r in T:
                ref=x['base'][r];z=x['values'][cond][r]
                count+=int(z['top']==opposite(ref['top']))
                unknown+=int(z['top']=='?')
                delta.append((ref['margin']-z['margin'])*(1 if ref['top']=='A' else -1))
            flips+=count
            if count==4:complete.append(x['family'])
        out['contrasts'][cond]=dict(flips=flips,total=len(delta),other=unknown,complete=complete,
            median_margin_shift=round(statistics.median(delta),5) if delta else None)
    for x in good:
        for label,swap in [('membership','cross'),('letter','map')]:
            if all(x['values'][c][r]['top']==(opposite(x['base'][r]['top']) if c in ('same',swap) else x['base'][r]['top'])
                   for c in MAIN for r in T):out[label].append(x['family'])
    return out

def decide(screen):
    p=[screen[k] for k in PRIMARY]
    joint=sorted(set(p[0]['membership']) & set(p[1]['letter']) & set(p[2]['letter']))
    if any(len(z['eligible'])<4 for z in p):label='BASELINE_INCOMPLETE'
    elif any(z['side_damage'] for z in p):label='SIDE_DAMAGE'
    elif any(z['contrasts'][c]['flips']>1 or z['contrasts'][c]['other'] for z in p for c in RANDOM):label='RANDOM_NOT_SEPARATED'
    elif len(joint)>=3:label='EARLY_MEMBERSHIP_LATE_LETTER_PILOT'
    elif len(p[0]['membership'])>=3:label='EARLY_ONLY_OR_MIXED'
    elif len(p[0]['letter'])>=3:label='EARLY_LETTER_PATTERN'
    else:label='NO_CLEAR_PATTERN'
    return dict(label=label,joint=joint,blocks={k:{a:screen[k][a] for a in ('eligible','membership','letter','side_damage')} for k in PRIMARY})

def paired(rows,early):
    # Compare the same recipient and contrast. Positive = stronger movement away from baseline.
    report={}
    for c in MAIN:
        lost=gained=unchanged_flip=0;diff=[]
        for x,y in zip(rows,early):
            require(x['family']==y['family'],'PAIR')
            if not valid(x['family'],x['base']):continue
            for r in T:
                b=x['base'][r]['top'];a=y['values'][c][r];z=x['values'][c][r]
                lost+=int(a['top']==opposite(b) and z['top']==b)
                gained+=int(a['top']==b and z['top']==opposite(b))
                unchanged_flip+=int(a['top']==z['top']==opposite(b))
                diff.append((a['margin']-z['margin'])*(1 if b=='A' else -1))
        report[c]=dict(returned_to_base=lost,additional_flips=gained,retained_flips=unchanged_flip,
                       median_extra_shift=round(statistics.median(diff),5) if diff else None)
    return report

def experiment(get,freeze):
    groups={}
    for n in TESTSET:
        for k,(a,b) in ARMS.items():
            for dose in DOSES if k=='B18' else [100]:
                name=k if dose==100 else k+'_'+str(dose)
                stage='PRIMARY' if k in PRIMARY and dose==100 else 'EXPLORATORY'
                groups.setdefault(name,[]).append(get(n,k,a+b,None,dose,stage))
    s={k:score(v) for k,v in groups.items()}
    for k,v in groups.items():
        if k!='B18':s[k]['vs_B18']=paired(v,groups['B18'])
    d=dict(fixed=PRIMARY,families=TESTSET,selection=False)
    freeze(d,s)
    v=decide(s)
    return d,s,v,v['label']

def evaluate(rows,mode):
    require(mode in ('GPU','SIMULATION'),'MODE')
    idx=0;prev=None;refs={}
    def get(n,k,ls,hs,dose,stage):
        nonlocal idx,prev
        require(idx<len(rows),'MISSING_ROW')
        x=rows[idx]
        require(x['seq']==idx and x['prev']==prev and x['hash']==jsha({a:b for a,b in x.items() if a!='hash'}),'CHAIN')
        validate_row(x,n,k,ls,hs,dose,stage)
        sig=jsha([x['base'],x['input_sha']]);require(refs.setdefault(n,sig)==sig,'BASE_MISMATCH')
        prev=x['hash'];idx+=1
        return x
    d,s,v,l=experiment(get,lambda *_:None)
    require(idx==len(rows),'EXTRA_ROWS')
    return dict(mode=mode,label=l if mode=='GPU' else 'SIMULATION_ONLY',synthetic_label=l if mode!='GPU' else None,
                discovery=d,screen=s,validation=v,completed=idx,scope='OFF, last token, forced diagnostic donor; no natural error rescue')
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
            e=Engine(R);e.load_tokenizer()
            put(d/'token_preflight.json',e.audit_inputs())
            say('GATE G0_LOT_FIELD_OFFSETS PASS')
            e.load_weights();e.setup()
            e.deadline=time.monotonic()+CFG['time_cap_after_load_s']
            ids=[e.enc(z) for z in 'AB'];require(all(len(z)==1 for z in ids) and ids[0]!=ids[1],'LABEL_TOKEN')
            e.letters=[z[0] for z in ids];facts['letters']=e.letters
        from contextlib import nullcontext
        with e.t.inference_mode() if e else nullcontext():
            if e:put(d/'a0_gate.json',e.native_audit(cell(TESTSET[0],'T+0')))
            def get(n,k,ls,hs,dose,stage):
                if n not in data:
                    data.clear()
                    if e:e.relays={}
                    data[n]=e.prepare(n) if e else (None,None,{r:fixture(n,r) for r in T+U},{})
                    inputs[str(n)]=data[n][3]
                    say('REFERENCE',n,valid(n,data[n][2]))
                x=run_arm(e,data[n],n,k,ls,hs,dose,stage,'member')
                validate_row(x,n,k,ls,hs,dose,stage);emit(x);return x
            def freeze(discovery,screen):
                put(d/'discovery_frozen.json',discovery);put(d/'screen.json',screen)
                say('FIXED',cjson(discovery));data.clear()
            _,_,v,_=experiment(get,freeze)
            if v:put(d/'validation.json',v)
            put(d/'input_ids.json',inputs)
            rep=evaluate(rows,mode)
            if e:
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
    require(canonical_source_sha((d/'DRA_37_T4.py').read_text())==SOURCE_SHA256,'ARCHIVED_SOURCE')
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
        require(set(audit)==set(map(str,TRAIN+TESTSET)),'PREFLIGHT_COVERAGE')
        for r in load_rows(d):
            n=str(r['family']);require(jsha(inputs[n])==r['input_sha']==audit[n]['input_sha'],'INPUT_SHA')
    return rep

def short_report(report):
    lines=['DRA37 '+report['mode']+' | '+report['label']]
    if report['mode']!='GPU':lines.append('YAPAY VERİ. Bu tablo model sonucu değildir.')
    lines+=['Ortak örüntü gösteren aileler: '+str(report['validation']['joint']),
            'Her sayı, geçerli ailelerde cevabın diğer harfe döndüğü yön sayısıdır.',
            'SAME: üyelik değişir. CROSS: üyelik ve kod değişir. MAP: yalnız kod değişir.',
            'Üyelik örüntüsü SAME ve CROSS, harf örüntüsü SAME ve MAP dönüşü gerektirir.',
            'Son iki sütun CROSS için B18 ile eşleştirilmiştir. ? çıktılar dönüş sayılmaz.',
            'Kol                 Toplam SAME CROSS MAP YanEtki(aile) GeriDönen EkDönüş']
    for k,z in report['screen'].items():
        c=z['contrasts'];pair=z.get('vs_B18',{}).get('cross',{})
        lines.append('%-20s %5d %4d %5d %3d %13d %9s %7s'%(k,c['same']['total'],
            c['same']['flips'],c['cross']['flips'],c['map']['flips'],len(z['side_damage']),
            pair.get('returned_to_base','-'),pair.get('additional_flips','-')))
    lines+=['B18, B24 ve B12 tam doz ana testtir. Diğer kollar keşif amaçlıdır.',
            'hold = B18 uygulanırken belirtilen çıkışı alıcının ilk değerine sabitle.',
            'relay = B18 altındaki ara çıktıları temiz alıcıda tek başına oynat.',
            'A dikkat, M MLP, R katman sonu. Katmanlar sıfırdan başlar.',
            'Bu ölçüm kendiliğinden hata düzeltmeyi veya genel anlam aktarımını göstermez.']
    return '\n'.join(lines)+'\n'

def launch_run(run):
    d=run.dir;mode=run.mode;err=None;child=None
    try:
        drive_preflight(run)
        require(run.src_text and canonical_source_sha(run.src_text)==SOURCE_SHA256,'SOURCE_MISMATCH: paste whole unchanged file')
        exe=d/'DRA_37_T4.py';write_new(exe,run.src_text)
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
    require(canonical_source_sha(src)==SOURCE_SHA256,'SOURCE_SELF')
    checks()
    def bad(fn):
        try:fn()
        except (Stop,KeyError,IndexError,ValueError):return
        stop('UNDETECTED_FAULT')
    import copy
    for style,want in [('member','EARLY_MEMBERSHIP_LATE_LETTER_PILOT'),('letter','EARLY_LETTER_PATTERN'),('null','NO_CLEAR_PATTERN')]:
        rows=[]
        def get(n,k,ls,hs,dose,stage):
            data=(None,None,{r:fixture(n,r) for r in T+U},{})
            x=run_arm(None,data,n,k,ls,hs,dose,stage,style)
            x.update(seq=len(rows),prev=rows[-1]['hash'] if rows else None);x['hash']=jsha(x);rows.append(x)
            return x
        d,s,v,l=experiment(get,lambda *_:None)
        require(l==want and evaluate(rows,'SIMULATION')['synthetic_label']==want,'FIXTURE '+l)
        if style=='member':
            require(s['hold_AM24_29']['vs_B18']['cross']['returned_to_base']==16 and s['relay_AM']['membership']==TESTSET,'PATH')
            require(not s['B18_50']['membership'] and s['B18_75']['membership']==TESTSET,'DOSE')
            for key,val,reason in [('side_damage',[8],'SIDE_DAMAGE'),('eligible',[],'BASELINE_INCOMPLETE')]:
                z=copy.deepcopy(s);z['B18'][key]=val;require(decide(z)['label']==reason,reason)
            z=copy.deepcopy(s);z['B24']['contrasts']['random_map']['flips']=2
            require(decide(z)['label']=='RANDOM_NOT_SEPARATED','RANDOM')
            z=copy.deepcopy(s);z['B18']['membership']=[8,9,10];z['B12']['letter']=[9,10,11]
            require(decide(z)['label']=='EARLY_ONLY_OR_MIXED','JOINT')
        bad(lambda:evaluate(rows[:-1],'SIMULATION'))
        rows[0]['key']='corrupt';bad(lambda:evaluate(rows,'SIMULATION'))
    # Regression of real ONE_LOT_TOKEN stop: two changed digits are valid,
    # extra changes outside E10 or position drift are invalid.
    e1=('E10','DEV-123','L-47','A','FAILED')
    e2=('E10','DEV-123','L-91','A','FAILED')
    a='START '+record(e1)+'END'
    b='START '+record(e2)+'END'
    off=[(i,i+1) for i in range(len(a))]
    ids_a=list(map(ord,a));ids_b=list(map(ord,b))
    require(audit_lot_pair(a,b,e1,e2,ids_a,ids_b,off,off)['changed_count']==2,'TWO_DIGIT_REGRESSION')
    e3=('E10','DEV-123','L-48','A','FAILED');c='START '+record(e3)+'END'
    require(audit_lot_pair(a,c,e1,e3,ids_a,list(map(ord,c)),off,off)['changed_count']==1,'ONE_DIGIT_REGRESSION')
    leaked=ids_b[:];leaked[0]+=1
    bad(lambda:audit_lot_pair(a,b,e1,e2,ids_a,leaked,off,off))
    bad(lambda:audit_lot_pair(a,b+'!',e1,e2,ids_a,ids_b,off,off))
    bad(lambda:audit_lot_pair(a,b,e1,e2,ids_a,ids_b[:-1],off,off[:-1]))
    bad(lambda:audit_lot_pair(a,b,e1,e2,ids_a,ids_a,off,off))
    bad(lambda:matchnorm({'1':1},{'1':2}))
    require(blend(0.,4.,.25)==1.,'INTERPOLATION')
    say('CPU SELFTEST PASS | joint / letter / null / clamp / relay / dose / harm / random / missing / tamper / E10 1-or-2 token regression')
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
