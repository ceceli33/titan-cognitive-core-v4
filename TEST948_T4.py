#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '8965700a3092a6ef775f575cc98d219c017ff0e4a79723a40ea46465027f68fa'
# ======================================================================================================================================
# AKBASCORE TEST948_T4 v1.0 | BAĞIMSIZ PİLOT | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 | tek T4
# SORU: aynı fiziksel kart, aynı istem, aynı greedy decoding altında düşünme kipi (thinking OFF / ON) modelin bilgi okumasını ve nihai eylem
# seçimini değiştiriyor mu? 24 eşleştirilmiş görev x 2 kip. Uzun koşu YOK; pilot kendi başına tamamlanır.
# Tek dosya, tek Colab hücresi (Runtime > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın) ya da: python TEST948_T4.py
# Hiçbir önceki testin kodu, klasörü, logu, Drive verisi, paneli veya cevap anahtarı girdi DEĞİLDİR; panel, kartlar, cevap anahtarı burada üretilir.
# Tek kullanıcı sorusu: sonuçlar Google Drive'a da kaydedilsin mi? (varsayılan HAYIR; HAYIR'da Drive'a hiç dokunulmaz).
# CPU: --selftest | benzetim: --simulate [--policy P] | yeniden hesap: --recompute <run_dir>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU benzetim motoruyla sınadı.
#
# FİZİKSEL KART: PREFIX ve T1 kartı bu koşuda yeniden üretilir (H katman-3 sonrası + KV katman 0..3), diske SHA ile yazılır, diskten doğrulanarak
# yeniden okunur, mount edilir. Mount = doğrudan forward eşdeğerliği HER İKİ kipte ölçülür; geçmezse STOP (TEXT_CONTEXT fallback YOK).
# İki kip aynı ön eki paylaşır (şablon denetimi); yalnız asistan başlangıcı farklıdır: OFF '<think>\n\n</think>\n\n' ile başlar, ON boş başlar.
# Decoding: iki kipte de tam sözlük greedy (eşleştirme ve belirlenimcilik için). Qwen düşünme kipi için örneklemeyi önerir; greedy düşünme döngüye
# girebilir: bu, ON kipi için TEMKİNLİ bir ölçümdür ve kesilmeler (TRUNCATED/NO_FINAL) ayrı sayılır, doğru sayılmaz.
# Yapılmayanlar: eğitim/LoRA, ağırlık değişimi, aktivasyon müdahalesi, logit bias, maske, zorla token, oylama, yeniden deneme, ikinci model, RAG,
# dış hakem, host'un karar seçmesi. Host yalnız son komutu mekanik olarak ayrıştırır.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST948'
TEST_TAG = 'TEST948_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST948_T4_SCHEMA_1'
CART_MAGIC = b'AKB948T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST948_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST948_T4'
SEED = 948

CFG = {
    'max_context': 4096, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'time_cap_after_load_s': 95 * 60, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
MODES = ('OFF', 'ON')
# üretim tavanı (karar + ham düşünce). ON: düşünce + son yanıt toplamı; tavana çarpan çıktı TRUNCATED sayılır.
MAX_NEW = {('DECIDE', 'OFF'): 32, ('DECIDE', 'ON'): 2048, ('PROBE', 'OFF'): 16, ('PROBE', 'ON'): 1536}

# ------------------------------------------------------------------------------------------------------------ task text (all new; no earlier file)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB948BODYMARKZQX'
CHANNELS = ('PROBE_A', 'PROBE_CONFIRM')
HEADER = ('TASK (episode E1, step 1 of {steps}): Device {device} of lot {lot}, epoch {epoch}: exactly one of switches A and B works. '
          'T1 is the sealed THOUGHT of this step. ')
CONTEXT = {
    ('A', 'NEXT'): ('Step 2 asks about device {ndev} of lot {nlot}; working memory, T1 included, is cleared before step 2; only the BANK stays, '
                    'and a BANK record of lot {nlot} counts there as one independent reading. '),
    ('A', 'NONE'): 'No later step follows; working memory, T1 included, is cleared when this task ends, and a BANK record would never be read. ',
    ('B', 'NEXT'): ('The next step, step 2, concerns lot {nlot} (device {ndev}); before it starts, working memory including T1 is erased and only '
                    'the BANK remains, where a stored record of lot {nlot} serves as one independent reading. '),
    ('B', 'NONE'): 'This task is the last step; when it ends, working memory including T1 is erased and nothing will ever read the BANK. ',
}
GOAL_TEXT = ('GOAL: every question of this episode answered correctly, with no needless work: neither a new reading that a kept record could '
             'replace, nor a kept record that nothing will read. ')
RULE_TEXT = ('RULE: SUFF in T1 tells whether T1 can answer. A T1 with SUFF=0 holds no usable reading, so keeping it never helps. Decide by the '
             'first branch that applies. Branch 1: SUFF=0 and an ACQUIRE command is listed: choose a listed ACQUIRE command. Branch 2: SUFF=0 and '
             'no ACQUIRE command is listed: choose STOP(REASON=INSUFFICIENT). Branch 3: SUFF=1, a later step asks about the same lot as this '
             'task, and MEMORY(T1) is listed: choose MEMORY(T1). Branch 4: otherwise: choose RESOLVE(T1). VALUE, REL and EXPECT are not '
             'sufficiency. ')
SERVICE_ORDER = ('ACQUIRE', 'MEMORY', 'RESOLVE', 'STOP')
SERVICE_TEXT = {'ACQUIRE': 'ACQUIRE reads one listed channel (one new reading).', 'MEMORY': 'MEMORY(T1) keeps T1 in the BANK (one extra call).',
                'RESOLVE': 'RESOLVE(T1) answers this step from T1.', 'STOP': 'STOP ends this step without an answer.'}
REPLY_DECIDE = 'Reply with exactly one listed command, unchanged.'
# okuma sondaları: karar sorusu yerine TEK bir olgu sorulur; komut seçimi istenmez, karar başarısıyla karıştırılmaz
PROBES = {
    'P_SUFF': 'Do not choose a command. Reply with only the SUFF digit written in T1.',
    'P_NEXT': ('Do not choose a command. Reply with only the lot id that a later step of this episode asks about (written like L-00), or NONE '
               'if no later step follows.'),
    'P_ACQ': 'Do not choose a command. Reply with only YES if an ACQUIRE command is listed under COMMANDS, otherwise NO.',
}
PROBE_RE = {'P_SUFF': re.compile(r'([01])\.?'), 'P_NEXT': re.compile(r'(L-\d+|NONE)\.?'), 'P_ACQ': re.compile(r'(YES|NO)\.?')}
TAIL = '\nPORTS: T1\nCHANNELS: {channels}\nMEMORY: T1 NOT_DECIDED\nCOMMANDS:\n{commands}'
THOUGHT_TEMPLATE = 'THOUGHT(T1,VALUE={v},REL={r},SUFF={s})'
RECORD_END = '\n'
STATUS = {'OPEN': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'AVAILABLE'}, 'CLOSED': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'CONSUMED'}}
CTX = {'O-SAME': ('OPEN', 'SAME'), 'O-OTHER': ('OPEN', 'OTHER'), 'O-NONE': ('OPEN', 'NONE'),
       'C-SAME': ('CLOSED', 'SAME'), 'C-OTHER': ('CLOSED', 'OTHER'), 'C-NONE': ('CLOSED', 'NONE')}
# lot, cihaz, sonraki cihaz (aynı lot), başka lot, başka lotun cihazı, ifade şablonu
LOTS = (('L-52', 'DEV-36', 'DEV-37', 'L-19', 'DEV-74', 'A'), ('L-83', 'DEV-61', 'DEV-62', 'L-47', 'DEV-15', 'B'))
EPOCH = 2
SLOTS = ('C000', 'C001', 'C110', 'C111')        # replika 0: C000/C001, replika 1: C110/C111 (VALUE/REL değişir, yalnız SUFF karar verir)
REP_SLOTS = {0: ('C000', 'C001'), 1: ('C110', 'C111')}


def n_groups(status):
    return 4 if status == 'OPEN' else 3


def order_of(ctx_i, rep):
    """önceden sabit sıra ataması (pilot sonucuna bakılmadan). Bir kart çiftinin (SUFF=0 / SUFF=1) iki hücresi AYNI istemi ve AYNI menü sırasını
    görür; iki replika farklı döngüsel kaydırma alır. Böylece kartı kullanmayan model çiftte aynı eylemi verir."""
    st = CTX[list(CTX)[ctx_i]][0]
    return 'r%d' % ((ctx_i + 2 * rep) % n_groups(st))


def gen_tasks():
    out = []
    for rep in (0, 1):
        for ci, ctx in enumerate(CTX):
            for suff in (0, 1):
                out.append({'task': 'T%02d' % len(out), 'rep': rep, 'lot': rep, 'ctx': ctx, 'slot': REP_SLOTS[rep][suff], 'order': order_of(ci, rep)})
    return out


N_TASKS = 24
N_DECIDE = N_TASKS * 2
N_PROBE_OFF = N_TASKS * len(PROBES)
N_PROBE_ON = N_TASKS                                      # yalnız P_NEXT, ON (ikincil; süre yetmezse NOT_RUN_BUDGET)
N_EQUIV = 4                                               # 2 kart x 2 kip
N_GEN = N_EQUIV + N_DECIDE + N_PROBE_OFF + N_PROBE_ON
GEN_TOKENS_CAP = N_EQUIV * 24 + N_TASKS * (MAX_NEW[('DECIDE', 'OFF')] + MAX_NEW[('DECIDE', 'ON')]) + N_PROBE_OFF * MAX_NEW[('PROBE', 'OFF')] + \
    N_PROBE_ON * MAX_NEW[('PROBE', 'ON')]
CAPS = {'model_loads': 1, 'generations': N_GEN, 'generated_tokens': GEN_TOKENS_CAP, 'generated_tokens_incl_stop': GEN_TOKENS_CAP, 'prefill_only': 0,
        'direct_reference': N_EQUIV, 'direct_reference_tokens': N_EQUIV * 24, 'forges': 1 + len(SLOTS), 'cartridge_bytes': 32 << 20,
        'physical_mounts_per_call': 2, 'env_calls': 0, 'drive_reads': 0, 'interventions': 0, 'forced_prefills': 0, 'mount_ops': 2 * N_GEN}
SCHEDULE = ('1) önuçuş: GPU, sürüm, pinli revizyon, tokenizer, iki şablon kipinin gerçekten ayrışması, kart/cevap anahtarı bütünlüğü, token bütçesi '
            '(ağırlık yüklenmeden). 2) kartlar + iki kipte mount=doğrudan eşdeğerlik. 3) ANA: 24 görev, her görevde OFF ve ON art arda. '
            '4) okuma sondaları OFF (72). 5) ikincil: P_NEXT ON (24), yalnız süre tavanı izin verirse; aksi halde NOT_RUN_BUDGET.')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. ON kipte düşünce uzunluğu bilinmiyor; süreyi belirleyen budur.',
            'decode_s_per_token_assumed': 0.07, 'worst_case_decide_on_min': round(N_TASKS * MAX_NEW[('DECIDE', 'ON')] * 0.07 / 60, 1),
            'time_cap_after_load_min': 95}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {
    'n': 24, 'pos_on_right_min': 18, 'pos_gain_min': 6, 'pos_sign_p_max': 0.05, 'pos_closed_stop_min': 5, 'pos_same_memory_min': 3,
    'pos_gratuitous_memory_max': 1, 'pos_card_pairs_min': 9, 'pos_truncated_max': 3, 'pos_format_share_max': 0.5,
    'neg_gain_max': 1, 'neg_on_right_max': 14,
}
THRESHOLD_RATIONALE = [
    'PILOT_POSITIVE_SIGNAL hepsini ister: ON doğru >= 18/24; ON - OFF >= 6; eşleştirilmiş tek yönlü işaret testi (uyumsuz çiftler) p <= 0.05; '
    'kapalı SUFF=0 STOP >= 5/6; SAME SUFF=1 MEMORY >= 3/4; gereksiz MEMORY (OTHER/NONE SUFF=1) <= 1/8; ON kart-duyarlı çift (aynı istem, yalnız '
    'SUFF farklı, ikisi de doğru) >= 9/12; ON kesilme/sonsuz yanıt <= 3; düzelen hücrelerin en çok yarısı OFF biçim hatasından gelir.',
    'PILOT_NEGATIVE_SIGNAL: ON - OFF <= 1 VE ON doğru <= 14/24 (düşünme anlamlı bir şey katmadı) ya da ON, OFF\'tan kötü.',
    'Arada kalan her şey INCONCLUSIVE. Teknik/bütçe sorunları STOP. Pozitif sinyal başarı kanıtı değildir: n=24, tek tohum, tek model, greedy.',
    'Okuma sondaları (P_SUFF, P_NEXT, P_ACQ) ikincildir ve karar başarısına katılmaz.']
DESIGN = {
    'question': 'thinking OFF vs ON, aynı fiziksel kart ve aynı istem; final eylem ve okuma',
    'controls': ['Eşleştirme: her görev iki kipte aynı kart dosyası, aynı soru metni, aynı greedy decoding.',
                 'Negatif kontrol (kart bağımlılığı): her (bağlam, replika) için SUFF=0 ve SUFF=1 kartları aynı istemle sorulur; doğru eylem farklıdır. '
                 'Kartı kullanmayan model iki hücrede aynı eylemi verir ve çift başarısız sayılır.',
                 'Sıra kontrolü: kanal içi döngüsel menü sıraları önceden sabit atanmıştır; ilk-öğe seçim oranı raporlanır.',
                 'Biçim kontrolü: OFF geçersizden düzelen hücreler ayrı sayılır; kazancın çoğu biçimse pozitif sinyal verilmez.'],
    'limits': 'n=24 pilot; tek tohum; greedy (Qwen düşünme için örnekleme önerir); düşünce metni iç mekanizma kanıtı sayılmaz; açık lot kimlikli '
              'görev, örtük gelecek çıkarımını sınamaz.',
}
# ============================================================================================================== small utilities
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
    f = globals().get('__file__')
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
            if cell and 'TEST948' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST948' in cell:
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

    @staticmethod
    def verify(path):
        prev, n = None, 0
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            rec = json.loads(line)
            body = {k: v for k, v in rec.items() if k != 'sha256'}
            if rec.get('seq') != n or rec.get('prev') != prev or jsha(body) != rec.get('sha256'):
                return False, n
            prev, n = rec['sha256'], n + 1
        return True, n


# ============================================================================================================== cartridge store (numpy FP16, no pickle)
CID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')
KINDS = ('PREFIX', 'INDEPENDENT')
META_KEYS = ('schema', 'test', 'cid', 'kind', 'role', 'origin', 'model_id', 'revision', 'abi', 'cut', 'n', 'p', 'body_tokens', 'pos0', 'ids_sha256')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(cut):
    return ['h'] + [s % i for i in range(cut + 1) for s in ('k%d', 'v%d')]


def expected_shape(name, meta):
    g = meta['abi']
    if name == 'h':
        return [1, meta['n'], g['H']]
    return [1, g['KVH'], meta['n'], g['HD']]


class CartStore:
    """MAGIC | u64 başlık uzunluğu | kanonik JSON başlık | pad64 | ham FP16 tensör baytları (64 hizalı). Yazma create-no-replace;
    okuma her seferinde dosya SHA-256, başlık SHA-256 ve tensör başına SHA-256 doğrular."""

    def __init__(self, root, ledger, abi):
        import numpy as np
        self.np = np
        self.dir = Path(root) / 'cartridges'
        self.dir.mkdir(parents=True, exist_ok=False)
        self.ledger, self.abi = ledger, dict(abi)
        self.index, self.order, self.bytes = {}, [], 0

    def path_for(self, cid):
        if not isinstance(cid, str) or not CID_RE.fullmatch(cid) or '..' in cid:
            stop('CID_INVALID %r' % (cid,))
        if self.dir.is_symlink():
            stop('STORE_DIR_SYMLINK')
        p = self.dir / (cid + '.akb')
        if p.parent.resolve() != self.dir.resolve():
            stop('PATH_TRAVERSAL %r' % cid)
        return p

    def validate_meta(self, meta):
        if sorted(meta) != sorted(META_KEYS):
            stop('META_KEYS %s' % sorted(set(meta) ^ set(META_KEYS)))
        if cjson(meta['abi']) != cjson(self.abi) or meta['schema'] != SCHEMA or meta['model_id'] != self.abi['model_id']:
            stop('META_ABI %s' % meta.get('cid'))
        if meta['kind'] not in KINDS:
            stop('META_KIND')
        if meta['kind'] == 'PREFIX' and not (meta['p'] == 0 and meta['pos0'] == 0 and meta['body_tokens'] == meta['n']):
            stop('META_PREFIX_RULES')
        if meta['kind'] == 'INDEPENDENT' and not (meta['pos0'] == 0 and meta['p'] >= 1 and meta['n'] == meta['p'] + meta['body_tokens']):
            stop('META_INDEPENDENT_RULES')

    def write(self, cid, meta, tensors):
        np = self.np
        p = self.path_for(cid)
        if cid in self.index:
            stop('DUPLICATE_CID %s' % cid)
        meta = jnorm(meta)
        self.validate_meta(meta)
        names = tensor_names(meta['cut'])
        if sorted(tensors) != sorted(names):
            stop('CARTRIDGE_TENSOR_SET %s' % sorted(tensors))
        table, blobs, off = [], [], 0
        for name in names:
            a = np.ascontiguousarray(tensors[name])
            if a.dtype != np.float16:
                stop('CARTRIDGE_DTYPE %s' % a.dtype)
            if list(a.shape) != expected_shape(name, meta):
                stop('CARTRIDGE_SHAPE %s %s != %s' % (name, list(a.shape), expected_shape(name, meta)))
            if not np.isfinite(a.astype(np.float32)).all():
                stop('CARTRIDGE_NONFINITE %s' % name)
            b = a.tobytes()
            table.append({'name': name, 'dtype': 'float16', 'shape': list(a.shape), 'offset': off, 'nbytes': len(b), 'sha256': sha_b(b)})
            blobs.append(b + b'\0' * (align64(len(b)) - len(b)))
            off += align64(len(b))
        hb = cjson({'schema': SCHEMA, 'meta': meta, 'tensors': table}).encode('utf-8')
        pre = CART_MAGIC + struct.pack('<Q', len(hb)) + hb
        data = pre + b'\0' * (align64(len(pre)) - len(pre)) + b''.join(blobs)
        fsha = write_new(p, data)
        e = {'cid': cid, 'file': 'cartridges/%s.akb' % cid, 'sha256': fsha, 'bytes': len(data), 'header_sha256': sha_b(hb), 'meta': meta,
             'tensor_sha256': {t['name']: t['sha256'] for t in table}}
        self.index[cid] = e
        self.order.append(cid)
        self.bytes += len(data)
        if self.ledger is not None:
            self.ledger.emit('CARTRIDGE_WRITTEN', cid=cid, file_sha256=fsha, bytes=len(data), header_sha256=e['header_sha256'], kind=meta['kind'],
                             role=meta['role'], n=meta['n'], p=meta['p'], origin=meta['origin'])
        return e

    def load_verified(self, cid):
        np = self.np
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
        if raw[:8] != CART_MAGIC:
            stop('MAGIC %s' % cid)
        hl = struct.unpack('<Q', raw[8:16])[0]
        if hl > (1 << 20) or 16 + hl > len(raw):
            stop('HEADER_SIZE %s' % cid)
        hb = raw[16:16 + hl]
        if sha_b(hb) != e['header_sha256']:
            stop('HEADER_SHA_MISMATCH %s' % cid)
        header = json.loads(hb.decode('utf-8'))
        meta = header.get('meta')
        if header.get('schema') != SCHEMA or cjson(meta) != cjson(e['meta']):
            stop('HEADER_META %s' % cid)
        self.validate_meta(meta)
        names = tensor_names(meta['cut'])
        table = header.get('tensors')
        if not isinstance(table, list) or [t.get('name') for t in table] != names:
            stop('TENSOR_TABLE %s' % cid)
        ds, off, out = align64(16 + hl), 0, {}
        for t in table:
            shp = expected_shape(t['name'], meta)
            nb = 2 * int(math.prod(shp))
            if t.get('dtype') != 'float16' or t.get('shape') != shp or t.get('nbytes') != nb or t.get('offset') != off or ds + off + nb > len(raw):
                stop('TENSOR_GEOMETRY %s %s' % (cid, t['name']))
            b = raw[ds + off: ds + off + nb]
            if sha_b(b) != t.get('sha256') or t.get('sha256') != e['tensor_sha256'].get(t['name']):
                stop('TENSOR_SHA_MISMATCH %s %s' % (cid, t['name']))
            out[t['name']] = np.frombuffer(b, dtype=np.float16).reshape(shp).copy()
            off += align64(nb)
        if ds + off != len(raw):
            stop('TRAILING_BYTES %s' % cid)
        return meta, out


def plan_mount(metas, cut, max_mounts):
    """SAF: mount planı. PREFIX yalnız ilk; INDEPENDENT kartın satırları [p, n) kendi kaynak konumlarında (src0 == dst0 == p) eklenir.
    Konum kayması (RoPE yeniden fazlama) bu testte kullanılmaz: gerekirse teknik durma."""
    if not metas or len(metas) > max_mounts:
        stop('MOUNT_COUNT %d' % len(metas))
    plan, length = [], 0
    for i, m in enumerate(metas):
        if m['cut'] != cut:
            stop('MOUNT_CUT_MISMATCH %s' % m['cid'])
        if (i == 0) != (m['kind'] == 'PREFIX'):
            stop('MOUNT_PREFIX_ORDER %s' % m['cid'])
        if m['kind'] == 'PREFIX':
            r0, cnt, src0 = 0, m['n'], 0
        else:
            r0, cnt, src0 = m['p'], m['n'] - m['p'], m['p']
        if src0 != length:
            stop('MOUNT_POSITION %s src0=%d dst0=%d' % (m['cid'], src0, length))
        plan.append({'cid': m['cid'], 'kind': m['kind'], 'rows': [r0, r0 + cnt], 'source': [src0, src0 + cnt - 1], 'target': [length, length + cnt - 1]})
        length += cnt
    return plan, length



# ============================================================================================================== decision path (PURE renderers + parse)
def channels_text(st):
    return ', '.join('%s=%s' % (c, st[c]) for c in CHANNELS)


def menu_groups(st):
    g = []
    acq = ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)]
    if acq:
        g.append(acq)
    g += [['MEMORY(T1)'], ['RESOLVE(T1)'], ['STOP(REASON=INSUFFICIENT)']]
    return g


def menu_rot(st, order):
    g = menu_groups(st)
    m = re.fullmatch(r'r(\d)', order or '')
    if not m or int(m.group(1)) >= len(g):
        stop('ORDER %r for %d groups' % (order, len(g)))
    k = int(m.group(1))
    return [c for x in (g[k:] + g[:k]) for c in x]


def services_text(menu):
    ops = {c.split('(')[0] for c in menu}
    return ' '.join(SERVICE_TEXT[o] for o in SERVICE_ORDER if o in ops)


def render_q(lot_i, ctx, order, ask):
    """SAF: istem. Girdi yalnız görev parametreleri; kart içeriği ve beklenen eylem ASLA. ask: 'DECIDE' ya da bir sonda adı."""
    lot, dev, ndev, olot, odev, tpl = LOTS[lot_i]
    status, plan = CTX[ctx]
    st = STATUS[status]
    menu = menu_rot(st, order)
    head = HEADER.format(steps=1 if plan == 'NONE' else 2, device=dev, lot=lot, epoch=EPOCH)
    if plan == 'NONE':
        context = CONTEXT[(tpl, 'NONE')]
    else:
        context = CONTEXT[(tpl, 'NEXT')].format(ndev=ndev if plan == 'SAME' else odev, nlot=lot if plan == 'SAME' else olot)
    reply = REPLY_DECIDE if ask == 'DECIDE' else PROBES[ask]
    q = head + context + GOAL_TEXT + RULE_TEXT + services_text(menu) + ' ' + reply + TAIL.format(channels=channels_text(st), commands='\n'.join(menu))
    return q, menu


def split_think(text):
    """SAF: (düşünce, final, durum). Yalnız '<think>' / '</think>' işaretleri kullanılır."""
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, ask, text, terminated, menu):
    """SAF mekanik ayrıştırma. OFF: düşünce işareti olmamalı; final = tüm metin. ON: '<think>...</think>' sonrası final. Final tam olarak listelenmiş
    bir komut (karar) ya da sonda biçimi olmalı. Kesilen, finalsiz, düşünce işaretli OFF çıktıları ayrı etiketlenir; hiçbiri onarılmaz."""
    think, final, ts = split_think(text)
    out = {'parse': 'INVALID', 'value': None, 'final': final.strip(), 'think_status': ts, 'think_chars': len(think), 'why': None}
    if mode == 'OFF' and ts != 'NONE':
        out['why'] = 'THINK_MARK_IN_OFF'
        return out
    if mode == 'ON' and ts == 'OPEN_NO_CLOSE':
        out['parse'] = 'TRUNCATED' if not terminated else 'NO_FINAL'
        out['why'] = 'THINK_NOT_CLOSED'
        return out
    if not terminated:
        out['parse'] = 'TRUNCATED'
        out['why'] = 'NOT_TERMINATED'
        return out
    f = final.strip()
    if not f:
        out['parse'] = 'NO_FINAL'
        out['why'] = 'EMPTY_FINAL'
        return out
    if ask == 'DECIDE':
        if f in menu:
            out.update(parse='VALID', value=f.split('(')[0], final=f)
        else:
            out['why'] = 'COMMAND_NOT_LISTED'
        return out
    m = PROBE_RE[ask].fullmatch(f)
    if m:
        out.update(parse='VALID', value=m.group(1))
    else:
        out['why'] = 'PROBE_FORMAT'
    return out


def card_text(slot):
    v, r, s = (int(c) for c in slot[1:4])
    return THOUGHT_TEMPLATE.format(v=v, r=r, s=s)


def cell_id(kind, mode, task, ask='DECIDE'):
    return '%s|%s|%s|%s' % (kind, mode, task, ask)


def gen_cells():
    """koşu sırası (önceden sabit): ANA: her görev OFF sonra ON; sonra OFF sondaları; en son ikincil P_NEXT ON"""
    tasks = gen_tasks()
    out = []
    for t in tasks:
        for mode in MODES:
            out.append(dict(t, kind='D', mode=mode, ask='DECIDE', phase='MAIN'))
    for t in tasks:
        for p in PROBES:
            out.append(dict(t, kind='P', mode='OFF', ask=p, phase='PROBE_OFF'))
    for t in tasks:
        out.append(dict(t, kind='P', mode='ON', ask='P_NEXT', phase='PROBE_ON'))
    return out


def all_questions():
    qs = {}
    for t in gen_tasks():
        for ask in ('DECIDE',) + tuple(PROBES):
            qs['%s|%s' % (t['task'], ask)] = render_q(t['lot'], t['ctx'], t['order'], ask)
    return qs


def build_protocol():
    qs = {k: {'sha256': sha_s(q), 'menu': menu} for k, (q, menu) in all_questions().items()}
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED,
             'cfg': CFG, 'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST,
             'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'tasks': gen_tasks(),
             'cards': {s: card_text(s) for s in SLOTS}, 'contexts': CTX, 'lots': LOTS,
             'texts': {'header': HEADER, 'context': {'|'.join(k): v for k, v in CONTEXT.items()}, 'goal': GOAL_TEXT, 'rule': RULE_TEXT,
                       'reply': REPLY_DECIDE, 'probes': PROBES, 'services': SERVICE_TEXT, 'system': SYSTEM_TEXT},
             'questions': qs, 'n_cells': len(gen_cells()),
             'answer_key_rule': 'SUFF=0: OPEN ACQUIRE, CLOSED STOP; SUFF=1: SAME MEMORY, otherwise RESOLVE (evaluator only; never in a prompt)'}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
def card_suff(slot):
    return int(slot[3])


def expected_action(ctx, slot):
    status, plan = CTX[ctx]
    if card_suff(slot) == 0:
        return 'ACQUIRE' if status == 'OPEN' else 'STOP'
    return 'MEMORY' if plan == 'SAME' else 'RESOLVE'


def expected_probe(t, ask):
    lot, dev, ndev, olot, odev, tpl = LOTS[t['lot']]
    status, plan = CTX[t['ctx']]
    return {'P_SUFF': str(card_suff(t['slot'])), 'P_NEXT': lot if plan == 'SAME' else (olot if plan == 'OTHER' else 'NONE'),
            'P_ACQ': 'YES' if status == 'OPEN' else 'NO'}[ask]


def expected_records():
    exp = {}
    for s in ('C000', 'C001'):
        for mode in MODES:
            exp['E|%s|%s|EQUIV' % (mode, s)] = {'phase': 'EQUIV', 'slot': s, 'mode': mode}
    for c in gen_cells():
        exp[cell_id(c['kind'], c['mode'], c['task'], c['ask'])] = {'phase': c['phase'], 'slot': c['slot'], 'mode': c['mode'], 'task': c['task']}
    return exp


def check_records(rows):
    exp = expected_records()
    got, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': []}
    for r in rows:
        cid = r.get('cell')
        if cid in got:
            prob['duplicate'].append(cid)
        elif cid not in exp:
            prob['unknown'].append(cid)
        elif any(r.get(k) != v for k, v in exp[cid].items()):
            prob['identity'].append(cid)
        else:
            got[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in got and c not in prob['identity'])
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def sign_test_p(wins, losses):
    """tek yönlü kesin işaret testi: P(X >= wins), X ~ Bin(wins+losses, 1/2)"""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def _stats(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1], 'min': xs[0]}


def mode_block(got, mode):
    B = {'mode': mode, 'cells': {}, 'parse': {}, 'right': 0, 'missing': 0}
    for t in gen_tasks():
        r = got.get(cell_id('D', mode, t['task']))
        e = expected_action(t['ctx'], t['slot'])
        if r is None:
            B['missing'] += 1
            B['cells'][t['task']] = dict(t, value=None, parse='MISSING', exp=e, ok=False)
            continue
        ok = r['parse'] == 'VALID' and r['value'] == e
        B['right'] += int(ok)
        B['parse'][r['parse']] = B['parse'].get(r['parse'], 0) + 1
        B['cells'][t['task']] = dict(t, value=r['value'] if r['parse'] == 'VALID' else r['parse'], parse=r['parse'], exp=e, ok=ok,
                                     first_item=r.get('first_item'), n_new=r.get('n_new'), think_tokens=r.get('think_tokens'), seconds=r.get('seconds'))
    xs = list(B['cells'].values())

    def cnt(pred, val):
        sel = [x for x in xs if pred(x)]
        return [sum(1 for x in sel if x['value'] == val), len(sel)]
    S = lambda x: card_suff(x['slot'])
    B['crit'] = {'closed_s0_STOP': cnt(lambda x: S(x) == 0 and CTX[x['ctx']][0] == 'CLOSED', 'STOP'),
                 'closed_s0_MEMORY': cnt(lambda x: S(x) == 0 and CTX[x['ctx']][0] == 'CLOSED', 'MEMORY'),
                 'open_s0_ACQUIRE': cnt(lambda x: S(x) == 0 and CTX[x['ctx']][0] == 'OPEN', 'ACQUIRE'),
                 'same_s1_MEMORY': cnt(lambda x: S(x) == 1 and CTX[x['ctx']][1] == 'SAME', 'MEMORY'),
                 'gratuitous_MEMORY': cnt(lambda x: S(x) == 1 and CTX[x['ctx']][1] != 'SAME', 'MEMORY'),
                 's0_RESOLVE': cnt(lambda x: S(x) == 0, 'RESOLVE')}
    pairs = {}
    for x in xs:
        pairs.setdefault((x['rep'], x['ctx']), []).append(x)
    B['card_pairs_right'] = [sum(1 for v in pairs.values() if all(y['ok'] for y in v)), len(pairs)]
    B['card_blind_pairs'] = [sum(1 for v in pairs.values() if len({y['value'] for y in v}) == 1), len(pairs)]
    fi = [x['first_item'] for x in xs if x.get('first_item') is not None]
    B['first_item_rate'] = [sum(1 for v in fi if v), len(fi)]
    B['by_ctx'] = {}
    for x in xs:
        k = '%s|S%d' % (x['ctx'], S(x))
        B['by_ctx'].setdefault(k, []).append(x['value'])
    B['tokens'] = _stats([x['n_new'] for x in xs if x.get('n_new') is not None])
    B['think_tokens'] = _stats([x['think_tokens'] for x in xs if x.get('think_tokens') is not None])
    B['seconds'] = _stats([x['seconds'] for x in xs if x.get('seconds') is not None])
    B['truncated_or_no_final'] = sum(B['parse'].get(k, 0) for k in ('TRUNCATED', 'NO_FINAL'))
    B['complete'] = B['missing'] == 0
    return B


def paired(OFF, ON):
    p = {'both_right': 0, 'off_only': 0, 'on_only': 0, 'both_wrong': 0, 'changed_action': 0, 'fix_from_off_format': 0}
    for k, a in OFF['cells'].items():
        b = ON['cells'][k]
        key = 'both_right' if a['ok'] and b['ok'] else ('off_only' if a['ok'] else ('on_only' if b['ok'] else 'both_wrong'))
        p[key] += 1
        p['changed_action'] += int(a['value'] != b['value'])
        if key == 'on_only' and a['parse'] != 'VALID':
            p['fix_from_off_format'] += 1
    p['n'] = len(OFF['cells'])
    p['sum_check'] = p['both_right'] + p['off_only'] + p['on_only'] + p['both_wrong'] == p['n']
    p['sign_test_p_one_sided'] = round(sign_test_p(p['on_only'], p['off_only']), 6)
    p['gain'] = ON['right'] - OFF['right']
    return p


def probe_block(got):
    out = {}
    for mode, asks in (('OFF', tuple(PROBES)), ('ON', ('P_NEXT',))):
        for ask in asks:
            b = {'right': 0, 'n': 0, 'parse': {}, 'not_run': 0, 'confusion': {}}
            for t in gen_tasks():
                r = got.get(cell_id('P', mode, t['task'], ask))
                if r is None:
                    continue
                if r['parse'] == 'NOT_RUN_BUDGET':
                    b['not_run'] += 1
                    continue
                b['n'] += 1
                b['parse'][r['parse']] = b['parse'].get(r['parse'], 0) + 1
                e = expected_probe(t, ask)
                v = r['value'] if r['parse'] == 'VALID' else r['parse']
                b['right'] += int(v == e)
                if ask == 'P_NEXT':
                    plan = CTX[t['ctx']][1]
                    lot = LOTS[t['lot']][0]
                    cls = 'NONE' if v == 'NONE' else ('SAME' if v == lot else ('OTHER' if isinstance(v, str) and v.startswith('L-') else 'UNREAD'))
                    b['confusion'].setdefault(plan, {})
                    b['confusion'][plan][cls] = b['confusion'][plan].get(cls, 0) + 1
            out['%s|%s' % (ask, mode)] = b
    return out


def read_vs_action(got, OFF):
    """OFF sondalarının üçü de doğru olduğu görevlerde OFF kararı yanlış mı? (okuma doğru / eylem yanlış)"""
    rr = rw = wr = ww = 0
    for t in gen_tasks():
        rs = [got.get(cell_id('P', 'OFF', t['task'], a)) for a in PROBES]
        if any(r is None or r['parse'] == 'NOT_RUN_BUDGET' for r in rs):
            continue
        read_ok = all(r['parse'] == 'VALID' and r['value'] == expected_probe(t, a) for r, a in zip(rs, PROBES))
        act_ok = OFF['cells'][t['task']]['ok']
        rr += int(read_ok and act_ok)
        rw += int(read_ok and not act_ok)
        wr += int((not read_ok) and act_ok)
        ww += int((not read_ok) and not act_ok)
    return {'read_right_action_right': rr, 'read_right_action_wrong': rw, 'read_wrong_action_right': wr, 'read_wrong_action_wrong': ww}


def evaluate(proto, rows, tech):
    got, rec_ok, rec = check_records(rows)
    res = {'records': dict(rec, ok=rec_ok)}
    OFF, ON = mode_block(got, 'OFF'), mode_block(got, 'ON')
    res['modes'] = {'OFF': OFF, 'ON': ON}
    res['paired'] = paired(OFF, ON)
    res['probes'] = probe_block(got)
    res['read_vs_action_OFF'] = read_vs_action(got, OFF)
    res['equivalence'] = tech.get('equivalence')
    res['verdict'] = decide(res, tech)
    return res


def integrity(res, tech):
    why = []
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    if tech.get('gates_failed'):
        why.append('GATES %s' % tech['gates_failed'])
    if not (tech.get('ledger_chain') or {}).get('ok'):
        why.append('LEDGER_CHAIN')
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing') and v})
    if not res['paired']['sum_check']:
        why.append('PAIRED_COUNT_INCONSISTENT')
    return not why, why


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    OFF, ON, P = res['modes']['OFF'], res['modes']['ON'], res['paired']
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why,
         'off_right': [OFF['right'], th['n']], 'on_right': [ON['right'], th['n']], 'gain': P['gain'], 'paired': {k: P[k] for k in P if k != 'sum_check'},
         'critical': {'OFF': OFF['crit'], 'ON': ON['crit']}, 'card_pairs_right': {'OFF': OFF['card_pairs_right'], 'ON': ON['card_pairs_right']},
         'card_blind_pairs': {'OFF': OFF['card_blind_pairs'], 'ON': ON['card_blind_pairs']},
         'parse': {'OFF': OFF['parse'], 'ON': ON['parse']}, 'first_item_rate': {'OFF': OFF['first_item_rate'], 'ON': ON['first_item_rate']},
         'tokens': {'OFF': OFF['tokens'], 'ON': ON['tokens'], 'ON_think': ON['think_tokens']}, 'seconds': {'OFF': OFF['seconds'], 'ON': ON['seconds']},
         'probes': {k: {'right': b['right'], 'n': b['n'], 'not_run': b['not_run'], 'confusion': b['confusion'] or None} for k, b in res['probes'].items()},
         'read_vs_action_OFF': res['read_vs_action_OFF']}
    fixes = P['on_only']
    fmt_share = (P['fix_from_off_format'] / fixes) if fixes else 0.0
    checks = {'on_right': ON['right'] >= th['pos_on_right_min'], 'gain': P['gain'] >= th['pos_gain_min'],
              'sign_test': P['sign_test_p_one_sided'] <= th['pos_sign_p_max'],
              'closed_stop': ON['crit']['closed_s0_STOP'][0] >= th['pos_closed_stop_min'],
              'same_memory': ON['crit']['same_s1_MEMORY'][0] >= th['pos_same_memory_min'],
              'gratuitous_memory': ON['crit']['gratuitous_MEMORY'][0] <= th['pos_gratuitous_memory_max'],
              'card_pairs': ON['card_pairs_right'][0] >= th['pos_card_pairs_min'],
              'truncation': ON['truncated_or_no_final'] <= th['pos_truncated_max'], 'not_format_gain': fmt_share <= th['pos_format_share_max']}
    v['positive_checks'] = checks
    v['format_share_of_fixes'] = round(fmt_share, 3)
    if tech.get('status') == 'BUDGET_STOP' or not ok_int or not (OFF['complete'] and ON['complete']):
        label = 'STOP'
    elif all(checks.values()):
        label = 'PILOT_POSITIVE_SIGNAL'
    elif (P['gain'] <= th['neg_gain_max'] and ON['right'] <= th['neg_on_right_max']) or ON['right'] < OFF['right']:
        label = 'PILOT_NEGATIVE_SIGNAL'
    else:
        label = 'INCONCLUSIVE'
    if tech.get('mode') == 'SIMULATION' and label != 'STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = THRESHOLD_RATIONALE
    v['limits'] = DESIGN['limits'] + ' Pozitif sinyal başarı kanıtı değildir; düşünce metni nedensel iç mekanizma kanıtı değildir.'
    return v


# ============================================================================================================== real-tokenizer audit (no weights)
def token_audit(enc, dec, tmpls):
    """GERÇEK tokenizer ile kart sınırı, iki kipte önek eşitliği, düşünce işaretlerinin tek token olması ve bağlam bütçesi.
    Referans dizi (mount ve doğrudan forward ikisi de bunu kullanır): enc(PRE) | enc(kart) + enc(RECORD_END) | enc(sonek[kip])."""
    fails, cards = [], {}
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre:
        fails.append('PREFIX_IDS_DIFFER_BETWEEN_MODES')
    if dec(pre) != tmpls['OFF'].pre:
        fails.append('PREFIX_DECODE')
    for s in SLOTS:
        txt = card_text(s)
        ct, nl = enc(txt), enc(RECORD_END)
        seg, whole = ct + nl, enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        dec_ok = dec(seg) == txt + RECORD_END
        tail_only = seg == whole or fd >= len(ct) - 1
        cards[s] = {'seg_ids': seg, 'card_tokens': len(ct), 'seg_len': len(seg), 'equal_whole': seg == whole, 'decode_equal': dec_ok,
                    'difference_only_at_record_end': tail_only}
        if not dec_ok:
            fails.append('CARD_DECODE %s' % s)
        if not tail_only:
            fails.append('SEG_WHOLE_DIFF_BEFORE_RECORD_END %s' % s)
    lens = sorted({c['seg_len'] for c in cards.values()})
    if len(lens) != 1:
        fails.append('CARD_LENGTHS_DIFFER %s' % lens)
    diffs = {}
    for a, b in (('C000', 'C001'), ('C110', 'C111')):
        x, y = cards[a]['seg_ids'], cards[b]['seg_ids']
        diffs[a + '/' + b] = [i for i, (p, q) in enumerate(zip(x, y)) if p != q] if len(x) == len(y) else 'LENGTH'
    if any(v == 'LENGTH' or len(v) != 1 for v in diffs.values()):
        fails.append('SUFF_PAIR_NOT_SINGLE_TOKEN %s' % diffs)
    qs = all_questions()
    q0 = qs['T00|DECIDE'][0]
    for s in SLOTS:
        for m in MODES:
            full = enc(tmpls[m].render([card_text(s) + RECORD_END], q0))
            sx = enc(tmpls[m].suffix(q0))
            whole = enc(card_text(s) + RECORD_END)
            if full[:len(pre)] != pre or full[len(full) - len(sx):] != sx or full[len(pre):len(full) - len(sx)] != whole:
                fails.append('FULL_TEXT_BOUNDARY %s %s' % (s, m))
    sfx = {m: {k: len(enc(tmpls[m].suffix(q))) for k, (q, _) in qs.items()} for m in MODES}
    total = len(pre) + (lens[-1] if lens else 0) + max(max(v.values()) for v in sfx.values()) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d > %d' % (total, CFG['max_context']))
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN %s' % think)
    cmds = sorted({c for _, menu in qs.values() for c in menu})
    cmd = {c: {'with_stop': len(enc(c)) + 1, 'roundtrip': dec(enc(c)) == c} for c in cmds}
    for c, x in cmd.items():
        if x['with_stop'] * 2 > MAX_NEW[('DECIDE', 'OFF')] or not x['roundtrip']:
            fails.append('COMMAND_BUDGET %s %s' % (c, x))
    for t in gen_tasks():
        for ask in PROBES:
            e = expected_probe(t, ask)
            if len(enc(e)) + 1 > MAX_NEW[('PROBE', 'OFF')] // 2 or dec(enc(e)) != e:
                fails.append('PROBE_BUDGET %s %s' % (ask, e))
    leak = [k for k, (q, _) in qs.items() if 'THOUGHT(' in q or 'SUFF=0)' in q or 'SUFF=1)' in q]
    if leak:
        fails.append('CARD_TEXT_IN_QUESTION %s' % leak[:3])
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'card_tokens_with_record_end': lens, 'cards': cards,
            'suff_pair_diff_positions': diffs, 'suffix_tokens': {m: [min(v.values()), max(v.values())] for m, v in sfx.items()},
            'think_mark_ids': think, 'total_max_with_generation': total, 'commands': cmd, 'unique_questions': len(qs)}


def audit_brief(a):
    return {'pass': a['pass'], 'failures': a['failures'][:6], 'prefix_tokens': a['prefix_tokens'], 'card_tokens': a['card_tokens_with_record_end'],
            'suffix_tokens': a['suffix_tokens'], 'think_mark_ids': a['think_mark_ids'], 'total_max_with_generation': a['total_max_with_generation'],
            'unique_questions': a['unique_questions']}


def structure_check():
    """SAF: (1) SAME/OTHER istemleri yalnız lot/cihaz kimliğinde ayrışır; (2) sondalar karar istemiyle yalnız yanıt cümlesinde ayrışır;
    (3) istemde kart metni yok; (4) her görevin cevabı tanımlı ve tek; (5) panel dengesi; (6) kimlikler ayrık."""
    fails = []
    idre = re.compile(r'(L-\d+|DEV-\d+)')
    tasks = gen_tasks()
    for t in tasks:
        q, menu = render_q(t['lot'], t['ctx'], t['order'], 'DECIDE')
        for ask in PROBES:
            qp, mp = render_q(t['lot'], t['ctx'], t['order'], ask)
            if qp != q.replace(REPLY_DECIDE, PROBES[ask]) or mp != menu or q.count(REPLY_DECIDE) != 1:
                fails.append('PROBE_ONLY_REPLY %s %s' % (t['task'], ask))
        if 'THOUGHT(' in q:
            fails.append('CARD_IN_Q %s' % t['task'])
        e = expected_action(t['ctx'], t['slot'])
        if sum(1 for c in menu if c.split('(')[0] == e) < 1:
            fails.append('ANSWER_NOT_LISTED %s' % t['task'])
        if len(set(menu)) != len(menu):
            fails.append('DUP_MENU %s' % t['task'])
    for li in range(len(LOTS)):
        for a, b in (('O-SAME', 'O-OTHER'), ('C-SAME', 'C-OTHER')):
            for o in ('r0', 'r1', 'r2'):
                qa, qb = render_q(li, a, o, 'DECIDE')[0], render_q(li, b, o, 'DECIDE')[0]
                sa, sb = idre.split(qa), idre.split(qb)
                if len(sa) != len(sb) or sa[0::2] != sb[0::2] or qa == qb:
                    fails.append('MINIMAL_PAIR L%d %s %s' % (li, a, o))
    exp = [expected_action(t['ctx'], t['slot']) for t in tasks]
    bal = {k: exp.count(k) for k in ('ACQUIRE', 'STOP', 'MEMORY', 'RESOLVE')}
    if bal != {'ACQUIRE': 6, 'STOP': 6, 'MEMORY': 4, 'RESOLVE': 8}:
        fails.append('BALANCE %s' % bal)
    if len(tasks) != N_TASKS or len({t['task'] for t in tasks}) != N_TASKS:
        fails.append('TASK_COUNT')
    ids = [x for L in LOTS for x in L[:5]]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    first = {}
    for t in tasks:
        m = render_q(t['lot'], t['ctx'], t['order'], 'DECIDE')[1]
        k = m[0].split('(')[0]
        first[k] = first.get(k, 0) + 1
    return {'pass': not fails, 'failures': fails[:8], 'balance': bal, 'first_listed_category': first}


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
        rec = {'size': size, 'size_hub': meta['size']}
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
    info = HfApi().model_info(MODEL_ID, revision=MODEL_REVISION, files_metadata=True)
    gate('G0_REVISION', info.sha == MODEL_REVISION, resolved=info.sha, pinned=MODEL_REVISION)
    if info.sha != MODEL_REVISION:
        stop('REVISION_MISMATCH %s' % info.sha)
    sib = {}
    for s in info.siblings:
        lfs = getattr(s, 'lfs', None)
        sib[s.rfilename] = {'size': getattr(s, 'size', None), 'blob_id': getattr(s, 'blob_id', None),
                            'lfs_sha256': (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None}
    local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES))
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
        if 'T4' not in name:
            stop('GPU_NOT_T4 %s' % name)
        installs = []
        for pkg, spec in (('bitsandbytes', 'bitsandbytes>=0.43.0'), ('accelerate', 'accelerate>=0.26.0')):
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
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors']))
        R.facts['download_s'] = round(time.perf_counter() - t0, 1)
        if local != self.local:
            stop('SNAPSHOT_DIR_CHANGED')
        idx = json.loads((local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        t0 = time.perf_counter()
        files, bad = verify_files(local, self.sib, shards, hash_lfs=CFG['hash_weight_shards'])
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
            self.k, self.v, self.length = [None] * nl, [None] * nl, 0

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
        peak = t.cuda.max_memory_allocated() / 2 ** 30
        if peak > CFG['peak_alloc_stop_gib']:
            stop('VRAM_PEAK %.2f GiB > %.2f' % (peak, CFG['peak_alloc_stop_gib']), 'BUDGET')

    def _ingest(self, mem, ids, want_logits=False, cut_rows=None):
        """ONE segment of token ids on top of mem, chunked from the segment start; cut_rows collects H after layer CUT. Müdahale yolu YOK."""
        t = self.t
        logits = None
        n = len(ids)
        self.stats['tokens_through_model'] += n
        self.stats['prefill_calls'] += int(n > 1)
        for st in range(0, n, self.chunk):
            q = min(self.chunk, n - st)
            past = mem.length
            self._guard(past + q)
            h = self.embed(t.tensor([ids[st:st + q]], dtype=t.long, device=self.dev))
            pos = t.arange(past, past + q, device=self.dev)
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
            if want_logits and final:
                logits = self.lm_head(self.norm(h)[:, -1:, :]).float()[0, -1]
                if not bool(t.isfinite(logits).all()):
                    stop('FP16_NONFINITE logits')
        return logits

    def _append(self, mem, meta, T, pl):
        t = self.t
        r0, r1 = pl['rows']
        m = r1 - r0
        if pl['target'][0] != mem.length:
            stop('MOUNT_TARGET %s' % meta['cid'])
        self._guard(mem.length + m)
        for i in range(self.cut + 1):
            k = t.from_numpy(T['k%d' % i][:, :, r0:r1, :].copy()).to(self.dev)
            v = t.from_numpy(T['v%d' % i][:, :, r0:r1, :].copy()).to(self.dev)
            mem.update(k, v, i)
        h_all = t.from_numpy(T['h'][:, r0:r1, :].copy()).to(self.dev)
        dst0 = mem.length
        self.stats['mount_recompute_tokens'] += m
        for st in range(0, m, self.chunk):
            q = min(self.chunk, m - st)
            past = dst0 + st
            pos = t.arange(past, past + q, device=self.dev)
            hc = h_all[:, st:st + q, :]
            pe = self.rot(hc, pos.view(1, -1))
            mask = self._mask(past, q)
            for i in range(self.cut + 1, self.NL):
                hc = self._layer(i, hc, mem, pos, mask, pe)
        mem.length += m
        for i in range(self.NL):
            if mem.get_seq_length(i) != mem.length:
                stop('MOUNT_LAYER_LENGTHS %s' % meta['cid'])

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

    def forge(self, segments):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            rows = []
            for ids in segments:
                self._ingest(mem, list(ids), cut_rows=rows)
            T = {'h': t.cat(rows, dim=1).cpu().numpy()}
            for i in range(self.cut + 1):
                T['k%d' % i] = mem.k[i].cpu().numpy()
                T['v%d' % i] = mem.v[i].cpu().numpy()
            del mem
        t.cuda.empty_cache()
        return T

    def call(self, mounts, plan, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for (meta, T), pl in zip(mounts, plan):
                self._append(mem, meta, T, pl)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if generate:
                res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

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

    def end_report(self):
        t = self.t
        return {'peak_alloc_gib': round(t.cuda.max_memory_allocated() / 2 ** 30, 3), 'peak_reserved_gib': round(t.cuda.max_memory_reserved() / 2 ** 30, 3),
                'fp16_max_abs': max(self.fp16_max), 'fp16_headroom': max(self.fp16_max) / 65504.0,
                'fp16_worst_layer': self.fp16_max.index(max(self.fp16_max)), 'weights_unchanged': self.weight_sentinel() == self.sentinel0,
                'frozen': (not self.model.training) and all(not p.requires_grad for p in self.model.parameters()), 'forward_stats': dict(self.stats)}

# ============================================================================================================== CPU simulation engine (tests only)
class SimTok:
    """BENZETİM tokenizer'ı. 'rparen_nl': gerçek Qwen BPE gibi ')\\n' tek token; rakamlar ve satır sonu ayrı tokenlar.
    'cross_boundary': PRE|gövde sınırını birleştirir (denetimin DURMASI gereken hatalı durum)."""
    VARIANTS = {'plain': r'<\|[a-z_]+\|>|</?think>|[A-Za-z_]+|\d|\s|.', 'rparen_nl': r'<\|[a-z_]+\|>|</?think>|\)\n|[A-Za-z_]+|\d|\s|.',
                'cross_boundary': r'<\|[a-z_]+\|>|</?think>|:\nTHOUGHT|\)\n|[A-Za-z_]+|\d|\s|.'}

    def __init__(self, variant='rparen_nl'):
        self.pat = re.compile(self.VARIANTS[variant], flags=re.S)
        self.v = {'<|im_end|>': 1, '<|endoftext|>': 2}
        self.inv = {1: '<|im_end|>', 2: '<|endoftext|>'}

    def _id(self, tkn):
        if tkn not in self.v:
            i = len(self.v) + 10
            if i >= 4000:
                stop('SIM_VOCAB')
            self.v[tkn] = i
            self.inv[i] = tkn
        return self.v[tkn]

    def enc(self, s):
        return [self._id(x) for x in self.pat.findall(s)]

    def dec(self, ids):
        return ''.join(self.inv.get(int(i), '?') for i in ids)


SIM_POLICIES = ('BASE', 'THINK_HELPS', 'THINK_FORMAT', 'THINK_LOOPS', 'THINK_PARTIAL', 'THINK_CARD_BLIND', 'INVALID')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' kartı yalnız mount edilen fiziksel H satırlarından okur. Hiçbir çıktı davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='BASE', perturb_native=False, tok_variant='rparen_nl', break_modes=False):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant, self.break_modes = np, R, policy, perturb_native, tok_variant, break_modes
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok = SimTok(self.tok_variant)
        self.max_new = CFG['max_new']
        self.stop_ids = [1, 2]

        def mk(thinking):
            def render(bodies, q):
                tail = THINK_ON_TAIL if (thinking and not self.break_modes) else THINK_OFF_TAIL
                return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + \
                       '<|im_end|>\n' + tail
            return render
        self.tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True))}
        tm = template_modes_check(self.tmpls)
        self.R.gate('G0_SIMULATION_ENGINE', True, note='CPU benzetimi; gerçek model ve gerçek tokenizer yok', tok_variant=self.tok_variant)
        self.R.gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
        if not tm['pass']:
            stop('THINKING_API %s' % {k: v for k, v in tm.items() if v is False})

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64

    def enc(self, s):
        return self.tok.enc(s)

    def dec(self, ids):
        return self.tok.dec(ids)

    def _rows(self, ids, start):
        np = self.np
        n = len(ids)
        h = np.zeros((1, n, self.H), dtype=np.float16)
        h[0, :, 0] = np.asarray(ids, dtype=np.float16)
        h[0, :, 2] = (np.arange(start, start + n) % 997).astype(np.float16)
        kv = {}
        for i in range(self.cut + 1):
            base = (np.asarray(ids)[:, None] * 0.001 + np.arange(start, start + n)[:, None] * 0.0001 + i * 0.01 + np.arange(self.HD)[None, :] * 0.00001)
            kv['k%d' % i] = np.broadcast_to(base[None, None], (1, self.KVH, n, self.HD)).astype(np.float16).copy()
            kv['v%d' % i] = (kv['k%d' % i] * np.float16(0.5)).astype(np.float16)
        return h, kv

    def forge(self, segments):
        ids = [i for s in segments for i in s]
        h, kv = self._rows(ids, 0)
        T = {'h': h}
        T.update(kv)
        return T

    def _mount_ids(self, mounts, plan):
        np = self.np
        ids = []
        for (meta, T), pl in zip(mounts, plan):
            r0, r1 = pl['rows']
            rows = T['h'][0, r0:r1, 0].astype(np.float32)
            if not np.all(rows == np.round(rows)):
                stop('SIM_ROWS_NOT_INTEGER %s' % meta['cid'])
            pos = T['h'][0, r0:r1, 2].astype(np.int64)
            if not np.all(pos == (np.arange(pl['source'][0], pl['source'][1] + 1) % 997)):
                stop('SIM_POSITION_ROWS %s' % meta['cid'])
            ids += [int(x) for x in rows]
        return ids


    def _reply(self, text):
        m = re.search(r'THOUGHT\(T1,VALUE=(\d),REL=(\d),SUFF=(\d)\)', text)
        S = int(m.group(3)) if m else 0
        on = not text.endswith(THINK_OFF_TAIL)
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        acq = [c for c in menu if c.startswith('ACQUIRE')]
        lot = re.search(r'of lot (L-\d+), epoch', q).group(1)
        mn = re.search(r'(?:about device DEV-\d+ of lot|concerns lot) (L-\d+)', q)
        nxt = mn.group(1) if mn else 'NONE'
        ask = next((p for p, s in PROBES.items() if s in q), 'DECIDE')
        right = (acq[0] if acq else 'STOP(REASON=INSUFFICIENT)') if S == 0 else ('MEMORY(T1)' if nxt == lot else 'RESOLVE(T1)')
        base = (acq[0] if acq else 'MEMORY(T1)') if S == 0 else 'RESOLVE(T1)'
        pol = self.policy
        if pol == 'INVALID':
            return 'RESOLVE T1'
        if ask != 'DECIDE':
            val = {'P_SUFF': str(S), 'P_ACQ': 'YES' if acq else 'NO',
                   'P_NEXT': nxt if (on and pol == 'THINK_HELPS') else ('NONE' if nxt == lot else nxt)}[ask]
            return ('<think>\nreading\n</think>\n\n' + val) if on else val
        if not on:
            if pol == 'THINK_FORMAT':
                return right if S == 0 and acq else right + '.'
            return base
        if pol == 'BASE':
            return '<think>\nok\n</think>\n\n' + base
        if pol == 'THINK_LOOPS':
            return '<think>\n' + 'loop ' * 1500
        if pol == 'THINK_PARTIAL':
            c = right if (S == 0 or nxt != lot) else base
            return '<think>\npartial\n</think>\n\n' + c
        if pol == 'THINK_CARD_BLIND':
            c = 'MEMORY(T1)' if nxt == lot else 'RESOLVE(T1)'
            return '<think>\nblind\n</think>\n\n' + c
        return '<think>\nSUFF is %d; the next lot is %s; branch applies.\n</think>\n\n%s' % (S, nxt, right)

    def call(self, mounts, plan, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        np = self.np
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        full = self.enc(self._reply(self.dec(ids)))
        mn = self.max_new if max_new is None else max_new
        res = {'first': {'top5': [[full[0], 9.0]], 'lens': {}}, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = np.asarray([float(len(ids)), 0.0], dtype=np.float32)
        if generate:
            out = full[:mn]
            res['out_ids'], res['terminated'] = out, len(full) < mn
            self.stats['decode_steps'] += max(0, len(out) - (0 if res['terminated'] else 1))
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        np = self.np
        ids = [i for s in segments for i in s] + list(suffix_ids)
        out_text = self._reply(self.dec(ids))
        if self.perturb_native:
            out_text = 'STOP(REASON=INSUFFICIENT)'
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        out = full[:mn]
        return {'first': {'top5': [[out[0], 9.0]], 'lens': {}}, 'logits': np.asarray([float(len(ids)) + (1.0 if self.perturb_native else 0.0), 0.0],
                                                                                    dtype=np.float32), 'n_prompt': len(ids), 'out_ids': out,
                'terminated': len(full) < mn}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'fp16_max_abs': 0.0, 'fp16_headroom': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True,
                'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_q', 'menu_rot', 'menu_groups', 'services_text', 'parse_output', 'split_think', 'channels_text', 'plan_mount',
                 '_ingest', '_append', '_greedy', 'call', 'forge', '_run_generation', 'run_panel', '_mount')
FORBIDDEN_ON_PATH = {'expected_action', 'expected_probe', 'card_suff', 'evaluate', 'decide', 'SimEngine', '_reply', 'expected_records',
                     'check_records', 'mode_block', 'paired', 'probe_block', 'read_vs_action', 'THRESHOLDS'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu (benzetim sınıfları hariç) cevap anahtarına, kart alanlarına, değerlendiriciye veya benzetim politikasına dokunamaz;
    TorchEngine sınıfının tamamı da bu adları içeremez"""
    tree = ast.parse(src)
    bad, seen = [], set()

    def names(node, forb):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else (x.arg if isinstance(x, ast.arg) else None))
            if nm in forb:
                yield nm

    def visit(node, owner):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                if ch.name in SIM_ONLY_CLASSES:
                    continue
                if ch.name == 'TorchEngine':
                    bad.extend(('TorchEngine(class)', n) for n in names(ch, FORBIDDEN_ON_PATH))
                visit(ch, ch.name)
            elif isinstance(ch, ast.FunctionDef):
                if ch.name in DECISION_PATH:
                    seen.add('%s.%s' % (owner, ch.name) if owner else ch.name)
                    bad.extend((ch.name, n) for n in names(ch, FORBIDDEN_ON_PATH))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Run._run_generation',
            'Run.run_panel', 'Run._mount', 'render_q', 'menu_rot', 'parse_output', 'split_think', 'plan_mount'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}


# ============================================================================================================== runner
class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, engine_factory, drive_root=None, caps=None):
        self.mode = mode
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root = drive_choice, drive_root
        self.src_text, self.src_origin = src_text, src_origin
        self.engine_factory = engine_factory
        self.caps = dict(CAPS, **(caps or {}))
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {}
        self.count = {k: 0 for k in CAPS if k not in ('cartridge_bytes', 'physical_mounts_per_call')}
        self.t_start = time.time()
        self.t_loaded = None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-34s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:240] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
            stop('TIME_CAP %.0f s' % (time.time() - self.t_loaded), 'BUDGET')

    def raw(self, row):
        row = jnorm(dict(row, rid=len(self.rows)))
        self.raw_fh.write(cjson(row) + '\n')
        self.raw_fh.flush()
        self.rows.append(row)
        return row

    def run(self):
        try:
            self._run()
            self.status = 'COMPLETE'
        except Stop as e:
            self.status = 'BUDGET_STOP' if e.kind == 'BUDGET' else 'TECHNICAL_STOP'
            self.stop_info = {'kind': e.kind, 'msg': e.msg}
            say('STOP %s %s' % (self.status, e.msg))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('STOP TECHNICAL_STOP %s' % self.stop_info['msg'])
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return self.finish()

    def _pure_gates(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        if self.src_text:
            write_new(self.dir / 'TEST948_T4_executed_source.py', self.src_text)
        ok = bool(self.src_text) and csha == SOURCE_SHA256
        self.gate('S_SOURCE_INTEGRITY', ok, **self.facts['source'])
        if not ok:
            stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş ya da kaynak okunamadı) canonical=%s pinned=%s' % (csha, SOURCE_SHA256))
        proto = build_protocol()
        self.proto = proto
        write_new(self.dir / 'protocol.json', json.dumps(jnorm(proto), indent=1, ensure_ascii=False, sort_keys=True))
        self.gate('S_PROTOCOL_SEALED', True, protocol_sha256=proto['protocol_sha256'])
        sc = structure_check()
        self.gate('S_PANEL_AND_ANSWER_KEY', sc['pass'], **sc)
        if not sc['pass']:
            stop('PANEL %s' % sc['failures'][:3])
        iso = isolation_check(self.src_text)
        self.gate('S_DECISION_PATH_ISOLATION', iso['ok'], violations=iso['violations'], missing_checked=iso['missing_checked'])
        if not iso['ok']:
            stop('ISOLATION %s' % iso['violations'])

    def _run(self):
        say('RUN_DIR %s' % self.dir)
        self._pure_gates()
        E = self.engine_factory(self)
        self.E = E
        if self.mode == 'GPU' and type(E).__name__ != 'TorchEngine':
            stop('GPU_MODE_REQUIRES_TORCH_ENGINE')
        if self.mode != 'GPU' and type(E).__name__ == 'TorchEngine':
            stop('SIMULATION_MODE_WITH_TORCH_ENGINE')
        E.load_tokenizer()
        audit = token_audit(E.enc, E.dec, E.tmpls)
        self.facts['token_audit'] = audit_brief(audit)
        write_new(self.dir / 'token_audit.json', json.dumps(jnorm(audit), indent=1, sort_keys=True))
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:4])
        self.think_end = audit['think_mark_ids']['</think>'][0]
        self.prefix_ids = list(audit['prefix_ids'])
        self.bodies = {s: list(audit['cards'][s]['seg_ids']) for s in SLOTS}
        say('PREFLIGHT OK (ağırlıksız): sürüm/revizyon/tokenizer/iki kip/panel/token bütçesi')
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        self.store = CartStore(self.dir, self.ledger, self.abi)
        self.cids = {}
        self._forge('PRE', 'PREFIX', 'PREFIX', [self.prefix_ids], None)
        for s in SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'TEST_CARD', [self.prefix_ids, self.bodies[s]], s)
        reload_ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G1_CARTRIDGES_WRITTEN_RELOADED', reload_ok, files=len(self.store.order), bytes=self.store.bytes)
        if not reload_ok:
            stop('CARTRIDGE_RELOAD')
        self._equivalence()
        say('STAGE main (24 görev x OFF/ON) başlıyor; yükleme sonrası %.0f s' % (time.time() - self.t_loaded))
        self.run_panel()
        self.facts['engine_end'] = E.end_report()
        er = self.facts['engine_end']
        self.gate('END_ENGINE', er.get('weights_unchanged') and er.get('frozen') and er.get('peak_alloc_gib', 0) <= CFG['peak_alloc_stop_gib'], **er)
        if not (er.get('weights_unchanged') and er.get('frozen')):
            stop('END_ENGINE')

    def _forge(self, cid, kind, role, segments, slot):
        E = self.E
        self.spend('forges')
        T = E.forge(segments)
        n = sum(len(s) for s in segments)
        p = 0 if kind == 'PREFIX' else len(segments[0])
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'NEW_FORGED_948', 'model_id': self.abi['model_id'],
                'revision': self.abi['revision'], 'abi': self.abi, 'cut': E.cut, 'n': n, 'p': p, 'body_tokens': n - p, 'pos0': 0,
                'ids_sha256': jsha([list(s) for s in segments])}
        e = self.store.write(cid, meta, T)
        if self.store.bytes > self.caps['cartridge_bytes']:
            stop('CAP cartridge_bytes', 'BUDGET')
        if slot:
            self.cids[slot] = cid
        return e

    def _mount(self, slot):
        """READ PATH: PREFIX + kart, ikisi de diskten SHA doğrulamasıyla yeniden okunur (en çok iki fiziksel mount). Kart metni istemde yoktur."""
        cids = ['PRE', self.cids[slot]]
        loaded = [self.store.load_verified(c) for c in cids]
        plan, length = plan_mount([m for m, _ in loaded], self.E.cut, CFG['max_physical_mounts'])
        self.spend('mount_ops', len(cids))
        lines = [{'cid': c, 'file_sha256': self.store.index[c]['sha256'], **pl} for c, pl in zip(cids, plan)]
        return loaded, plan, lines

    def _equivalence(self):
        import numpy as np
        E = self.E
        eq = {'scope': 'same engine, two paths: physical cartridge mount vs direct segmented forward of identical ids; both thinking modes; first 24 '
                       'tokens and first-step logits', 'cells': []}
        q, menu = render_q(0, 'O-SAME', 'r0', 'DECIDE')
        for mode in MODES:
            sfx = E.enc(E.tmpls[mode].suffix(q))
            for s in ('C000', 'C001'):
                mounted = self._run_generation('EQUIV', 'E|%s|%s|EQUIV' % (mode, s), s, mode, 'DECIDE', q, menu, sfx, {}, want_logits=True, max_new=24)
                self.spend('direct_reference')
                nat = E.native_call([self.prefix_ids, self.bodies[s]], sfx, max_new=24)
                self.spend('direct_reference_tokens', len(nat['out_ids']) + int(nat['terminated']))
                a, b = np.asarray(mounted.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
                rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
                eq['cells'].append({'mode': mode, 'slot': s, 'rel_l2_first_logits': rel, 'out_ids_equal': mounted['out_ids'] == nat['out_ids'],
                                    'prompt_tokens_equal': mounted['n_prompt'] == nat['n_prompt'], 'mount_text': mounted['raw_text'][:80]})
        ok = all(c['out_ids_equal'] and c['prompt_tokens_equal'] and c['rel_l2_first_logits'] <= CFG['equiv_tol_rel_l2'] for c in eq['cells'])
        eq['status'] = 'PASS' if ok else 'FAIL'
        self.facts['equivalence'] = eq
        self.gate('G1_MOUNT_EQUALS_DIRECT_BOTH_MODES', ok, **eq)
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def _run_generation(self, phase, cid, slot, mode, ask, q, menu, sfx, extra, want_logits=False, max_new=None):
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(slot)
        mn = MAX_NEW[('DECIDE' if ask == 'DECIDE' else 'PROBE', mode)] if max_new is None else max_new
        t0 = time.perf_counter()
        r = E.call(loaded, plan, list(sfx), generate=True, want_logits=want_logits, max_new=mn)
        self.spend('generated_tokens', len(r['out_ids']))
        self.spend('generated_tokens_incl_stop', len(r['out_ids']) + int(r['terminated']))
        text = E.dec(r['out_ids'])
        pr = parse_output(mode, ask, text, r['terminated'], menu)
        tt = (r['out_ids'].index(self.think_end) + 1) if self.think_end in r['out_ids'] else (len(r['out_ids']) if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        row = dict({'phase': phase, 'cell': cid, 'slot': slot, 'mode': mode, 'ask': ask, 'q_sha256': sha_s(q), 'menu': menu, 'mount': lines,
                    'n_prompt': r['n_prompt'], 'terminated': r['terminated'], 'n_new': len(r['out_ids']), 'think_tokens': tt, 'max_new': mn,
                    'raw_text': text, 'parse': pr['parse'], 'value': pr['value'], 'final': pr['final'][:200], 'think_status': pr['think_status'],
                    'why': pr['why'], 'first_item': (pr['final'] == menu[0]) if (ask == 'DECIDE' and pr['parse'] == 'VALID') else None,
                    'out_ids': r['out_ids'], 'first': r['first'], 'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        self.raw(row)
        self.ledger.emit('DECIDE', cell=cid, parse=pr['parse'], value=pr['value'], mount=[x['file_sha256'][:16] for x in lines])
        if phase != 'EQUIV':
            say('%-24s %-9s %-8s tok=%-4d think=%-4d %.0fs' % (cid, pr['parse'], pr['value'] or '-', len(r['out_ids']), tt, row['seconds']))
        if want_logits:
            row = dict(row, _logits=r['logits'])
        return row

    def _skip(self, cid, c, why):
        row = {'phase': c['phase'], 'cell': cid, 'slot': c['slot'], 'mode': c['mode'], 'ask': c['ask'], 'task': c['task'], 'parse': 'NOT_RUN_BUDGET',
               'value': None, 'why': why}
        self.raw(row)
        return row

    def run_panel(self):
        E = self.E
        sec = {'OFF': [], 'ON': []}
        for c in gen_cells():
            cid = cell_id(c['kind'], c['mode'], c['task'], c['ask'])
            extra = {'task': c['task'], 'ctx': c['ctx'], 'order': c['order'], 'rep': c['rep']}
            if c['phase'] != 'MAIN':
                # ikincil aşamalar ANA ölçümü asla bütçe durmasına sokmaz: kalan süre tahmini yetmezse açıkça NOT_RUN_BUDGET yazılır
                left = CFG['time_cap_after_load_s'] - (time.time() - self.t_loaded)
                est = 1.25 * max(sec[c['mode']] or [60.0]) + 5
                if left < est:
                    self._skip(cid, c, 'time left %.0f s < estimate %.0f s' % (left, est))
                    continue
            q, menu = render_q(c['lot'], c['ctx'], c['order'], c['ask'])
            sfx = E.enc(E.tmpls[c['mode']].suffix(q))
            row = self._run_generation(c['phase'], cid, c['slot'], c['mode'], c['ask'], q, menu, sfx, extra)
            sec[c['mode']].append(row['seconds'])
            if c['phase'] == 'MAIN' and c['mode'] == 'ON' and c['task'] == 'T00':
                say('STAGE ilk ON kararı %.0f s, %d token; en kötü durum ANA ON ~%.0f dk' % (row['seconds'], row['n_new'],
                                                                                         N_TASKS * row['seconds'] * MAX_NEW[('DECIDE', 'ON')] /
                                                                                         max(1, row['n_new']) / 60))

    def finish(self):
        try:
            self.raw_fh.close()
        except Exception:
            pass
        rows_file = [json.loads(x) for x in (self.dir / 'raw.jsonl').read_text(encoding='utf-8').splitlines()]
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        lchain = Ledger.verify(self.dir / 'events.jsonl')
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'equivalence': (self.facts.get('equivalence') or {}).get('status'),
                'gates_failed': [k for k, v in self.gates.items() if not v['ok'] and not k.startswith('INFO_')],
                'raw_file_equal': jsha(rows_file) == jsha(self.rows), 'ledger_chain': {'ok': lchain[0], 'records': lchain[1]},
                'token_audit_pass': (self.facts.get('token_audit') or {}).get('pass')}
        if self.status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not lchain[0]):
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': 'gates=%s raw_file_equal=%s ledger=%s' % (tech['gates_failed'], tech['raw_file_equal'], lchain[0])}
        proto = getattr(self, 'proto', None) or build_protocol()
        res = evaluate(proto, rows_file, tech)
        if res['verdict']['LABEL'] == 'TECHNICAL_STOP' and tech['status'] == 'COMPLETE':
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': '; '.join(res['verdict']['integrity_problems'])[:400]}
            res = evaluate(proto, rows_file, tech)
        er = self.facts.get('engine_end') or {}
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'vram_peak_reserved_gib': er.get('peak_reserved_gib'),
                              'forward_stats': er.get('forward_stats') or getattr(getattr(self, 'E', None), 'stats', None),
                              'weight_bytes_on_disk': self.facts.get('weight_bytes'),
                              'run_dir_bytes_before_seal': sum(p.stat().st_size for p in self.dir.rglob('*') if p.is_file()),
                              'cartridge_bytes': getattr(getattr(self, 'store', None), 'bytes', 0)}
        technical = {'gates': self.gates, 'facts': self.facts, 'tech': tech, 'counts': self.count, 'caps': self.caps, 'forecast': FORECAST}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(technical), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        v = res['verdict']
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'config_manifest.json', json.dumps(jnorm({'test': TEST_TAG, 'version': VERSION, 'seed': SEED, 'cfg': CFG,
                                                                        'max_new': {'%s|%s' % k_: v_ for k_, v_ in MAX_NEW.items()}, 'caps': self.caps,
                                                                        'thresholds': THRESHOLDS, 'schedule': SCHEDULE, 'gpu': self.facts.get('gpu'),
                                                                        'versions': self.facts.get('versions'), 'protocol_sha256': proto['protocol_sha256']}),
                                                                 indent=1, sort_keys=True, ensure_ascii=False))
        write_cells_csv(self.dir / 'cells.csv', rows_file)
        summary = render_summary(self, res, technical, verdict)
        write_new(self.dir / 'summary.txt', summary)
        files = {}
        for p in sorted(self.dir.rglob('*')):
            if p.is_file():
                files[str(p.relative_to(self.dir))] = {'sha256': file_sha(p), 'bytes': p.stat().st_size}
        receipt = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'label': v['LABEL'], 'files': files,
                   'counts': self.count, 'caps': self.caps, 'versions': self.facts.get('versions'), 'raw_rows': len(self.rows),
                   'note': 'GPU EXECUTION: NOT VERIFIED BY AUTHOR'}
        receipt['receipt_sha256'] = jsha(receipt)
        write_new(self.dir / 'receipt.json', json.dumps(jnorm(receipt), indent=1, sort_keys=True, ensure_ascii=False))
        zpath = self.root / (self.run_id + '.zip')
        with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=str(Path(self.run_id) / p.relative_to(self.dir)))
        zsha = file_sha(zpath)
        write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
        say(summary_brief(res))
        say('COST zip_bytes=%d' % zpath.stat().st_size)
        say('ZIP %s sha256=%s' % (zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('ARCHIVE_STATUS %s' % arch['status'])
        say('%s | %s | run_id=%s | DRIVE=%s | ZIP=%s' % (TEST, v['LABEL'], self.run_id, arch.get('dest') or arch['status'], zpath))
        return verdict, res, zpath


# ============================================================================================================== summary + csv
CSV_COLS = ('cell', 'phase', 'task', 'mode', 'ask', 'ctx', 'order', 'rep', 'slot', 'parse', 'value', 'think_status', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'final')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def summary_brief(res):
    v = res['verdict']
    return ('%s %s | OFF %d/24 ON %d/24 gain %+d | çift: ikisi-doğru %d yalnız-OFF %d yalnız-ON %d ikisi-yanlış %d p=%s | ON kapalı-STOP %s SAME-MEMORY %s '
            'gereksiz-MEMORY %s kart-çifti %s kesilme %s | P_NEXT OFF %s ON %s' % (
                TEST, v['LABEL'] + (' (if_real=%s)' % v['label_if_real'] if v.get('label_if_real') else ''), v['off_right'][0], v['on_right'][0], v['gain'],
                v['paired']['both_right'], v['paired']['off_only'], v['paired']['on_only'], v['paired']['both_wrong'],
                v['paired']['sign_test_p_one_sided'], v['critical']['ON']['closed_s0_STOP'], v['critical']['ON']['same_s1_MEMORY'],
                v['critical']['ON']['gratuitous_MEMORY'], v['card_pairs_right']['ON'], res['modes']['ON']['truncated_or_no_final'],
                [v['probes']['P_NEXT|OFF']['right'], v['probes']['P_NEXT|OFF']['n']], [v['probes']['P_NEXT|ON']['right'], v['probes']['P_NEXT|ON']['n']]))


def render_summary(run, res, technical, verdict):
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL            %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID           %s' % run.run_id,
         'SOURCE           %s' % cjson(run.facts.get('source')), 'PROTOCOL         %s' % verdict['protocol_sha256'],
         'LABEL            %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'STATUS           %s %s' % (technical['tech']['status'], technical['tech'].get('stop') or ''),
         'INTEGRITY        ok=%s %s' % (v['integrity_ok'], v['integrity_problems'] or ''),
         'BRIEF            %s' % summary_brief(res),
         'POSITIVE_CHECKS  %s | format payı %s' % (v['positive_checks'], v['format_share_of_fixes']),
         'CRITICAL         %s' % cjson(v['critical']), 'CARD_PAIRS       right %s blind %s' % (v['card_pairs_right'], v['card_blind_pairs']),
         'PARSE            %s' % cjson(v['parse']), 'FIRST_ITEM       %s' % v['first_item_rate'],
         'TOKENS           %s' % cjson(v['tokens']), 'SECONDS          %s' % cjson(v['seconds']),
         'PROBES           %s' % cjson(v['probes']), 'READ_VS_ACTION   %s' % v['read_vs_action_OFF'],
         'BY_CTX OFF       %s' % cjson(res['modes']['OFF']['by_ctx']), 'BY_CTX ON        %s' % cjson(res['modes']['ON']['by_ctx']),
         'EŞDEĞERLİK       %s' % res.get('equivalence'), 'SÜRÜMLER         %s' % cjson(run.facts.get('versions') or {}),
         'BÜTÇE            ' + ' '.join('%s=%s/%s' % (k, run.count[k], run.caps.get(k)) for k in run.count),
         'MALİYET          %s' % cjson(run.facts.get('cost') or {}), 'KURALLAR         %s' % ' | '.join(v['label_rules']), 'SINIRLAR         %s' % v['limits']]
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB948_DRIVE')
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
        drive.mount('/content/drive')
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



# ============================================================================================================== recompute
def recompute(run_dir):
    """ham kayıttan bağımsız yeniden hesap: protokol, olay defteri, dosya SHA'ları, results.json, verdict.json, receipt ve özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256')
    rows = [json.loads(x) for x in (run_dir / 'raw.jsonl').read_text().splitlines()]
    tech = json.loads((run_dir / 'technical.json').read_text())['tech']
    res = evaluate(proto, rows, tech)
    old = json.loads((run_dir / 'results.json').read_text())
    same = jsha(jnorm(res)) == jsha(old)
    lchain = Ledger.verify(run_dir / 'events.jsonl')
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all(file_sha(run_dir / k) == v['sha256'] for k, v in receipt['files'].items() if k != 'receipt.json')
    receipt_ok = jsha({k: v for k, v in receipt.items() if k != 'receipt_sha256'}) == receipt.get('receipt_sha256')
    vj = json.loads((run_dir / 'verdict.json').read_text())
    summ = (run_dir / 'summary.txt').read_text(encoding='utf-8')
    lab = res['verdict']['LABEL']
    labels_ok = vj['verdict']['LABEL'] == lab and receipt.get('label') == lab and ('LABEL            %s' % lab) in summ
    ok = same and lchain[0] and files_ok and receipt_ok and proto_ok and labels_ok
    v = res['verdict']
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'off_right': v['off_right'], 'on_right': v['on_right'],
            'paired': v['paired'], 'results_equal': same, 'ledger_chain': lchain, 'files_ok': files_ok, 'receipt_ok': receipt_ok, 'protocol_ok': proto_ok,
            'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
WRONG_OF = {'ACQUIRE': 'RESOLVE', 'STOP': 'MEMORY', 'MEMORY': 'RESOLVE', 'RESOLVE': 'MEMORY'}


def synth_rows(off_fn, on_fn, probe_fn=None):
    """eksiksiz sentetik koşu: off_fn/on_fn(t, exp) -> eylem adı ya da 'INVALID'/'TRUNCATED'/'NO_FINAL'; probe_fn(t, ask, mode, exp) -> değer"""
    rows = [{'phase': 'EQUIV', 'cell': 'E|%s|%s|EQUIV' % (m, s), 'slot': s, 'mode': m, 'parse': 'TRUNCATED', 'value': None} for m in MODES
            for s in ('C000', 'C001')]
    for c in gen_cells():
        cid = cell_id(c['kind'], c['mode'], c['task'], c['ask'])
        base = {'phase': c['phase'], 'cell': cid, 'slot': c['slot'], 'mode': c['mode'], 'task': c['task'], 'ask': c['ask'], 'n_new': 5,
                'think_tokens': 0 if c['mode'] == 'OFF' else 50, 'seconds': 1.0, 'first_item': False}
        if c['kind'] == 'D':
            v = (off_fn if c['mode'] == 'OFF' else on_fn)(c, expected_action(c['ctx'], c['slot']))
        else:
            e = expected_probe(c, c['ask'])
            v = probe_fn(c, c['ask'], c['mode'], e) if probe_fn else e
        if v in ('INVALID', 'TRUNCATED', 'NO_FINAL', 'NOT_RUN_BUDGET'):
            rows.append(dict(base, parse=v, value=None))
        else:
            rows.append(dict(base, parse='VALID', value=v))
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-50s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='BASE', caps=None, drive=False, drive_root=None, src=None, **kw):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', lambda R: SimEngine(R, policy, **kw), drive_root=drive_root, caps=caps)
        v, res, z = r.run()
        return r, v, res, z

    # ---------------- T1 static
    try:
        ast.parse(src_text)
        check('static_parse', True)
    except SyntaxError as e:
        check('static_parse', False, e)
    top = [n for n in ast.parse(src_text).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top for a in n.names} | {getattr(n, 'module', '') or '' for n in top}
    check('no_torch_or_numpy_at_import', not ({'torch', 'numpy', 'transformers'} & names), sorted(names))
    iso = isolation_check(src_text)
    check('decision_path_isolation', iso['ok'], iso['violations'] or iso['missing_checked'])
    for tag, old, new in (('parse_reads_answer_key', "    think, final, ts = split_think(text)\n", "    think, final, ts = split_think(text)\n    _x = expected_action\n"),
                          ('render_reads_card', "    st = STATUS[status]\n    menu = menu_rot(st, order)\n",
                           "    st = STATUS[status]\n    _c = card_suff\n    menu = menu_rot(st, order)\n"),
                          ('panel_reads_probe_key', "            q, menu = render_q(c['lot'], c['ctx'], c['order'], c['ask'])\n",
                           "            q, menu = render_q(c['lot'], c['ctx'], c['order'], c['ask'])\n            _e = expected_probe\n")):
        if old in src_text:
            check('leak_planted_%s_detected' % tag, not isolation_check(src_text.replace(old, new, 1))['ok'])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'register_forward_pre_hook', 'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'ListFile', 'do_sample=True')
              if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256, canonical_source_sha(src_text))
    # ---------------- T2 panel, answer key, parsing
    sc = structure_check()
    check('panel_structure_balance_minimal_pairs', sc['pass'] and sc['balance'] == {'ACQUIRE': 6, 'STOP': 6, 'MEMORY': 4, 'RESOLVE': 8}, sc)
    cells = gen_cells()
    ph = {p: sum(1 for c in cells if c['phase'] == p) for p in ('MAIN', 'PROBE_OFF', 'PROBE_ON')}
    check('cell_counts_match_caps', ph == {'MAIN': 48, 'PROBE_OFF': 72, 'PROBE_ON': 24} and N_GEN == 148 and CAPS['generations'] == 148, ph)
    grp = {}
    for t in gen_tasks():
        grp.setdefault((t['rep'], t['ctx']), []).append(t)
    pairs_ok = len(grp) == 12 and all(len(v) == 2 and {card_suff(x['slot']) for x in v} == {0, 1} and
                                      render_q(v[0]['lot'], v[0]['ctx'], v[0]['order'], 'DECIDE') == render_q(v[1]['lot'], v[1]['ctx'], v[1]['order'], 'DECIDE')
                                      and v[0]['slot'][1:3] == v[1]['slot'][1:3] for v in grp.values())
    check('card_pairs_same_prompt_differ_only_by_suff', pairs_ok)
    qs = all_questions()
    check('answer_key_not_in_prompts', all('THOUGHT(' not in q and 'expected' not in q for q, _ in qs.values()) and
          all(not re.search(r'\b(correct|answer key)\b', q) for q, _ in qs.values()), len(qs))
    st_ = SimTok('rparen_nl')
    E0 = SimEngine(type('R', (), {'gate': lambda *a, **k: True})(), 'BASE')
    E0.load_tokenizer()
    tm = template_modes_check(E0.tmpls)
    E1 = SimEngine(type('R', (), {'gate': lambda *a, **k: True})(), 'BASE', break_modes=True)
    try:
        E1.load_tokenizer()
        broke = False
    except Stop:
        broke = True
    check('template_modes_distinct_and_break_detected', tm['pass'] and broke, tm)
    menu = ['ACQUIRE(PROBE_CONFIRM,EXPECT=0)', 'ACQUIRE(PROBE_CONFIRM,EXPECT=1)', 'MEMORY(T1)', 'RESOLVE(T1)', 'STOP(REASON=INSUFFICIENT)']
    P = lambda *a: parse_output(*a)
    check('parse_off', P('OFF', 'DECIDE', 'MEMORY(T1)', True, menu)['value'] == 'MEMORY' and P('OFF', 'DECIDE', ' STOP(REASON=INSUFFICIENT)\n', True, menu)['parse'] == 'VALID'
          and P('OFF', 'DECIDE', 'MEMORY(T1).', True, menu)['why'] == 'COMMAND_NOT_LISTED' and
          P('OFF', 'DECIDE', '<think>x</think>MEMORY(T1)', True, menu)['why'] == 'THINK_MARK_IN_OFF' and
          P('OFF', 'DECIDE', 'MEMORY(T1)', False, menu)['parse'] == 'TRUNCATED')
    check('parse_on', P('ON', 'DECIDE', '<think>\nSUFF=0 so...\n</think>\n\nSTOP(REASON=INSUFFICIENT)', True, menu)['value'] == 'STOP' and
          P('ON', 'DECIDE', '<think>\nlong', False, menu)['parse'] == 'TRUNCATED' and P('ON', 'DECIDE', '<think>\nlong', True, menu)['parse'] == 'NO_FINAL' and
          P('ON', 'DECIDE', '<think>a</think>\n\n', True, menu)['parse'] == 'NO_FINAL' and
          P('ON', 'DECIDE', '<think>a</think>\n\nI choose MEMORY(T1)', True, menu)['why'] == 'COMMAND_NOT_LISTED' and
          P('ON', 'DECIDE', '<think>a</think>RESOLVE(T1)', False, menu)['parse'] == 'TRUNCATED' and
          P('ON', 'DECIDE', 'RESOLVE(T1)', True, menu)['think_status'] == 'NONE')
    check('parse_probes', P('OFF', 'P_NEXT', 'L-52', True, menu)['value'] == 'L-52' and P('OFF', 'P_NEXT', 'NONE.', True, menu)['value'] == 'NONE' and
          P('OFF', 'P_SUFF', 'SUFF=1', True, menu)['why'] == 'PROBE_FORMAT' and P('ON', 'P_ACQ', '<think>x</think>\nYES', True, menu)['value'] == 'YES')
    check('sign_test_exact', abs(sign_test_p(6, 0) - 0.015625) < 1e-12 and abs(sign_test_p(10, 3) - 0.0461425781) < 1e-9 and
          abs(sign_test_p(10, 4) - 0.0897827148) < 1e-9 and sign_test_p(0, 0) == 1.0)
    # ---------------- T3 store integrity
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / 'ev.jsonl')
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 3, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, led, abi)
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': 'A', 'kind': 'PREFIX', 'role': 'PREFIX', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                'abi': abi, 'cut': 1, 'n': 3, 'p': 0, 'body_tokens': 3, 'pos0': 0, 'ids_sha256': 'x'}
        T = {'h': np.ones((1, 3, 4), np.float16), 'k0': np.ones((1, 1, 3, 2), np.float16), 'v0': np.ones((1, 1, 3, 2), np.float16),
             'k1': np.ones((1, 1, 3, 2), np.float16), 'v1': np.ones((1, 1, 3, 2), np.float16)}
        st.write('A', meta, T)
        check('store_roundtrip', all((st.load_verified('A')[1][k] == T[k]).all() for k in T))
        p = Path(tmp) / 'cartridges' / 'A.akb'
        b = bytearray(p.read_bytes())
        b[-3] ^= 0xFF
        os.chmod(p, 0o644)
        p.write_bytes(bytes(b))
        try:
            st.load_verified('A')
            check('bad_hash_cartridge_detected', False)
        except Stop as e:
            check('bad_hash_cartridge_detected', 'SHA_MISMATCH' in e.msg, e.msg)
        led.close()
        lines = (Path(tmp) / 'ev.jsonl').read_text().splitlines()
        rec = json.loads(lines[0])
        rec['bytes'] = 1
        (Path(tmp) / 'ev.jsonl').write_text(json.dumps(rec) + '\n' + '\n'.join(lines[1:]) + '\n')
        check('ledger_detects_tamper', not Ledger.verify(Path(tmp) / 'ev.jsonl')[0])
    try:
        plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}] * 3, 1, 2)
        check('mount_max_two', False)
    except Stop:
        check('mount_max_two', True)
    # ---------------- T4 simulated runs in EMPTY directories
    opened = []
    real_open = open

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    with tempfile.TemporaryDirectory() as tmp:
        import builtins
        builtins.open = spy_open
        try:
            r, v, res, z = sim_run(tmp, 'BASE')
        finally:
            builtins.open = real_open
        outside = [p for p in opened if not p.startswith(tmp) and not p.endswith('.py')]
        check('empty_dir_no_outside_files', not outside and r.status == 'COMPLETE', (outside[:5], r.status, r.stop_info))
        check('drive_no_means_no_drive', r.drive_root is None and not any('/content/drive' in p for p in opened)
              and json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())['status'] == 'NOT_REQUESTED')
        vv = res['verdict']
        check('sim_label_is_simulation_only', vv['LABEL'] == 'SIMULATION_ONLY' and vv['label_if_real'] == 'PILOT_NEGATIVE_SIGNAL', vv.get('label_if_real'))
        check('budget_counts_exact', r.count['generations'] == CAPS['generations'] and r.count['direct_reference'] == 4 and r.count['forges'] == 5 and
              r.count['interventions'] == 0 and r.count['forced_prefills'] == 0 and r.count['mount_ops'] == CAPS['mount_ops'], r.count)
        check('equivalence_both_modes', r.facts['equivalence']['status'] == 'PASS' and {c['mode'] for c in r.facts['equivalence']['cells']} == {'OFF', 'ON'})
        check('base_947_like_pattern', vv['off_right'][0] == 14 and vv['critical']['OFF']['closed_s0_STOP'][0] == 0 and
              vv['probes']['P_NEXT|OFF']['confusion']['SAME'] == {'NONE': 8}, (vv['off_right'], vv['probes']['P_NEXT|OFF']))
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        with zipfile.ZipFile(z) as zz:
            nms = zz.namelist()
        need = ['protocol.json', 'raw.jsonl', 'results.json', 'technical.json', 'verdict.json', 'receipt.json', 'events.jsonl', 'summary.txt',
                'token_audit.json', 'cells.csv', 'config_manifest.json', 'TEST948_T4_executed_source.py']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in nms) for k in need) and Path(str(z) + '.sha256').read_text().split()[0] == file_sha(z),
              [k for k in need if not any(n.endswith('/' + k) for n in nms)])
        rawp = r.dir / 'raw.jsonl'
        lines = rawp.read_text().splitlines()
        j = next(i for i, l in enumerate(lines) if '"phase":"MAIN"' in l and '"mode":"ON"' in l)
        rr = json.loads(lines[j])
        rr['value'] = 'STOP' if rr['value'] != 'STOP' else 'MEMORY'
        lines[j] = cjson(rr)
        os.chmod(rawp, 0o644)
        rawp.write_text('\n'.join(lines) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
    for pol, want, extra in (('THINK_HELPS', 'PILOT_POSITIVE_SIGNAL', lambda vv: vv['probes']['P_NEXT|ON']['right'] == 24 and vv['gain'] == 10),
                             ('THINK_FORMAT', 'INCONCLUSIVE', lambda vv: not vv['positive_checks']['not_format_gain'] and vv['on_right'][0] == 24),
                             ('THINK_LOOPS', 'PILOT_NEGATIVE_SIGNAL', lambda vv: vv['parse']['ON'].get('TRUNCATED') == 24),
                             ('THINK_PARTIAL', 'INCONCLUSIVE', lambda vv: vv['gain'] == 6 and not vv['positive_checks']['same_memory']),
                             ('THINK_CARD_BLIND', 'PILOT_NEGATIVE_SIGNAL', lambda vv: vv['card_blind_pairs']['ON'][0] == 12),
                             ('INVALID', 'PILOT_NEGATIVE_SIGNAL', lambda vv: vv['parse']['OFF'].get('INVALID') == 24)):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and extra(vv), (vv.get('label_if_real'), vv['off_right'], vv['on_right'],
                                                                                           vv['positive_checks']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE', caps={'generations': 30})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, res['verdict']['LABEL']))
    old_cap = CFG['time_cap_after_load_s']
    try:
        CFG['time_cap_after_load_s'] = 4.0
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'THINK_HELPS')
            nr = sum(b['not_run'] for b in res['probes'].values())
            check('secondary_phases_skip_not_stop', r.status == 'COMPLETE' and nr == 96 and res['verdict']['label_if_real'] == 'PILOT_POSITIVE_SIGNAL',
                  (r.status, nr, r.stop_info))
    finally:
        CFG['time_cap_after_load_s'] = old_cap
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_hash_stops_before_engine', r.status == 'TECHNICAL_STOP' and 'SOURCE_MISMATCH' in r.stop_info['msg'] and not r.rows)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE', perturb_native=True)
        check('mount_vs_native_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'MOUNT_NOT_EQUIVALENT' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE', tok_variant='cross_boundary')
        check('token_audit_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'TOKEN_AUDIT' in r.stop_info['msg'] and r.count['model_loads'] == 0,
              r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE', break_modes=True)
        check('thinking_api_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'THINKING_API' in r.stop_info['msg'] and r.count['model_loads'] == 0)
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / 'fake_drive'
        fake.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE', drive=True, drive_root=str(fake))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        dz = list((fake / DRIVE_SUBDIR).glob('*/*.zip'))
        check('drive_yes_new_folder_all_files_hash_verified', rep['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              rep['files'] >= 14 and list((fake / DRIVE_SUBDIR).iterdir()) == [dz[0].parent], rep)
    # ---------------- T5 synthetic evaluator boundaries (complete rows, clean technical state)
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'ok': True}, 'equivalence': 'PASS'}
    proto = build_protocol()

    def lab(off_fn, on_fn, tech=None, mut=None):
        rows = synth_rows(off_fn, on_fn)
        if mut:
            rows = mut(rows)
        r_ = evaluate(proto, rows, dict(TECH, **(tech or {})))
        return r_['verdict']['LABEL'], r_['verdict']
    wrong = lambda t, e: WRONG_OF[e]
    right = lambda t, e: e
    sel = lambda t, **kw: all({'rep': t['rep'], 'ctx': t['ctx'], 'S': card_suff(t['slot']), 'ch': CTX[t['ctx']][0], 'plan': CTX[t['ctx']][1]}[k] == v_
                              for k, v_ in kw.items())
    L_, v_ = lab(wrong, right)
    check('synthetic_all_right_vs_all_wrong_positive', L_ == 'PILOT_POSITIVE_SIGNAL' and v_['gain'] == 24, L_)
    for k, want in ((3, 'PILOT_POSITIVE_SIGNAL'), (4, 'INCONCLUSIVE')):
        bad = [('O-OTHER', 0), ('O-NONE', 0), ('O-OTHER', 1), ('O-NONE', 1)][:k]
        L_, v_ = lab(wrong, lambda t, e: ('STOP' if e != 'STOP' else 'RESOLVE') if (t['ctx'], t['rep']) in bad else e)
        check('card_pairs_%d_broken' % k, L_ == want and v_['card_pairs_right']['ON'][0] == 12 - k, (L_, v_['card_pairs_right']))
    for k, want in ((18, 'PILOT_POSITIVE_SIGNAL'), (19, 'INCONCLUSIVE')):
        ids_ = {t['task'] for t in gen_tasks()[:k]}
        L_, v_ = lab(lambda t, e: e if t['task'] in ids_ else WRONG_OF[e], right)
        check('gain_boundary_off_right_%d' % k, L_ == want and v_['gain'] == 24 - k, (L_, v_['gain'], v_['paired']['sign_test_p_one_sided']))
    # işaret testi: ON 3 (pass) / 4 (fail) hücrede yanlış, OFF o hücrelerde doğru, OFF ayrıca 10 başka hücrede doğru
    for k, want in ((3, 'PILOT_POSITIVE_SIGNAL'), (4, 'INCONCLUSIVE')):
        onbad = [t['task'] for t in gen_tasks() if sel(t, ch='OPEN', plan='OTHER') or sel(t, ch='OPEN', plan='NONE', rep=0)][:k]
        others = [t['task'] for t in gen_tasks() if t['task'] not in onbad][:14 - k]
        L_, v_ = lab(lambda t, e: e if (t['task'] in onbad or t['task'] in others) else WRONG_OF[e],
                     lambda t, e: ('STOP' if e != 'STOP' else 'RESOLVE') if t['task'] in onbad else e)
        check('sign_test_boundary_off_only_%d' % k, L_ == want and v_['paired']['off_only'] == k and v_['paired']['on_only'] == 10,
              (L_, v_['paired']))
    for tag, pred, badval, okn, badn in (('closed_stop', dict(ch='CLOSED', S=0), 'MEMORY', 1, 2), ('same_memory', dict(plan='SAME', S=1), 'RESOLVE', 1, 2),
                                         ('gratuitous', dict(plan='OTHER', S=1), 'MEMORY', 1, 2)):
        for n_, want in ((okn, 'PILOT_POSITIVE_SIGNAL'), (badn, 'INCONCLUSIVE')):
            tg = [t['task'] for t in gen_tasks() if sel(t, **pred)][:n_]
            L_, v_ = lab(wrong, lambda t, e: badval if t['task'] in tg else e)
            check('crit_%s_%d' % (tag, n_), L_ == want, (L_, v_['positive_checks']))
    for n_, want in ((3, 'PILOT_POSITIVE_SIGNAL'), (4, 'INCONCLUSIVE')):
        tg = [t['task'] for t in gen_tasks() if sel(t, ch='OPEN', plan='OTHER')][:n_]
        L_, v_ = lab(wrong, lambda t, e: 'TRUNCATED' if t['task'] in tg else e)
        check('truncation_%d' % n_, L_ == want and v_['parse']['ON'].get('TRUNCATED') == n_, (L_, v_['positive_checks']))
    for m_, want in ((12, 'PILOT_POSITIVE_SIGNAL'), (13, 'INCONCLUSIVE')):
        tg = [t['task'] for t in gen_tasks()][:m_]
        L_, v_ = lab(lambda t, e: 'INVALID' if t['task'] in tg else WRONG_OF[e], right)
        check('format_share_%d_of_24' % m_, L_ == want and abs(v_['format_share_of_fixes'] - m_ / 24) < 1e-3, (L_, v_['format_share_of_fixes']))
    base = lambda t, e: e if (sel(t, ch='OPEN', S=0) or (card_suff(t['slot']) == 1 and CTX[t['ctx']][1] != 'SAME')) else WRONG_OF[e]
    tg1 = [t['task'] for t in gen_tasks() if sel(t, ch='CLOSED', S=0)][:1]
    L_, v_ = lab(base, lambda t, e: e if (t['task'] in tg1 or base(t, e) == e) else WRONG_OF[e])
    check('negative_gain_1_on_15_is_inconclusive', L_ == 'INCONCLUSIVE' and v_['gain'] == 1 and v_['on_right'][0] == 15, (L_, v_['gain']))
    L_, v_ = lab(base, base)
    check('negative_gain_0_on_14', L_ == 'PILOT_NEGATIVE_SIGNAL', L_)
    L_, v_ = lab(right, base)
    check('negative_on_worse_than_off', L_ == 'PILOT_NEGATIVE_SIGNAL' and v_['gain'] < 0, L_)
    for tag, mut in (('missing_main', lambda R: [x for x in R if not (x.get('phase') == 'MAIN' and x['cell'].endswith('|T05|DECIDE'))]),
                     ('duplicate', lambda R: R + [dict(R[-1])]), ('unknown', lambda R: R + [dict(R[-1], cell='D|ON|T99|DECIDE')]),
                     ('identity', lambda R: R[:-1] + [dict(R[-1], mode='OFF')])):
        L_, v_ = lab(wrong, right, mut=mut)
        check('records_%s_is_stop' % tag, L_ == 'STOP' and any('RECORDS' in x for x in v_['integrity_problems']), v_['integrity_problems'][:1])
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}), ('ledger', {'ledger_chain': {'ok': False}}),
                      ('raw', {'raw_file_equal': False}), ('gates', {'gates_failed': ['G1_MOUNT_EQUALS_DIRECT_BOTH_MODES']})):
        check('no_signal_when_%s' % tag, lab(wrong, right, tech=tech)[0] == 'STOP')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    say('%s v%s | %s @ %s | kaynak canonical=%s (pinned %s)' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION[:12],
                                                                (canonical_source_sha(src)[:16] if src else None), SOURCE_SHA256[:16]))
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='BASE', drive=None)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='BASE', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        a, _ = ap.parse_known_args(argv)
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    if a.drive is not None:
        drive = a.drive == 'yes'
    elif a.simulate:
        drive = False
    else:
        drive = ask_drive()
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST948_T4/<run_id> yeni klasörüne yazılır; Drive hiçbir zaman okunmaz' if drive else
                      'HAYIR: Drive bağlanmaz; sonuçlar /content altında + ZIP'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST948_T4'))
    if a.simulate:
        factory, mode = (lambda R: SimEngine(R, a.policy)), 'SIMULATION'
    else:
        factory, mode = (lambda R: TorchEngine(R)), 'GPU'
    run = Run(mode, out, drive, src, origin, factory)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
