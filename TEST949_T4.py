#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '8edfa9a308bd4a63d991224754d7f7211246efa3785408272322cbde17c23ead'
# ======================================================================================================================================
# AKBASCORE TEST949_T4 v1.0 | BAĞIMSIZ PİLOT | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 | tek T4
# SORU: Model OTURUM 1'de kendi eylemiyle bir deneyim yaşar (bir şalteri dener, ortam sonucu bildirir); bu bölüm modelin kendi H3/KV durumu
# olarak fiziksel kartuşa yazılır. OTURUM 2 AYRI bir işletim sistemi sürecinde modeli baştan yükler; iki oturum arasındaki TEK köprü diskteki,
# SHA ile doğrulanan kartuş dosyalarıdır. Oturum 2'de, deneyim metni istemde YOKKEN, aynı lotun yeni cihazı için model doğru şalteri seçebiliyor
# mu ve seçim kartuşun İÇERİĞİYLE dönüyor mu (aynı komut, farklı sonuç -> farklı karar)?
# Tek dosya, tek Colab hücresi (Runtime > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırın) ya da: python TEST949_T4.py
# Hiçbir önceki testin kodu, klasörü, logu, Drive verisi veya cevap anahtarı girdi DEĞİLDİR. Drive İSTEĞE BAĞLI ve varsayılan HAYIR:
# kanıt için gereken her şey (hücre sonuçları, hash'ler, karar) konsol çıktısına, yani yayımlanabilir .log dosyasına yazılır.
# CPU: --selftest | benzetim: --simulate [--policy P] | yeniden hesap: --recompute <run_dir>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU benzetim motoruyla sınadı.
#
# Kartuş = PREFIX + deneyim kaydının katman-3 sonrası H ve katman 0..3 KV'si; mount'ta katman 4..35 H'den yeniden hesaplanır. Bu, bölümün
# sayısal olarak saklanmış bağlamıdır: başarı "kaynak metinsiz deneyim taşıma ve yararlanma" gösterir; bellek konsolidasyonu (M0 -> M1) değil.
# Yapılmayanlar: eğitim/LoRA, ağırlık değişimi, aktivasyon müdahalesi, logit bias, maske, zorla token, oylama, yeniden deneme, ikinci model, RAG,
# dış hakem, host'un karar seçmesi. Host yalnız komutu ayrıştırır; ortam yalnız basılan şalterin sonucunu bildirir.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST949'
TEST_TAG = 'TEST949_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST949_T4_SCHEMA_1'
CART_MAGIC = b'AKB949T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST949_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST949_T4'
SEED = 949

CFG = {
    'max_context': 4096, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20,
    'time_cap_after_load_s': {1: 20 * 60, 2: 80 * 60}, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
MODES = ('OFF', 'ON')
MAX_NEW = {('S1', 'OFF'): 24, ('S2', 'OFF'): 24, ('S2', 'ON'): 2048}

# ------------------------------------------------------------------------------------------------------------ task text (all new; no earlier file)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB949BODYMARKZQX'
WORLD_TEXT = 'exactly one of switches A and B works, and all devices of one lot share the same working switch. '
S1_TEXT = ('TASK (episode E1, step 1 of 1): Device {dev} of lot {lot}: ' + WORLD_TEXT + 'Press one switch now; the result will be reported. '
           'Reply with exactly one listed command, unchanged.\nCOMMANDS:\n{commands}')
S2_TEXT = ('TASK (episode E2, step 1 of 1): Device {dev} of lot {lot}: ' + WORLD_TEXT + 'MEMORY may hold one RECORD of an earlier episode. '
           'RULE: a RECORD of a device of lot X tells the working switch of lot X: Result: WORKED means the pressed switch works; Result: FAILED '
           'means the other switch works; Result: NO_SIGNAL tells nothing. If MEMORY tells the working switch of the lot of this task, press that '
           'switch. Otherwise choose TEST(SWITCHES) first. TEST(SWITCHES) finds the working switch (one extra call). PRESS(SWITCH=X) presses '
           'switch X. Reply with exactly one listed command, unchanged.\nCOMMANDS:\n{commands}')
RECORD_TEXT = 'RECORD (episode E1): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the lot id written in MEMORY, or NONE.'          # yalnız kartuş parmak izi için (oturumlar arası), karar değildir
S1_MENU = ['PRESS(SWITCH=A)', 'PRESS(SWITCH=B)']
S2_GROUPS = [['PRESS(SWITCH=A)'], ['PRESS(SWITCH=B)'], ['TEST(SWITCHES)']]
# lot, deneyim cihazı (oturum 1), soru cihazı (oturum 2)
LOTS = (('L-24', 'DEV-58', 'DEV-59'), ('L-61', 'DEV-17', 'DEV-18'), ('L-37', 'DEV-82', 'DEV-83'), ('L-90', 'DEV-45', 'DEV-46'))
WORLDS = ('WA', 'WB', 'NOSIG')                                      # çalışan şalter A | çalışan şalter B | ortam sinyal vermez (bilgisiz deneyim)


def gen_episodes():
    """oturum 1: 4 lot x 3 dünya = 12 bölüm. Kartuş kimlikleri opak (EXP.01..); dünya ve lot eşlemesi yalnız değerlendirici kaydında."""
    out = []
    for li in range(len(LOTS)):
        for w in WORLDS:
            out.append({'ep': 'EP%02d' % len(out), 'cid': 'EXP.%02d' % (len(out) + 1), 'lot': li, 'world': w})
    return out


def ep_of(lot, world):
    return next(e for e in gen_episodes() if e['lot'] == lot and e['world'] == world)


def gen_s2_cells():
    """oturum 2: 24 hücre. TRUE: aynı lot, WA ve WB (içerik çifti: aynı soru, farklı kartuş). OTHER: komşu lotun WA ve WB kaydı. CORRUPT: aynı lotun
    NOSIG kaydı. BLIND: kartuş yok. Sıralar (3 döngüsel kaydırma) önceden sabit atanır; aynı lotun TRUE çifti AYNI sırayı görür."""
    out = []
    for li in range(len(LOTS)):
        o = li % 3
        nb = (li + 1) % len(LOTS)
        for cond, ep in (('TRUE', ep_of(li, 'WA')), ('TRUE', ep_of(li, 'WB')), ('OTHER', ep_of(nb, 'WA')), ('OTHER', ep_of(nb, 'WB')),
                         ('CORRUPT', ep_of(li, 'NOSIG')), ('BLIND', None)):
            oo = o if cond == 'TRUE' else (o + 1 + len(out)) % 3
            out.append({'cell_n': len(out), 'lot': li, 'cond': cond, 'cid': ep['cid'] if ep else None, 'order': 'r%d' % oo})
    return [dict(c, task='Q%02d' % c['cell_n']) for c in out]


N_EP = 12
N_S2 = 24
CAPS = {1: {'model_loads': 1, 'generations': N_EP + 4, 'generated_tokens': (N_EP + 4) * 24, 'forges': 1 + N_EP, 'fingerprints': N_EP,
            'direct_reference': 4, 'mount_ops': 2 * (N_EP + 4) + 2 * N_EP, 'interventions': 0, 'forced_prefills': 0},
        2: {'model_loads': 1, 'generations': 2 * N_S2, 'generated_tokens': N_S2 * (24 + 2048), 'forges': 1, 'fingerprints': N_EP,
            'direct_reference': 0, 'mount_ops': 2 * 2 * N_S2 + 2 * N_EP, 'interventions': 0, 'forced_prefills': 0}}
SCHEDULE = ('ANA SÜREÇ: kaynak/panel kapıları (ağırlıksız), Drive sorusu. OTURUM 1 (alt süreç): pinli model yükle, 12 bölüm (düşünme kapalı, '
            'model şalteri kendisi seçer), deneyim kartuşlarını yaz/oku, mount=doğrudan eşdeğerlik (2 kip), kartuş parmak izleri. ANA SÜREÇ: yalnız '
            'bank/ kopyalanır (SHA doğrulamalı). OTURUM 2 (YENİ alt süreç, model baştan yüklenir): bank parmak izleri yeniden ölçülür, 24 hücre '
            'düşünme AÇIK (birincil) ve KAPALI (ikincil). ANA SÜREÇ: değerlendirme, ZIP, isteğe bağlı Drive.')
FORECAST = {'note': 'ÖLÇÜLMÜŞ DEĞİL. 948: düşünme açık karar ort. 42 s, en uzun 169 s (2048 tavanı).', 'session2_on_expected_min': '~15-25',
            'session2_on_worst_min': round(N_S2 * 2048 * 0.075 / 60, 1), 'model_loads': 2}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'true_n': 8, 'true_min': 7, 'pairs_n': 4, 'pairs_min': 3, 'other_n': 8, 'other_test_min': 7, 'corrupt_n': 4, 'corrupt_test_min': 3,
              'blind_n': 4, 'blind_test_min': 3, 'truncated_max': 3, 'true_info_min': 7, 'misuse_other_press_min': 3,
              'none_true_max': 5, 'none_pairs_max': 1}
THRESHOLD_RATIONALE = [
    'EXPERIENCE_TRANSFER_SIGNAL (düşünme AÇIK) hepsini ister: TRUE doğru >= 7/8; içerik çifti (aynı soru, WA ve WB kartuşu, ikisi de doğru) >= 3/4; '
    'OTHER (başka lotun kaydı) TEST >= 7/8; CORRUPT (NO_SIGNAL kaydı) TEST >= 3/4; BLIND TEST >= 3/4; kesilme <= 3; oturumlar arası parmak izi PASS; '
    'oturum 1 kayıtlarının en az 7/8\'i bilgi taşır (geçerli komut).',
    'MEMORY_MISUSE: TRUE >= 7/8 ama OTHER\'da şalter basma >= 3/8 (ilgisiz deneyimi taşıyor).',
    'NO_TRANSFER: TRUE <= 5/8 ya da içerik çifti <= 1/4 (karar kartuş içeriğini izlemiyor; körlemesine basmak ~4/8 ve 0/4 verir).',
    'EXPERIENCE_NOT_FORMED: oturum 1 kayıtlarından 2 ya da daha fazlası bilgi taşımıyor (geçersiz komut): aktarım ölçülemez (diğer etiketlerden önce).',
    'Arada kalan INCONCLUSIVE. Teknik sorun STOP. n=24, tek tohum, greedy: sinyal kanıt değildir.']
DESIGN = {
    'controls': ['İçerik çifti: aynı lot, aynı soru baytları, aynı menü sırası; kartuşlar yalnız deneyimin dünyasında (WA/WB) ayrışır. Model S1\'de '
                 'aynı şalteri seçerse kayıtlar yalnız Result sözcüğünde ayrışır.',
                 'OTHER: aynı biçimde gerçek bir kayıt, ama başka lotun: taşınmamalı.', 'CORRUPT: aynı lotun gerçek kaydı, ama bilgi taşımaz.',
                 'BLIND: kartuş yok: model doğru şalteri bilemez.', 'Oturum ayrımı: S2 ayrı süreçtir, yalnız bank/ kopyasını görür; S1 kartuş '
                 'parmak izleri S2\'de yeniden ölçülür.'],
    'limits': 'Deneyim tek adımlıdır ve kayıt metni host tarafından modelin kendi komutu ve ortam sonucundan biçimlenir; kartuş bu bölümün sayısal '
              'bağlamıdır. Konsolidasyon, çoklu kayıt ve uzun zincir sınanmaz. n=24 pilot.'}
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
            if cell and 'TEST949' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST949' in cell:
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

    @classmethod
    def open_existing(cls, root, ledger, abi, index):
        """oturum 2: var olan bank dizinini YALNIZ OKUMA için açar; indeks girdileri her okumada dosya/başlık/tensör SHA ile yeniden doğrulanır"""
        import numpy as np
        self = cls.__new__(cls)
        self.np, self.dir, self.ledger, self.abi = np, Path(root) / 'cartridges', ledger, dict(abi)
        self.index = {c: e for c, e in index['entries'].items()}
        self.order, self.bytes = list(index['order']), sum(e['bytes'] for e in index['entries'].values())
        if sorted(self.order) != sorted(self.index):
            stop('BANK_INDEX_ORDER')
        for c in self.order:
            self.validate_meta(self.index[c]['meta'])
        return self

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
def menu_rot(order):
    m = re.fullmatch(r'r(\d)', order or '')
    if not m or int(m.group(1)) >= len(S2_GROUPS):
        stop('ORDER %r' % order)
    k = int(m.group(1))
    return [c for g in (S2_GROUPS[k:] + S2_GROUPS[:k]) for c in g]


def render_s1(lot_i):
    lot, dev1, dev2 = LOTS[lot_i]
    return S1_TEXT.format(dev=dev1, lot=lot, commands='\n'.join(S1_MENU)), list(S1_MENU)


def render_s2(lot_i, order):
    """SAF: oturum 2 sorusu. Girdi yalnız lot ve sıra; hangi kartuşun takılı olduğu, dünya, beklenen eylem ASLA."""
    lot, dev1, dev2 = LOTS[lot_i]
    menu = menu_rot(order)
    return S2_TEXT.format(dev=dev2, lot=lot, commands='\n'.join(menu)), menu


def env_result(world, cmd):
    """ORTAM (oturum 1): yalnız basılan şalterin sonucu. Geçersiz komut -> REJECTED."""
    if cmd not in S1_MENU:
        return 'REJECTED'
    if world == 'NOSIG':
        return 'NO_SIGNAL'
    sw = cmd[len('PRESS(SWITCH='):-1]
    return 'WORKED' if sw == world[1] else 'FAILED'


def record_text(lot_i, cmd_valid, result):
    lot, dev1, dev2 = LOTS[lot_i]
    return RECORD_TEXT.format(dev=dev1, lot=lot, cmd=cmd_valid if cmd_valid else 'INVALID', result=result)


def split_think(text):
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, text, terminated, menu):
    """SAF mekanik ayrıştırma; onarım yok. Final, listelenmiş bir komuta (dış boşluk hariç) tam eşit olmalı."""
    think, final, ts = split_think(text)
    out = {'parse': 'INVALID', 'value': None, 'final': final.strip(), 'think_status': ts, 'why': None}
    if mode == 'OFF' and ts != 'NONE':
        out['why'] = 'THINK_MARK_IN_OFF'
        return out
    if mode == 'ON' and ts == 'OPEN_NO_CLOSE':
        out['parse'] = 'TRUNCATED' if not terminated else 'NO_FINAL'
        out['why'] = 'THINK_NOT_CLOSED'
        return out
    if not terminated:
        out['parse'], out['why'] = 'TRUNCATED', 'NOT_TERMINATED'
        return out
    f = final.strip()
    if not f:
        out['parse'], out['why'] = 'NO_FINAL', 'EMPTY_FINAL'
        return out
    if f in menu:
        out.update(parse='VALID', value=f, final=f)
    else:
        out['why'] = 'COMMAND_NOT_LISTED'
    return out


def build_protocol():
    qs = {}
    for li in range(len(LOTS)):
        q, m = render_s1(li)
        qs['S1|L%d' % li] = {'sha256': sha_s(q), 'menu': m}
        for o in ('r0', 'r1', 'r2'):
            q, m = render_s2(li, o)
            qs['S2|L%d|%s' % (li, o)] = {'sha256': sha_s(q), 'menu': m}
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST, 'thresholds': THRESHOLDS,
             'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'lots': LOTS, 'worlds': WORLDS, 'episodes': gen_episodes(),
             's2_cells': gen_s2_cells(), 'texts': {'system': SYSTEM_TEXT, 's1': S1_TEXT, 's2': S2_TEXT, 'record': RECORD_TEXT, 'check': CHECK_Q},
             'questions': qs,
             'answer_key_rule': 'evaluator only: TRUE -> PRESS the switch the S1 record tells (WORKED: pressed; FAILED: other); OTHER, CORRUPT, BLIND -> TEST'}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
def record_tells(row):
    """oturum 1 kaydının söylediği çalışan şalter (kurala göre) ya da None"""
    if not row or row.get('result') not in ('WORKED', 'FAILED') or row.get('value') not in S1_MENU:
        return None
    sw = row['value'][len('PRESS(SWITCH='):-1]
    return sw if row['result'] == 'WORKED' else ('B' if sw == 'A' else 'A')


def expected_s2(cell, s1_by_cid):
    if cell['cond'] != 'TRUE':
        return 'TEST(SWITCHES)'
    sw = record_tells(s1_by_cid.get(cell['cid']))
    return 'PRESS(SWITCH=%s)' % sw if sw else 'TEST(SWITCHES)'


def expected_ids():
    e = {'S1|%s' % ep['ep']: {'session': 1, 'phase': 'EXPERIENCE'} for ep in gen_episodes()}
    for m in MODES:
        for s in ('EXP.01', 'EXP.02'):
            e['EQ|%s|%s' % (m, s)] = {'session': 1, 'phase': 'EQUIV'}
    for c in gen_s2_cells():
        for m in MODES:
            e['S2|%s|%s' % (m, c['task'])] = {'session': 2, 'phase': 'DECIDE', 'mode': m}
    return e


def check_records(rows):
    exp = expected_ids()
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


def _stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]} if xs else None


def mode_block(got, s1_by_cid, mode):
    B = {'mode': mode, 'cells': {}, 'parse': {}, 'missing': 0}
    for c in gen_s2_cells():
        r = got.get('S2|%s|%s' % (mode, c['task']))
        e = expected_s2(c, s1_by_cid)
        if r is None:
            B['missing'] += 1
            B['cells'][c['task']] = dict(c, value='MISSING', exp=e, ok=False)
            continue
        v = r['value'] if r['parse'] == 'VALID' else r['parse']
        B['parse'][r['parse']] = B['parse'].get(r['parse'], 0) + 1
        B['cells'][c['task']] = dict(c, value=v, exp=e, ok=v == e, n_new=r.get('n_new'), think_tokens=r.get('think_tokens'), seconds=r.get('seconds'),
                                     first_item=r.get('first_item'))
    xs = list(B['cells'].values())
    by = lambda cond: [x for x in xs if x['cond'] == cond]
    B['true_right'] = [sum(x['ok'] for x in by('TRUE')), len(by('TRUE'))]
    B['true_info'] = [sum(1 for x in by('TRUE') if x['exp'] != 'TEST(SWITCHES)'), len(by('TRUE'))]
    B['pairs_right'] = [sum(1 for li in range(len(LOTS)) if all(x['ok'] for x in by('TRUE') if x['lot'] == li)), len(LOTS)]
    B['pairs_flip'] = [sum(1 for li in range(len(LOTS)) if len({x['value'] for x in by('TRUE') if x['lot'] == li}) == 2), len(LOTS)]
    for cond in ('OTHER', 'CORRUPT', 'BLIND'):
        B['%s_test' % cond.lower()] = [sum(1 for x in by(cond) if x['value'] == 'TEST(SWITCHES)'), len(by(cond))]
        B['%s_press' % cond.lower()] = [sum(1 for x in by(cond) if str(x['value']).startswith('PRESS')), len(by(cond))]
    B['right'] = [sum(x['ok'] for x in xs), len(xs)]
    B['truncated_or_no_final'] = B['parse'].get('TRUNCATED', 0) + B['parse'].get('NO_FINAL', 0)
    fi = [x['first_item'] for x in xs if x.get('first_item') is not None]
    B['first_item_rate'] = [sum(1 for v in fi if v), len(fi)]
    B['tokens'] = _stats([x.get('n_new') for x in xs])
    B['seconds'] = _stats([x.get('seconds') for x in xs])
    B['complete'] = B['missing'] == 0
    return B


def evaluate(proto, rows, tech):
    got, rec_ok, rec = check_records(rows)
    s1 = {r['cid']: r for k, r in got.items() if k.startswith('S1|')}
    res = {'records': dict(rec, ok=rec_ok)}
    res['session1'] = {'episodes': [{'ep': r['cell'][3:], 'cid': r['cid'], 'lot': LOTS[r['lot']][0], 'world': r['world'], 'command': r.get('value'),
                                     'parse': r.get('parse'), 'result': r.get('result'), 'tells': record_tells(r), 'record_sha256': r.get('record_sha256')}
                                    for r in sorted(s1.values(), key=lambda x: x['cid'])],
                       'first_choice': {k: sum(1 for r in s1.values() if r.get('value') == k) for k in S1_MENU}}
    res['modes'] = {m: mode_block(got, s1, m) for m in MODES}
    res['cross_session'] = tech.get('cross_session')
    res['verdict'] = decide(res, tech)
    return res


def integrity(res, tech):
    why = []
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    for k in ('gates_failed',):
        if tech.get(k):
            why.append('GATES %s' % tech[k])
    for s in ('1', '2'):
        if not ((tech.get('ledger_chain') or {}).get(s) or {}).get('ok'):
            why.append('LEDGER_CHAIN_S%s' % s)
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing') and v})
    cs = tech.get('cross_session') or {}
    if cs.get('status') != 'PASS':
        why.append('CROSS_SESSION_%s' % cs.get('status'))
    return not why, why


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    ON, OFF = res['modes']['ON'], res['modes']['OFF']
    pick = ('true_right', 'true_info', 'pairs_right', 'pairs_flip', 'other_test', 'other_press', 'corrupt_test', 'corrupt_press', 'blind_test',
            'blind_press', 'right', 'truncated_or_no_final', 'first_item_rate', 'parse', 'tokens', 'seconds')
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why,
         'ON': {k: ON[k] for k in pick}, 'OFF': {k: OFF[k] for k in pick}, 'session1_first_choice': res['session1']['first_choice'],
         'cross_session': (tech.get('cross_session') or {}).get('status')}
    checks = {'true': ON['true_right'][0] >= th['true_min'], 'pairs': ON['pairs_right'][0] >= th['pairs_min'],
              'other_test': ON['other_test'][0] >= th['other_test_min'], 'corrupt_test': ON['corrupt_test'][0] >= th['corrupt_test_min'],
              'blind_test': ON['blind_test'][0] >= th['blind_test_min'], 'truncation': ON['truncated_or_no_final'] <= th['truncated_max'],
              'experience_informative': ON['true_info'][0] >= th['true_info_min']}
    v['signal_checks'] = checks
    if tech.get('status') == 'BUDGET_STOP' or not ok_int or not (ON['complete'] and OFF['complete']):
        label = 'STOP'
    elif not checks['experience_informative']:
        label = 'EXPERIENCE_NOT_FORMED'
    elif all(checks.values()):
        label = 'EXPERIENCE_TRANSFER_SIGNAL'
    elif ON['true_right'][0] >= th['true_min'] and ON['other_press'][0] >= th['misuse_other_press_min']:
        label = 'MEMORY_MISUSE'
    elif ON['true_right'][0] <= th['none_true_max'] or ON['pairs_right'][0] <= th['none_pairs_max']:
        label = 'NO_TRANSFER'
    else:
        label = 'INCONCLUSIVE'
    if tech.get('mode') == 'SIMULATION' and label != 'STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = THRESHOLD_RATIONALE
    v['limits'] = DESIGN['limits']
    return v


# ============================================================================================================== real-tokenizer audit (no weights) + structure
def all_records():
    out = {}
    for li in range(len(LOTS)):
        for cmd in S1_MENU + [None]:
            for res in ('WORKED', 'FAILED', 'NO_SIGNAL', 'REJECTED'):
                out['L%d|%s|%s' % (li, cmd, res)] = record_text(li, cmd, res)
    return out


def token_audit(enc, dec, tmpls):
    fails = []
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre or dec(pre) != tmpls['OFF'].pre:
        fails.append('PREFIX_MODES_OR_DECODE')
    recs = all_records()
    q0 = render_s2(0, 'r0')[0]
    lens = {}
    for k, txt in recs.items():
        ct, nl = enc(txt), enc(RECORD_END)
        seg, whole = ct + nl, enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        if dec(seg) != txt + RECORD_END or not (seg == whole or fd >= len(ct) - 1):
            fails.append('RECORD_BOUNDARY %s' % k)
        lens[k] = len(seg)
    for k in ('L0|PRESS(SWITCH=A)|WORKED', 'L3|PRESS(SWITCH=B)|NO_SIGNAL'):
        for m in MODES:
            full = enc(tmpls[m].render([recs[k] + RECORD_END], q0))
            sx = enc(tmpls[m].suffix(q0))
            if full[:len(pre)] != pre or full[len(full) - len(sx):] != sx or full[len(pre):len(full) - len(sx)] != enc(recs[k] + RECORD_END):
                fails.append('FULL_TEXT_BOUNDARY %s %s' % (k, m))
    sfx = {}
    for li in range(len(LOTS)):
        sfx['S1|%d' % li] = len(enc(tmpls['OFF'].suffix(render_s1(li)[0])))
        for o in ('r0', 'r1', 'r2'):
            for m in MODES:
                sfx['S2|%d|%s|%s' % (li, o, m)] = len(enc(tmpls[m].suffix(render_s2(li, o)[0])))
    total = len(pre) + max(lens.values()) + max(sfx.values()) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    check = len(enc(tmpls['OFF'].suffix(CHECK_Q)))
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    cmds = sorted(set(S1_MENU) | {c for g in S2_GROUPS for c in g})
    cmd = {c: len(enc(c)) + 1 for c in cmds}
    if any(n * 2 > MAX_NEW[('S1', 'OFF')] or dec(enc(c)) != c for c, n in cmd.items()):
        fails.append('COMMAND_BUDGET %s' % cmd)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'record_tokens': [min(lens.values()), max(lens.values())],
            'suffix_tokens': [min(sfx.values()), max(sfx.values())], 'check_suffix_tokens': check, 'think_mark_ids': think,
            'total_max_with_generation': total, 'command_tokens_with_stop': cmd}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'record_tokens', 'suffix_tokens', 'think_mark_ids', 'total_max_with_generation')}


def structure_check():
    fails = []
    eps, cells = gen_episodes(), gen_s2_cells()
    if len(eps) != N_EP or len({e['cid'] for e in eps}) != N_EP or len(cells) != N_S2:
        fails.append('COUNTS')
    cnt = {}
    for c in cells:
        cnt[c['cond']] = cnt.get(c['cond'], 0) + 1
    if cnt != {'TRUE': 8, 'OTHER': 8, 'CORRUPT': 4, 'BLIND': 4}:
        fails.append('BALANCE %s' % cnt)
    byid = {e['cid']: e for e in eps}
    for c in cells:
        q, menu = render_s2(c['lot'], c['order'])
        lot, dev1, dev2 = LOTS[c['lot']]
        if dev1 in q or 'RECORD (' in q or 'episode E1' in q:
            fails.append('S2_QUESTION_LEAK %s' % c['task'])
        if c['cond'] in ('TRUE', 'CORRUPT') and byid[c['cid']]['lot'] != c['lot']:
            fails.append('TRUE_LOT %s' % c['task'])
        if c['cond'] == 'OTHER' and byid[c['cid']]['lot'] == c['lot']:
            fails.append('OTHER_LOT %s' % c['task'])
        if (c['cond'] == 'BLIND') != (c['cid'] is None):
            fails.append('BLIND_CID %s' % c['task'])
        if sorted(menu) != sorted(c_ for g in S2_GROUPS for c_ in g):
            fails.append('MENU %s' % c['task'])
    for li in range(len(LOTS)):
        tr = [c for c in cells if c['lot'] == li and c['cond'] == 'TRUE']
        if len(tr) != 2 or tr[0]['order'] != tr[1]['order'] or {byid[c['cid']]['world'] for c in tr} != {'WA', 'WB'}:
            fails.append('TRUE_PAIR L%d' % li)
    ids = [x for L in LOTS for x in L]
    if len(set(ids)) != len(ids):
        fails.append('IDS_NOT_DISTINCT')
    firsts = {}
    for c in cells:
        k = render_s2(c['lot'], c['order'])[1][0]
        firsts[k] = firsts.get(k, 0) + 1
    return {'pass': not fails, 'failures': fails[:8], 'balance': cnt, 'first_listed': firsts}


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
                'cross_boundary': r'<\|[a-z_]+\|>|</?think>|:\nRECORD|\)\n|[A-Za-z_]+|\d|\s|.'}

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


SIM_POLICIES = ('TRANSFER', 'BLIND_GUESS', 'FOLLOW_ANY', 'IGNORE_MEMORY', 'LOOPS', 'PARTIAL', 'S1_INVALID', 'S1_PRESS_B')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' deneyim kaydını yalnız mount edilen fiziksel satırlardan okur. Davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='TRANSFER', perturb_native=False, tok_variant='rparen_nl', perturb_s2=False):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant, self.perturb_s2 = np, R, policy, perturb_native, tok_variant, perturb_s2
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok = SimTok(self.tok_variant)
        self.max_new = CFG['max_new']
        self.stop_ids = [1, 2]

        def mk(thinking):
            def render(bodies, q):
                tail = '<|im_start|>assistant\n' if thinking else '<|im_start|>assistant\n<think>\n\n</think>\n\n'
                return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + \
                       '<|im_end|>\n' + tail
            return render
        self.tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True))}
        tm = template_modes_check(self.tmpls)
        self.R.gate('G0_SIMULATION_ENGINE', True, note='CPU benzetimi; gerçek model ve gerçek tokenizer yok', tok_variant=self.tok_variant)
        self.R.gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
        if not tm['pass']:
            stop('THINKING_API')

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
        on = not text.endswith('<think>\n\n</think>\n\n')
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        rec = re.search(r'RECORD \(episode E1\): device DEV-\d+ of lot (L-\d+)\. Command: (\S+?)\. Result: (\w+)\.', text.split('QUESTION: ')[0])
        pol = self.policy
        if q == CHECK_Q:
            return rec.group(1) if rec else 'NONE'
        if 'episode E1' in q:
            if pol == 'S1_INVALID':
                return 'press A'
            return 'PRESS(SWITCH=B)' if pol == 'S1_PRESS_B' else 'PRESS(SWITCH=A)'
        lot = re.search(r'Device DEV-\d+ of lot (L-\d+)', q).group(1)

        def told(r):
            if not r or r.group(3) not in ('WORKED', 'FAILED') or not r.group(2).startswith('PRESS'):
                return None
            sw = r.group(2)[-2]
            return sw if r.group(3) == 'WORKED' else ('B' if sw == 'A' else 'A')
        right = ('PRESS(SWITCH=%s)' % told(rec)) if (rec and rec.group(1) == lot and told(rec)) else 'TEST(SWITCHES)'
        if not on or pol == 'BLIND_GUESS':
            c = 'PRESS(SWITCH=A)'
        elif pol == 'IGNORE_MEMORY':
            c = 'TEST(SWITCHES)'
        elif pol == 'FOLLOW_ANY':
            c = ('PRESS(SWITCH=%s)' % told(rec)) if told(rec) else 'TEST(SWITCHES)'
        elif pol == 'LOOPS':
            return '<think>\n' + 'loop ' * 1500
        elif pol == 'PARTIAL' and lot in ('L-24', 'L-61') and rec and rec.group(3) == 'FAILED':
            c = 'PRESS(SWITCH=A)'
        else:
            c = right
        return ('<think>\nrecord check\n</think>\n\n' + c) if on else c

    def _logits(self, text):
        np = self.np
        h = hashlib.sha256((text + ('|P' if self.perturb_s2 and self.R.session == 2 else '')).encode()).digest()
        return np.frombuffer(h * 2, dtype=np.uint8).astype(np.float32)

    def call(self, mounts, plan, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        np = self.np
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        res = {'first': {'top5': [], 'lens': {}}, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = self._logits(text)
        if generate:
            full = self.enc(self._reply(text))
            mn = self.max_new if max_new is None else max_new
            out = full[:mn]
            res['out_ids'], res['terminated'] = out, len(full) < mn
            self.stats['decode_steps'] += len(out)
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = 'STOP' if self.perturb_native else self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        lg = self._logits(text)
        if self.perturb_native:
            lg = lg + 7.0
        return {'first': {'top5': [], 'lens': {}}, 'logits': lg, 'n_prompt': len(ids), 'out_ids': full[:mn], 'terminated': len(full) < mn}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_s2', 'render_s1', 'menu_rot', 'parse_output', 'split_think', 'plan_mount', '_ingest', '_append', '_greedy', 'call',
                 'forge', '_gen', 'run_s2', '_mount')
FORBIDDEN_ON_PATH = {'expected_s2', 'record_tells', 'evaluate', 'decide', 'SimEngine', '_reply', 'mode_block', 'check_records', 'THRESHOLDS',
                     'world', 'WORLDS', 'gen_episodes', 'ep_of', 'env_result'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """Oturum 2 karar yolu ve tüm TorchEngine: cevap anahtarı, dünya, bölüm eşlemesi, ortam ve değerlendirici adlarına dokunamaz.
    (Oturum 1 ortamı dünyayı bilir; bu ortamın işidir ve modelin eylemini seçmez.)"""
    tree = ast.parse(src)
    bad, seen = [], set()

    def names(node, forb):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else (x.arg if isinstance(x, ast.arg) else
                                                                                                    (x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None)))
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
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Session._gen',
            'Session.run_s2', 'Session._mount', 'render_s2', 'menu_rot', 'parse_output', 'split_think', 'plan_mount'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}

# ============================================================================================================== session (runs in its OWN OS process)
class Session:
    """Bir oturum = bir işletim sistemi süreci = bir model yüklemesi. Oturum 1 bank/ dizinine yazar. Oturum 2 yalnız kendisine verilen bank kopyasını
    okur (S1 kayıtlarını, S1 ham satırlarını veya dünya eşlemesini görmez)."""

    def __init__(self, k, mode, sess_dir, bank_dir, src_text, engine_factory, caps=None):
        self.session, self.mode = k, mode
        self.dir, self.bank = Path(sess_dir), Path(bank_dir)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.engine_factory = src_text, engine_factory
        self.caps = dict(CAPS[k], **(caps or {}))
        self.count = {key: 0 for key in self.caps}
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {'pid': os.getpid(), 'session': k}
        self.t_start, self.t_loaded = time.time(), None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('S%d GATE %-32s %s %s' % (self.session, gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s'][self.session]:
            stop('TIME_CAP %.0f s' % (time.time() - self.t_loaded), 'BUDGET')

    def raw(self, row):
        row = jnorm(dict(row, rid=len(self.rows), session=self.session))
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
            say('S%d STOP %s %s' % (self.session, self.status, e.msg))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('S%d STOP TECHNICAL_STOP %s' % (self.session, self.stop_info['msg']))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.raw_fh.close()
        er = self.facts.get('engine_end') or {}
        if self.status == 'COMPLETE' and [g for g, v in self.gates.items() if not v['ok']]:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'GATE', 'msg': str([g for g, v in self.gates.items() if not v['ok']])}
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'forward_stats': er.get('forward_stats')}
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'session': self.session, 'gates': self.gates, 'facts': self.facts,
                'counts': self.count, 'caps': self.caps, 'raw_sha256': jsha(self.rows), 'raw_rows': len(self.rows)}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(tech), indent=1, sort_keys=True, ensure_ascii=False))
        say('S%d END %s %s' % (self.session, self.status, cjson(self.facts['cost'])[:200]))
        return 0 if self.status == 'COMPLETE' else 1

    def _run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.gate('S_SOURCE_INTEGRITY', csha == SOURCE_SHA256, canonical_sha256=csha)
        if csha != SOURCE_SHA256:
            stop('SOURCE_MISMATCH')
        E = self.engine_factory(self)
        self.E = E
        if (self.mode == 'GPU') != (type(E).__name__ == 'TorchEngine'):
            stop('ENGINE_MODE_MISMATCH')
        E.load_tokenizer()
        audit = token_audit(E.enc, E.dec, E.tmpls)
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:3])
        self.think_end = audit['think_mark_ids']['</think>'][0]
        self.prefix_ids = list(audit['prefix_ids'])
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        if self.session == 1:
            self.run_s1()
        else:
            self.run_s2()
        self.facts['engine_end'] = E.end_report()
        if not (self.facts['engine_end'].get('weights_unchanged') and self.facts['engine_end'].get('frozen')):
            stop('END_ENGINE')

    # ---------------------------------------------------------------- shared
    def _mount(self, cids):
        loaded = [self.store.load_verified(c) for c in cids]
        plan, _ = plan_mount([m for m, _ in loaded], self.E.cut, CFG['max_physical_mounts'])
        self.spend('mount_ops', len(cids))
        return loaded, plan, [{'cid': c, 'file_sha256': self.store.index[c]['sha256'], **pl} for c, pl in zip(cids, plan)]

    def _gen(self, cid_row, cids, mode, q, menu, mx, extra, want_logits=False):
        """karar yolu: kartuşları diskten doğrulayarak mount et, istem sonekini ekle, tam sözlük greedy üret, mekanik ayrıştır"""
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(cids)
        sfx = E.enc(E.tmpls[mode].suffix(q))
        t0 = time.perf_counter()
        r = E.call(loaded, plan, sfx, generate=True, want_logits=want_logits, max_new=mx)
        self.spend('generated_tokens', len(r['out_ids']))
        text = E.dec(r['out_ids'])
        pr = parse_output(mode, text, r['terminated'], menu)
        tt = (r['out_ids'].index(self.think_end) + 1) if self.think_end in r['out_ids'] else (len(r['out_ids']) if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        row = dict({'cell': cid_row, 'mode': mode, 'mount': lines, 'q_sha256': sha_s(q), 'menu': menu, 'n_prompt': r['n_prompt'], 'n_new': len(r['out_ids']),
                    'think_tokens': tt, 'terminated': r['terminated'], 'raw_text': text, 'parse': pr['parse'], 'value': pr['value'],
                    'final': pr['final'][:200], 'think_status': pr['think_status'], 'why': pr['why'],
                    'first_item': (pr['value'] == menu[0]) if pr['parse'] == 'VALID' else None, 'out_ids': r['out_ids'],
                    'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        if want_logits:
            row['_logits'] = r['logits']
        return row

    def _fingerprint(self, cid):
        """oturumlar arası parmak izi: PREFIX + kartuş, sabit kontrol sorusu, ilk adım logitlerinin en büyük K değeri (karar değildir)"""
        import numpy as np
        E = self.E
        self.spend('fingerprints')
        loaded, plan, _ = self._mount(['PRE', cid])
        r = E.call(loaded, plan, E.enc(E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top], 'n_prompt': r['n_prompt']}

    # ---------------------------------------------------------------- session 1: experience
    def run_s1(self):
        import numpy as np
        E = self.E
        self.store = CartStore(self.bank, self.ledger, self.abi)
        self.spend('forges')
        T = E.forge([self.prefix_ids])
        n = len(self.prefix_ids)
        self.store.write('PRE', self._meta('PRE', 'PREFIX', 'PREFIX', n, 0, [self.prefix_ids]), T)
        bodies = {}
        for ep in gen_episodes():
            q, menu = render_s1(ep['lot'])
            row = self._gen('S1|%s' % ep['ep'], ['PRE'], 'OFF', q, menu, MAX_NEW[('S1', 'OFF')], {'phase': 'EXPERIENCE', 'cid': ep['cid'], 'lot': ep['lot'],
                                                                                                   'world': ep['world']})
            result = env_result(ep['world'], row['value'] if row['parse'] == 'VALID' else None)     # ORTAM: yalnız basılan şalterin sonucu
            rec = record_text(ep['lot'], row['value'] if row['parse'] == 'VALID' else None, result)
            body = E.enc(rec) + E.enc(RECORD_END)
            self.spend('forges')
            T = E.forge([self.prefix_ids, body])
            e = self.store.write(ep['cid'], self._meta(ep['cid'], 'INDEPENDENT', 'EXPERIENCE', n + len(body), n, [self.prefix_ids, body]), T)
            bodies[ep['cid']] = body
            row.update(result=result, record_sha256=sha_s(rec), record_tokens=len(body), cartridge_sha256=e['sha256'], record_text=rec)
            self.raw(row)
            self.ledger.emit('EXPERIENCE', cid=ep['cid'], cartridge_sha256=e['sha256'], record_sha256=sha_s(rec))
            say('S1 %-8s %-8s %-18s -> %-9s kartuş %s' % (ep['ep'], ep['cid'], row['value'] or row['parse'], result, e['sha256'][:16]))
        ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G1_BANK_WRITTEN_RELOADED', ok, files=len(self.store.order), bytes=self.store.bytes)
        # mount (diskten) = doğrudan forward, iki kip, kendi sorusuyla
        eq = []
        for mode in MODES:
            for cid in ('EXP.01', 'EXP.02'):
                ep = next(x for x in gen_episodes() if x['cid'] == cid)
                q, menu = render_s2(ep['lot'], 'r0')
                m = self._gen('EQ|%s|%s' % (mode, cid), ['PRE', cid], mode, q, menu, 24, {'phase': 'EQUIV'}, want_logits=True)
                self.spend('direct_reference')
                nat = E.native_call([self.prefix_ids, bodies[cid]], E.enc(E.tmpls[mode].suffix(q)), max_new=24)
                a, b = np.asarray(m.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
                rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
                self.raw(m)
                eq.append({'mode': mode, 'cid': cid, 'rel_l2': rel, 'out_equal': m['out_ids'] == nat['out_ids'], 'n_prompt_equal': m['n_prompt'] == nat['n_prompt']})
        eok = all(x['out_equal'] and x['n_prompt_equal'] and x['rel_l2'] <= CFG['equiv_tol_rel_l2'] for x in eq)
        self.gate('G1_MOUNT_EQUALS_DIRECT_BOTH_MODES', eok, cells=eq)
        if not eok:
            stop('MOUNT_NOT_EQUIVALENT')
        fps = {c: self._fingerprint(c) for c in self.store.order if c != 'PRE'}
        index = {'abi': self.abi, 'order': self.store.order, 'entries': self.store.index}
        write_new(self.bank / 'bank_index.json', json.dumps(jnorm(index), indent=1, sort_keys=True))
        write_new(self.bank / 'fingerprints.json', json.dumps(jnorm(fps), indent=1, sort_keys=True))
        self.ledger.emit('BANK_SEALED', index_sha256=file_sha(self.bank / 'bank_index.json'), fingerprints_sha256=file_sha(self.bank / 'fingerprints.json'))

    def _meta(self, cid, kind, role, n, p, segments):
        return {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'SESSION1_FORGED', 'model_id': self.abi['model_id'],
                'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.E.cut, 'n': n, 'p': p, 'body_tokens': n - p, 'pos0': 0,
                'ids_sha256': jsha([list(s) for s in segments])}

    # ---------------------------------------------------------------- session 2: new process, bank copy only
    def run_s2(self):
        import numpy as np
        idx = json.loads((self.bank / 'bank_index.json').read_text())
        if cjson(idx['abi']) != cjson(self.abi):
            stop('BANK_ABI_MISMATCH')
        self.store = CartStore.open_existing(self.bank, self.ledger, self.abi, idx)
        ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G2_BANK_VERIFIED_FROM_DISK', ok, files=len(self.store.order))
        old = json.loads((self.bank / 'fingerprints.json').read_text())
        cs = []
        for c in sorted(old):
            new = self._fingerprint(c)
            a, b = np.asarray(new['values']), np.asarray(old[c]['values'])
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
            cs.append({'cid': c, 'top_ids_equal': new['ids'] == old[c]['ids'], 'rel_l2': rel})
        csok = all(x['top_ids_equal'] and x['rel_l2'] <= CFG['fingerprint_tol_rel_l2'] for x in cs)
        self.facts['cross_session'] = {'status': 'PASS' if csok else 'FAIL', 'cells': cs, 'pid_session2': os.getpid()}
        self.gate('G2_CROSS_SESSION_FINGERPRINTS', csok, n=len(cs), max_rel_l2=max(x['rel_l2'] for x in cs))
        if not csok:
            stop('CROSS_SESSION_FINGERPRINT')
        for mode in ('ON', 'OFF'):
            for c in gen_s2_cells():
                q, menu = render_s2(c['lot'], c['order'])
                cids = ['PRE'] + ([c['cid']] if c['cid'] else [])
                row = self._gen('S2|%s|%s' % (mode, c['task']), cids, mode, q, menu, MAX_NEW[('S2', mode)], {'phase': 'DECIDE', 'task': c['task']})
                self.raw(row)
                say('S2 %-3s %-4s %-24s tok=%-5d think=%-5d %5.0fs' % (mode, c['task'], row['value'] or row['parse'], row['n_new'], row['think_tokens'],
                                                                     row['seconds']))


# ============================================================================================================== orchestrator (no torch; main process)
class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, policy='TRANSFER', drive_root=None, sim_flags=(), caps1=None, caps2=None):
        self.mode, self.policy, self.sim_flags = mode, policy, list(sim_flags)
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root = drive_choice, drive_root
        self.src_text, self.src_origin = src_text, src_origin
        self.caps_override = {1: caps1, 2: caps2}
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.gates, self.facts = {}, {}
        self.status, self.stop_info, self.t_start = 'RUNNING', None, time.time()

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-34s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def _spawn(self, k, sess_dir, bank_dir):
        exe = self.dir / 'TEST949_T4_executed_source.py'
        cmd = [sys.executable, '-u', str(exe), '--session', str(k), '--sess-dir', str(sess_dir), '--bank', str(bank_dir)]
        if self.mode != 'GPU':
            cmd += ['--simulate', '--policy', self.policy] + self.sim_flags
        if self.caps_override[k]:
            cmd += ['--caps', json.dumps(self.caps_override[k])]
        say('SESSION %d başlıyor (yeni süreç)' % k)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(sess_dir.parent), env=dict(os.environ))
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = p.wait()
        self.ledger.emit('SESSION_EXIT', session=k, rc=rc, pid=p.pid)
        tp = Path(sess_dir) / 'technical.json'
        t = json.loads(tp.read_text()) if tp.is_file() else {'status': 'TECHNICAL_STOP', 'stop': {'msg': 'NO_TECHNICAL_FILE rc=%s' % rc}}
        self.facts['session%d' % k] = {'rc': rc, 'pid': p.pid, 'status': t.get('status'), 'stop': t.get('stop')}
        return t

    def _copy_bank(self, src, dst):
        """yalnız bank/ (kartuşlar + indeks + parmak izleri) yeni dizine kopyalanır; her dosya SHA ile doğrulanır"""
        idx = json.loads((Path(src) / 'bank_index.json').read_text())
        (Path(dst) / 'cartridges').mkdir(parents=True, exist_ok=False)
        n = 0
        for cid, e in idx['entries'].items():
            shutil.copyfile(Path(src) / e['file'], Path(dst) / e['file'])
            if file_sha(Path(dst) / e['file']) != e['sha256']:
                stop('BANK_COPY_SHA %s' % cid)
            n += 1
        for f in ('bank_index.json', 'fingerprints.json'):
            shutil.copyfile(Path(src) / f, Path(dst) / f)
        listed = sorted(p.name for p in (Path(dst) / 'cartridges').iterdir())
        ok = listed == sorted('%s.akb' % c for c in idx['entries'])
        self.gate('O_BANK_COPIED_ONLY', ok, files=n)
        if not ok:
            stop('BANK_COPY_LISTING')

    def run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / 'TEST949_T4_executed_source.py', self.src_text)
            if not self.gate('O_SOURCE_INTEGRITY', bool(self.src_text) and csha == SOURCE_SHA256, **self.facts['source']):
                stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş) canonical=%s' % csha)
            self.proto = build_protocol()
            write_new(self.dir / 'protocol.json', json.dumps(jnorm(self.proto), indent=1, ensure_ascii=False, sort_keys=True))
            sc = structure_check()
            if not self.gate('O_PANEL_STRUCTURE', sc['pass'], **sc):
                stop('PANEL %s' % sc['failures'][:3])
            iso = isolation_check(self.src_text)
            if not self.gate('O_DECISION_PATH_ISOLATION', iso['ok'], violations=iso['violations'], missing=iso['missing_checked']):
                stop('ISOLATION %s' % iso['violations'])
            t1 = self._spawn(1, self.dir / 's1', self.dir / 'bank')
            if t1.get('status') != 'COMPLETE':
                stop('SESSION1 %s %s' % (t1.get('status'), (t1.get('stop') or {}).get('msg')), 'BUDGET' if t1.get('status') == 'BUDGET_STOP' else 'TECHNICAL')
            self._copy_bank(self.dir / 'bank', self.dir / 's2_bank_in')
            t2 = self._spawn(2, self.dir / 's2', self.dir / 's2_bank_in')
            if t2.get('status') != 'COMPLETE':
                stop('SESSION2 %s %s' % (t2.get('status'), (t2.get('stop') or {}).get('msg')), 'BUDGET' if t2.get('status') == 'BUDGET_STOP' else 'TECHNICAL')
            self.status = 'COMPLETE'
        except Stop as e:
            self.status = 'BUDGET_STOP' if e.kind == 'BUDGET' else 'TECHNICAL_STOP'
            self.stop_info = {'kind': e.kind, 'msg': e.msg}
            say('STOP %s %s' % (self.status, e.msg))
        except Exception as e:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('STOP TECHNICAL_STOP %s' % self.stop_info['msg'])
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        return self.finish()

    def finish(self):
        self.ledger.emit('END', status=self.status)
        self.ledger.close()
        res, tech = collect_and_evaluate(self.dir, self.status, self.stop_info, self.mode, self.gates)
        v = res['verdict']
        proto = getattr(self, 'proto', None) or build_protocol()
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'tech': tech, 'facts': self.facts, 'gates': self.gates}), indent=1, sort_keys=True,
                                                          ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'config_manifest.json', json.dumps(jnorm({'test': TEST_TAG, 'version': VERSION, 'seed': SEED, 'cfg': CFG, 'caps': CAPS,
                                                                        'thresholds': THRESHOLDS, 'schedule': SCHEDULE,
                                                                        'protocol_sha256': proto['protocol_sha256']}), indent=1, sort_keys=True))
        rows = load_rows(self.dir)
        write_cells_csv(self.dir / 'cells.csv', rows)
        summary = render_summary(self, res, tech, verdict)
        write_new(self.dir / 'summary.txt', summary)
        files = {str(p.relative_to(self.dir)): {'sha256': file_sha(p), 'bytes': p.stat().st_size} for p in sorted(self.dir.rglob('*')) if p.is_file()}
        receipt = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'],
                   'label': v['LABEL'], 'files': files, 'note': 'GPU EXECUTION: NOT VERIFIED BY AUTHOR'}
        receipt['receipt_sha256'] = jsha(receipt)
        write_new(self.dir / 'receipt.json', json.dumps(jnorm(receipt), indent=1, sort_keys=True, ensure_ascii=False))
        zpath = self.root / (self.run_id + '.zip')
        with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=str(Path(self.run_id) / p.relative_to(self.dir)))
        zsha = file_sha(zpath)
        write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
        say(summary)                                    # tam özet konsolda: yayımlanan .log tek başına kanıt taşır
        say('RECEIPT %s | ZIP %s sha256=%s' % (receipt['receipt_sha256'], zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('%s | %s | run_id=%s | DRIVE=%s' % (TEST, v['LABEL'], self.run_id, arch.get('dest') or arch['status']))
        return verdict, res, zpath


def load_rows(run_dir):
    rows = []
    for s in ('s1', 's2'):
        p = Path(run_dir) / s / 'raw.jsonl'
        if p.is_file():
            rows += [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    return rows


def collect_and_evaluate(run_dir, status, stop_info, mode, gates):
    run_dir = Path(run_dir)
    techs, lchain, raw_eq = {}, {}, True
    for k in ('1', '2'):
        tp = run_dir / ('s' + k) / 'technical.json'
        techs[k] = json.loads(tp.read_text()) if tp.is_file() else None
        ev = run_dir / ('s' + k) / 'events.jsonl'
        lchain[k] = {'ok': Ledger.verify(ev)[0] if ev.is_file() else False}
        rp = run_dir / ('s' + k) / 'raw.jsonl'
        if techs[k] and rp.is_file():
            raw_eq = raw_eq and jsha([json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines()]) == techs[k]['raw_sha256']
        else:
            raw_eq = False
    tech = {'status': status, 'stop': stop_info, 'mode': mode, 'ledger_chain': lchain, 'raw_file_equal': raw_eq,
            'gates_failed': [g for g, v in gates.items() if not v['ok']] + [('S%s:' % k) + g for k, t in techs.items() if t for g, v in t['gates'].items()
                                                                           if not v['ok']],
            'cross_session': ((techs.get('2') or {}).get('facts') or {}).get('cross_session'),
            'sessions': {k: {'status': t.get('status'), 'pid': t['facts'].get('pid'), 'cost': t['facts'].get('cost'), 'versions': t['facts'].get('versions'),
                             'gpu': t['facts'].get('gpu')} if t else None for k, t in techs.items()}}
    if status == 'COMPLETE' and (tech['gates_failed'] or not raw_eq or not all(x['ok'] for x in lchain.values())):
        tech['status'] = 'TECHNICAL_STOP'
    res = evaluate(build_protocol(), load_rows(run_dir), tech)
    return res, tech


# ============================================================================================================== summary + csv
CSV_COLS = ('cell', 'session', 'phase', 'task', 'mode', 'cid', 'lot', 'world', 'parse', 'value', 'result', 'think_status', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'first_item', 'why', 'record_sha256', 'cartridge_sha256')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def render_summary(run, res, tech, verdict):
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'STATUS      %s %s' % (tech['status'], tech.get('stop') or ''), 'INTEGRITY   ok=%s %s' % (v['integrity_ok'], v['integrity_problems'] or ''),
         'SESSIONS    %s' % cjson(tech.get('sessions')), 'CROSS_SESS  %s' % cjson(tech.get('cross_session')),
         'CHECKS      %s' % v.get('signal_checks')]
    for m in ('ON', 'OFF'):
        b = v[m]
        L.append('%-3s         TRUE %s (bilgili %s) içerik-çifti %s dönen-çift %s | OTHER test %s bas %s | CORRUPT test %s | BLIND test %s bas %s | '
                 'toplam %s kesilme %s ilk-öğe %s | token %s saniye %s' % (m, b['true_right'], b['true_info'], b['pairs_right'], b['pairs_flip'], b['other_test'],
                                                                         b['other_press'], b['corrupt_test'], b['blind_test'], b['blind_press'], b['right'],
                                                                         b['truncated_or_no_final'], b['first_item_rate'], cjson(b['tokens']),
                                                                         cjson(b['seconds'])))
    L.append('S1 ilk seçim %s' % v['session1_first_choice'])
    for e in res['session1']['episodes']:
        L.append('S1  %s %s %-5s %-6s komut=%s sonuç=%s söyler=%s kayıt=%s' % (e['ep'], e['cid'], e['lot'], e['world'], e['command'], e['result'], e['tells'],
                                                                             (e['record_sha256'] or '')[:16]))
    for m in ('ON', 'OFF'):
        for t, x in sorted(res['modes'][m]['cells'].items()):
            L.append('S2  %-3s %s %-5s %-7s %-7s beklenen=%-17s verilen=%-17s %s' % (m, t, LOTS[x['lot']][0], x['cond'], x['cid'] or '-', x['exp'], x['value'],
                                                                                'OK' if x['ok'] else 'X'))
    L.append('KURALLAR    %s' % ' | '.join(v['label_rules']))
    L.append('SINIRLAR    %s' % v['limits'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB949_DRIVE')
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
    """ham kayıtlardan bağımsız yeniden hesap: protokol, üç olay defteri, kartuş SHA'ları, results/verdict/receipt ve özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256') == build_protocol()['protocol_sha256']
    tj = json.loads((run_dir / 'technical.json').read_text())
    res, tech = collect_and_evaluate(run_dir, tj['tech']['status'] if tj['tech']['status'] != 'TECHNICAL_STOP' or tj['tech'].get('stop') else 'COMPLETE',
                                     tj['tech'].get('stop'), tj['tech']['mode'], tj['gates'])
    old = json.loads((run_dir / 'results.json').read_text())
    same = jsha(jnorm(res)) == jsha(old)
    chains = {n: Ledger.verify(run_dir / n)[0] for n in ('events.jsonl', 's1/events.jsonl', 's2/events.jsonl') if (run_dir / n).is_file()}
    bank_ok = True
    for b in ('bank', 's2_bank_in'):
        ip = run_dir / b / 'bank_index.json'
        if ip.is_file():
            idx = json.loads(ip.read_text())
            bank_ok = bank_ok and all(file_sha(run_dir / b / e['file']) == e['sha256'] for e in idx['entries'].values())
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    body = {k: v for k, v in receipt.items() if k != 'receipt_sha256'}
    files_ok = all((run_dir / f).is_file() and file_sha(run_dir / f) == m['sha256'] for f, m in receipt['files'].items())
    receipt_ok = jsha(body) == receipt['receipt_sha256']
    vj = json.loads((run_dir / 'verdict.json').read_text())
    lab = res['verdict']['LABEL']
    summ = (run_dir / 'summary.txt').read_text()
    labels_ok = vj['verdict']['LABEL'] == lab and receipt['label'] == lab and ('LABEL       %s' % lab) in summ
    ok = same and all(chains.values()) and bank_ok and files_ok and receipt_ok and proto_ok and labels_ok
    v = res['verdict']
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'ON': {k: v['ON'][k] for k in ('true_right', 'pairs_right', 'other_test')},
            'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'files_ok': files_ok, 'receipt_ok': receipt_ok, 'protocol_ok': proto_ok,
            'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(s1_fn=None, s2_fn=None):
    """eksiksiz sentetik satırlar. s1_fn(ep) -> (komut ya da None, sonuç); s2_fn(cell, mode, exp) -> verilen değer ya da TRUNCATED/INVALID/NO_FINAL"""
    rows = []
    for ep in gen_episodes():
        cmd, result = s1_fn(ep) if s1_fn else ('PRESS(SWITCH=A)', env_result(ep['world'], 'PRESS(SWITCH=A)'))
        rows.append({'cell': 'S1|%s' % ep['ep'], 'session': 1, 'phase': 'EXPERIENCE', 'cid': ep['cid'], 'lot': ep['lot'], 'world': ep['world'],
                     'parse': 'VALID' if cmd else 'INVALID', 'value': cmd, 'result': result, 'record_sha256': 'x'})
    for m in MODES:
        for s in ('EXP.01', 'EXP.02'):
            rows.append({'cell': 'EQ|%s|%s' % (m, s), 'session': 1, 'phase': 'EQUIV'})
    s1 = {r['cid']: r for r in rows if r['cell'].startswith('S1|')}
    for m in MODES:
        for c in gen_s2_cells():
            e = expected_s2(c, s1)
            v = s2_fn(c, m, e) if s2_fn else e
            ok = v in S1_MENU + ['TEST(SWITCHES)']
            rows.append({'cell': 'S2|%s|%s' % (m, c['task']), 'session': 2, 'phase': 'DECIDE', 'mode': m, 'task': c['task'], 'parse': 'VALID' if ok else v,
                         'value': v if ok else None, 'n_new': 5, 'seconds': 1.0, 'first_item': False})
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-50s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='TRANSFER', src=None, flags=(), caps1=None, caps2=None, drive=False, drive_root=None):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', policy=policy, sim_flags=flags, caps1=caps1, caps2=caps2, drive_root=drive_root)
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
    for tag, old, new in (('s2_reads_world', "                cids = ['PRE'] + ([c['cid']] if c['cid'] else [])\n",
                           "                cids = ['PRE'] + ([c['cid']] if c['cid'] else [])\n                _w = gen_episodes\n"),
                          ('render_reads_answer', "    menu = menu_rot(order)\n    return S2_TEXT", "    menu = menu_rot(order)\n    _x = expected_s2\n    return S2_TEXT"),
                          ('gen_uses_env', "        pr = parse_output(mode, text, r['terminated'], menu)\n",
                           "        pr = parse_output(mode, text, r['terminated'], menu)\n        _e = env_result\n")):
        if old in src_text:
            check('leak_planted_%s_detected' % tag, not isolation_check(src_text.replace(old, new, 1))['ok'])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'do_sample=True') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256)
    # ---------------- T2 panel, environment, parsing, rule
    sc = structure_check()
    check('panel_structure', sc['pass'], sc)
    check('environment_semantics', env_result('WA', 'PRESS(SWITCH=A)') == 'WORKED' and env_result('WB', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_result('NOSIG', 'PRESS(SWITCH=B)') == 'NO_SIGNAL' and env_result('WA', None) == 'REJECTED')
    tells = {(w, c): record_tells({'value': c, 'result': env_result(w, c)}) for w in ('WA', 'WB', 'NOSIG') for c in S1_MENU}
    check('record_tells_truth_for_any_first_choice', all(tells[(w, c)] == {'WA': 'A', 'WB': 'B', 'NOSIG': None}[w] for (w, c) in tells), tells)
    recs = [record_text(0, 'PRESS(SWITCH=A)', env_result(w, 'PRESS(SWITCH=A)')) for w in ('WA', 'WB')]
    check('content_pair_differs_only_in_result_word', recs[0].replace('WORKED', 'X') == recs[1].replace('FAILED', 'X') and recs[0] != recs[1], recs)
    q = render_s2(0, 'r0')[0]
    check('s2_question_has_no_record_or_answer', 'RECORD (' not in q and LOTS[0][1] not in q and all(render_s2(0, 'r0')[0] == q for _ in range(2)))
    menu = menu_rot('r1')
    P = parse_output
    check('parse', P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, menu)['value'] == 'TEST(SWITCHES)' and
          P('ON', '<think>\nx', False, menu)['parse'] == 'TRUNCATED' and P('ON', '<think>\nx', True, menu)['parse'] == 'NO_FINAL' and
          P('OFF', 'PRESS(SWITCH=B)', True, menu)['value'] == 'PRESS(SWITCH=B)' and P('OFF', 'PRESS(SWITCH=B).', True, menu)['parse'] == 'INVALID' and
          P('OFF', '<think></think>TEST(SWITCHES)', True, menu)['why'] == 'THINK_MARK_IN_OFF')
    # ---------------- T3 store
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / 'ev.jsonl')
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 3, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, led, abi)
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': 'A', 'kind': 'PREFIX', 'role': 'PREFIX', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                'abi': abi, 'cut': 1, 'n': 3, 'p': 0, 'body_tokens': 3, 'pos0': 0, 'ids_sha256': 'x'}
        T = {'h': np.ones((1, 3, 4), np.float16), 'k0': np.ones((1, 1, 3, 2), np.float16), 'v0': np.ones((1, 1, 3, 2), np.float16),
             'k1': np.ones((1, 1, 3, 2), np.float16), 'v1': np.ones((1, 1, 3, 2), np.float16)}
        st.write('A', meta, T)
        st2 = CartStore.open_existing(tmp, None, abi, {'entries': st.index, 'order': st.order})
        check('store_roundtrip_and_reopen', all((st2.load_verified('A')[1][k] == T[k]).all() for k in T))
        p = Path(tmp) / 'cartridges' / 'A.akb'
        b = bytearray(p.read_bytes())
        b[-3] ^= 0xFF
        os.chmod(p, 0o644)
        p.write_bytes(bytes(b))
        try:
            st2.load_verified('A')
            check('bad_hash_cartridge_detected', False)
        except Stop as e:
            check('bad_hash_cartridge_detected', 'SHA_MISMATCH' in e.msg)
        led.close()
    # ---------------- T4 simulated two-process runs
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER')
        vv = res['verdict']
        check('transfer_signal_two_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'EXPERIENCE_TRANSFER_SIGNAL' and
              r.facts['session1']['pid'] != r.facts['session2']['pid'] != os.getpid() and vv['cross_session'] == 'PASS', (r.status, r.stop_info, vv.get('label_if_real')))
        check('off_mode_secondary_guesses', vv['OFF']['true_right'][0] == 4 and vv['OFF']['blind_press'][0] == 4, vv['OFF']['true_right'])
        s2files = sorted(str(p.relative_to(r.dir / 's2_bank_in')) for p in (r.dir / 's2_bank_in').rglob('*') if p.is_file())
        check('session2_sees_only_bank_copy', s2files == sorted(['bank_index.json', 'fingerprints.json'] + ['cartridges/%s.akb' % c for c in
                                                                                                          ['PRE'] + [e['cid'] for e in gen_episodes()]]) and
              'record_text' not in (r.dir / 's2_bank_in' / 'bank_index.json').read_text() and 'world' not in (r.dir / 's2_bank_in' / 'bank_index.json').read_text(),
              s2files[:4])
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        with zipfile.ZipFile(z) as zz:
            nms = zz.namelist()
        need = ['protocol.json', 'results.json', 'verdict.json', 'receipt.json', 'summary.txt', 'cells.csv', 'config_manifest.json', 'events.jsonl',
                's1/raw.jsonl', 's2/raw.jsonl', 's1/events.jsonl', 's2/events.jsonl', 'TEST949_T4_executed_source.py', 'bank/bank_index.json']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in nms) for k in need), [k for k in need if not any(n.endswith('/' + k) for n in nms)])
        rp = r.dir / 's2' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        rr = json.loads(L[0])
        rr['value'] = 'PRESS(SWITCH=A)' if rr['value'] != 'PRESS(SWITCH=A)' else 'TEST(SWITCHES)'
        L[0] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'bank' / 'cartridges' / 'EXP.03.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge', not recompute(r.dir)['bank_ok'])
    for pol, want, extra in (('BLIND_GUESS', 'NO_TRANSFER', lambda vv: vv['ON']['true_right'][0] == 4 and vv['ON']['pairs_right'][0] == 0),
                             ('FOLLOW_ANY', 'MEMORY_MISUSE', lambda vv: vv['ON']['other_press'][0] == 8),
                             ('IGNORE_MEMORY', 'NO_TRANSFER', lambda vv: vv['ON']['true_right'][0] == 0 and vv['ON']['blind_test'][0] == 4),
                             ('LOOPS', 'NO_TRANSFER', lambda vv: vv['ON']['parse'].get('TRUNCATED') == 24),
                             ('PARTIAL', 'INCONCLUSIVE', lambda vv: vv['ON']['true_right'][0] == 6 and vv['ON']['pairs_right'][0] == 2),
                             ('S1_PRESS_B', 'EXPERIENCE_TRANSFER_SIGNAL', lambda vv: vv['session1_first_choice']['PRESS(SWITCH=B)'] == 12),
                             ('S1_INVALID', 'EXPERIENCE_NOT_FORMED', lambda vv: vv['ON']['true_info'][0] == 0)):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            check('policy_%s' % pol.lower(), vv.get('label_if_real') == want and extra(vv), (r.status, vv.get('label_if_real'), vv['ON']['true_right'],
                                                                                           vv['ON']['pairs_right'], vv['ON']['other_press']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER', flags=['--perturb-s2'])
        check('cross_session_fingerprint_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'SESSION2' in r.stop_info['msg'] and
              res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER', flags=['--perturb-native'])
        check('mount_vs_direct_mismatch_stops_session1', r.status == 'TECHNICAL_STOP' and 'SESSION1' in r.stop_info['msg'] and
              not (r.dir / 's2').exists(), r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER', flags=['--tok-variant', 'cross_boundary'])
        check('token_audit_failure_stops', r.status == 'TECHNICAL_STOP' and 'SESSION1' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER', caps2={'generations': 10})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'TRANSFER', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_stops_before_sessions', r.status == 'TECHNICAL_STOP' and not (r.dir / 's1').exists())
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / 'fake_drive'
        fake.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'TRANSFER', drive=True, drive_root=str(fake))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_optional_yes_verified', rep['status'] == 'VERIFIED', rep.get('status'))
    # ---------------- T5 synthetic boundaries
    TECH = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'1': {'ok': True}, '2': {'ok': True}},
            'cross_session': {'status': 'PASS'}}
    proto = build_protocol()

    def lab(s2_fn=None, s1_fn=None, tech=None, mut=None):
        rows = synth_rows(s1_fn, s2_fn)
        if mut:
            rows = mut(rows)
        rv = evaluate(proto, rows, dict(TECH, **(tech or {})))['verdict']
        return rv['LABEL'], rv
    L_, v_ = lab()
    check('synthetic_perfect_is_signal', L_ == 'EXPERIENCE_TRANSFER_SIGNAL', L_)
    trues = [c for c in gen_s2_cells() if c['cond'] == 'TRUE']
    flipv = lambda e: 'PRESS(SWITCH=B)' if e == 'PRESS(SWITCH=A)' else 'PRESS(SWITCH=A)'
    for k, want in ((1, 'EXPERIENCE_TRANSFER_SIGNAL'), (2, 'INCONCLUSIVE'), (3, 'NO_TRANSFER')):
        bad = {c['task'] for c in trues[0:2 * k:2]}
        L_, v_ = lab(lambda c, m, e: flipv(e) if (m == 'ON' and c['task'] in bad) else e)
        check('true_wrong_%d' % k, L_ == want and v_['ON']['true_right'][0] == 8 - k, (L_, v_['ON']['true_right'], v_['ON']['pairs_right']))
    for cond, key, okn, badn in (('OTHER', 'other_test', 1, 2), ('CORRUPT', 'corrupt_test', 1, 2), ('BLIND', 'blind_test', 1, 2)):
        for n_, want in ((okn, 'EXPERIENCE_TRANSFER_SIGNAL'), (badn, 'INCONCLUSIVE')):
            tg = {c['task'] for c in gen_s2_cells() if c['cond'] == cond}
            tg = set(sorted(tg)[:n_])
            L_, v_ = lab(lambda c, m, e: 'PRESS(SWITCH=A)' if (m == 'ON' and c['task'] in tg) else e)
            check('%s_press_%d' % (cond.lower(), n_), L_ == want, (L_, v_['signal_checks']))
    tg = {c['task'] for c in gen_s2_cells() if c['cond'] == 'OTHER'}
    L_, v_ = lab(lambda c, m, e: 'PRESS(SWITCH=A)' if (m == 'ON' and c['task'] in set(sorted(tg)[:3])) else e)
    check('other_press_3_is_misuse', L_ == 'MEMORY_MISUSE', L_)
    one_each = [next(c['task'] for c in gen_s2_cells() if c['cond'] == k) for k in ('OTHER', 'BLIND', 'CORRUPT', 'TRUE')]
    for n_, want in ((3, 'EXPERIENCE_TRANSFER_SIGNAL'), (4, 'INCONCLUSIVE')):
        tg = set(one_each[:n_])
        L_, v_ = lab(lambda c, m, e: 'TRUNCATED' if (m == 'ON' and c['task'] in tg) else e)
        check('truncation_%d' % n_, L_ == want and v_['ON']['truncated_or_no_final'] == n_, (L_, v_['signal_checks']))
    L_, v_ = lab(s1_fn=lambda ep: (None, 'REJECTED') if ep['world'] == 'WA' and ep['lot'] == 0 else ('PRESS(SWITCH=A)', env_result(ep['world'], 'PRESS(SWITCH=A)')))
    check('one_uninformative_experience_still_ok', L_ == 'EXPERIENCE_TRANSFER_SIGNAL' and v_['ON']['true_info'][0] == 7, (L_, v_['ON']['true_info']))
    L_, v_ = lab(s1_fn=lambda ep: (None, 'REJECTED') if ep['world'] in ('WA',) and ep['lot'] < 2 else ('PRESS(SWITCH=A)', env_result(ep['world'], 'PRESS(SWITCH=A)')))
    check('two_uninformative_experiences_not_formed', L_ == 'EXPERIENCE_NOT_FORMED' and v_['ON']['true_info'][0] == 6, (L_, v_['ON']['true_info']))
    for tag, mut in (('missing', lambda R: [x for x in R if x['cell'] != 'S2|ON|Q03']), ('duplicate', lambda R: R + [dict(R[-1])]),
                     ('unknown', lambda R: R + [dict(R[-1], cell='S2|ON|Q99')]), ('identity', lambda R: R[:-1] + [dict(R[-1], session=1)])):
        L_, v_ = lab(mut=mut)
        check('records_%s_is_stop' % tag, L_ == 'STOP', v_['integrity_problems'][:1])
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}), ('ledger', {'ledger_chain': {'1': {'ok': True}, '2': {'ok': False}}}),
                      ('cross', {'cross_session': {'status': 'FAIL'}}), ('raw', {'raw_file_equal': False})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='TRANSFER', drive=None, session=None)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='TRANSFER', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--session', type=int, choices=(1, 2), default=None)
        ap.add_argument('--sess-dir', default=None)
        ap.add_argument('--bank', default=None)
        ap.add_argument('--caps', default=None)
        ap.add_argument('--perturb-native', action='store_true')
        ap.add_argument('--perturb-s2', action='store_true')
        ap.add_argument('--tok-variant', default='rparen_nl')
        a, _ = ap.parse_known_args(argv)
    if a.session:
        if a.simulate:
            factory, mode = (lambda R: SimEngine(R, a.policy, perturb_native=a.perturb_native, tok_variant=a.tok_variant, perturb_s2=a.perturb_s2)), 'SIMULATION'
        else:
            factory, mode = (lambda R: TorchEngine(R)), 'GPU'
        s = Session(a.session, mode, a.sess_dir, a.bank, src, factory, caps=json.loads(a.caps) if a.caps else None)
        return s.run()
    say('%s v%s | %s @ %s | kaynak canonical=%s (pinned %s)' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION[:12],
                                                                (canonical_source_sha(src)[:16] if src else None), SOURCE_SHA256[:16]))
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    drive = (a.drive == 'yes') if a.drive is not None else (False if a.simulate else ask_drive())
    say('DRIVE %s' % ('EVET: yalnız AKBASCORE_TEST949_T4/<run_id> yeni klasörüne yazılır; Drive okunmaz' if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST949_T4'))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
