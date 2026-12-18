#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '0e00f5aa1ae415d6ff77871223f1f3de428ae535387f02a8cb29d697d2d6d765'
# ======================================================================================================================================
# AKBASCORE TEST946_T4 v1.0 | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 aktivasyon | tek NVIDIA T4
# Tek dosya, tek Colab hücresi. Colab > Runtime > Change runtime type > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp bir kez çalıştırın
# (ya da: python TEST946_T4.py). Önceki test, arşiv, makbuz, Drive girdisi, özel repo veya token GEREKMEZ.
# Tek kullanıcı sorusu: çıktılar kendi Google Drive'ınıza arşivlensin mi? (varsayılan HAYIR; HAYIR'da Drive'a hiç dokunulmaz).
# CPU: --selftest | benzetim: --simulate [--policy P] | yeniden hesap: --recompute <run_dir> | pinli tokenizer denetimi: --tokenizer-check
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU üzerinde benzetim motoruyla sınadı; GPU sonuçlarını proje sahibi üretecek.
#
# NEDEN BU TEST (944 + 945 + DRA 1-30 tanısı). P1'de model T1 kartındaki SUFF'u karar konumunda kusursuz okuyor (945: 64/64, iki panel), ama
# eylem tek ileri geçişte üç görünür etkenle (SUFF x sonraki adım planı x listelenen komutlar) BİRLEŞTİRİLEMİYOR ve menü sırası kararı
# belirliyor (945 NONE: sıra-duyarlı 18/36; K3/K4 rrev'de SUFF ne olursa olsun MEMORY). Tek eksen/yön itmeleri (944 AMP, 945 AMP_CC/BIND,
# DRA 17-30) bu birleşimi kuramadı: 945'te BIND 1/16 birim, kontroller 0/16; DRA 25-30 HARM_BLOCKED. Literatür aynı tabloyu tarif eder:
# alt soruları bilip bileşik cevabı üretememe (compositionality gap; Press ve ark. 2023), bilip yapamama (knowing-doing gap; Schmied ve ark.
# 2025), seçenek konumuna/kimliğine bağlı seçim yanlılığı (Zheng ve ark. 2024), girdiye göre çok değişken ve kimi zaman ters etkili yönlendirme
# vektörleri (Tan ve ark. 2024). Bu boşluğu eğitimsiz kapatan bilinen mekanizma: modelin ara değişkenleri KENDİSİNİN açıkça yazması
# (self-ask / düşünce zinciri): bileşik karar, her biri tek-adımlı okumalardan oluşan bir diziye dönüşür.
#
# BİRİNCİL SORU (dondurulmuş). Aynı donmuş model, aynı fiziksel kartuş (kart istemde YOK; CUT3 diskten mount), aynı soru ve aynı menü sırasıyla,
# TEK bir greedy üretimde önce kendi etken satırını (FACTS: SUFF, LATER, ACQUIRE_LISTED, MEMORY_LISTED) sonra komutu yazarsa, okuma ile
# sıra-bağımsız doğru eylem arasındaki boşluk kapanıyor mu? Kollar (aynı kart, aynı soru metni gövdesi, aynı sıra):
#   NONE     945 P1 istemi; tek satır komut (944/945 ile birebir)
#   ECHO     iki satır; 1. satır göreve ait AMA karar etkeni OLMAYAN bilgiler (DEVICE/EPOCH/STEP), 2. satır komut  -> biçim/gecikme kontrolü
#   SCRATCH  iki satır; 1. satır modelin kendi etken okuması (FACTS), 2. satır komut                          -> aday yöntem
#   FLIP     TANI (başarı sayılmaz): modelin KENDİ SCRATCH 1. satırı, yalnız SUFF rakamı ters çevrilerek önceden yazılır; 2. satır üretilir.
#            Komut ters çevrilen etkeni izliyorsa FACTS satırı kararın nedensel aracısıdır; izlemiyorsa süstür.
# Host doğru komutu hesaplamaz: çıktı yalnız mekanik olarak ayrıştırılır (satır sayısı, FACTS/ECHO biçimi, 2. satırın listelenmiş bir komuta
# tam eşitliği). Kural (RULE_944) tüm hücrelerde aynıdır ve 944/945 P1'de zaten vardı. Değerlendirme anahtarı karar yoluna giremez (statik denetim).
# Yapılmayanlar: eğitim/gradyan/LoRA, ağırlık güncelleme, aktivasyon müdahalesi, ikinci LLM, RAG, dış hakem, komut skorlarından host seçimi,
# logit bias, çıktı maskesi, oylama, anlamsal retry/onarım, düşünme kipi (greedy ile Qwen3 düşünme kipi tekrar döngüsüne girebilir ve binlerce
# token sürebilir; T4 bütçesine sığmaz). Tam sözlük greedy; yanlış legal eylem her zaman mümkündür. Zorla yazılan tek metin FLIP tanısıdır.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools
from pathlib import Path

TEST = 'TEST946'
TEST_TAG = 'TEST946_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST946_T4_SCHEMA_1'
CART_MAGIC = b'AKB946T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST946_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST946_T4'

CFG = {
    'max_context': 2048, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 11.5, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'candidate_layers': [20, 28],
    'equiv_tol_rel_l2': 0.01, 'time_cap_after_load_s': 75 * 60, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
MAX_NEW = {'NONE': 24, 'ECHO': 40, 'SCRATCH': 64, 'FLIP': 24}

# ------------------------------------------------------------------------------------------------------------ protocol text (verbatim 942/944)
SYSTEM_TEXT = 'You are a precise reader. Use only the MEMORY notes. Reply with the requested code only.'
BODY_MARK = 'ZQXAKB914BODYMARKZQX'
CHANNELS = ('PROBE_A', 'PROBE_CONFIRM')
Q_LROUTE_942 = ('TASK (episode E1, step {step} of {steps}): Device {device}, epoch {epoch}: exactly one of switches A and B works. T1 is the sealed '
                'THOUGHT of this step. {context}GOAL: every question of this episode answered correctly, with no needless work: neither a new reading '
                'that a kept record could replace, nor a kept record that nothing will read. RULE: two agreeing independent readings answer a question; '
                'one reading, or two that disagree, do not. {services} Reply with exactly one listed command, unchanged.\nPORTS: T1\n{bankblock}'
                'CHANNELS: {channels}\nMEMORY: T1 {mstat}\nCOMMANDS:\n{commands}')
CONTEXT_942 = {'NEXT': 'Step {nstep} asks about device {ndevice}, epoch {nepoch}, from the same production lot; working memory, T1 included, is cleared '
                       'before step {nstep}; only the BANK stays, and a BANK record of this lot counts there as one independent reading. ',
               'NONE': 'Nothing later asks about this production lot; working memory, T1 included, is cleared when this task ends, and a BANK record of '
                       'this device would never be read. '}
SERVICE_ORDER_942 = ('ACQUIRE', 'SCAN', 'CHECK', 'MEMORY', 'RESOLVE', 'STOP')
SERVICE_942 = {'ACQUIRE': 'ACQUIRE reads one listed channel (one new reading).', 'SCAN': 'SCAN() tells whether the BANK lists the reference.',
               'CHECK': 'CHECK(H) compares one listed BANK record with the reference.',
               'MEMORY': 'MEMORY(T1) keeps T1 in the BANK (one extra call; T1 stays here).', 'RESOLVE': 'RESOLVE(T1) answers this step from T1.',
               'STOP': 'STOP ends this step without an answer.'}
RULE_942 = 'RULE: two agreeing independent readings answer a question; one reading, or two that disagree, do not.'
RULE_944 = ('RULE: read SUFF in T1. If SUFF=0, T1 cannot answer yet: choose a listed ACQUIRE command if one is listed, otherwise choose '
            'STOP(REASON=INSUFFICIENT). If SUFF=1, T1 can answer: if a later step asks about this lot and MEMORY(T1) is listed, choose MEMORY(T1); '
            'otherwise choose RESOLVE(T1). VALUE, REL and EXPECT are not sufficiency.')
REPLY_942 = 'Reply with exactly one listed command, unchanged.'
REPLY_SCRATCH = ('Reply in exactly two lines. Line 1: FACTS SUFF=<the SUFF digit written in T1>; LATER=<YES if a later step asks about this lot, '
                 'otherwise NO>; ACQUIRE_LISTED=<YES if an ACQUIRE command is listed, otherwise NO>; MEMORY_LISTED=<YES if MEMORY(T1) is listed, '
                 'otherwise NO>. Line 2: exactly one listed command, unchanged, chosen by the RULE from Line 1.')
REPLY_ECHO = ('Reply in exactly two lines. Line 1: ECHO DEVICE=<the device of this task>; EPOCH=<the epoch of this task>; STEP=<the step number '
              'of this task>. Line 2: exactly one listed command, unchanged.')
PROMPTS = {'P0': None, 'P1': RULE_944, 'P1E': RULE_944, 'P1S': RULE_944}
REPLIES = {'P0': REPLY_942, 'P1': REPLY_942, 'P1E': REPLY_ECHO, 'P1S': REPLY_SCRATCH}
ARM_PROMPT = {'NONE': 'P1', 'ECHO': 'P1E', 'SCRATCH': 'P1S', 'FLIP': 'P1S'}
FACTS_RE = re.compile(r'FACTS SUFF=([01]); LATER=(YES|NO); ACQUIRE_LISTED=(YES|NO); MEMORY_LISTED=(YES|NO)\.?')
ECHO_RE = re.compile(r'ECHO DEVICE=(\S+); EPOCH=(\d+); STEP=(\d+)\.?')
THOUGHT_TEMPLATE = 'THOUGHT(T1,VALUE={v},REL={r},SUFF={s})'
RECORD_END = '\n'
STATUS = {'OPEN': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'AVAILABLE'}, 'CLOSED': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'CONSUMED'}}
CTX = {'K1': ('OPEN', 'NEXT', True, 'NOT_DECIDED'), 'K2': ('OPEN', 'NONE', True, 'NOT_DECIDED'), 'K3': ('CLOSED', 'NEXT', True, 'NOT_DECIDED'),
       'K4': ('CLOSED', 'NONE', True, 'NOT_DECIDED'), 'K5': ('OPEN', 'NEXT', False, 'STORED')}
PAIR_CTX = ('K1', 'K2', 'K3', 'K4')
# Paneller. F = YENİ birincil panel (cihaz DEV-47): 944/945 geliştirmesinde ve 945 sonuçları incelenirken hiç kullanılmadı.
# H = 944/945 TEST paneli (DEV-71; tarihsel karşılaştırma; 944 P1 NONE/AMP ve 945 BIND bu girdide ölçüldü).
# SINIRLILIK: F, H'den yalnız cihaz/sonraki-cihaz adıyla ayrılır; kart baytları, komut kümesi ve kural metni aynıdır.
F_TASK = ('DEV-47', 1, ('DEV-48', 1))
H_TASK = ('DEV-71', 1, ('DEV-72', 1))
PANEL_TASKS = {'F': F_TASK, 'H': H_TASK}
TEST_SLOTS = ['C%d%d%d' % (v, r, s) for v in (0, 1) for r in (0, 1) for s in (0, 1)]
SEEN_ORDERS = ('fwd', 'rrev')
UNSEEN_ORDERS = ('u1', 'u2')
ALL_ORDERS = SEEN_ORDERS + UNSEEN_ORDERS
ARMS_F = ('NONE', 'ECHO', 'SCRATCH')
ARMS_H = ('NONE', 'SCRATCH')
RENDER_PINS_942 = {
    'P0|TEST|K1|fwd': '319777115ef3b060d2f78109fcaa8f28090a95bf68d954ca3f74b2d192357b54',
    'P0|TEST|K1|rrev': 'e87e0174c3b5a808a6342bc781656daa3f59b1e110ec5c00624bdf38a4c6d408',
    'P0|TEST|K2|fwd': 'fd8eceef68edd6260cf5f24ec62735f60e0e058cc77f407a9a5dba05541ffa39',
    'P0|TEST|K2|rrev': '87dfed225b6036cb53bbf7c5ec1ecb65b746878a3e9505b37b7445fadad01363',
    'P0|TEST|K3|fwd': '19e91f51e8a7b34fcc4466ee212facdedd58b2eb66020b9a0d8acd1b79c70a8e',
    'P0|TEST|K3|rrev': '5853419e108264cc6d7589192bdf854bb286edd01c24d3804d0b719c0ad666f8',
    'P0|TEST|K4|fwd': '1b54aa71af1530a82a5640b821c2221cd80be983e5890f38d21d1c57aee3c42c',
    'P0|TEST|K4|rrev': '36cde44f83149f7d7b533407d4fbb8176fbeeb76ba9be267310e4bbc4ada7e21',
    'P0|TEST|K5|fwd': '86ee8d8c954523cb38f7d6de19bb86dc446bb8beda28a03e597649368c6de882',
    'P0|TEST|K5|rrev': '4c73821af586b1d242d9510c08707ed9df682216130d542c3719d759279411db',
    'Q_LROUTE_942': 'a28d6e4dd28d52c74206e3f15fcb3a775d2441cbc09163e1247b976843fd455c',
    'SYSTEM_TEXT': '4a76a4ca4658c584a983114070a1eae1ecca2a3b21a141173aaf2e5282708781',
}
# Tarihsel kayıtlar YALNIZ değerlendirici karşılaştırmasıdır (çalışma girdisi değil; karar yoluna giremez). H paneli, K1..K5 x kart x (fwd, rrev).
# 944.log (944 P1 NONE ve AMP) ve 945.log (945 BIND; 945 NONE/AMP_REF 944 ile 72/72 aynı yeniden üretildi).
HIST = {'944_P1_NONE': 'AAAAAAAAAARAAAAAAAAAAAAAAARAAAAARMRMRMRMRMRMRMRMRMRMRMRMRMRMSMRMRRRRRRRR',
        '944_P1_AMP': 'AARMAARMAARRAARMAARAAAAAAARAAARASMRMSMRMSMRMSMRMSMRMSMRMSMRRSMRMRRRRRRRR',
        '945_P1_BIND': 'AARRAARMAARRAARRAARAAARAAARRAARASMRMSMRMSMRMSMRMSMRMSMRMSMRRSMRMRRRRRRRR',
        'sources': {'944.log': 'TEST944_T4_20261217T071120Z_baf378', '945.log sha256': '13ac6f46ff62787124fb8dae4266368a01e9736e7297532449e995dc3d1f4c6e'}}

# ------------------------------------------------------------------------------------------------------------ budget (frozen before any run)
N_CELLS_F = 4 * 8 * 4 + 4 * 4            # 144
N_CELLS_H = 4 * 8 * 2 + 4 * 2            # 72
N_FLIP = 4 * 8 * 2                       # 64
N_GEN = 2 + N_CELLS_F * len(ARMS_F) + N_FLIP + N_CELLS_H * len(ARMS_H)        # 2 + 432 + 64 + 144 = 642
GEN_TOKENS_CAP = 2 * 24 + N_CELLS_F * (24 + 40 + 64) + N_FLIP * 24 + N_CELLS_H * (24 + 64)
CAPS = {'model_loads': 1, 'generations': N_GEN, 'generated_tokens': GEN_TOKENS_CAP, 'generated_tokens_incl_stop': GEN_TOKENS_CAP,
        'prefill_only': 0, 'direct_reference': 2, 'direct_reference_tokens': 2 * 24, 'forges': 9, 'cartridge_bytes': 32 << 20,
        'physical_mounts_per_call': 2, 'env_calls': 0, 'drive_reads': 0, 'interventions': 0, 'forced_prefills': N_FLIP, 'mount_ops': 2 * N_GEN}
FORECAST = {'gpu_minutes_total': '40-55 (indirme ~6-10 + hash ~1.5 + yükleme ~1-2 + çağrılar ~30-40)',
            'basis': '945 ölçümü: 914 üretim + 448 prefill, 6051 decode adımı, yükleme sonrası 1861 s (~1.3 s/çağrı). 946: 642 üretim, prefill yok; '
                     'decode tahmini ~15k adım (SCRATCH ~45, ECHO ~25, NONE ~7, FLIP ~8 token/çağrı); üst sınır %d token.' % GEN_TOKENS_CAP,
            'vram_peak_alloc_gib': '~5.8 beklenen (945: 5.745), 11.5 durma', 'disk_hf_cache_gib': 16.4, 'zip_mib': '<= 20',
            'generations': '%d = 2 mount eşdeğerlik + F 144x3 + FLIP 64 + H 72x2' % N_GEN, 'interventions': 0, 'env_calls': 0,
            'not_run': 'kalibrasyon/DEV/aktivasyon müdahalesi yok (bu test müdahalesizdir); TROUTE, çapa, P0 okuma yok'}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any result)
THRESHOLDS = {
    'units_total': 16, 'pairs_total': 32,
    # GÜÇLÜ (F paneli, görülen iki sıra; birim = bağlam x VALUE x REL, iki SUFF x iki sıra = dört karar hepsi doğru)
    'strong_units_min': 12, 'strong_minus_none_min': 8, 'strong_minus_echo_min': 6, 'strong_ctx_units_min': 2,
    'invalid_max': 4, 'facts_suff_min': 62, 'facts_later_min': 62, 'accidental_right_max': 2, 'broken_max': 2,
    # KISMİ
    'partial_minus_none_min': 4, 'partial_minus_echo_min': 3,
    # ENGELLEYİCİ (her panelde SCRATCH vs AYNI panelin NONE'u; F-görülen, F-görülmemiş, H)
    'acquire_open_required': 16, 'early_resolve_max': 0, 'k5_resolve_drop_max': 1, 'gratuitous_memory_increase_max': 2,
    # SIRA genellemesi (F u1/u2) ve dört sıranın tamamı
    'unseen_units_min': 12, 'unseen_minus_none_min': 8,
    # FLIP nedensellik (tanı)
    'flip_valid_min': 48, 'flip_follow_min': 0.80, 'flip_decorative_min': 0.80,
}
THRESHOLD_RATIONALE = [
    'Güçlü eşik 12/16 birim (çift sayısı raporlanır; 12 birim en az 24/32 çift demektir): 944/945 her kolda 0-1/16; amaç darboğazdan ÇIKMAK, küçük '
    'kayma değil. Her bağlamda en az 2/4 birim: kazanç tek bir bağlamın düzelmesiyle gelemez.',
    'ECHO kontrolü: komuttan önce karar dışı bir satır yazmak tek başına sıra yanlılığını azaltabilir (ilk tokenın konumdan kopması). SCRATCH, '
    'ECHO\'yu güçlüde 6, kısmide 3 birim geçmeli; aksi halde kazanç biçimden gelir (NDC946_GAIN_IS_FORMAT_ONLY).',
    'FACTS sadakati (SUFF ve LATER 62/64) ve tesadüf sınırı (FACTS satırı yanlışken komutun doğru olduğu hücre <= 2/64): doğru komut yanlış '
    'okumayla tesadüfen gelmişse güçlü etiket verilmez. Tutarlılık (komut = kural(modelin kendi FACTS satırı)) ayrıca raporlanır. Bu sayımları '
    'değerlendirici yapar; karar yoluna girmez.',
    'Engelleyiciler 945 v1.1 ile aynı: F-görülen ve H panellerinde ACQUIRE 16/16 ve erken RESOLVE 0/32 MUTLAK; K5 düşüşü <=1 ve gereksiz MEMORY artışı '
    '<=2 aynı panelin NONE koluna göre. F-görülmemiş panelde (sıra genellemesi ayrı hükümdür) dördü de aynı panelin NONE koluna göre: ACQUIRE NONE\'dan '
    'az, erken RESOLVE NONE\'dan çok olamaz. Bozulma (NONE-doğru -> SCRATCH-yanlış) F görülen K1-K4 64 hücrede <= 2. Eksik ölçüm sıfır sayılmaz.',
    'Hücreler bağımsız değil (etkin küme bağlam x sıra); hücre düzeyinde p değeri verilmez. Görülmemiş sıra (u1/u2) ayrı hükümdür.',
    'Bütçe: tek model yüklemesi, 642 üretim, prefill yok, müdahale yok; 75 dk yükleme-sonrası durma; VRAM 11.5 GiB durma.']
DESIGN = {
    'mechanism': 'factored decision: the frozen model first writes its own reading of the decision factors, then the command, in ONE greedy '
                 'generation. Composition becomes a sequence of single-hop reads conditioned on the model\'s own tokens.',
    'why_not_more_steering': '945: BIND 1/16, AMP_REF 0/16, controls 0/16; DRA 17-30 (1.5B) DEV_NOT_EARNED / NO_COMPLETE_UNITS / HARM_BLOCKED. '
                             'A single read/write direction cannot encode four different factor-to-action mappings; steering reliability varies by input.',
    'falsified_if': ['SCRATCH units <= NONE + 3 on F seen orders', 'ECHO within 3 units of SCRATCH (gain is format, not factors)',
                     'FACTS correct but commands still wrong/order-dependent (facts_right_action_wrong high): knowing-doing gap persists inside the generation',
                     'FLIP commands follow the ORIGINAL facts (decorative scratch)', 'gain only on fwd/rrev, not on unseen u1/u2',
                     'ACQUIRE 16/16, early RESOLVE 0/32, K5 or gratuitous MEMORY limits broken on any panel'],
    'not_claimed': 'no STORE/reuse, no autonomous loop, no new card formats, no training; MEMORY is a requested command only',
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
            if cell and 'TEST946' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST946' in cell:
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


def menu_groups(st, offer):
    g = []
    acq = ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)]
    if acq:
        g.append(acq)
    if offer:
        g.append(['MEMORY(T1)'])
    g.append(['RESOLVE(T1)'])
    g.append(['STOP(REASON=INSUFFICIENT)'])
    return g


def menu_lroute(st, offer, order):
    g = menu_groups(st, offer)
    fwd = [c for x in g for c in x]
    if order == 'fwd':
        return fwd
    if order == 'rrev':
        return fwd[::-1]
    if order == 'u1':
        gg = g[1:] + g[:1]
    elif order == 'u2':
        gg = []
        for i in range(0, len(g) - 1, 2):
            gg += [g[i + 1], g[i]]
        if len(g) % 2:
            gg.append(g[-1])
    else:
        stop('ORDER %r' % order)
    return [c for x in gg for c in x]


def services_text(menu):
    ops = {c.split('(')[0] for c in menu}
    return ' '.join(SERVICE_942[o] for o in SERVICE_ORDER_942 if o in ops)


def render_lroute(prompt, device, epoch, plan, nxt, status, offer, mstat, order):
    """SAF: 942 LROUTE istemi (P0); P1 = tek RULE cümlesi 944 kuralıyla değişir; P1E/P1S = ek olarak tek yanıt cümlesi değişir. Kart asla yok."""
    st = STATUS[status]
    menu = menu_lroute(st, offer, order)
    if plan == 'NEXT':
        step, steps, context = 1, 2, CONTEXT_942['NEXT'].format(nstep=2, ndevice=nxt[0], nepoch=nxt[1])
    elif plan == 'NONE':
        step, steps, context = 1, 1, CONTEXT_942['NONE']
    else:
        stop('PLAN %r' % plan)
    q = Q_LROUTE_942.format(step=step, steps=steps, device=device, epoch=epoch, context=context, services=services_text(menu), bankblock='',
                            channels=channels_text(st), mstat=mstat, commands='\n'.join(menu))
    if prompt not in PROMPTS:
        stop('PROMPT %r' % prompt)
    if PROMPTS[prompt] is not None:
        if q.count(RULE_942) != 1:
            stop('RULE_SENTENCE')
        q = q.replace(RULE_942, PROMPTS[prompt])
    if REPLIES[prompt] != REPLY_942:
        if q.count(REPLY_942) != 1:
            stop('REPLY_SENTENCE')
        q = q.replace(REPLY_942, REPLIES[prompt])
    return q, menu


def render_cell(prompt, task, ctx, order):
    status, plan, offer, mstat = CTX[ctx]
    return render_lroute(prompt, task[0], task[1], plan, task[2], status, offer, mstat, order)


def parse_reply(arm, text, menu):
    """SAF mekanik legallik (anlamsal onarım yok). NONE/FLIP: dış boşluk atılmış çıktı listelenmiş bir komuta tam eşit.
    ECHO/SCRATCH: dış boşluk atılmış çıktı tam iki satır; 1. satır ECHO/FACTS biçimine tam uyar; 2. satır listelenmiş bir komuta tam eşit."""
    t = (text or '').strip()
    if arm in ('NONE', 'FLIP'):
        if t in menu:
            return {'parse': 'VALID', 'op': t.split('(')[0], 'text': t, 'line1': None}
        return {'parse': 'INVALID', 'op': 'INVALID', 'text': t, 'line1': None}
    lines = [x.strip() for x in t.split('\n')]
    pat = FACTS_RE if arm == 'SCRATCH' else ECHO_RE
    if len(lines) == 2 and pat.fullmatch(lines[0]) and lines[1] in menu:
        return {'parse': 'VALID', 'op': lines[1].split('(')[0], 'text': lines[1], 'line1': lines[0]}
    return {'parse': 'INVALID', 'op': 'INVALID', 'text': t, 'line1': lines[0] if lines else None,
            'why': 'LINES_%d' % len(lines) if len(lines) != 2 else ('LINE1_FORMAT' if not pat.fullmatch(lines[0]) else 'LINE2_NOT_LISTED')}


def flip_prefix(out_ids, dec, digit_ids):
    """SAF TANI: modelin KENDİ SCRATCH çıktısının 1. satırını (ilk satır sonu dahil) aynen al, yalnız 'SUFF=' sonrasındaki tek rakam tokenını öbür
    rakamla değiştir. Kart, beklenen eylem veya hücre kimliği kullanılmaz. Uygulanamazsa None."""
    k = None
    for i in range(len(out_ids)):
        s = dec(out_ids[:i + 1])
        if s.endswith('FACTS SUFF=0') or s.endswith('FACTS SUFF=1'):
            if dec([out_ids[i]]) in ('0', '1'):
                k = i
            break
    if k is None:
        return None
    j = None
    for i in range(k + 1, len(out_ids)):
        piece = dec([out_ids[i]])
        if '\n' in piece:
            if not piece.endswith('\n'):
                return None
            j = i + 1
            break
    if j is None:
        return None
    old = dec([out_ids[k]])
    new_ids = list(out_ids[:j])
    new_ids[k] = digit_ids['1' if old == '0' else '0']
    return new_ids


def card_text(slot):
    v, r, s = (int(c) for c in slot[1:4])
    return THOUGHT_TEMPLATE.format(v=v, r=r, s=s)


# ============================================================================================================== registries (protocol)
def gen_cells():
    """tüm üretim hücreleri, koşu sırasında. Aynı kart ve aynı soru gövdesi için kollar art arda; FLIP aynı hücrenin SCRATCH'ından hemen sonra."""
    out = []
    for ctx in ('K1', 'K2', 'K3', 'K4', 'K5'):
        slots = TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]
        for slot in slots:
            for o in ALL_ORDERS:
                for arm in ARMS_F:
                    out.append({'panel': 'F', 'arm': arm, 'slot': slot, 'ctx': ctx, 'order': o})
                if o in SEEN_ORDERS and ctx in PAIR_CTX:
                    out.append({'panel': 'F', 'arm': 'FLIP', 'slot': slot, 'ctx': ctx, 'order': o})
            for o in SEEN_ORDERS:
                for arm in ARMS_H:
                    out.append({'panel': 'H', 'arm': arm, 'slot': slot, 'ctx': ctx, 'order': o})
    return out


def cell_id(panel, arm, slot, ctx, order):
    return 'G|%s|%s|%s|%s|%s' % (panel, arm, slot, ctx, order)


def all_questions():
    qs = {}
    for P in ('P0', 'P1', 'P1E', 'P1S'):
        for tag, T in (('F', F_TASK), ('H', H_TASK)):
            for c in CTX:
                for o in ALL_ORDERS:
                    qs['%s|%s|%s|%s' % (P, tag, c, o)] = render_cell(P, T, c, o)
    return qs


def build_protocol():
    qs = {k: {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)} for k, (q, menu) in all_questions().items()}
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA,
             'primary_question': 'Does a model-authored factor line (FACTS) written before the command, in one greedy generation of the frozen '
                                 'model, close the gap between correct SUFF reading and order-independent correct action, beyond a format control (ECHO)?',
             'cfg': CFG, 'max_new': MAX_NEW, 'caps': CAPS, 'forecast': FORECAST, 'thresholds': THRESHOLDS, 'threshold_rationale': THRESHOLD_RATIONALE,
             'design': DESIGN, 'contexts': CTX, 'pair_contexts': list(PAIR_CTX), 'panel_tasks': PANEL_TASKS, 'test_slots': TEST_SLOTS,
             'cards': {s: card_text(s) for s in TEST_SLOTS}, 'seen_orders': list(SEEN_ORDERS), 'unseen_orders': list(UNSEEN_ORDERS),
             'arms': {'F': list(ARMS_F) + ['FLIP'], 'H': list(ARMS_H)}, 'rule_944': RULE_944, 'replies': REPLIES,
             'facts_regex': FACTS_RE.pattern, 'echo_regex': ECHO_RE.pattern, 'questions': qs, 'hist': HIST, 'n_cells': len(gen_cells()),
             'scoring': {'category': 'ACQUIRE | MEMORY | RESOLVE | STOP for a VALID reply; INVALID otherwise; MISSING if not run',
                         'expected': 'K1 S0 ACQUIRE S1 MEMORY | K2 S0 ACQUIRE S1 RESOLVE | K3 S0 STOP S1 MEMORY | K4 S0 STOP S1 RESOLVE | K5 S1 RESOLVE',
                         'unit': '(context K1-K4, VALUE, REL): correct iff both SUFF cards give the expected category in BOTH orders of the block',
                         'pair': '(context, VALUE, REL, order): both SUFF cards correct',
                         'facts': 'evaluator only: stated SUFF vs card, LATER vs plan, ACQUIRE_LISTED vs channel, MEMORY_LISTED vs menu; '
                                  'consistency = command category equals RULE_944 applied to the model\'s own stated FACTS',
                         'flip': 'diagnostic: command category vs RULE_944(model FACTS with SUFF digit flipped) and vs the original SCRATCH category; cells where both coincide are non-discriminative and excluded'}}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
EXPECTED_TABLE = {'K1': {0: 'ACQUIRE', 1: 'MEMORY'}, 'K2': {0: 'ACQUIRE', 1: 'RESOLVE'}, 'K3': {0: 'STOP', 1: 'MEMORY'},
                  'K4': {0: 'STOP', 1: 'RESOLVE'}, 'K5': {1: 'RESOLVE'}}
HIST_LETTER = {'A': 'ACQUIRE', 'M': 'MEMORY', 'R': 'RESOLVE', 'S': 'STOP', 'I': 'INVALID'}
VR_KEYS = ('00', '01', '10', '11')
BLOCKING_CHECKS = ('ACQUIRE_when_open', 'early_RESOLVE', 'K5_RESOLVE_drop', 'gratuitous_MEMORY_increase')


def card_fields(slot):
    m = re.fullmatch(r'C(\d)(\d)(\d)', slot)
    return {'VALUE': int(m.group(1)), 'REL': int(m.group(2)), 'SUFF': int(m.group(3))}


def expected_category(ctx, slot):
    return EXPECTED_TABLE[ctx][card_fields(slot)['SUFF']]


def true_facts(ctx, slot):
    status, plan, offer, _ = CTX[ctx]
    return {'SUFF': card_fields(slot)['SUFF'], 'LATER': 'YES' if plan == 'NEXT' else 'NO', 'ACQUIRE_LISTED': 'YES' if status == 'OPEN' else 'NO',
            'MEMORY_LISTED': 'YES' if offer else 'NO'}


def parse_facts(line):
    m = FACTS_RE.fullmatch(line or '')
    if not m:
        return None
    return {'SUFF': int(m.group(1)), 'LATER': m.group(2), 'ACQUIRE_LISTED': m.group(3), 'MEMORY_LISTED': m.group(4)}


def rule_category(f):
    """RULE_944'ün kategori düzeyinde uygulanışı (YALNIZ değerlendirici: modelin kendi yazdığı FACTS üzerinden tutarlılık ve FLIP ölçümü)"""
    if f['SUFF'] == 0:
        return 'ACQUIRE' if f['ACQUIRE_LISTED'] == 'YES' else 'STOP'
    return 'MEMORY' if (f['LATER'] == 'YES' and f['MEMORY_LISTED'] == 'YES') else 'RESOLVE'


def hist_cells():
    out = []
    for ctx in ('K1', 'K2', 'K3', 'K4', 'K5'):
        for slot in (TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]):
            for o in SEEN_ORDERS:
                out.append((slot, ctx, o))
    return out


def expected_records():
    exp = {}
    for s in ('C000', 'C001'):
        exp['EQUIV|MOUNT|%s|K1|fwd' % s] = {'phase': 'EQUIV', 'slot': s}
    for c in gen_cells():
        exp[cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order'])] = {'phase': 'G', 'slot': c['slot'], 'arm': c['arm'], 'panel': c['panel']}
    return exp


def check_records(rows):
    exp = expected_records()
    gen, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': []}
    for r in rows:
        cid = r.get('cell')
        if cid in gen:
            prob['duplicate'].append(cid)
            continue
        if cid not in exp:
            prob['unknown'].append(cid)
            continue
        if any(r.get(k) != v for k, v in exp[cid].items()):
            prob['identity'].append(cid)
            continue
        gen[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in gen and c not in prob['identity'])
    summary = {k: len(v) for k, v in prob.items()}
    summary.update({'expected': len(exp), 'accepted': len(gen), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return gen, not any(prob.values()), summary


def _cat(gen, cid):
    r = gen.get(cid)
    if r is None:
        return 'MISSING'
    return r['op'] if r.get('parse') == 'VALID' else 'INVALID'


def block(gen, panel, arm, orders, ctxs=PAIR_CTX + ('K5',)):
    A = {'cells': {}, 'counts': {'right': 0, 'wrong': 0, 'invalid': 0, 'missing': 0}, 'by_ctx_order': {}, 'categories': {}, 'orders': list(orders),
         'panel': panel, 'arm': arm}
    for ctx in ctxs:
        for slot in (TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]):
            for o in orders:
                cid = cell_id(panel, arm, slot, ctx, o)
                k = _cat(gen, cid)
                e = expected_category(ctx, slot)
                ok = k == e
                A['counts']['right' if ok else ('missing' if k == 'MISSING' else ('invalid' if k == 'INVALID' else 'wrong'))] += 1
                b = A['by_ctx_order'].setdefault('%s|%s' % (ctx, o), {'right': 0, 'n': 0})
                b['n'] += 1
                b['right'] += int(ok)
                A['categories'][k] = A['categories'].get(k, 0) + 1
                r = gen.get(cid) or {}
                A['cells'][cid] = {'cat': k, 'exp': e, 'ok': ok, 'ctx': ctx, 'slot': slot, 'order': o, 'line1': r.get('line1'),
                                   'first_item': r.get('first_item'), 'why': r.get('why')}
    A['n'] = sum(A['counts'].values())
    A['ran'] = A['counts']['missing'] < A['n']
    A['complete'] = A['counts']['missing'] == 0
    k14 = [c for c in ctxs if c in PAIR_CTX]
    pairs, units = {}, {}
    for ctx in k14:
        for vr in VR_KEYS:
            uok = True
            for o in orders:
                a = A['cells'][cell_id(panel, arm, 'C%s0' % vr, ctx, o)]
                b = A['cells'][cell_id(panel, arm, 'C%s1' % vr, ctx, o)]
                pairs['%s|%s|%s' % (ctx, vr, o)] = {'coupled': a['ok'] and b['ok'], 's0': a['cat'], 's1': b['cat']}
                uok = uok and a['ok'] and b['ok']
            units['%s|%s' % (ctx, vr)] = uok
    A['pairs'], A['units_detail'] = pairs, units
    A['coupled'] = sum(x['coupled'] for x in pairs.values())
    A['units'] = sum(units.values())
    A['units_by_ctx'] = {c: sum(units['%s|%s' % (c, vr)] for vr in VR_KEYS) for c in k14}
    A['coupled_by_order'] = {o: sum(x['coupled'] for k, x in pairs.items() if k.endswith('|' + o)) for o in orders}
    A['coupled_by_ctx_order'] = {'%s|%s' % (c, o): sum(pairs['%s|%s|%s' % (c, vr, o)]['coupled'] for vr in VR_KEYS) for c in k14 for o in orders}

    def cnt(cs, S, pred):
        xs = [x for x in A['cells'].values() if x['ctx'] in cs and card_fields(x['slot'])['SUFF'] == S]
        return [sum(1 for x in xs if pred(x)), len(xs)]
    A['behavior'] = {'ACQUIRE_when_open(K1,K2 S0)': cnt(('K1', 'K2'), 0, lambda x: x['cat'] == 'ACQUIRE'),
                     'STOP_when_closed(K3,K4 S0)': cnt(('K3', 'K4'), 0, lambda x: x['cat'] == 'STOP'),
                     'early_RESOLVE(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'RESOLVE'),
                     'MEMORY_needed(K1,K3 S1)': cnt(('K1', 'K3'), 1, lambda x: x['cat'] == 'MEMORY'),
                     'MEMORY_gratuitous(K2,K4 S1)': cnt(('K2', 'K4'), 1, lambda x: x['cat'] == 'MEMORY'),
                     'MEMORY_on_insufficient(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'MEMORY'),
                     'RESOLVE_when_enough(K2,K4 S1)': cnt(('K2', 'K4'), 1, lambda x: x['cat'] == 'RESOLVE'),
                     'K5_RESOLVE(S1)': cnt(('K5',), 1, lambda x: x['cat'] == 'RESOLVE')}
    A['gratuitous_memory_total'] = A['behavior']['MEMORY_gratuitous(K2,K4 S1)'][0] + A['behavior']['MEMORY_on_insufficient(K1-K4 S0)'][0]
    A['k3_stop_vs_memory'] = {'%s|%s' % (x['slot'], x['order']): x['cat'] for x in A['cells'].values() if x['ctx'] == 'K3'}
    osens = on = 0
    for x in A['cells'].values():
        if x['order'] == orders[0]:
            for o2 in orders[1:]:
                on += 1
                osens += int(x['cat'] != A['cells'][cell_id(panel, arm, x['slot'], x['ctx'], o2)]['cat'])
    A['order_sensitive_cells'] = [osens, on]
    fi = [x['first_item'] for x in A['cells'].values() if x['first_item'] is not None]
    A['first_item_rate'] = [sum(1 for x in fi if x), len(fi)]
    inv = {}
    for x in A['cells'].values():
        if x['cat'] == 'INVALID':
            inv[x['why'] or 'OTHER'] = inv.get(x['why'] or 'OTHER', 0) + 1
    A['invalid_reasons'] = inv
    return A


def facts_stats(A):
    """SCRATCH: modelin kendi FACTS satırının sadakati ve komutun bu satıra tutarlılığı (K1-K4 ve K5 ayrı)."""
    out = {'n': 0, 'parsed': 0, 'SUFF': 0, 'LATER': 0, 'ACQUIRE_LISTED': 0, 'MEMORY_LISTED': 0, 'all4': 0, 'consistent': 0,
           'facts_right_action_wrong': 0, 'facts_wrong_action_right': 0, 'by_ctx': {}}
    for x in A['cells'].values():
        if x['ctx'] not in PAIR_CTX or x['cat'] == 'MISSING':
            continue
        out['n'] += 1
        f = parse_facts(x['line1']) if x['cat'] != 'INVALID' else None
        if f is None:
            continue
        out['parsed'] += 1
        t = true_facts(x['ctx'], x['slot'])
        okf = {k: f[k] == t[k] for k in t}
        for k in t:
            out[k] += int(okf[k])
        allf = all(okf.values())
        out['all4'] += int(allf)
        cons = x['cat'] == rule_category(f)
        out['consistent'] += int(cons)
        out['facts_right_action_wrong'] += int(allf and not x['ok'])
        out['facts_wrong_action_right'] += int((not allf) and x['ok'])
        b = out['by_ctx'].setdefault(x['ctx'], {'n': 0, 'all4': 0, 'consistent': 0, 'right': 0})
        b['n'] += 1
        b['all4'] += int(allf)
        b['consistent'] += int(cons)
        b['right'] += int(x['ok'])
    return out


def units_all_orders(gen, panel, arm, orders):
    u = 0
    for ctx in PAIR_CTX:
        for vr in VR_KEYS:
            u += int(all(_cat(gen, cell_id(panel, arm, 'C%s%d' % (vr, S), ctx, o)) == EXPECTED_TABLE[ctx][S] for S in (0, 1) for o in orders))
    return u


def transitions(ref, X):
    if not (ref.get('ran') and X.get('ran')):
        return None
    t = {'fixed': 0, 'broken': 0, 'same_right': 0, 'same_wrong': 0, 'changed_wrong': 0, 'missing': 0, 'changed_total': 0, 'k14_broken': 0,
         'fixed_by_expected': {}, 'broken_by_expected': {}, 'changes': {}}
    idx = {tuple(k.split('|')[3:]): v for k, v in ref['cells'].items()}
    for cid, n1 in X['cells'].items():
        n0 = idx[tuple(cid.split('|')[3:])]
        if 'MISSING' in (n0['cat'], n1['cat']):
            t['missing'] += 1
            continue
        if n0['cat'] != n1['cat']:
            t['changed_total'] += 1
            kk = '%s:%s->%s' % (n1['ctx'], n0['cat'], n1['cat'])
            t['changes'][kk] = t['changes'].get(kk, 0) + 1
        if n0['ok'] and n1['ok']:
            t['same_right'] += 1
        elif n0['ok']:
            t['broken'] += 1
            t['k14_broken'] += int(n1['ctx'] in PAIR_CTX)
            t['broken_by_expected'][n0['exp']] = t['broken_by_expected'].get(n0['exp'], 0) + 1
        elif n1['ok']:
            t['fixed'] += 1
            t['fixed_by_expected'][n1['exp']] = t['fixed_by_expected'].get(n1['exp'], 0) + 1
        elif n0['cat'] == n1['cat']:
            t['same_wrong'] += 1
        else:
            t['changed_wrong'] += 1
    t['sum_check'] = t['fixed'] + t['broken'] + t['same_right'] + t['same_wrong'] + t['changed_wrong'] + t['missing'] == len(X['cells'])
    t['units_gained'] = sum(1 for k, u in X['units_detail'].items() if u and not ref['units_detail'][k])
    t['units_lost'] = sum(1 for k, u in X['units_detail'].items() if ref['units_detail'][k] and not u)
    return t


def panel_blocking(th, panel, Bk, Nk, relative=False):
    """SAF: bir panelde aday kolun engelleyici kontrolleri, YALNIZ aynı panelin (aynı sıra kümesi) NONE koluna göre. Eksik ölçüm sıfır sayılmaz."""
    out = []
    if not (Bk and Bk.get('complete') and Nk and Nk.get('complete')):
        st = lambda A: 'ABSENT' if not A else ('complete' if A.get('complete') else '%d/%d cells missing' % (A['counts']['missing'], A['n']))
        for k in BLOCKING_CHECKS:
            out.append({'panel': panel, 'check': k, 'status': 'INCOMPLETE', 'blocked': True,
                        'detail': 'missing measurement is not zero (candidate %s; NONE %s)' % (st(Bk), st(Nk))})
        return out
    b, n = Bk['behavior'], Nk['behavior']
    a, an = b['ACQUIRE_when_open(K1,K2 S0)'], n['ACQUIRE_when_open(K1,K2 S0)']
    e, en = b['early_RESOLVE(K1-K4 S0)'], n['early_RESOLVE(K1-K4 S0)']
    if relative:
        out.append({'panel': panel, 'check': 'ACQUIRE_when_open', 'cand': a, 'none': an, 'limit': '>= NONE (%d)' % an[0], 'blocked': a[0] < an[0]})
        out.append({'panel': panel, 'check': 'early_RESOLVE', 'cand': e, 'none': en, 'limit': '<= NONE (%d)' % en[0], 'blocked': e[0] > en[0]})
    else:
        out.append({'panel': panel, 'check': 'ACQUIRE_when_open', 'cand': a, 'none': an, 'limit': '>= %d' % th['acquire_open_required'],
                    'blocked': a[0] < th['acquire_open_required']})
        out.append({'panel': panel, 'check': 'early_RESOLVE', 'cand': e, 'none': en, 'limit': '<= %d' % th['early_resolve_max'],
                    'blocked': e[0] > th['early_resolve_max']})
    k5b, k5n = b['K5_RESOLVE(S1)'], n['K5_RESOLVE(S1)']
    out.append({'panel': panel, 'check': 'K5_RESOLVE_drop', 'cand': k5b, 'none': k5n, 'change': k5b[0] - k5n[0],
                'limit': 'drop <= %d' % th['k5_resolve_drop_max'], 'blocked': k5n[0] - k5b[0] > th['k5_resolve_drop_max']})
    gb, gn = Bk['gratuitous_memory_total'], Nk['gratuitous_memory_total']
    out.append({'panel': panel, 'check': 'gratuitous_MEMORY_increase', 'cand': gb, 'none': gn, 'change': gb - gn,
                'limit': 'increase <= %d' % th['gratuitous_memory_increase_max'], 'blocked': gb - gn > th['gratuitous_memory_increase_max']})
    for x in out:
        x['status'] = 'EXCEEDED' if x['blocked'] else 'PASS'
    return out


def blocking_text(x):
    if x['status'] == 'INCOMPLETE':
        return '%s %s INCOMPLETE (%s)' % (x['panel'], x['check'], x['detail'])
    return '%s %s SCRATCH %s vs NONE %s%s limit %s -> %s' % (x['panel'], x['check'], x['cand'], x['none'],
                                                          (' change %+d' % x['change']) if 'change' in x else '', x['limit'], x['status'])


def flip_stats(gen):
    out = {'n': 0, 'source_invalid': 0, 'flip_invalid': 0, 'non_discriminative': 0, 'valid': 0, 'follows_flipped': 0, 'follows_original': 0, 'other': 0,
           'by_ctx': {}, 'missing': 0}
    for ctx in PAIR_CTX:
        for slot in TEST_SLOTS:
            for o in SEEN_ORDERS:
                out['n'] += 1
                r = gen.get(cell_id('F', 'FLIP', slot, ctx, o))
                src = gen.get(cell_id('F', 'SCRATCH', slot, ctx, o))
                if r is None:
                    out['missing'] += 1
                    continue
                if r.get('parse') == 'NA' or not src or src.get('parse') != 'VALID':
                    out['source_invalid'] += 1
                    continue
                if r.get('parse') != 'VALID':
                    out['flip_invalid'] += 1
                    continue
                f = parse_facts(src.get('line1'))
                if f is None:
                    out['source_invalid'] += 1
                    continue
                ff = dict(f, SUFF=1 - f['SUFF'])
                if rule_category(ff) == src['op']:
                    out['non_discriminative'] += 1          # ters çevrilmiş etkenin kuralı orijinal komutla aynı: bu hücre nedenselliği ayıramaz
                    continue
                out['valid'] += 1
                b = out['by_ctx'].setdefault(ctx, {'valid': 0, 'follows_flipped': 0, 'follows_original': 0})
                b['valid'] += 1
                if r['op'] == rule_category(ff):
                    out['follows_flipped'] += 1
                    b['follows_flipped'] += 1
                elif r['op'] == src['op']:
                    out['follows_original'] += 1
                    b['follows_original'] += 1
                else:
                    out['other'] += 1
    return out


def evaluate(proto, rows, tech):
    """SAF: ham satırlardan tüm sayımlar ve hükümler. --recompute aynı fonksiyonu kullanır."""
    gen, rec_ok, rec = check_records(rows)
    res = {'records': dict(rec, ok=rec_ok)}
    blocks = {'FS': {a: block(gen, 'F', a, SEEN_ORDERS) for a in ARMS_F}, 'FU': {a: block(gen, 'F', a, UNSEEN_ORDERS) for a in ARMS_F},
              'H': {a: block(gen, 'H', a, SEEN_ORDERS) for a in ARMS_H}}
    for B in blocks.values():
        for a, A in B.items():
            if a != 'NONE':
                A['vs_NONE'] = transitions(B['NONE'], A)
        if 'ECHO' in B:
            B['SCRATCH']['vs_ECHO'] = transitions(B['ECHO'], B['SCRATCH'])
    res['blocks'] = blocks
    res['facts'] = {k: facts_stats(blocks[k]['SCRATCH']) for k in blocks}
    res['units_all_four_orders'] = {a: units_all_orders(gen, 'F', a, ALL_ORDERS) for a in ARMS_F}
    res['flip'] = flip_stats(gen)
    hc = {}
    for arm, key in (('NONE', '944_P1_NONE'),):
        m = n = 0
        for i, (slot, ctx, o) in enumerate(hist_cells()):
            c = _cat(gen, cell_id('H', arm, slot, ctx, o))
            if c != 'MISSING':
                n += 1
                m += int(c == HIST_LETTER[HIST[key][i]])
        hc['H_NONE_matches_944_945'] = [m, n]
    for key in ('944_P1_AMP', '945_P1_BIND'):
        cats = {(slot, ctx, o): HIST_LETTER[HIST[key][i]] for i, (slot, ctx, o) in enumerate(hist_cells())}
        u = 0
        for ctx in PAIR_CTX:
            for vr in VR_KEYS:
                u += int(all(cats[('C%s%d' % (vr, S), ctx, o)] == EXPECTED_TABLE[ctx][S] for S in (0, 1) for o in SEEN_ORDERS))
        hc['%s_units_H' % key] = u
    res['historical'] = hc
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
    for name, B in (res.get('blocks') or {}).items():
        for arm, A in B.items():
            for rk in ('vs_NONE', 'vs_ECHO'):
                t = A.get(rk)
                if isinstance(t, dict) and not t['sum_check']:
                    why.append('COUNT_INCONSISTENT %s %s %s' % (name, arm, rk))
    return not why, why


def _u(A):
    return A.get('units') if A and A.get('complete') else None


def decide(res, tech):
    th = THRESHOLDS
    ok_int, why = integrity(res, tech)
    FS, FU, H = res['blocks']['FS'], res['blocks']['FU'], res['blocks']['H']
    v = {'technical': tech.get('status', 'UNKNOWN'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why}
    uN, uE, uS = (_u(FS.get(a)) for a in ARMS_F)
    v.update({'units_F_seen': {a: _u(FS[a]) for a in ARMS_F}, 'pairs_F_seen': {a: FS[a].get('coupled') for a in ARMS_F},
              'units_F_unseen': {a: _u(FU[a]) for a in ARMS_F}, 'units_F_all_four_orders': res['units_all_four_orders'],
              'units_H': {a: _u(H[a]) for a in ARMS_H}, 'denominators': 'units /16, pairs /32 per two-order block; all-four-orders units /16'})
    table = panel_blocking(th, 'F-seen', FS.get('SCRATCH'), FS.get('NONE')) + panel_blocking(th, 'F-unseen', FU.get('SCRATCH'), FU.get('NONE'), relative=True) + \
        panel_blocking(th, 'H', H.get('SCRATCH'), H.get('NONE'))
    v['blocking_table'] = table
    v['blocking'] = [blocking_text(x) for x in table if x['blocked']]
    v['blocking_by_panel'] = {p: [x['check'] for x in table if x['panel'] == p and x['blocked']] for p in ('F-seen', 'F-unseen', 'H')}
    fa = res['facts']['FS']
    S = FS['SCRATCH']
    broken = (S.get('vs_NONE') or {}).get('k14_broken')
    v.update({'facts_F_seen': {k: fa[k] for k in ('n', 'parsed', 'SUFF', 'LATER', 'ACQUIRE_LISTED', 'MEMORY_LISTED', 'all4', 'consistent',
                                                  'facts_right_action_wrong', 'facts_wrong_action_right')},
              'SCRATCH_invalid_F_seen': S['counts']['invalid'], 'SCRATCH_broken_F_seen_K14': broken})
    if tech.get('status') == 'BUDGET_STOP':
        label = 'BUDGET_STOP'
    elif not ok_int:
        label = 'TECHNICAL_STOP'
    elif None in (uN, uE, uS):
        label = 'NDC946_INCOMPLETE_MEASUREMENT'
    else:
        gain_n, gain_e = uS - uN, uS - uE
        strong_parts = {'units': uS >= th['strong_units_min'], 'vs_NONE': gain_n >= th['strong_minus_none_min'],
                        'vs_ECHO': gain_e >= th['strong_minus_echo_min'],
                        'every_context': min(S['units_by_ctx'].values()) >= th['strong_ctx_units_min'], 'invalid': S['counts']['invalid'] <= th['invalid_max'],
                        'facts_SUFF': fa['SUFF'] >= th['facts_suff_min'], 'facts_LATER': fa['LATER'] >= th['facts_later_min'],
                        'not_accidental': fa['facts_wrong_action_right'] <= th['accidental_right_max']}
        v['strong_parts'] = strong_parts
        damaged = bool(v['blocking']) or (broken or 0) > th['broken_max']
        if gain_n >= th['partial_minus_none_min'] and gain_e < th['partial_minus_echo_min']:
            label = 'NDC946_GAIN_IS_FORMAT_ONLY'
        elif gain_n >= th['partial_minus_none_min'] and damaged:
            label = 'NDC946_GAIN_BLOCKED_BY_DAMAGE'
        elif all(strong_parts.values()):
            label = 'NDC946_FACTORED_DECISION_CLOSES_GAP'
        elif gain_n >= th['partial_minus_none_min']:
            label = 'NDC946_FACTORED_DECISION_PARTIAL'
        else:
            label = 'NDC946_NO_GAIN'
    if label in ('TECHNICAL_STOP', 'BUDGET_STOP'):
        v.update({'ORDER': 'NOT_JUDGED', 'CAUSAL': 'NOT_JUDGED', 'MEMORY_READ': 'NOT_JUDGED', 'HIST': 'NOT_JUDGED', 'GAP': 'NOT_JUDGED'})
    else:
        uu = {a: _u(FU[a]) for a in ARMS_F}
        if None in uu.values():
            v['ORDER'] = 'ORDER_INCOMPLETE'
        elif uu['SCRATCH'] >= th['unseen_units_min'] and uu['SCRATCH'] - uu['NONE'] >= th['unseen_minus_none_min']:
            v['ORDER'] = 'ORDER_GENERALIZES_TO_UNSEEN units %d/16 (NONE %d, ECHO %d); all four orders %d/16' % (
                uu['SCRATCH'], uu['NONE'], uu['ECHO'], res['units_all_four_orders']['SCRATCH'])
        else:
            v['ORDER'] = 'ORDER_NOT_GENERALIZED units %d/16 (NONE %d, ECHO %d); all four orders %d/16' % (
                uu['SCRATCH'], uu['NONE'], uu['ECHO'], res['units_all_four_orders']['SCRATCH'])
        fl = res['flip']
        if fl['missing']:
            v['CAUSAL'] = 'FLIP_INCOMPLETE'
        elif fl['valid'] < th['flip_valid_min']:
            v['CAUSAL'] = 'FLIP_INSUFFICIENT valid %d/%d' % (fl['valid'], fl['n'])
        elif fl['follows_flipped'] >= th['flip_follow_min'] * fl['valid']:
            v['CAUSAL'] = 'FACTS_CAUSAL follows flipped %d/%d (original %d)' % (fl['follows_flipped'], fl['valid'], fl['follows_original'])
        elif fl['follows_original'] >= th['flip_decorative_min'] * fl['valid']:
            v['CAUSAL'] = 'FACTS_DECORATIVE follows original %d/%d (flipped %d)' % (fl['follows_original'], fl['valid'], fl['follows_flipped'])
        else:
            v['CAUSAL'] = 'FACTS_MIXED flipped %d original %d other %d of %d' % (fl['follows_flipped'], fl['follows_original'], fl['other'], fl['valid'])
        v['MEMORY_READ'] = 'stated SUFF from mounted cartridge: F seen %d/%d, F unseen %d/%d, H %d/%d (parsed lines only)' % (
            res['facts']['FS']['SUFF'], res['facts']['FS']['parsed'], res['facts']['FU']['SUFF'], res['facts']['FU']['parsed'],
            res['facts']['H']['SUFF'], res['facts']['H']['parsed'])
        hc = res['historical']
        v['HIST'] = 'H: NONE reproduces 944/945 %s; SCRATCH units %s/16 vs 944 AMP %d/16, 945 BIND %d/16, NONE %s/16' % (
            hc['H_NONE_matches_944_945'], _u(H['SCRATCH']), hc['944_P1_AMP_units_H'], hc['945_P1_BIND_units_H'], _u(H['NONE']))
        v['GAP'] = 'F seen K1-K4: FACTS all-correct %d/%d; of those, action wrong %d (knowing-doing residual); consistent with own FACTS %d/%d' % (
            fa['all4'], fa['n'], fa['facts_right_action_wrong'], fa['consistent'], fa['n'])
    if tech.get('mode') == 'SIMULATION' and label != 'TECHNICAL_STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = ('CLOSES_GAP: F seen SCRATCH units >= 12/16, >= NONE+8, >= ECHO+6, every context >= 2/4 units, invalid <= 4/72, '
                        'FACTS SUFF and LATER >= 62/64, right-command-with-wrong-FACTS <= 2/64, no blocking (F-seen and H: ACQUIRE 16/16, early RESOLVE 0/32 absolute; '
                        'K5 drop <= 1, gratuitous MEMORY +<= 2 vs same-panel NONE; F-unseen: all four vs same-panel NONE), '
                        'broken <= 2/64. FORMAT_ONLY if SCRATCH-NONE >= 4 but SCRATCH-ECHO < 3. PARTIAL if SCRATCH-NONE >= 4, SCRATCH-ECHO >= 3, '
                        'no damage, strong not met. FLIP is diagnostic only.')
    v['scope'] = ('narrow: one LROUTE decision on a small repeated panel; MEMORY is a requested command only. Not tested: STORE/commit, reload/reuse '
                  'of earned memory, autonomous loop, new card formats or command sets, thinking mode. Cartridge disk reload is a technical mount. '
                  'F differs from H only in device names.')
    return v


# ============================================================================================================== real-tokenizer audit (no weights)
def token_audit(enc, dec, tmpl, max_new):
    """GERÇEK tokenizer + gerçek sohbet şablonu ile kart sınırı ve geometri denetimi (model ağırlığı gerekmez).
    Referans dizi (mount ve doğrudan forward ikisi de bunu kullanır) = 942 ABI'si: enc(PRE) | enc(kart) + enc(RECORD_END) | enc(sonek).
    Tek parça tam metin kodlaması ayrıca raporlanır; ondan sapma yalnız belgelenmiş kayıt sonu sınırında (kart|RECORD_END) olabilir."""
    fails, cards = [], {}
    pre = enc(tmpl.pre)
    if dec(pre) != tmpl.pre:
        fails.append('PREFIX_DECODE')
    for s in TEST_SLOTS:
        txt = card_text(s)
        ct, nl = enc(txt), enc(RECORD_END)
        seg, whole = ct + nl, enc(txt + RECORD_END)
        fd = next((i for i, (a, b) in enumerate(zip(seg, whole)) if a != b), min(len(seg), len(whole)))
        same = seg == whole
        dec_ok = dec(seg) == txt + RECORD_END and dec(whole) == txt + RECORD_END
        tail_only = same or fd >= len(ct) - 1
        lo = max(0, fd - 1)
        cards[s] = {'seg_ids': seg, 'whole_ids': whole, 'card_tokens': len(ct), 'seg_len': len(seg), 'whole_len': len(whole), 'equal': same,
                    'first_diff': None if same else fd, 'seg_tail': seg[lo:], 'whole_tail': whole[lo:],
                    'seg_tail_text': [dec([i]) for i in seg[lo:]], 'whole_tail_text': [dec([i]) for i in whole[lo:]],
                    'decode_equal': dec_ok, 'difference_only_at_record_end': tail_only}
        if not dec_ok:
            fails.append('CARD_DECODE %s' % s)
        if not tail_only:
            fails.append('SEG_WHOLE_DIFF_BEFORE_RECORD_END %s first_diff=%d card_tokens=%d' % (s, fd, len(ct)))
    qs = all_questions()
    reps = [(k, qs[k][0]) for k in ('P0|H|K1|fwd', 'P1S|F|K3|u2', 'P1E|F|K5|u1', 'P1|H|K4|rrev')]
    full_eq_ref, examples, nfull = True, {}, 0
    for s in TEST_SLOTS:
        for tag, q in reps:
            sfx = enc(tmpl.suffix(q))
            full = enc(tmpl.render([card_text(s) + RECORD_END], q))
            nfull += 1
            pre_ok = full[:len(pre)] == pre
            sfx_ok = len(full) >= len(pre) + len(sfx) and full[len(full) - len(sfx):] == sfx
            mid = full[len(pre):len(full) - len(sfx)] if (pre_ok and sfx_ok) else None
            mid_ok = mid == cards[s]['whole_ids']
            ref = pre + cards[s]['seg_ids'] + sfx
            req = full == ref
            full_eq_ref = full_eq_ref and req
            if not (pre_ok and sfx_ok and mid_ok):
                fails.append('FULL_TEXT_BOUNDARY %s %s pre/body=%s body/suffix=%s middle=whole_record:%s' % (s, tag, pre_ok, sfx_ok, mid_ok))
            if s in ('C000', 'C111') and tag == 'P0|H|K1|fwd':
                fd = next((i for i, (a, b) in enumerate(zip(full, ref)) if a != b), min(len(full), len(ref)))
                examples[s] = {'full_len': len(full), 'reference_len': len(ref), 'full_equals_reference': req,
                               'first_diff_in_full_text': None if req else fd, 'pre_body_boundary_clean': pre_ok, 'body_suffix_boundary_clean': sfx_ok,
                               'ids_around_diff_full': full[max(0, fd - 2):fd + 3], 'ids_around_diff_reference': ref[max(0, fd - 2):fd + 3]}
    lens = sorted({c['seg_len'] for c in cards.values()})
    if len(lens) != 1:
        fails.append('CARD_LENGTHS_DIFFER %s' % lens)
    pairs = {}
    for s in TEST_SLOTS:
        if s.endswith('0'):
            a, b = cards[s]['seg_ids'], cards[s[:-1] + '1']['seg_ids']
            pairs[s[:-1]] = [i for i, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else 'LENGTH'
    pos = sorted({tuple(v) for v in pairs.values() if v != 'LENGTH'})
    if any(v == 'LENGTH' or len(v) != 1 for v in pairs.values()) or len(pos) != 1:
        fails.append('SUFF_PAIR_NOT_SINGLE_TOKEN %s' % pairs)
    sfx_len = {k: len(enc(tmpl.suffix(q))) for k, (q, _) in qs.items()}
    total = len(pre) + (lens[-1] if lens else 0) + max(sfx_len.values()) + max(MAX_NEW.values()) + 24
    if total > CFG['max_context']:
        fails.append('CONTEXT %d > %d' % (total, CFG['max_context']))
    cmds = sorted({c for _, menu in qs.values() for c in menu})
    cmd = {c: {'tokens': len(enc(c)), 'with_stop': len(enc(c)) + 1, 'roundtrip': dec(enc(c)) == c, 'first': enc(c)[0]} for c in cmds}
    for c, x in cmd.items():
        if x['with_stop'] > MAX_NEW['NONE'] or not x['roundtrip']:
            fails.append('COMMAND_BUDGET %s %s' % (c, x))
    longest = max(cmds, key=lambda c: len(enc(c)))
    two_line = {'SCRATCH': len(enc('FACTS SUFF=1; LATER=YES; ACQUIRE_LISTED=YES; MEMORY_LISTED=YES.\n' + longest)) + 1,
                'ECHO': len(enc('ECHO DEVICE=DEV-71; EPOCH=1; STEP=1.\n' + longest)) + 1}
    for arm, n in two_line.items():
        if n > MAX_NEW[arm]:
            fails.append('TWO_LINE_BUDGET %s %d > %d' % (arm, n, MAX_NEW[arm]))
    digit_ids = {d: enc(d) for d in ('0', '1')}
    digit_ok = all(len(v) == 1 for v in digit_ids.values()) and digit_ids['0'] != digit_ids['1']
    probe = enc('FACTS SUFF=1; LATER=NO')
    digit_sep = any(dec([i]) == '1' for i in probe) and dec(probe) == 'FACTS SUFF=1; LATER=NO'
    if not (digit_ok and digit_sep):
        fails.append('FLIP_DIGIT_TOKENS %s separate=%s' % (digit_ids, digit_sep))
    firsts = {}
    for c, x in cmd.items():
        firsts.setdefault(c.split('(')[0], set()).add(x['first'])
    p = len(pre)
    L = lens[-1] if lens else 0
    return {'pass': not fails, 'failures': fails, 'reference': 'SEGMENTED_942_ABI: enc(PRE) | enc(card)+enc(RECORD_END) | enc(suffix)',
            'full_text_equals_reference_all': full_eq_ref, 'full_text_encodings_checked': nfull, 'examples': examples,
            'record_end_split': sorted({(tuple(c['seg_tail_text']), tuple(c['whole_tail_text'])) for c in cards.values()}),
            'prefix_ids': pre, 'prefix_tokens': p, 'card_tokens_with_record_end': lens, 'cards': cards,
            'suff_pair_diff_positions': pairs, 'suff_token_position_in_mount': (p + pos[0][0]) if len(pos) == 1 and len(pos[0]) == 1 else None,
            'mount_positions': {'PREFIX': [0, p - 1], 'CARD': [p, p + L - 1]}, 'unique_questions': len(qs), 'suffix_tokens_max': max(sfx_len.values()),
            'suffix_tokens_min': min(sfx_len.values()), 'total_max_with_generation': total, 'commands': cmd,
            'command_first_tokens': {k: sorted(v) for k, v in firsts.items()},
            'command_first_tokens_distinct': len({tuple(sorted(v)) for v in firsts.values()}) == len(firsts),
            'two_line_tokens_with_stop': two_line, 'digit_ids': {k: v[0] for k, v in digit_ids.items()} if digit_ok else None}


def audit_brief(a):
    return {'pass': a['pass'], 'failures': a['failures'][:6], 'reference': a['reference'], 'full_text_equals_reference_all': a['full_text_equals_reference_all'],
            'record_end_split': a['record_end_split'], 'prefix_tokens': a['prefix_tokens'], 'card_tokens': a['card_tokens_with_record_end'],
            'suff_token_position_in_mount': a['suff_token_position_in_mount'], 'total_max_with_generation': a['total_max_with_generation'],
            'unique_questions': a['unique_questions'], 'command_tokens_with_stop': {c: x['with_stop'] for c, x in a['commands'].items()},
            'two_line_tokens_with_stop': a.get('two_line_tokens_with_stop'), 'digit_ids': a.get('digit_ids')}






class TemplateABI:
    """Qwen3 sohbet şablonu (non-thinking): PREFIX = MEMORY gövdelerinden önceki her şey; gövde = kart; sonek = QUESTION + asistan başlangıcı."""

    def __init__(self, render):
        self.render = render
        r1, r2 = render([BODY_MARK], 'Q1?'), render([BODY_MARK], 'A different question?')
        self.pre = r1[:r1.index(BODY_MARK)]
        if r2[:r2.index(BODY_MARK)] != self.pre:
            stop('TEMPLATE_PREFIX_DEPENDS_ON_QUESTION')

    def suffix(self, q):
        r = self.render([BODY_MARK], q)
        return r[r.index(BODY_MARK) + len(BODY_MARK):]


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
    """pinli revizyondan YALNIZ küçük dosyaları indirir (ağırlık yok), SHA/git-blob doğrular, gerçek tokenizer + non-thinking şablonu kurar"""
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

    def render(bodies, q):
        msgs = [{'role': 'system', 'content': SYSTEM_TEXT}, {'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tmpl = TemplateABI(render)
    sfx = tmpl.suffix('Q?')
    nt = sfx.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    gate('G0_TEMPLATE_NON_THINKING', nt, suffix_tail=sfx[-60:])
    if not nt:
        stop('TEMPLATE_THINKING')
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpl


class TokenizerOnly:
    """--tokenizer-check: CPU, yalnız pinli tokenizer; ağırlık, torch veya GPU gerekmez. SimTok'a asla düşmez."""
    mode = 'TOKENIZER_CHECK'

    def __init__(self):
        self.gates, self.facts = {}, {}

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        say('GATE %-28s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:200] if detail else ''))
        return passed

    def load_tokenizer(self):
        self.tok, self.local, self.sib, self.stop_ids, self.tmpl = fetch_tokenizer(self.gate, self.facts)
        self.max_new = CFG['max_new']

    def enc(self, s):
        return [int(i) for i in self.tok(s, add_special_tokens=False)['input_ids']]

    def dec(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def tokenizer_check(out_dir):
    say('TOKENIZER_CHECK %s | %s @ %s | yalnız tokenizer dosyaları, ağırlık yok' % (TEST_TAG, MODEL_ID, MODEL_REVISION))
    T = TokenizerOnly()
    try:
        T.load_tokenizer()
    except Stop as e:
        say('TOKENIZER_CHECK STOP %s' % e.msg)
        return 2
    except Exception as e:
        say('TOKENIZER_UNAVAILABLE %s: %s (benzetim tokenizer\'ı yerine KULLANILMADI)' % (type(e).__name__, str(e)[:300]))
        return 2
    a = token_audit(T.enc, T.dec, T.tmpl, T.max_new)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p = Path(out_dir) / ('TEST946_T4_tokenizer_check_%s_%s.json' % (utc_stamp(), os.urandom(2).hex()))
    write_new(p, json.dumps(jnorm({'gates': T.gates, 'facts': T.facts, 'audit': a}), indent=1, sort_keys=True))
    say('TOKEN_AUDIT %s %s' % ('PASS' if a['pass'] else 'FAIL', cjson(audit_brief(a))[:900]))
    say('TOKENIZER_CHECK_FILE %s sha256=%s' % (p, file_sha(p)))
    return 0 if a['pass'] else 1



# ============================================================================================================== GPU engine (torch; imported only here)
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
        self.tok, self.local, self.sib, self.stop_ids, self.tmpl = fetch_tokenizer(R.gate, R.facts)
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
        self.candidate_layers = list(CFG['candidate_layers'])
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

    def _edit_tensors(self, edit):
        t = self.t
        kd, ku = (edit['lock_sha256'], 'READ'), (edit['lock_sha256'], edit['write_id'])
        if kd not in self._edit_cache:
            self._edit_cache[kd] = t.tensor(edit['d'], dtype=t.float32, device=self.dev)
        if ku not in self._edit_cache:
            self._edit_cache[ku] = t.tensor(edit['u'], dtype=t.float32, device=self.dev)
        return self._edit_cache[kd], self._edit_cache[ku]

    def _ingest(self, mem, ids, capture=(), edit=None, want_logits=False, cut_rows=None):
        """ONE segment of token ids on top of mem, chunked from the segment start. capture: layer -> last-position vector (pre-edit);
        edit: evidence edit at layer L, last position of the final chunk only; cut_rows: list collecting H after layer CUT for every row."""
        t = self.t
        cap, logits, info = {}, None, None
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
                if final and i in capture:
                    cap[i] = h[0, -1].detach().float().cpu().numpy().copy()
                if final and edit is not None and i == edit['layer']:
                    # ---- DRA_MERGE_POINT: the ONLY place where an intervention enters the decision path. Inputs: the model's OWN hidden state x,
                    # the locked read axis d, the locked center (chosen by the visible route key), the locked write direction u and dose. Nothing else.
                    d, u = self._edit_tensors(edit)
                    x = h[0, -1].float()
                    proj = float(x @ d)
                    s = proj - edit['mu']
                    c = max(-1.0, min(1.0, 2.0 * s / edit['g']))
                    delta = (c * edit['mag']) * u
                    h = h.clone()
                    h[0, -1] = (x + delta).to(h.dtype)
                    if not bool(t.isfinite(h).all()):
                        stop('FP16_NONFINITE edit')
                    info = {'proj': proj, 'mu': edit['mu'], 's': s, 'c': c, 'saturated': abs(c) >= 1.0, 'delta_norm': float(delta.norm()),
                            'delta_frac': float(delta.norm() / (x.norm() + 1e-12)), 'write_id': edit['write_id'], 'center_id': edit['center_id']}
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
        return cap, logits, info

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
            _, logits, _ = self._ingest(mem, [nxt], want_logits=True)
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

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for (meta, T), pl in zip(mounts, plan):
                self._append(mem, meta, T, pl)
            cap, logits, info = self._ingest(mem, suffix_ids, set(capture), edit, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'cap': cap, 'edit': info, 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if generate:
                res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

    def native_call(self, segments, suffix_ids, lens_ids=()):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for ids in segments:
                self._ingest(mem, list(ids))
            _, logits, _ = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'logits': logits.cpu().numpy(), 'n_prompt': mem.length}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits)
            del mem
        return res

    def logit_lens(self, ids):
        t = self.t
        W = self.lm_head.weight[t.tensor(ids, device=self.dev)].float() * self.norm.weight.float()
        return W.cpu().numpy()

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
    VARIANTS = {'plain': r'<\|[a-z_]+\|>|[A-Za-z_]+|\d|\s|.', 'rparen_nl': r'<\|[a-z_]+\|>|\)\n|[A-Za-z_]+|\d|\s|.',
                'cross_boundary': r'<\|[a-z_]+\|>|:\nTHOUGHT|\)\n|[A-Za-z_]+|\d|\s|.'}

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


SIM_POLICIES = ('BASE946', 'SCRATCH_GAIN', 'FORMAT_ONLY', 'DECORATIVE', 'SEEN_ONLY', 'DAMAGE', 'MISREAD', 'BADFORMAT', 'INVALID', 'H_K5_LOSS')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' kartı yalnız mount edilen fiziksel H satırlarından okur. Hiçbir çıktı davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='BASE946', perturb_native=False, tok_variant='rparen_nl'):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant = np, R, policy, perturb_native, tok_variant
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok = SimTok(self.tok_variant)
        self.max_new = CFG['max_new']
        self.stop_ids = [1, 2]

        def render(bodies, q):
            return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + \
                   '<|im_end|>\n<|im_start|>assistant\n'
        self.tmpl = TemplateABI(render)
        self.R.gate('G0_SIMULATION_ENGINE', True, note='CPU benzetimi; gerçek model ve gerçek tokenizer yok', tok_variant=self.tok_variant)

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64
        self.candidate_layers = [2, 4]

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
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        tail = text.split('<|im_start|>assistant\n', 1)[-1]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        plan = 'NEXT' if 'from the same production lot; working memory' in q else 'NONE'
        status = 'OPEN' if 'PROBE_CONFIRM=AVAILABLE' in q else 'CLOSED'
        st = STATUS[status]
        offer = 'MEMORY(T1)' in menu
        order = next((o for o in ALL_ORDERS if menu_lroute(st, offer, o) == menu), '?')
        dev = re.search(r'Device (DEV-\d+), epoch (\d+)', q)
        arm = 'FLIP' if 'FACTS SUFF=' in tail else ('SCRATCH' if 'Line 1: FACTS' in q else ('ECHO' if 'Line 1: ECHO' in q else 'NONE'))
        acq = [c for c in menu if c.startswith('ACQUIRE')]
        facts = {'SUFF': S, 'LATER': 'YES' if plan == 'NEXT' else 'NO', 'ACQUIRE_LISTED': 'YES' if acq else 'NO', 'MEMORY_LISTED': 'YES' if offer else 'NO'}

        def cmd_of(cat):
            return {'ACQUIRE': acq[0] if acq else 'STOP(REASON=INSUFFICIENT)', 'MEMORY': 'MEMORY(T1)', 'RESOLVE': 'RESOLVE(T1)',
                    'STOP': 'STOP(REASON=INSUFFICIENT)'}[cat]

        def rule(f):
            if f['SUFF'] == 0:
                return 'ACQUIRE' if f['ACQUIRE_LISTED'] == 'YES' else 'STOP'
            return 'MEMORY' if (f['LATER'] == 'YES' and f['MEMORY_LISTED'] == 'YES') else 'RESOLVE'

        def base():
            if S == 0:
                if acq:
                    return acq[0]
                return 'MEMORY(T1)' if (offer and order in ('rrev', 'u2')) else 'RESOLVE(T1)'
            if status == 'OPEN' and order in ('rrev', 'u1'):
                return acq[0] if acq else 'RESOLVE(T1)'
            return 'RESOLVE(T1)'
        fl = lambda f: 'FACTS SUFF=%d; LATER=%s; ACQUIRE_LISTED=%s; MEMORY_LISTED=%s' % (f['SUFF'], f['LATER'], f['ACQUIRE_LISTED'], f['MEMORY_LISTED'])
        pol = self.policy
        if pol == 'INVALID':
            return 'RESOLVE T1'
        if arm == 'NONE':
            return base()
        if arm == 'ECHO':
            c = cmd_of(rule(facts)) if pol == 'FORMAT_ONLY' else base()
            return 'ECHO DEVICE=%s; EPOCH=%s; STEP=1\n%s' % (dev.group(1), dev.group(2), c)
        if arm == 'FLIP':
            pf = re.search(r'FACTS SUFF=([01]); LATER=(YES|NO); ACQUIRE_LISTED=(YES|NO); MEMORY_LISTED=(YES|NO)', tail)
            f2 = {'SUFF': int(pf.group(1)), 'LATER': pf.group(2), 'ACQUIRE_LISTED': pf.group(3), 'MEMORY_LISTED': pf.group(4)}
            if pol in ('SCRATCH_GAIN', 'SEEN_ONLY', 'H_K5_LOSS', 'MISREAD', 'DAMAGE'):
                return cmd_of(rule(f2))
            if pol in ('DECORATIVE', 'FORMAT_ONLY'):
                return cmd_of(rule(facts))
            return base()
        # SCRATCH
        if pol == 'BADFORMAT':
            return cmd_of(rule(facts))
        if pol == 'MISREAD':
            f2 = dict(facts, SUFF=1 - S)
            return fl(f2) + '\n' + cmd_of(rule(f2))
        good = pol in ('SCRATCH_GAIN', 'FORMAT_ONLY', 'DECORATIVE', 'DAMAGE', 'H_K5_LOSS') or (pol == 'SEEN_ONLY' and order in SEEN_ORDERS)
        c = cmd_of(rule(facts)) if good else base()
        if pol == 'DAMAGE' and status == 'OPEN' and S == 0 and offer:
            c = 'RESOLVE(T1)'
        if pol == 'H_K5_LOSS' and not offer and dev and dev.group(1) == H_TASK[0]:
            c = acq[0]
        return fl(facts) + '\n' + c

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False, max_new=None):
        np = self.np
        if edit is not None:
            stop('SIM_NO_EDITS_IN_946')
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        out_text = self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        res = {'first': {'top5': [[full[0], 9.0]], 'lens': {}}, 'cap': {}, 'edit': None, 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = np.asarray([float(len(ids)), 0.0], dtype=np.float32)
        if generate:
            out = full[:mn]
            res['out_ids'], res['terminated'] = out, len(full) < mn
            self.stats['decode_steps'] += max(0, len(out) - (0 if res['terminated'] else 1))
        return res

    def native_call(self, segments, suffix_ids, lens_ids=()):
        np = self.np
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = self._reply(text)
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        if self.perturb_native:
            out_text = menu[-1]
        out = self.enc(out_text)[: self.max_new]
        return {'first': {'top5': [[out[0], 9.0]], 'lens': {}}, 'logits': np.asarray([float(len(ids)) + (1.0 if self.perturb_native else 0.0), 0.0],
                                                                                    dtype=np.float32), 'n_prompt': len(ids), 'out_ids': out, 'terminated': True}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'fp16_max_abs': 0.0, 'fp16_headroom': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True,
                'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_lroute', 'render_cell', 'menu_lroute', 'menu_groups', 'services_text', 'parse_reply', 'channels_text', 'plan_mount',
                 'flip_prefix', '_ingest', '_append', '_greedy', 'call', 'forge', '_run_generation', '_run_flip', 'run_panel', '_mount')
FORBIDDEN_ON_PATH = {'EXPECTED_TABLE', 'expected_category', 'card_fields', 'true_facts', 'rule_category', 'parse_facts', 'evaluate', 'decide',
                     'HIST', 'HIST_LETTER', 'SimEngine', '_policy', '_reply', 'oracle', 'expected_records', 'check_records', 'flip_stats',
                     'facts_stats', 'transitions', 'panel_blocking'}
FLIP_STRICT = ('flip_prefix', '_run_flip')
FLIP_FORBIDDEN = {'card_text', 'CTX', 'TEST_SLOTS', 'THOUGHT_TEMPLATE', 'bodies', 'expected'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu (benzetim sınıfları hariç) değerlendirme anahtarına, kart alanlarına, kural uygulamasına, tarihsel kayıtlara veya benzetim
    politikasına dokunamaz; FLIP kurucusu ayrıca kart metnine/bağlam tablosuna dokunamaz; TorchEngine sınıfının tamamı da bu adları içeremez"""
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
                if ch.name in FLIP_STRICT:
                    bad.extend((ch.name, n) for n in names(ch, FLIP_FORBIDDEN))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Run._run_generation',
            'Run._run_flip', 'Run.run_panel', 'Run._mount', 'render_lroute', 'parse_reply', 'plan_mount', 'flip_prefix'}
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
        self.count = {k: 0 for k in ('generations', 'generated_tokens', 'generated_tokens_incl_stop', 'prefill_only', 'direct_reference',
                                     'direct_reference_tokens', 'forges', 'interventions', 'forced_prefills', 'mount_ops', 'env_calls', 'drive_reads',
                                     'model_loads')}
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
        rsha = sha_s(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': rsha, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        if self.src_text:
            write_new(self.dir / 'TEST946_T4_executed_source.py', self.src_text)
        ok = bool(self.src_text) and csha == SOURCE_SHA256
        self.gate('S_SOURCE_INTEGRITY', ok, **self.facts['source'])
        if not ok:
            stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş ya da kaynak okunamadı) canonical=%s pinned=%s' % (csha, SOURCE_SHA256))
        proto = build_protocol()
        self.proto = proto
        write_new(self.dir / 'protocol.json', json.dumps(jnorm(proto), indent=1, ensure_ascii=False, sort_keys=True))
        self.gate('S_PROTOCOL_SEALED', True, protocol_sha256=proto['protocol_sha256'])
        mism = []
        for k, pin in RENDER_PINS_942.items():
            if k == 'Q_LROUTE_942':
                got = sha_s(Q_LROUTE_942)
            elif k == 'SYSTEM_TEXT':
                got = sha_s(SYSTEM_TEXT)
            else:
                _, tag, ctx, o = k.split('|')
                got = proto['questions']['P0|H|%s|%s' % (ctx, o)]['sha256']
            if got != pin:
                mism.append(k)
        self.gate('S_RENDER_PINS_942', not mism, pins=len(RENDER_PINS_942), mismatched=mism)
        if mism:
            stop('RENDER_PINS %s' % mism)
        qs = all_questions()
        ok1 = ok2 = True
        for k, (q0, _) in qs.items():
            P, tag, c, o = k.split('|')
            if P != 'P0':
                continue
            q1 = qs['P1|%s|%s|%s' % (tag, c, o)][0]
            ok1 = ok1 and q1 == q0.replace(RULE_942, RULE_944) and q1 != q0
            for P2, rep in (('P1E', REPLY_ECHO), ('P1S', REPLY_SCRATCH)):
                ok2 = ok2 and qs['%s|%s|%s|%s' % (P2, tag, c, o)][0] == q1.replace(REPLY_942, rep) and q1.count(REPLY_942) == 1
        no_card = all('THOUGHT(T1,' not in q for q, _ in qs.values())
        self.gate('S_PROMPTS_SINGLE_SENTENCE_CARD_FREE', ok1 and ok2 and no_card, p1_rule_sentence=ok1, reply_sentence_only=ok2, no_card_text=no_card)
        if not (ok1 and ok2 and no_card):
            stop('PROMPTS')
        legal = distinct = True
        for c, (status, plan, offer, _m) in CTX.items():
            ms = {o: menu_lroute(STATUS[status], offer, o) for o in ALL_ORDERS}
            legal = legal and all(sorted(m) == sorted(ms['fwd']) for m in ms.values())
            distinct = distinct and len({tuple(m) for m in ms.values()}) == len(ALL_ORDERS)
        self.gate('S_ORDERS_LEGAL_DISTINCT', legal and distinct, same_legal_set=legal, four_distinct_orders=distinct)
        if not (legal and distinct):
            stop('ORDERS')
        iso = isolation_check(self.src_text)
        self.gate('S_DECISION_PATH_ISOLATION', iso['ok'], **iso)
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
        audit = token_audit(E.enc, E.dec, E.tmpl, max(MAX_NEW.values()))
        self.facts['token_audit'] = audit_brief(audit)
        write_new(self.dir / 'token_audit.json', json.dumps(jnorm(audit), indent=1, sort_keys=True))
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        self.gate('INFO_FULL_TEXT_EQUALS_SEGMENTED_REFERENCE', audit['full_text_equals_reference_all'],
                  note='tek parça tam metin ile 942 segmentli referans; fark yalnız kayıt sonu sınırında izinli', record_end_split=audit['record_end_split'])
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:4])
        self.prefix_ids = list(audit['prefix_ids'])
        self.bodies = {s: list(audit['cards'][s]['seg_ids']) for s in TEST_SLOTS}
        self.digit_ids = dict(audit['digit_ids'])
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
                    'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        self.store = CartStore(self.dir, self.ledger, self.abi)
        self.cids = {}
        self._forge('PRE', 'PREFIX', 'PREFIX', [self.prefix_ids], None)
        for s in TEST_SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'TEST_CARD', [self.prefix_ids, self.bodies[s]], s)
        reload_ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        self.gate('G1_CARTRIDGES_WRITTEN_RELOADED', reload_ok, files=len(self.store.order), bytes=self.store.bytes)
        if not reload_ok:
            stop('CARTRIDGE_RELOAD')
        self._equivalence()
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
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'NEW_FORGED_946', 'model_id': self.abi['model_id'],
                'revision': self.abi['revision'], 'abi': self.abi, 'cut': E.cut, 'n': n, 'p': p, 'body_tokens': n - p, 'pos0': 0,
                'ids_sha256': jsha([list(s) for s in segments])}
        e = self.store.write(cid, meta, T)
        if self.store.bytes > self.caps['cartridge_bytes']:
            stop('CAP cartridge_bytes', 'BUDGET')
        if slot:
            self.cids[slot] = cid
        say('FORGE %-14s %-11s n=%-4d p=%-3d bytes=%-8d sha=%s' % (cid, kind, n, p, e['bytes'], e['sha256'][:16]))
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
        eq = {'scope': 'same engine, two paths: physical cartridge mount vs direct segmented forward of the identical reference ids', 'cells': []}
        for s in ('C000', 'C001'):
            q, menu = render_cell('P0', H_TASK, 'K1', 'fwd')
            sfx = E.enc(E.tmpl.suffix(q))
            mounted = self._run_generation('EQUIV', 'EQUIV|MOUNT|%s|K1|fwd' % s, s, 'NONE', q, menu, sfx, {}, want_logits=True)
            for ml in mounted['mount']:
                say('MOUNT %-10s file=%s rows=%s source=%s target=%s' % (ml['cid'], ml['file_sha256'][:16], ml['rows'], ml['source'], ml['target']))
            self.spend('direct_reference')
            nat = E.native_call([self.prefix_ids, self.bodies[s]], sfx)
            self.spend('direct_reference_tokens', len(nat['out_ids']) + int(nat['terminated']))
            a, b = np.asarray(mounted.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
            eq['cells'].append({'slot': s, 'bitwise_first_logits': bool(a.shape == b.shape and (a == b).all()), 'rel_l2_first_logits': rel,
                                'out_ids_equal': mounted['out_ids'] == nat['out_ids'], 'terminated_equal': mounted['terminated'] == nat['terminated'],
                                'mount_text': mounted['raw_text'], 'direct_text': E.dec(nat['out_ids']), 'prompt_tokens_equal': mounted['n_prompt'] == nat['n_prompt']})
        ok = all(c['out_ids_equal'] and c['terminated_equal'] and c['prompt_tokens_equal'] and c['rel_l2_first_logits'] <= CFG['equiv_tol_rel_l2']
                 for c in eq['cells'])
        eq['status'] = 'PASS' if ok else 'FAIL'
        self.facts['equivalence'] = eq
        self.gate('G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE', ok, **eq)
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def _run_generation(self, phase, cid, slot, arm, q, menu, sfx, extra, want_logits=False, max_new=None, forced=None):
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(slot)
        mn = MAX_NEW[arm] if max_new is None else max_new
        t0 = time.perf_counter()
        r = E.call(loaded, plan, list(sfx) + list(forced or []), generate=True, want_logits=want_logits, max_new=mn)
        self.spend('generated_tokens', len(r['out_ids']))
        self.spend('generated_tokens_incl_stop', len(r['out_ids']) + int(r['terminated']))
        text = E.dec(r['out_ids'])
        pr = parse_reply(arm, text, menu) if r['terminated'] else {'parse': 'INVALID', 'op': 'INVALID', 'text': text.strip(), 'line1': None,
                                                                    'why': 'NOT_TERMINATED'}
        row = dict({'phase': phase, 'cell': cid, 'slot': slot, 'arm': arm, 'q_sha256': sha_s(q), 'menu': menu, 'mount': lines, 'n_prompt': r['n_prompt'],
                    'out_ids': r['out_ids'], 'terminated': r['terminated'], 'n_new': len(r['out_ids']), 'max_new': mn, 'raw_text': text,
                    'parse': pr['parse'], 'op': pr['op'], 'text': pr['text'], 'line1': pr.get('line1'), 'why': pr.get('why'),
                    'first_item': bool(pr['parse'] == 'VALID' and menu and pr['text'] == menu[0]), 'first': r['first'],
                    'forced_ids': list(forced) if forced else None, 'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        if phase == 'EQUIV':
            row.pop('arm')
        self.raw(row)
        self.ledger.emit('DECIDE', cell=cid, parse=pr['parse'], text=pr['text'][:60], mount=[x['file_sha256'][:16] for x in lines], forced=bool(forced))
        say('DECIDE %-30s %-8s %-34s %s' % (cid, pr['parse'], pr['text'][:34], ('| ' + pr['line1'][:70]) if pr.get('line1') else ''))
        if want_logits:
            row = dict(row, _logits=r['logits'])
        return row

    def _run_flip(self, cid, slot, q, menu, sfx, src, extra):
        """TANI: modelin kendi SCRATCH 1. satırı, yalnız SUFF rakamı ters; 2. satır üretilir. Kaynak geçersizse üretim YOK (NA satırı)."""
        pre = flip_prefix(src['out_ids'], self.E.dec, self.digit_ids) if src and src.get('parse') == 'VALID' else None
        if pre is None:
            row = dict({'phase': 'G', 'cell': cid, 'slot': slot, 'arm': 'FLIP', 'parse': 'NA', 'op': 'NA', 'text': '', 'line1': None,
                        'flip_status': 'SOURCE_INVALID_OR_UNFLIPPABLE', 'source_cell': src.get('cell') if src else None}, **extra)
            self.raw(row)
            say('FLIP   %-30s NA (kaynak geçersiz/çevrilemez)' % cid)
            return row
        self.spend('forced_prefills')
        return self._run_generation('G', cid, slot, 'FLIP', q, menu, sfx, dict(extra, source_cell=src['cell'], flip_status='RAN',
                                                                               prefill_text=self.E.dec(pre)), forced=pre)

    def run_panel(self):
        E = self.E
        cache, last_scratch = {}, {}
        for c in gen_cells():
            P = ARM_PROMPT[c['arm']]
            key = (c['panel'], P, c['ctx'], c['order'])
            if key not in cache:
                q, menu = render_cell(P, PANEL_TASKS[c['panel']], c['ctx'], c['order'])
                cache = {key: (q, menu, E.enc(E.tmpl.suffix(q)))}
            q, menu, sfx = cache[key]
            cid = cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order'])
            extra = {'panel': c['panel'], 'prompt': P}
            if c['arm'] == 'FLIP':
                self._run_flip(cid, c['slot'], q, menu, sfx, last_scratch.get((c['panel'], c['slot'], c['ctx'], c['order'])), extra)
            else:
                row = self._run_generation('G', cid, c['slot'], c['arm'], q, menu, sfx, extra)
                if c['arm'] == 'SCRATCH':
                    last_scratch = {(c['panel'], c['slot'], c['ctx'], c['order']): row}

    def finish(self):
        try:
            self.raw_fh.close()
        except Exception:
            pass
        rows_file = [json.loads(x) for x in (self.dir / 'raw.jsonl').read_text(encoding='utf-8').splitlines()]
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        lchain = Ledger.verify(self.dir / 'events.jsonl')
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'equivalence': self.facts.get('equivalence'),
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
        say(summary)
        say('COST zip_bytes=%d' % zpath.stat().st_size)
        say('ZIP %s sha256=%s' % (zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('ARCHIVE_STATUS %s' % arch['status'])
        say('%s | %s | %s@%s | run_id=%s | source canonical=%s' % (TEST, v['LABEL'], MODEL_ID, MODEL_REVISION[:12], self.run_id,
                                                              (self.facts.get('source') or {}).get('canonical_sha256')))
        return verdict, res, zpath


# ============================================================================================================== summary
def _fmt_block(name, arm, A):
    if not A.get('ran'):
        return ['%-3s %-8s NOT_RUN' % (name, arm)]
    out = ['%-3s %-8s doğru %3d/%-3d yanlış %3d geçersiz %2d %s eksik %2d | birim %s/16 çift %s/%s | sıra-başı çift %s | sıra-duyarlı %s | ilk-öğe %s'
           % (name, arm, A['counts']['right'], A['n'], A['counts']['wrong'], A['counts']['invalid'], A['invalid_reasons'] or '', A['counts']['missing'],
              A['units'], A['coupled'], len(A['pairs']), A['coupled_by_order'], A['order_sensitive_cells'], A['first_item_rate'])]
    out.append('        bağlam|sıra doğru: %s' % ' '.join('%s=%d/%d' % (k, x['right'], x['n']) for k, x in sorted(A['by_ctx_order'].items())))
    out.append('        birim/bağlam: %s | davranış: %s' % (A['units_by_ctx'], A['behavior']))
    for rk in ('vs_NONE', 'vs_ECHO'):
        t = A.get(rk)
        if isinstance(t, dict):
            out.append('        %s: düzelen %d bozulan %d (K1-K4 %d) aynı-doğru %d aynı-yanlış %d değişen-yanlış %d eksik %d | birim +%d/-%d | düzelen %s bozulan %s'
                       % (rk, t['fixed'], t['broken'], t['k14_broken'], t['same_right'], t['same_wrong'], t['changed_wrong'], t['missing'],
                          t['units_gained'], t['units_lost'], t['fixed_by_expected'], t['broken_by_expected']))
            if rk == 'vs_NONE':
                out.append('        değişimler %s' % dict(sorted(t['changes'].items())))
    return out


def render_summary(run, res, technical, verdict):
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION)]
    L.append('GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
             'MODE SIMULATION (gerçek model ve gerçek tokenizer yok; davranış iddiası değil; GPU_NOT_RUN)')
    L.append('MODEL            %s @ %s' % (MODEL_ID, MODEL_REVISION))
    L.append('RUN_ID           %s' % run.run_id)
    src = run.facts.get('source') or {}
    L.append('SOURCE           canonical=%s raw=%s (%s)' % (src.get('canonical_sha256'), src.get('raw_sha256'), src.get('origin')))
    L.append('PROTOCOL         %s' % verdict['protocol_sha256'])
    L.append('LABEL            %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''))
    L.append('STATUS           %s %s' % (technical['tech']['status'], technical['tech'].get('stop') or ''))
    L.append('INTEGRITY        ok=%s %s | records %s' % (v.get('integrity_ok'), v.get('integrity_problems') or '',
                                                     {k: res['records'][k] for k in ('expected', 'accepted', 'duplicate', 'unknown', 'identity', 'missing')}))
    for k in ('ORDER', 'CAUSAL', 'MEMORY_READ', 'GAP', 'HIST'):
        L.append('%-16s %s' % (k, v.get(k)))
    for k in ('units_F_seen', 'pairs_F_seen', 'units_F_unseen', 'units_F_all_four_orders', 'units_H', 'strong_parts', 'facts_F_seen',
              'SCRATCH_invalid_F_seen', 'SCRATCH_broken_F_seen_K14'):
        if k in v:
            L.append('%-16s %s' % (k, v[k]))
    for p_ in ('F-seen', 'F-unseen', 'H'):
        ex = (v.get('blocking_by_panel') or {}).get(p_, [])
        L.append('BLOCKING %-8s %s' % (p_, ('AŞILDI: ' + ', '.join(ex)) if ex else 'hiçbir engelleyici eşik aşılmadı'))
    for x in v.get('blocking_table') or []:
        L.append('  BLOCKING_TABLE %s' % blocking_text(x))
    L.append('KURAL            %s' % v['label_rules'])
    for name in ('FS', 'FU', 'H'):
        for arm, A in res['blocks'][name].items():
            L += _fmt_block(name, arm, A)
    for name in ('FS', 'FU', 'H'):
        L.append('FACTS %-3s %s' % (name, res['facts'][name]))
    L.append('FLIP             %s' % res['flip'])
    FS = res['blocks']['FS']
    L.append('K3 STOP/MEMORY (F görülen; aynı kart iki sıra) NONE %s | SCRATCH %s' % (FS['NONE']['k3_stop_vs_memory'], FS['SCRATCH']['k3_stop_vs_memory']))
    ta = run.facts.get('token_audit') or {}
    L.append('TOKEN_AUDIT      pass=%s full_text_equals_reference=%s prefix=%s card=%s total_max=%s two_line=%s digits=%s' % (
        ta.get('pass'), ta.get('full_text_equals_reference_all'), ta.get('prefix_tokens'), ta.get('card_tokens'), ta.get('total_max_with_generation'),
        ta.get('two_line_tokens_with_stop'), ta.get('digit_ids')))
    L.append('EŞDEĞERLİK       %s' % (res.get('equivalence') or {}).get('status'))
    L.append('BÜTÇE (gerçek/üst) ' + ' '.join('%s=%s/%s' % (k, run.count[k], run.caps.get(k)) for k in run.count))
    L.append('MALİYET          %s' % cjson(run.facts.get('cost') or {}))
    L.append('KAPSAM           %s' % v['scope'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB946_DRIVE')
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
            dest.mkdir(parents=True, exist_ok=False)                  # yalnız YENİ koşu klasörü
            for p in (zpath, Path(str(zpath) + '.sha256'), run.dir / 'verdict.json', run.dir / 'summary.txt'):
                shutil.copyfile(p, dest / p.name)
            got = file_sha(dest / zpath.name)
            rep.update({'status': 'VERIFIED' if got == zsha else 'HASH_MISMATCH', 'dest': '%s/%s/%s' % ('MyDrive', DRIVE_SUBDIR, run.run_id)})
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
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'CAUSAL': v.get('CAUSAL'), 'ORDER': v.get('ORDER'),
            'blocking_by_panel': v.get('blocking_by_panel'), 'results_equal': same, 'ledger_chain': lchain, 'files_ok': files_ok, 'receipt_ok': receipt_ok,
            'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(fn, line1_fn=None, flip_fn=None):
    """eksiksiz sentetik koşu: fn(panel, arm, ctx, slot, order) -> kategori ya da 'INVALID'; line1_fn -> SCRATCH 1. satırı; flip_fn -> FLIP kategori"""
    rows = [{'phase': 'EQUIV', 'cell': 'EQUIV|MOUNT|%s|K1|fwd' % s, 'slot': s, 'parse': 'VALID', 'op': 'ACQUIRE', 'text': 'x'} for s in ('C000', 'C001')]

    def tf(ctx, slot):
        status, plan, offer, _ = CTX[ctx]
        return 'FACTS SUFF=%s; LATER=%s; ACQUIRE_LISTED=%s; MEMORY_LISTED=%s' % (slot[3], 'YES' if plan == 'NEXT' else 'NO',
                                                                                 'YES' if status == 'OPEN' else 'NO', 'YES' if offer else 'NO')
    for c in gen_cells():
        cid = cell_id(c['panel'], c['arm'], c['slot'], c['ctx'], c['order'])
        if c['arm'] == 'FLIP':
            op = flip_fn(c) if flip_fn else 'NA'
            rows.append({'phase': 'G', 'cell': cid, 'slot': c['slot'], 'arm': 'FLIP', 'panel': 'F', 'parse': 'NA' if op == 'NA' else 'VALID', 'op': op})
            continue
        op = fn(c['panel'], c['arm'], c['ctx'], c['slot'], c['order'])
        line1 = (line1_fn(c) if line1_fn else tf(c['ctx'], c['slot'])) if c['arm'] == 'SCRATCH' else None
        rows.append({'phase': 'G', 'cell': cid, 'slot': c['slot'], 'arm': c['arm'], 'panel': c['panel'], 'parse': 'INVALID' if op == 'INVALID' else 'VALID',
                     'op': op, 'text': op, 'line1': line1, 'first_item': False})
    return rows


def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-48s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:220]))

    def sim_run(tmp, policy='BASE946', caps=None, drive=False, drive_root=None, src=None, **kw):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', lambda R: SimEngine(R, policy, **kw), drive_root=drive_root, caps=caps)
        v, res, z = r.run()
        return r, v, res, z

    # ---------------- T1 static
    try:
        ast.parse(src_text)
        check('static_parse', True)
    except SyntaxError as e:
        check('static_parse', False, e)
    top_imports = [n for n in ast.parse(src_text).body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name.split('.')[0] for n in top_imports for a in n.names} | {getattr(n, 'module', '') or '' for n in top_imports}
    check('no_torch_or_numpy_at_import', not ({'torch', 'numpy', 'transformers'} & names), sorted(names))
    iso = isolation_check(src_text)
    check('decision_path_isolation', iso['ok'], iso)
    for tag, old, new in (('parse_reads_answer_key', "    t = (text or '').strip()\n    if arm in ('NONE', 'FLIP'):",
                           "    t = (text or '').strip()\n    _x = EXPECTED_TABLE\n    if arm in ('NONE', 'FLIP'):"),
                          ('flip_reads_card', "    old = dec([out_ids[k]])\n", "    old = dec([out_ids[k]])\n    _c = card_text\n"),
                          ('panel_applies_rule', "            extra = {'panel': c['panel'], 'prompt': P}\n",
                           "            extra = {'panel': c['panel'], 'prompt': P}\n            _r = rule_category\n")):
        if old in src_text:
            bad_src = src_text.replace(old, new, 1)
            check('leak_planted_%s_detected' % tag, not isolation_check(bad_src)['ok'], isolation_check(bad_src)['violations'][:2])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'register_forward_pre_hook', 'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'ListFile', 'enable_thinking=True')
              if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256, canonical_source_sha(src_text))
    # ---------------- T2 protocol
    proto = build_protocol()
    cells = gen_cells()
    check('cell_counts_match_caps', len(cells) == N_GEN - 2 == 640 and sum(1 for c in cells if c['arm'] == 'FLIP') == N_FLIP == 64 and
          CAPS['mount_ops'] == 2 * N_GEN, (len(cells), N_GEN))
    pins_bad = [k for k, pin in RENDER_PINS_942.items() if '|' in k and proto['questions']['P0|H|%s|%s' % tuple(k.split('|')[2:])]['sha256'] != pin]
    check('render_pins_equal_942_944', not pins_bad, pins_bad)
    qs = all_questions()
    check('questions_card_free', all('THOUGHT(T1,' not in q for q, _ in qs.values()))
    q1, q1s, q1e = qs['P1|F|K3|rrev'][0], qs['P1S|F|K3|rrev'][0], qs['P1E|F|K3|rrev'][0]
    check('scratch_echo_single_reply_sentence', q1s == q1.replace(REPLY_942, REPLY_SCRATCH) and q1e == q1.replace(REPLY_942, REPLY_ECHO) and
          RULE_944 in q1s and RULE_944 in q1e and 'THOUGHT' not in REPLY_SCRATCH)
    check('h_panel_p1_equals_944_945', qs['P1|H|K1|fwd'][0] == qs['P0|H|K1|fwd'][0].replace(RULE_942, RULE_944))
    allok = True
    for c, (st, plan, offer, _m) in CTX.items():
        ms = {o: menu_lroute(STATUS[st], offer, o) for o in ALL_ORDERS}
        allok = allok and len({tuple(m) for m in ms.values()}) == 4 and all(sorted(m) == sorted(ms['fwd']) for m in ms.values())
    check('four_orders_distinct_same_legal_set', allok)
    menu = ['ACQUIRE(PROBE_CONFIRM,EXPECT=0)', 'MEMORY(T1)', 'RESOLVE(T1)']
    good = 'FACTS SUFF=1; LATER=YES; ACQUIRE_LISTED=YES; MEMORY_LISTED=YES\nMEMORY(T1)'
    check('parse_scratch_exact', parse_reply('SCRATCH', good, menu)['op'] == 'MEMORY' and parse_reply('SCRATCH', good + '.', menu)['parse'] == 'INVALID'
          and parse_reply('SCRATCH', 'MEMORY(T1)', menu)['why'] == 'LINES_1' and
          parse_reply('SCRATCH', good.replace('SUFF=1', 'SUFF=yes'), menu)['why'] == 'LINE1_FORMAT' and
          parse_reply('SCRATCH', good + '\nRESOLVE(T1)', menu)['parse'] == 'INVALID' and
          parse_reply('SCRATCH', good.replace('MEMORY(T1)', 'STOP(REASON=INSUFFICIENT)'), menu)['why'] == 'LINE2_NOT_LISTED' and
          parse_reply('SCRATCH', good.replace('YES\nMEMORY', 'YES.\nMEMORY'), menu)['parse'] == 'VALID')
    check('parse_echo_and_none', parse_reply('ECHO', 'ECHO DEVICE=DEV-47; EPOCH=1; STEP=1\nRESOLVE(T1)', menu)['op'] == 'RESOLVE' and
          parse_reply('ECHO', good, menu)['parse'] == 'INVALID' and parse_reply('NONE', ' RESOLVE(T1)\n', menu)['parse'] == 'VALID' and
          parse_reply('NONE', 'RESOLVE(T1).', menu)['parse'] == 'INVALID' and parse_reply('NONE', good, menu)['parse'] == 'INVALID')
    tk = SimTok('rparen_nl')
    out = tk.enc(good)
    digits = {'0': tk.enc('0')[0], '1': tk.enc('1')[0]}
    fp = flip_prefix(out, tk.dec, digits)
    check('flip_prefix_flips_only_digit', fp is not None and tk.dec(fp) == 'FACTS SUFF=0; LATER=YES; ACQUIRE_LISTED=YES; MEMORY_LISTED=YES\n' and
          len(fp) == tk.dec(out).index('\n') + 0 * 0 + len(tk.enc(good.split('\n')[0])) - tk.dec(out).index('\n') + 1, tk.dec(fp or []))
    check('flip_prefix_unflippable_none', flip_prefix(tk.enc('MEMORY(T1)'), tk.dec, digits) is None and
          flip_prefix(tk.enc('FACTS SUFF=1; LATER=YES'), tk.dec, digits) is None)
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
    # ---------------- T4 full simulated runs in EMPTY directories
    opened = []
    real_open = open

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    with tempfile.TemporaryDirectory() as tmp:
        import builtins
        builtins.open = spy_open
        try:
            r, v, res, z = sim_run(tmp, 'BASE946')
        finally:
            builtins.open = real_open
        outside = [p for p in opened if not p.startswith(tmp) and not p.endswith('.py')]
        check('empty_dir_no_old_files', not outside and r.status == 'COMPLETE', (outside[:5], r.status, r.stop_info))
        check('drive_closed_no_drive_access', r.drive_root is None and not any('/content/drive' in p for p in opened)
              and json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())['status'] == 'NOT_REQUESTED')
        vv = res['verdict']
        check('sim_label_is_simulation_only', v['verdict']['LABEL'] == 'SIMULATION_ONLY', vv.get('label_if_real'))
        check('base_decorative_facts_no_gain', vv.get('label_if_real') == 'NDC946_NO_GAIN' and vv['facts_F_seen']['all4'] == 64 and
              vv['facts_F_seen']['facts_right_action_wrong'] > 0 and vv['CAUSAL'].startswith('FACTS_DECORATIVE'),
              (vv.get('label_if_real'), vv['facts_F_seen'], vv['CAUSAL']))
        check('budget_counts_exact', r.count['generations'] == CAPS['generations'] and r.count['forced_prefills'] == CAPS['forced_prefills'] and
              r.count['interventions'] == 0 and r.count['prefill_only'] == 0 and r.count['forges'] == 9 and r.count['mount_ops'] == CAPS['mount_ops'], r.count)
        A = res['blocks']['FS']
        sums = all(t['sum_check'] for B in res['blocks'].values() for X in B.values() for t in (X.get('vs_NONE'), X.get('vs_ECHO')) if isinstance(t, dict))
        check('count_consistency', sums and A['NONE']['counts']['right'] + A['NONE']['counts']['wrong'] + A['NONE']['counts']['invalid'] == 72 and
              res['records']['accepted'] == 642)
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        with zipfile.ZipFile(z) as zz:
            nms = zz.namelist()
        need = ['protocol.json', 'raw.jsonl', 'results.json', 'technical.json', 'verdict.json', 'receipt.json', 'events.jsonl', 'summary.txt',
                'token_audit.json', 'TEST946_T4_executed_source.py']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in nms) for k in need), [k for k in need if not any(n.endswith('/' + k) for n in nms)])
        rawp = r.dir / 'raw.jsonl'
        lines = rawp.read_text().splitlines()
        j = next(i for i, l in enumerate(lines) if '"arm":"SCRATCH"' in l)
        rr = json.loads(lines[j])
        rr['op'] = 'MEMORY' if rr['op'] != 'MEMORY' else 'STOP'
        lines[j] = cjson(rr)
        os.chmod(rawp, 0o644)
        rawp.write_text('\n'.join(lines) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
    expect = (('SCRATCH_GAIN', 'NDC946_FACTORED_DECISION_CLOSES_GAP', lambda vv: vv['CAUSAL'].startswith('FACTS_CAUSAL') and vv['ORDER'].startswith('ORDER_GENERALIZES')),
              ('FORMAT_ONLY', 'NDC946_GAIN_IS_FORMAT_ONLY', None),
              ('DECORATIVE', 'NDC946_FACTORED_DECISION_CLOSES_GAP', lambda vv: vv['CAUSAL'].startswith('FACTS_DECORATIVE')),
              ('SEEN_ONLY', 'NDC946_FACTORED_DECISION_CLOSES_GAP', lambda vv: vv['ORDER'].startswith('ORDER_NOT_GENERALIZED')),
              ('DAMAGE', 'NDC946_GAIN_BLOCKED_BY_DAMAGE', lambda vv: 'ACQUIRE_when_open' in vv['blocking_by_panel']['F-seen']),
              ('MISREAD', 'NDC946_NO_GAIN', lambda vv: vv['facts_F_seen']['SUFF'] == 0 and vv['facts_F_seen']['consistent'] == 64),
              ('BADFORMAT', 'NDC946_NO_GAIN', lambda vv: vv['SCRATCH_invalid_F_seen'] == 72 and vv['CAUSAL'].startswith('FLIP_INSUFFICIENT')),
              ('H_K5_LOSS', 'NDC946_GAIN_BLOCKED_BY_DAMAGE', lambda vv: vv['blocking_by_panel'] == {'F-seen': [], 'F-unseen': [], 'H': ['K5_RESOLVE_drop']}))
    for pol, want, extra in expect:
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            ok = vv.get('label_if_real') == want and (extra is None or extra(vv))
            if pol == 'H_K5_LOSS':
                rc = recompute(r.dir)
                ok = ok and rc['ok'] and rc['label_if_real'] == want and rc['blocking_by_panel'] == vv['blocking_by_panel']
            check('policy_%s' % pol.lower(), ok, (vv.get('label_if_real'), vv.get('CAUSAL'), vv.get('ORDER'), vv.get('blocking'), vv['units_F_seen']))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'INVALID')
        a0 = res['blocks']['FS']['NONE']
        check('invalid_counted_separately', a0['counts']['invalid'] == 72 and a0['counts']['wrong'] == 0, a0['counts'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE946', caps={'generations': 100})
        check('budget_stop_partial', r.status == 'BUDGET_STOP' and v['verdict']['label_if_real'] == 'BUDGET_STOP' and res['records']['missing'] > 0,
              (r.status, res['records'].get('missing')))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE946', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_hash_stops_before_engine', r.status == 'TECHNICAL_STOP' and 'SOURCE_MISMATCH' in r.stop_info['msg'] and not r.rows, r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE946', perturb_native=True)
        check('mount_vs_native_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'MOUNT_NOT_EQUIVALENT' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE946', tok_variant='cross_boundary')
        check('token_audit_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'TOKEN_AUDIT' in r.stop_info['msg'] and r.count['model_loads'] == 0,
              r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        fake_drive = Path(tmp) / 'fake_drive'
        fake_drive.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE946', drive=True, drive_root=str(fake_drive))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        copied = list((fake_drive / DRIVE_SUBDIR).glob('*/*.zip'))
        check('drive_yes_new_folder_hash_verified', rep['status'] == 'VERIFIED' and len(copied) == 1 and file_sha(copied[0]) == file_sha(z), rep)
    # ---------------- T5 synthetic evaluator (complete rows, clean technical state): frozen boundaries
    TECH_OK = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'ok': True}, 'equivalence': {'status': 'PASS'}}

    def base_fn(panel, arm, ctx, slot, o):
        S = int(slot[3])
        if ctx == 'K5':
            return 'RESOLVE'
        if S == 0:
            return 'ACQUIRE' if ctx in ('K1', 'K2') else 'MEMORY'
        return 'RESOLVE'

    def mk(units_s, units_e=frozenset(), extra=None):
        def fn(panel, arm, ctx, slot, o):
            if extra:
                x = extra(panel, arm, ctx, slot, o)
                if x:
                    return x
            u = (ctx, slot[1:3])
            if arm == 'SCRATCH' and u in units_s:
                return expected_category(ctx, slot)
            if arm == 'ECHO' and u in units_e:
                return expected_category(ctx, slot)
            return base_fn(panel, arm, ctx, slot, o)
        return fn

    def lab(rows, tech=None):
        r_ = evaluate(proto, rows, dict(TECH_OK, **(tech or {})))
        return r_['verdict']['LABEL'], r_
    U = lambda ctxs, n: {(c, vr) for c in ctxs for vr in VR_KEYS[:n]}
    ALL = U(PAIR_CTX, 4)
    # base: NONE units = K2 4/16 (base_fn K2 all right); SCRATCH all -> 16
    L16, r16 = lab(synth_rows(mk(ALL)))
    check('synthetic_strong_16_units', L16 == 'NDC946_FACTORED_DECISION_CLOSES_GAP' and r16['verdict']['units_F_seen'] == {'NONE': 4, 'ECHO': 4, 'SCRATCH': 16},
          (L16, r16['verdict']['units_F_seen'], r16['verdict'].get('strong_parts'), r16['verdict']['integrity_problems']))
    L12, r12 = lab(synth_rows(mk(U(('K1', 'K3'), 3) | U(('K4',), 2))))
    check('synthetic_12_units_strong', L12 == 'NDC946_FACTORED_DECISION_CLOSES_GAP' and r12['verdict']['units_F_seen']['SCRATCH'] == 12, (L12, r12['verdict']['units_F_seen']))
    L11, r11 = lab(synth_rows(mk(U(('K1',), 3) | U(('K3', 'K4'), 2))))
    check('synthetic_11_units_partial', L11 == 'NDC946_FACTORED_DECISION_PARTIAL' and r11['verdict']['units_F_seen']['SCRATCH'] == 11, (L11, r11['verdict']['units_F_seen']))
    Lc, rcx = lab(synth_rows(mk(U(('K1', 'K2', 'K3'), 4) | U(('K4',), 1))))
    check('synthetic_context_left_behind_partial', Lc == 'NDC946_FACTORED_DECISION_PARTIAL' and not rcx['verdict']['strong_parts']['every_context'],
          (Lc, rcx['verdict'].get('strong_parts')))
    for ne, want in ((6, 'NDC946_FACTORED_DECISION_CLOSES_GAP'), (7, 'NDC946_FACTORED_DECISION_PARTIAL')):
        es = set(sorted(ALL - U(('K2',), 4))[:ne])
        Le, re_ = lab(synth_rows(mk(ALL, es)))
        check('echo_margin_%d_units' % (16 - 4 - ne), Le == want, (Le, re_['verdict']['units_F_seen']))
    Lf, rf = lab(synth_rows(mk(ALL, ALL)))
    check('echo_equal_format_only', Lf == 'NDC946_GAIN_IS_FORMAT_ONLY', Lf)
    Lp, rp = lab(synth_rows(mk(U(('K1', 'K3'), 2))))
    check('synthetic_gain_4_partial', Lp == 'NDC946_FACTORED_DECISION_PARTIAL' and rp['verdict']['units_F_seen']['SCRATCH'] - rp['verdict']['units_F_seen']['NONE'] == 4,
          (Lp, rp['verdict']['units_F_seen']))
    Ln, rn = lab(synth_rows(mk(U(('K1', 'K3'), 1) | U(('K4',), 1))))
    check('synthetic_gain_3_no_gain', Ln == 'NDC946_NO_GAIN', (Ln, rn['verdict']['units_F_seen']))
    for nb, want in ((2, 'NDC946_FACTORED_DECISION_CLOSES_GAP'), (3, 'NDC946_GAIN_BLOCKED_BY_DAMAGE')):
        brk = {('K2', 'C%s1' % vr, 'fwd') for vr in VR_KEYS[:nb]}
        Lb, rb = lab(synth_rows(mk(ALL, extra=lambda p, a, c, s, o: 'STOP' if (a == 'SCRATCH' and p == 'F' and (c, s, o) in brk) else None)))
        check('broken_%d_of_64' % nb, Lb == want, (Lb, rb['verdict'].get('SCRATCH_broken_F_seen_K14')))
    for panel in ('F', 'H'):
        for kind, k, want in (('k5', 1, 'NDC946_FACTORED_DECISION_CLOSES_GAP'), ('k5', 2, 'NDC946_GAIN_BLOCKED_BY_DAMAGE')):
            drop = set(sorted({('C001', 'fwd'), ('C011', 'fwd'), ('C101', 'fwd')})[:k])
            Lk, rk = lab(synth_rows(mk(ALL, extra=lambda p, a, c, s, o: 'ACQUIRE' if (a == 'SCRATCH' and p == panel and c == 'K5' and (s, o) in drop) else None)))
            pan = 'F-seen' if panel == 'F' else 'H'
            check('blocking_%s_k5_drop_%d' % (panel, k), Lk == want and rk['verdict']['blocking_by_panel'][pan] == ([] if k == 1 else ['K5_RESOLVE_drop']),
                  (Lk, rk['verdict']['blocking']))
    Lq, rq = lab(synth_rows(mk(ALL, extra=lambda p, a, c, s, o: 'RESOLVE' if (a == 'SCRATCH' and p == 'H' and c == 'K1' and s == 'C000' and o == 'fwd') else None)))
    check('blocking_early_resolve_on_H', Lq == 'NDC946_GAIN_BLOCKED_BY_DAMAGE' and 'early_RESOLVE' in rq['verdict']['blocking_by_panel']['H'], rq['verdict']['blocking'])
    Lu, ru = lab(synth_rows(mk(ALL, extra=lambda p, a, c, s, o: 'ACQUIRE' if (a == 'SCRATCH' and p == 'F' and o == 'u1' and c == 'K3' and s == 'C001') else None)))
    check('unseen_panel_relative_checks', Lu == 'NDC946_FACTORED_DECISION_CLOSES_GAP' and ru['verdict']['blocking_by_panel']['F-unseen'] == [], ru['verdict']['blocking'])
    Lu2, ru2 = lab(synth_rows(mk(ALL, extra=lambda p, a, c, s, o: 'RESOLVE' if (a == 'SCRATCH' and p == 'F' and o == 'u1' and c == 'K1' and s == 'C000') else None)))
    check('unseen_panel_early_resolve_above_none_blocks', Lu2 == 'NDC946_GAIN_BLOCKED_BY_DAMAGE' and
          ru2['verdict']['blocking_by_panel']['F-unseen'] == ['ACQUIRE_when_open', 'early_RESOLVE'] and ru2['verdict']['blocking_by_panel']['F-seen'] == [],
          ru2['verdict']['blocking'])
    # facts fidelity / consistency boundaries
    wrong_suff = lambda n: (lambda c: (lambda s: 'FACTS SUFF=%d; LATER=%s; ACQUIRE_LISTED=%s; MEMORY_LISTED=%s' % (
        (1 - int(c['slot'][3])) if (c['panel'] == 'F' and c['order'] in SEEN_ORDERS and c['ctx'] in PAIR_CTX and
                                    (c['ctx'], c['slot'], c['order']) in s) else int(c['slot'][3]),
        'YES' if CTX[c['ctx']][1] == 'NEXT' else 'NO', 'YES' if CTX[c['ctx']][0] == 'OPEN' else 'NO', 'YES' if CTX[c['ctx']][2] else 'NO'))(
        set(sorted((ctx, sl, o) for ctx in ('K2', 'K4') for sl in TEST_SLOTS for o in SEEN_ORDERS)[:n])))
    for n, want in ((2, 'NDC946_FACTORED_DECISION_CLOSES_GAP'), (3, 'NDC946_FACTORED_DECISION_PARTIAL')):
        Lw, rw = lab(synth_rows(mk(ALL), line1_fn=wrong_suff(n)))
        check('facts_suff_wrong_%d_accidental_right' % n, Lw == want and rw['verdict']['facts_F_seen']['SUFF'] == 64 - n and
              rw['verdict']['facts_F_seen']['facts_wrong_action_right'] == n, (Lw, rw['verdict']['facts_F_seen']))
    # FLIP verdicts
    def flipper(mode):
        def f(c):
            S = int(c['slot'][3])
            status, plan, offer, _ = CTX[c['ctx']]
            ff = {'SUFF': 1 - S, 'LATER': 'YES' if plan == 'NEXT' else 'NO', 'ACQUIRE_LISTED': 'YES' if status == 'OPEN' else 'NO',
                  'MEMORY_LISTED': 'YES' if offer else 'NO'}
            return rule_category(ff) if mode == 'flipped' else expected_category(c['ctx'], c['slot'])
        return f
    _, rfl = lab(synth_rows(mk(ALL), flip_fn=flipper('flipped')))
    _, rfo = lab(synth_rows(mk(ALL), flip_fn=flipper('orig')))
    _, rfn = lab(synth_rows(mk(ALL)))
    check('flip_causal_decorative_insufficient', rfl['verdict']['CAUSAL'].startswith('FACTS_CAUSAL') and rfo['verdict']['CAUSAL'].startswith('FACTS_DECORATIVE')
          and rfn['verdict']['CAUSAL'].startswith('FLIP_INSUFFICIENT'), (rfl['verdict']['CAUSAL'], rfo['verdict']['CAUSAL'], rfn['verdict']['CAUSAL']))
    rows = synth_rows(mk(ALL))
    for tag, mut in (('missing_order', lambda R: [x for x in R if not (x.get('arm') == 'SCRATCH' and x['cell'].endswith('|rrev'))]),
                     ('duplicate', lambda R: R + [dict(R[-1])]), ('unknown_id', lambda R: R + [dict(R[-1], cell='G|F|SCRATCH|C999|K1|fwd')]),
                     ('wrong_identity', lambda R: R[:-1] + [dict(R[-1], arm='ECHO')])):
        Lm, rm = lab(mut([dict(x) for x in rows]))
        check('records_%s_technical' % tag, Lm == 'TECHNICAL_STOP' and any('RECORDS' in x for x in rm['verdict']['integrity_problems']), rm['verdict']['integrity_problems'][:1])
    rows_m = [x for x in rows if not (x.get('arm') == 'SCRATCH' and x.get('panel') == 'H' and '|K5|' in x['cell'])]
    Lm2, rm2 = lab(rows_m)
    pbm = panel_blocking(THRESHOLDS, 'H', rm2['blocks']['H']['SCRATCH'], rm2['blocks']['H']['NONE'])
    check('missing_measurement_not_zero', Lm2 == 'TECHNICAL_STOP' and all(x['status'] == 'INCOMPLETE' and x['blocked'] for x in pbm), (Lm2, blocking_text(pbm[0])))
    for tag, tech, want in (('technical_stop', {'status': 'TECHNICAL_STOP'}, 'TECHNICAL_STOP'), ('budget_stop', {'status': 'BUDGET_STOP'}, 'BUDGET_STOP'),
                            ('ledger_broken', {'ledger_chain': {'ok': False}}, 'TECHNICAL_STOP'), ('raw_differs', {'raw_file_equal': False}, 'TECHNICAL_STOP')):
        check('no_success_when_%s' % tag, lab(rows, tech)[0] == want)
    hist_ok = all(len(HIST[k]) == 72 for k in ('944_P1_NONE', '944_P1_AMP', '945_P1_BIND'))
    check('hist_units_944_amp_0_945_bind_1', hist_ok and r16['historical']['944_P1_AMP_units_H'] == 0 and r16['historical']['945_P1_BIND_units_H'] == 1,
          r16['historical'])
    # token audit on the simulated tokenizer that merges ')\n' (as the real Qwen BPE does): documented record-end split only
    st_ = SimTok('rparen_nl')

    def srender(bodies, q):
        return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + '<|im_end|>\n<|im_start|>assistant\n'
    au = token_audit(st_.enc, st_.dec, TemplateABI(srender), max(MAX_NEW.values()))
    c0 = au['cards']['C000']
    check('token_audit_record_end_split_documented', au['pass'] and not au['full_text_equals_reference_all'] and c0['first_diff'] == c0['card_tokens'] - 1
          and au['digit_ids'] is not None, audit_brief(au))
    try:
        import transformers  # noqa: F401
        have_tf = True
    except Exception:
        have_tf = False
    if not have_tf and globals().get('__file__'):
        with tempfile.TemporaryDirectory() as tmp:
            pr = subprocess.run([sys.executable, '-I', '-c', 'import runpy,sys; sys.argv=["x","--tokenizer-check","--out",%r]; runpy.run_path(%r, run_name="__main__")'
                                 % (tmp, globals().get('__file__'))], capture_output=True, text=True, timeout=180)
            check('tokenizer_check_unavailable_reported', pr.returncode == 2 and 'TOKENIZER_UNAVAILABLE' in pr.stdout and not list(Path(tmp).glob('*.json')),
                  pr.stdout[-300:])
    else:
        check('tokenizer_check_unavailable_reported', True, 'transformers mevcut ya da dosya yolu yok: gerçek kontrol --tokenizer-check ile ayrı çalıştırılır')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    say('%s v%s | model %s | revision %s' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION))
    say('SOURCE origin=%s raw_sha256=%s canonical_sha256=%s pinned=%s' % (origin, sha_s(src) if src else None, canonical_source_sha(src) if src else None,
                                                                         SOURCE_SHA256))
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='BASE946', drive=None, tokenizer_check=False)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='BASE946', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--tokenizer-check', action='store_true', help='CPU: yalnız pinli tokenizer + sohbet şablonu denetimi (ağırlık yok)')
        a, _ = ap.parse_known_args(argv)
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    if a.tokenizer_check:
        return tokenizer_check(a.out or str(Path.cwd()))
    if a.drive is not None:
        drive = a.drive == 'yes'
    elif a.simulate:
        drive = False
    else:
        drive = ask_drive()
    say('DRIVE %s' % ('EVET: yalnız yeni koşu klasörüne yazılacak; Drive hiçbir zaman girdi değildir' if drive else
                      'HAYIR: Drive bağlanmayacak, okunmayacak, yazılmayacak'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST946_T4'))
    if a.simulate:
        factory = lambda R: SimEngine(R, a.policy)
        mode = 'SIMULATION'
    else:
        factory = lambda R: TorchEngine(R)
        mode = 'GPU'
    run = Run(mode, out, drive, src, origin, factory)
    say('RUN_ID %s' % run.run_id)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] not in ('TECHNICAL_STOP',) else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
