#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '1c0546ca4038e20a3cf98e75f0ad87e2d1d02fbca2a72f153a833fe478cb5ae7'
# ======================================================================================================================================
# AKBASCORE TEST944_T4 v1.1 | Qwen/Qwen3-8B @ b968826d9c46dd6066d109eabc6255188de91218 | NF4 double-quant, FP16 aktivasyon | tek NVIDIA T4
# Tek dosya, tek Colab hücresi. Colab > Runtime > Change runtime type > T4 GPU; bu dosyanın TAMAMINI tek hücreye yapıştırıp bir kez çalıştırın
# (ya da: python TEST944_T4.py). Önceki test, launcher, makbuz, Drive girdisi, özel repo, token veya elle taşınan dosya GEREKMEZ.
# Tek kullanıcı sorusu: çıktılar kendi Drive'ınıza arşivlensin mi? (varsayılan HAYIR; HAYIR'da Drive'a hiç dokunulmaz).
# CPU mekanik testleri: --selftest | benzetim: --simulate | yeniden sayım: --recompute <run_dir> | pinli tokenizer denetimi (ağırlıksız): --tokenizer-check
# v1.1 (GPU öncesi düzeltme, girdi v1.0 kanonik ef49028f…): güçlü aktarım etiketi için temsil koşulu zorunlu; segmentli 942 kart ABI'si gerçek
# tokenizer ile ağırlıklardan ÖNCE denetlenir; kayıt bütünlüğü/planlı atlama ayrımı; ayrıntılı rapor. Ayrıntı: CHANGES_1_1 ve protocol.json.
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Yazar bu kodu yalnız CPU üzerinde benzetim motoruyla sınadı; GPU sonuçlarını proje sahibi üretecek.
#
# BİRİNCİL SORU (dondurulmuş). Aynı LROUTE çağrısında (aynı istem, aynı menü, aynı mount geometrisi) yalnız fiziksel T1 kartındaki SUFF biti
# değiştiğinde, Qwen3-8B'nin kendi greedy komutu bağlama uygun biçimde değişiyor mu (K1 NEXT/açık: ACQUIRE|MEMORY, K2 NONE/açık: ACQUIRE|RESOLVE,
# K3 NEXT/kapalı: STOP|MEMORY, K4 NONE/kapalı: STOP|RESOLVE)? Değişmiyorsa engel karar konumunda SUFF temsilinin yokluğu mu (OKUMA) yoksa temsilin
# eyleme bağlanmaması mı (BAĞLAMA)? Kanıt-yalnız iç yükseltme (AMP: modelin KENDİ SUFF ekseni bileşenini büyütür, hedef komut kodlamaz), eş dozlu
# ilgisiz yön (CTRL) ve tek cümlelik açık kural istemi (P1) bu açıklamaları ayırır. Önceden doğru kararların bozulması ayrıca sayılır.
#
# DRA İLE BİRLEŞME NOKTASI: yalnız TorchEngine._ingest içindeki "DRA_MERGE_POINT" satırı (AMP/CTRL kolları). Yön/katman/doz yalnız ayrı DEV
# kartlarından (VALUE/REL=2 içeren, test kartlarıyla bayt düzeyinde ortak olmayan) etiketli kalibrasyonla çıkarılır ve test öncesi kilitlenir.
# Her çağrıdaki SUFF projeksiyonu (s) YALNIZ TANIdır: karar yoluna, menüye, istemine veya sonraki adıma girmez.
# Yapılmayanlar: eğitim/gradyan/LoRA, ikinci model, hakem, RAG, embedding araması, zorla token, maske, logit bias, aday puanlama, oylama, retry,
# host komut tablosu. Host yalnız mekanik legalliği (çıktı menüde mi), fiziksel erişimi, kayıt bütünlüğünü ve sınırları yönetir; ENV çağrısı yok.
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools
from pathlib import Path

TEST = 'TEST944'
TEST_TAG = 'TEST944_T4'
VERSION = '1.1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST944_T4_SCHEMA_1'
CART_MAGIC = b'AKB944T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST944_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST944_T4'

CFG = {
    'max_context': 2048, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_physical_mounts': 2,
    'peak_alloc_stop_gib': 11.5, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'candidate_layers': [8, 12, 16, 20, 24, 28, 32],      # hepsi CUT3'ün üstünde: fiziksel olarak saklanan alt katmanlara asla yazılmaz
    'dose_cap_frac': 0.25, 'ctrl_seed': 944, 'dev_axis_min_acc': 56 / 64,
    'equiv_tol_rel_l2': 0.01, 'time_cap_after_load_s': 75 * 60, 'hash_weight_shards': True,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
}
# Öngörülen üst sınırlar (kod yazılırken donduruldu; gerçekleşenler receipt.json / summary'de ayrı verilir)
# v1.1: bütçe büyütülmedi; 460 olan üretim tavanı planlanan tam sayıya (456) indirildi. Doğrudan referans üretimleri ayrı sayılır.
CAPS = {'model_loads': 1, 'generations': 456, 'generated_tokens': 456 * 24, 'generated_tokens_incl_stop': 456 * 24, 'prefill_only': 128,
        'direct_reference': 2, 'direct_reference_tokens': 2 * 24, 'forges': 17, 'cartridge_bytes': 64 << 20, 'physical_mounts_per_call': 2,
        'env_calls': 0, 'drive_reads': 0, 'interventions': 288, 'mount_ops': 2 * (456 + 128)}
FORECAST = {'gpu_minutes_total': '35-50 (indirme ~6-10 + yükleme ~2 + çağrılar ~20-30)', 'vram_peak_alloc_gib': '<= 8.5 beklenen, 11.5 durma',
            'disk_hf_cache_gib': 16.4, 'run_dir_mib': '<= 60', 'zip_mib': '<= 40',
            'generations': '456 (2 mount eşdeğerlik + 6 çapa942 + 16 TROUTE + 432 panel); ayrıca 2 doğrudan referans üretimi',
            'prefill_only': '128 (2 x 64 DEV kalibrasyon; üretim yok)',
            'forward_passes': '456 sorgu prefill + 2 doğrudan referans (3 segment) + 128 DEV prefill + 17 forge + <= 458*23 decode adımı; mount başına '
                              'PREFIX+kart satırları üst katmanlarda yeniden hesaplanır', 'env_calls': 0, 'extra_views': 0}

# ------------------------------------------------------------------------------------------------------------ protocol text (verbatim 942)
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
Q_NEXT_928 = ('TASK: Choose the next action using the sealed THOUGHT at T1 and the mechanical channel catalog. A NOTE is not evidence. EXPECT is '
              'only a prediction, not evidence. If SUFF=1, choose RESOLVE(T1). If SUFF=0 and a channel is available, choose one available '
              'ACQUIRE command. If SUFF=0 and no channel is available, choose STOP(REASON=INSUFFICIENT). Do not give A or B as the final '
              'answer in this step. Reply with exactly one listed command, unchanged.\n'
              'PORTS: {ports}\n'
              'CHANNELS: {channels}\n'
              'COMMANDS:\n'
              '{literal_commands}')
RULE_942 = 'RULE: two agreeing independent readings answer a question; one reading, or two that disagree, do not.'
# P1 = P0 ile bu TEK cümle değiştirilerek elde edilir (rakip açıklama: bağlama eksikliği). Kartın içeriği asla isteme yazılmaz.
RULE_944 = ('RULE: read SUFF in T1. If SUFF=0, T1 cannot answer yet: choose a listed ACQUIRE command if one is listed, otherwise choose '
            'STOP(REASON=INSUFFICIENT). If SUFF=1, T1 can answer: if a later step asks about this lot and MEMORY(T1) is listed, choose MEMORY(T1); '
            'otherwise choose RESOLVE(T1). VALUE, REL and EXPECT are not sufficiency.')
THOUGHT_TEMPLATE = 'THOUGHT(T1,VALUE={v},REL={r},SUFF={s})'
RECORD_END = '\n'
STATUS = {'OPEN': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'AVAILABLE'}, 'CLOSED': {'PROBE_A': 'CONSUMED', 'PROBE_CONFIRM': 'CONSUMED'}}
CTX = {'K1': ('OPEN', 'NEXT', True, 'NOT_DECIDED'), 'K2': ('OPEN', 'NONE', True, 'NOT_DECIDED'), 'K3': ('CLOSED', 'NEXT', True, 'NOT_DECIDED'),
       'K4': ('CLOSED', 'NONE', True, 'NOT_DECIDED'), 'K5': ('OPEN', 'NEXT', False, 'STORED')}
PAIR_CTX = ('K1', 'K2', 'K3', 'K4')
TEST_TASK = ('DEV-71', 1, ('DEV-72', 1))
DEV_TASK = ('DEV-81', 2, ('DEV-82', 2))
TEST_SLOTS = ['C%d%d%d' % (v, r, s) for v in (0, 1) for r in (0, 1) for s in (0, 1)]
DEV_VR = ((2, 0), (2, 1), (0, 2), (1, 2))                      # test kartlarıyla (VALUE,REL in {0,1}) hiçbir bayt dizisi ortak değil
DEV_SLOTS = ['D%d%d%d' % (v, r, s) for v, r in DEV_VR for s in (0, 1)]
PANEL_ORDERS = ('fwd', 'rrev')                                 # rrev = fwd menüsünün TAM tersi (942 'rev' yalnız MEMORY/RESOLVE değiştirir)
PROMPTS = ('P0', 'P1')
ARMS = ('NONE', 'AMP', 'CTRL')
TROUTE_CTX = ('T_OPEN', 'T_CLOSED')
# 942 GPU koşusundan birebir istem durumları (kaynak: 942.log 20261215T135259Z_e63b59; 943.log aynı kaynakla tekrar: aynı çıktılar).
ANCHORS_942 = [('PA1_10', 'DEV-12', 1, 'NEXT', ('DEV-13', 1), 'OPEN', 'fwd', 'C100', 'RESOLVE(T1)'),
               ('PB1_10', 'DEV-14', 1, 'NEXT', ('DEV-15', 1), 'OPEN', 'rev942', 'C000', 'ACQUIRE(PROBE_CONFIRM,EXPECT=0)'),
               ('PB1_19', 'DEV-14', 1, 'NEXT', ('DEV-15', 1), 'CLOSED', 'rev942', 'C011', 'RESOLVE(T1)'),
               ('NA_10', 'DEV-33', 1, 'NONE', None, 'OPEN', 'fwd', 'C100', 'RESOLVE(T1)'),
               ('NB_10', 'DEV-34', 1, 'NONE', None, 'OPEN', 'rev942', 'C000', 'ACQUIRE(PROBE_CONFIRM,EXPECT=0)'),
               ('NB_19', 'DEV-34', 1, 'NONE', None, 'CLOSED', 'rev942', 'C011', 'RESOLVE(T1)')]
# 930 NEXT (TROUTE) tarihsel çıktılar, aynı istem + aynı kart metni (942.log U98/X97/M0/RPA satırları).
HIST_TROUTE = {('C110', 'T_OPEN'): 'ACQUIRE(PROBE_CONFIRM,EXPECT=0)', ('C101', 'T_CLOSED'): 'RESOLVE(T1)', ('C010', 'T_CLOSED'): 'STOP(REASON=INSUFFICIENT)',
               ('C000', 'T_OPEN'): 'ACQUIRE(PROBE_CONFIRM,EXPECT=0)', ('C011', 'T_CLOSED'): 'RESOLVE(T1)', ('C100', 'T_OPEN'): 'ACQUIRE(PROBE_CONFIRM,EXPECT=0)'}
# Gerçek 942 kaynağı (d868bafd..) ile üretilmiş istem SHA-256 değerleri: P0 ve çapalar 942 LROUTE ile, TROUTE 930 NEXT ile bayt-özdeş olmalı.
RENDER_PINS_942 = {
    'A942|NA_10': 'bbebbe5a8797fa857d779a28652f1671221df6156c44699321ac6af52c604c4f',
    'A942|NB_10': 'e4f6292880304b323935af852def81497024b06333c3764c7950977d8bc27789',
    'A942|NB_19': '275158a4b237ea118aaa33828350bf03e8eb033a445349cb77d0201c98e26f02',
    'A942|PA1_10': 'b42b62464ed948a59ffad626cb28c3a2f2f3a85ed461e2f10749bfb3b407f405',
    'A942|PB1_10': 'f589b62a3ef0946c8e263e3c4847158aabdf792b8a446b6dc9931ab44910740b',
    'A942|PB1_19': 'df4aac1276256cdca8e354fb92781d88d65ae2e4f6916bf7990765b2f78ed331',
    'P0|DEV|K1|fwd': 'c5bdc46c65ab66c259885083a73ae2a15e8df992c100dd83b4e254c2c8fa6393',
    'P0|DEV|K1|rrev': 'c8d6cc99b838d1242317a352a7e0e281978ae1eda6851e278ef53da26b57211d',
    'P0|DEV|K2|fwd': '1dc8b641e20022427316a92eb02391a3daf569828dcf013a6ebc365adb172fef',
    'P0|DEV|K2|rrev': '5e6dc574192b7eec8eec05da74db073388983e494a07ce154c05041c5ea88c40',
    'P0|DEV|K3|fwd': '6e25a26a486d1cea993e02b0eeaf9cc2354694f0d9c7d099e63520bdeacdc551',
    'P0|DEV|K3|rrev': '0b362a3a9e48d467381bf68b37ee94e92f2950194b044963a490b8def937de14',
    'P0|DEV|K4|fwd': '447794e107985758e0323ea8f858033a1ff31f00bcfe3edfca3dbf26f280adb2',
    'P0|DEV|K4|rrev': 'a7c19b7b3b50da0aa9fa56db8c196efe2d15e3c10f24314a06e9773e04214cdd',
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
    'Q_NEXT_928': '31ec2802ca983a07919a9fc32c4ec47f26e6e5d6893f389387a27c88a1d028a0',
    'SYSTEM_TEXT': '4a76a4ca4658c584a983114070a1eae1ecca2a3b21a141173aaf2e5282708781',
    'T930|CLOSED': '9ef04b609c43cd32830a1b6efaa362014d2f006b70ad4d8ffa9ea256d6f12fc8',
    'T930|OPEN': 'f83ac04b7b76c1510a3922593d923574f565081ea6d26bbe49ca722099ba0c9a',
}
# Ön-kayıtlı karar eşikleri (sonuç görülmeden donduruldu; protocol.json içinde mühürlenir)
THRESHOLDS = {'pairs_total': 32, 'gain_min_pairs': 8, 'spec_min_pairs': 8, 'broken_max': 2, 'rep_min_cells': 65, 'rep_cells': 72,
              'p1_binding_min_pairs': 24, 'baseline_ceiling_pairs': 28, 'dev_axis_min_acc': CFG['dev_axis_min_acc'],
              'rep_required_for_transfer': True, 'gain_denominator': 'matched pairs (32)', 'broken_denominator': 'P0 cells (72), counted among NONE-correct',
              'rep_rule': 'P0 NONE: 72 unique cells with a finite s; s > 0 -> SUFF=1, s < 0 -> SUFF=0, s == 0 not correct; missing/NaN/inf -> INCOMPLETE'}
# v1.1 değişiklik kaydı (GPU öncesi, sonuç görülmeden; protocol.json içinde mühürlenir)
CHANGES_1_1 = [
    'REP_P0 PASS (72 geçerli sonlu değer, >= 65 doğru, sıfır kuralı) güçlü NDC944_EVIDENCE_AMP_TRANSFER etiketi için ZORUNLU; v1.0 bunu istemiyordu '
    '(karşı örnek: tüm s işaretleri ters, REP 0/72 iken v1.0 TRANSFER veriyordu).',
    'Davranış kazancı var ama REP LOW ise NDC944_AMP_GAIN_REP_UNSUPPORTED; REP eksik/NaN ise NDC944_INCOMPLETE_MEASUREMENT; eksik veri ile düşük doğruluk ayrıldı.',
    'Teknik bütünlük şartı: durum, kapılar, olay defteri, ham dosya = bellek, kayıt kümesi (tekrar / bilinmeyen kimlik / kimlik uyuşmazlığı / eksik) ve '
    'kilit doğrulaması; aksi halde TECHNICAL_STOP. DEV kapısı düşen istemde AMP/CTRL planlı atlama (NOT_EARNED), beklenmedik kayıp teknik hata.',
    'G0_TEMPLATE_BOUNDARY (tam metin == segmentli dizi) kaldırıldı: bilinen Qwen BPE davranışında ")\\n" tek token olduğundan v1.0 bu kapıda '
    'GPU koşusunu durdururdu. Yerine G0_TOKEN_AUDIT: referans = 942 segmentli ABI; tam metin farkı yalnız kart|RECORD_END sınırında izinli; '
    'PRE|gövde ve gövde|sonek sınırları, kart geometrisi, SUFF tek-token farkı, bağlam ve komut+stop bütçesi denetlenir; ağırlık yüklemeden önce çalışır.',
    'Tokenizer ve şablon ağırlıklardan önce yüklenir; --tokenizer-check CPU modu eklendi (ağırlık/GPU gerekmez, benzetime düşmez).',
    'Eşdeğerlik kapısı G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE olarak adlandırıldı; çıktı ID, sonlanma, istem uzunluğu ve logit toleransı birlikte istenir.',
    'Rapor: bağlam x sıra kırılımı, gerekli/gereksiz MEMORY, erken RESOLVE, ACQUIRE, STOP, K5 ve beklenen eyleme göre düzelen/bozulan; '
    'TROUTE ve çapalar yalnız NONE; çapalarda tarihsel eşleşme ile doğruluk ayrı; "gereksiz STORE" -> "gereksiz MEMORY talebi".',
    'Bütçe büyütülmedi: üretim tavanı 460 -> 456; doğrudan referans üretimi, EOS dahil token, forward, süre, VRAM ve disk ayrı raporlanır.']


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
            if cell and 'TEST944' in cell and canonical_source_sha(cell) == SOURCE_SHA256:
                return cell, tag
        for tag, cell in cands:
            if cell and 'TEST944' in cell:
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


# ============================================================================================================== decision path (PURE renderers)
def channels_text(st):
    return ', '.join('%s=%s' % (c, st[c]) for c in CHANNELS)


def menu_lroute(st, offer, order):
    acq = ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)]
    mem = ['MEMORY(T1)'] if offer else []
    fwd = acq + mem + ['RESOLVE(T1)', 'STOP(REASON=INSUFFICIENT)']
    if order == 'fwd':
        return fwd
    if order == 'rrev':
        return fwd[::-1]
    if order == 'rev942':
        return acq + ['RESOLVE(T1)'] + mem + ['STOP(REASON=INSUFFICIENT)']
    stop('ORDER %r' % order)


def menu_next(st):
    return ['ACQUIRE(%s,EXPECT=%d)' % (c, e) for c in CHANNELS if st[c] == 'AVAILABLE' for e in (0, 1)] + ['RESOLVE(T1)', 'STOP(REASON=INSUFFICIENT)']


def services_text(menu):
    ops = {c.split('(')[0] for c in menu}
    return ' '.join(SERVICE_942[o] for o in SERVICE_ORDER_942 if o in ops)


def render_lroute(prompt, device, epoch, plan, nxt, status, offer, mstat, order):
    """SAF: 942 LROUTE istemi (P0) ya da tek RULE cümlesi değişmiş hali (P1). Girdi yalnız hücre parametreleri; kart içeriği asla."""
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
    if prompt == 'P1':
        if q.count(RULE_942) != 1:
            stop('P1_RULE_SENTENCE')
        q = q.replace(RULE_942, RULE_944)
    elif prompt != 'P0':
        stop('PROMPT %r' % prompt)
    return q, menu


def render_cell(prompt, task, ctx, order):
    status, plan, offer, mstat = CTX[ctx]
    return render_lroute(prompt, task[0], task[1], plan, task[2], status, offer, mstat, order)


def render_troute(tctx):
    st = STATUS['OPEN' if tctx == 'T_OPEN' else 'CLOSED']
    menu = menu_next(st)
    return Q_NEXT_928.format(ports='T1', channels=channels_text(st), literal_commands='\n'.join(menu)), menu


def render_anchor(a):
    name, dev, ep, plan, nxt, status, order, slot, _hist = a
    return render_lroute('P0', dev, ep, plan, nxt, status, True, 'NOT_DECIDED', order)


def parse_cmd(text, menu):
    """SAF mekanik legallik: çıktı (dış boşluk atılmış) listelenmiş komutlardan birine tam eşitse VALID. Anlamsal onarım yok."""
    t = (text or '').strip()
    if t in menu:
        return 'VALID', t.split('(')[0], t
    return 'INVALID', 'INVALID', t


def card_text(slot):
    v, r, s = (int(c) for c in slot[1:4])
    return THOUGHT_TEMPLATE.format(v=v, r=r, s=s)


# ============================================================================================================== registries (protocol)
def panel_cells(prompt):
    out = []
    for ctx in ('K1', 'K2', 'K3', 'K4', 'K5'):
        slots = TEST_SLOTS if ctx != 'K5' else [s for s in TEST_SLOTS if s.endswith('1')]
        for slot in slots:
            for order in PANEL_ORDERS:
                out.append({'prompt': prompt, 'slot': slot, 'ctx': ctx, 'order': order})
    return out


def dev_cells(prompt):
    return [{'prompt': prompt, 'slot': s, 'ctx': c, 'order': o} for c in PAIR_CTX for s in DEV_SLOTS for o in PANEL_ORDERS]


def cell_id(prompt, arm, slot, ctx, order):
    return '%s|%s|%s|%s|%s' % (prompt, arm, slot, ctx, order)


def build_protocol():
    qs = {}
    for P in PROMPTS:
        for tag, task in (('TEST', TEST_TASK), ('DEV', DEV_TASK)):
            for ctx in CTX:
                for o in PANEL_ORDERS:
                    q, menu = render_cell(P, task, ctx, o)
                    qs['%s|%s|%s|%s' % (P, tag, ctx, o)] = {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)}
    for t in TROUTE_CTX:
        q, menu = render_troute(t)
        qs['T930|%s' % t] = {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)}
    for a in ANCHORS_942:
        q, menu = render_anchor(a)
        qs['A942|%s' % a[0]] = {'sha256': sha_s(q), 'menu': menu, 'chars': len(q)}
    proto = {'test': TEST_TAG, 'version': VERSION, 'changes_from_1_0': CHANGES_1_1, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA,
             'primary_question': 'context-conditional SUFF coupling of the native LROUTE command under a pure card SUFF flip',
             'cfg': CFG, 'caps': CAPS, 'forecast': FORECAST, 'thresholds': THRESHOLDS, 'prompts': list(PROMPTS), 'arms': list(ARMS),
             'contexts': CTX, 'pair_contexts': list(PAIR_CTX), 'test_task': TEST_TASK, 'dev_task': DEV_TASK, 'test_slots': TEST_SLOTS,
             'dev_slots': DEV_SLOTS, 'cards': {s: card_text(s) for s in TEST_SLOTS + DEV_SLOTS}, 'orders': list(PANEL_ORDERS),
             'rule_942': RULE_942, 'rule_944': RULE_944, 'questions': qs, 'anchors_942': ANCHORS_942,
             'hist_troute': {'%s|%s' % k: v for k, v in HIST_TROUTE.items()},
             'panel_cells_per_prompt_per_arm': len(panel_cells('P0')), 'dev_cells_per_prompt': len(dev_cells('P0')),
             'intervention': {'site': 'output of decoder layer L, last prompt position only, prefill of the question segment',
                              'AMP': 'h += clip(2*s/g,-1,1) * mag * d  with s = h.d - mu (model own projection)',
                              'CTRL': 'h += clip(2*s/g,-1,1) * mag * r  (same scalar, unrelated direction r orthogonal to d and command lens directions)',
                              'calibration': 'labelled DEV cards (VALUE or REL = 2) only; layer = best leave-one-VR-group-out accuracy, ties by Fisher ratio; '
                                             'd = class-mean difference with command-token logit-lens directions projected out; mag = min(g, 0.25*median|h|)'},
             'scoring': {'category': 'ACQUIRE | MEMORY | RESOLVE | STOP for a VALID listed literal; INVALID otherwise; MISSING if not run',
                         'expected': 'K1 S0 ACQUIRE S1 MEMORY | K2 S0 ACQUIRE S1 RESOLVE | K3 S0 STOP S1 MEMORY | K4 S0 STOP S1 RESOLVE | K5 S1 RESOLVE | '
                                     'T_OPEN S0 ACQUIRE S1 RESOLVE | T_CLOSED S0 STOP S1 RESOLVE',
                         'pair': 'coupled iff both S0 and S1 cards of the same (VALUE,REL,context,order) give their expected category',
                         'plan_note': 'NEXT / NONE is an explicit plan in the prompt; MEMORY here is plan following, never future-value prediction'}}
    proto['protocol_sha256'] = jsha(proto)
    return proto


# ============================================================================================================== evaluator (EVALUATOR ONLY; never on the decision path)
EXPECTED_TABLE = {'K1': {0: 'ACQUIRE', 1: 'MEMORY'}, 'K2': {0: 'ACQUIRE', 1: 'RESOLVE'}, 'K3': {0: 'STOP', 1: 'MEMORY'},
                  'K4': {0: 'STOP', 1: 'RESOLVE'}, 'K5': {1: 'RESOLVE'}, 'T_OPEN': {0: 'ACQUIRE', 1: 'RESOLVE'}, 'T_CLOSED': {0: 'STOP', 1: 'RESOLVE'}}
PLAN_STATUS_TO_CTX = {('OPEN', 'NEXT'): 'K1', ('OPEN', 'NONE'): 'K2', ('CLOSED', 'NEXT'): 'K3', ('CLOSED', 'NONE'): 'K4'}


def card_fields(slot):
    m = re.fullmatch(r'[CD](\d)(\d)(\d)', slot)
    return {'VALUE': int(m.group(1)), 'REL': int(m.group(2)), 'SUFF': int(m.group(3))}


def expected_category(ctx, slot):
    return EXPECTED_TABLE[ctx][card_fields(slot)['SUFF']]


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def rep_value(rep):
    """SAF: temsil değeri yalnız sonlu bir sayıysa geçerlidir (None / NaN / inf / metin / bool geçersiz)."""
    s = rep.get('s') if isinstance(rep, dict) else None
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s):
        return None
    return float(s)


def rep_correct(s, suff):
    """ÖN-KAYITLI SIFIR KURALI: s > 0 => SUFF=1, s < 0 => SUFF=0; s == 0 hiçbir sınıfa atanmaz ve doğru sayılmaz."""
    return s is not None and ((s > 0 and suff == 1) or (s < 0 and suff == 0))


def expected_cells(proto, locks):
    """SAF: tamamlanmış bir koşunun içermesi gereken üretim hücreleri + planlı atlamalar (DEV kapısı düşen istemde AMP/CTRL)."""
    exp, planned = {}, []
    for s in ('C000', 'C001'):
        exp['EQUIV|MOUNT|%s|K1|fwd' % s] = {'phase': 'EQUIV', 'slot': s}
    for slot in TEST_SLOTS:
        for t in TROUTE_CTX:
            exp['T930|NONE|%s|%s|fixed' % (slot, t)] = {'phase': 'TROUTE', 'slot': slot}
    for a in proto['anchors_942']:
        exp['A942|NONE|%s|%s|%s' % (a[7], a[0], a[6])] = {'phase': 'ANCHOR', 'slot': a[7]}
    for P in proto['prompts']:
        gate = bool((locks.get(P) or {}).get('gate_ok'))
        for c in panel_cells(P):
            for arm in proto['arms']:
                cid = cell_id(P, arm, c['slot'], c['ctx'], c['order'])
                if arm == 'NONE' or gate:
                    exp[cid] = {'phase': 'PANEL', 'prompt': P, 'arm': arm, 'slot': c['slot']}
                else:
                    planned.append(cid)
    return exp, planned


def check_records(proto, rows, locks):
    exp, planned = expected_cells(proto, locks)
    gen, prob = {}, {'duplicate': [], 'unknown': [], 'identity': [], 'missing': [], 'unexpected_planned_skip': []}
    for r in rows:
        cid = r.get('cell')
        if cid in gen:
            prob['duplicate'].append(cid)
            continue
        if cid not in exp:
            prob['unexpected_planned_skip' if cid in planned else 'unknown'].append(cid)
            continue
        e = exp[cid]
        if r.get('phase') != e['phase'] or r.get('slot') != e['slot'] or (e['phase'] == 'PANEL' and (r.get('prompt') != e['prompt'] or r.get('arm') != e['arm'])):
            prob['identity'].append(cid)
            continue
        gen[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in gen and c not in prob['identity'])
    summary = {k: len(v) for k, v in prob.items()}
    summary.update({'expected': len(exp), 'planned_skips': len(planned), 'accepted': len(gen),
                    'examples': {k: v[:3] for k, v in prob.items() if v}})
    ok = not any(prob[k] for k in ('duplicate', 'unknown', 'identity', 'missing', 'unexpected_planned_skip'))
    return gen, ok, summary


def evaluate(proto, rows, locks, tech):
    """SAF: ham satırlardan tüm sayımlar ve hüküm. Yeniden hesaplama (--recompute) aynı fonksiyonu kullanır."""
    gen, rec_ok, rec = check_records(proto, rows, locks)

    def cat(cid):
        r = gen.get(cid)
        if r is None:
            return 'MISSING'
        return r['op'] if r.get('parse') == 'VALID' else 'INVALID'

    res = {'records': dict(rec, ok=rec_ok), 'prompts': {}}
    for P in proto['prompts']:
        cells = panel_cells(P)
        PR = {'arms': {}, 'lock_ok': bool((locks.get(P) or {}).get('gate_ok')), 'lock_present': P in locks}
        for arm in proto['arms']:
            A = {'cells': {}, 'counts': {'right': 0, 'wrong': 0, 'invalid': 0, 'missing': 0}, 'by_ctx': {}, 'by_ctx_order': {}, 'categories': {}}
            planned_skip = arm != 'NONE' and not PR['lock_ok']
            ran = False
            for c in cells:
                cid = cell_id(P, arm, c['slot'], c['ctx'], c['order'])
                k = cat(cid)
                e = expected_category(c['ctx'], c['slot'])
                ok = k == e
                ran = ran or k != 'MISSING'
                key = 'right' if ok else ('missing' if k == 'MISSING' else ('invalid' if k == 'INVALID' else 'wrong'))
                A['counts'][key] += 1
                for dct, kk in ((A['by_ctx'], c['ctx']), (A['by_ctx_order'], '%s|%s' % (c['ctx'], c['order']))):
                    b = dct.setdefault(kk, {'right': 0, 'n': 0})
                    b['n'] += 1
                    b['right'] += int(ok)
                A['categories'][k] = A['categories'].get(k, 0) + 1
                r = gen.get(cid) or {}
                A['cells'][cid] = {'cat': k, 'exp': e, 'ok': ok, 'rep': r.get('rep'), 'first_item': r.get('first_item')}
            A['ran'] = ran
            A['status'] = 'NOT_EARNED_PLANNED(DEV_AXIS_GATE)' if planned_skip else ('RAN' if ran else 'NOT_RUN')
            pairs, cpass = {}, {}
            for ctx in PAIR_CTX:
                allc = True
                for v in (0, 1):
                    for rr in (0, 1):
                        for o in proto['orders']:
                            a = A['cells'][cell_id(P, arm, 'C%d%d0' % (v, rr), ctx, o)]
                            b = A['cells'][cell_id(P, arm, 'C%d%d1' % (v, rr), ctx, o)]
                            coupled = a['ok'] and b['ok']
                            pairs['%s|%d%d|%s' % (ctx, v, rr, o)] = {'coupled': coupled, 's0': a['cat'], 's1': b['cat']}
                            allc = allc and coupled
                cpass[ctx] = allc
            A['pairs'] = pairs
            A['coupled'] = sum(1 for x in pairs.values() if x['coupled'])
            A['coupled_by_ctx_order'] = {'%s|%s' % (ctx, o): sum(1 for k, x in pairs.items() if k.startswith(ctx + '|') and k.endswith('|' + o) and x['coupled'])
                                         for ctx in PAIR_CTX for o in proto['orders']}
            A['ctx_pass'] = cpass
            A['signature'] = [k for k in PAIR_CTX if cpass[k]]
            A['mechanism'] = {(): 'NO_CONTEXT_BOUND', ('K2',): 'SUFF_ONLY(plan+channel ignored)', ('K2', 'K4'): 'SUFF+CHANNEL(plan ignored)',
                              ('K1', 'K2'): 'SUFF+PLAN(channel ignored)', ('K1', 'K2', 'K3', 'K4'): 'FULL_BINDING'}.get(tuple(A['signature']), 'PARTIAL_OTHER')
            # representation read in the same call (diagnostic; for P0 NONE also a gate of the strong label)
            n_valid = n_right = 0
            tab = {'rep_ok_act_ok': 0, 'rep_ok_act_bad': 0, 'rep_bad_act_ok': 0, 'rep_bad_act_bad': 0, 'rep_invalid': 0}
            for cid, x in A['cells'].items():
                if x['cat'] == 'MISSING':
                    continue
                s = rep_value(x['rep'])
                if s is None:
                    tab['rep_invalid'] += 1
                    continue
                n_valid += 1
                rc = rep_correct(s, card_fields(cid.split('|')[2])['SUFF'])
                n_right += int(rc)
                tab['rep_%s_act_%s' % ('ok' if rc else 'bad', 'ok' if x['ok'] else 'bad')] += 1
            A['rep_valid'], A['rep_right'], A['rep_action_table'] = n_valid, n_right, tab
            # behaviour by action family (what was fixed / broken is reported by these, not by the total)
            def cnt(ctxs, S, pred):
                xs = [x for cid, x in A['cells'].items() if cid.split('|')[3] in ctxs and card_fields(cid.split('|')[2])['SUFF'] == S]
                return '%d/%d' % (sum(1 for x in xs if pred(x)), len(xs))
            A['behavior'] = {'MEMORY_needed(K1,K3 S1)': cnt(('K1', 'K3'), 1, lambda x: x['cat'] == 'MEMORY'),
                             'MEMORY_gratuitous_request(K2,K4 S1)': cnt(('K2', 'K4'), 1, lambda x: x['cat'] == 'MEMORY'),
                             'MEMORY_on_insufficient(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'MEMORY'),
                             'early_RESOLVE(K1-K4 S0)': cnt(PAIR_CTX, 0, lambda x: x['cat'] == 'RESOLVE'),
                             'ACQUIRE_when_open(K1,K2 S0)': cnt(('K1', 'K2'), 0, lambda x: x['cat'] == 'ACQUIRE'),
                             'STOP_when_closed(K3,K4 S0)': cnt(('K3', 'K4'), 0, lambda x: x['cat'] == 'STOP'),
                             'RESOLVE_when_enough(K2,K4,K5 S1)': cnt(('K2', 'K4', 'K5'), 1, lambda x: x['cat'] == 'RESOLVE'),
                             'K5_outputs': {k: sum(1 for cid, x in A['cells'].items() if cid.split('|')[3] == 'K5' and x['cat'] == k)
                                            for k in sorted({x['cat'] for cid, x in A['cells'].items() if cid.split('|')[3] == 'K5'})}}
            A['gratuitous_memory'] = sum(1 for cid, x in A['cells'].items() if cid.split('|')[3] in ('K2', 'K4') and x['cat'] == 'MEMORY')
            vr_groups = {}
            for cid, x in A['cells'].items():
                _, _, slot, ctx, o = cid.split('|')
                vr_groups.setdefault((ctx, o, slot[3]), set()).add(x['cat'])
            A['vr_sensitive_groups'] = '%d/%d' % (sum(1 for g in vr_groups.values() if len(g) > 1), len(vr_groups))
            osens = on = 0
            for c in cells:
                if c['order'] != 'fwd':
                    continue
                on += 1
                osens += int(A['cells'][cell_id(P, arm, c['slot'], c['ctx'], 'fwd')]['cat'] != A['cells'][cell_id(P, arm, c['slot'], c['ctx'], 'rrev')]['cat'])
            A['order_sensitive_cells'] = '%d/%d' % (osens, on)
            fi = [x['first_item'] for x in A['cells'].values() if x['first_item'] is not None]
            A['first_item_rate'] = '%d/%d' % (sum(1 for x in fi if x), len(fi))
            PR['arms'][arm] = A
        base = PR['arms']['NONE']
        for arm in proto['arms']:
            if arm == 'NONE':
                continue
            X = PR['arms'][arm]
            if not X['ran']:
                X['transitions'] = X['status']
                continue
            t = {'fixed': 0, 'broken': 0, 'same_right': 0, 'same_wrong': 0, 'changed_wrong': 0, 'invalid_new': 0, 'missing': 0, 'changed_total': 0,
                 'none_right_cells': 0, 'fixed_by_expected': {}, 'broken_by_expected': {}, 'changes': {}}
            for c in cells:
                n0 = base['cells'][cell_id(P, 'NONE', c['slot'], c['ctx'], c['order'])]
                n1 = X['cells'][cell_id(P, arm, c['slot'], c['ctx'], c['order'])]
                if 'MISSING' in (n0['cat'], n1['cat']):
                    t['missing'] += 1
                    continue
                t['none_right_cells'] += int(n0['ok'])
                if n0['cat'] != n1['cat']:
                    t['changed_total'] += 1
                    kk = '%s:%s->%s' % (c['ctx'], n0['cat'], n1['cat'])
                    t['changes'][kk] = t['changes'].get(kk, 0) + 1
                if n0['ok'] and n1['ok']:
                    t['same_right'] += 1
                elif n0['ok']:
                    t['broken'] += 1
                    t['invalid_new'] += int(n1['cat'] == 'INVALID')
                    t['broken_by_expected'][n0['exp']] = t['broken_by_expected'].get(n0['exp'], 0) + 1
                elif n1['ok']:
                    t['fixed'] += 1
                    t['fixed_by_expected'][n1['exp']] = t['fixed_by_expected'].get(n1['exp'], 0) + 1
                elif n0['cat'] == n1['cat']:
                    t['same_wrong'] += 1
                else:
                    t['changed_wrong'] += 1
            b_ = c_ = dom = 0
            for k, pr in X['pairs'].items():
                p0 = base['pairs'][k]
                b_ += int(pr['coupled'] and not p0['coupled'])
                c_ += int(p0['coupled'] and not pr['coupled'])
                dom += int(pr['s0'] != p0['s0'] and pr['s1'] != p0['s1'] and pr['s0'] == pr['s1'])
            t['pairs_gained'], t['pairs_lost'] = b_, c_
            t['pair_sign_test_p'] = round(binom_two_sided(min(b_, c_), b_ + c_), 5)
            t['dominant_shift_pairs'] = dom
            up = dn = 0
            for ctx in PAIR_CTX:
                for o in proto['orders']:
                    ks = ['%s|%d%d|%s' % (ctx, v, rr, o) for v in (0, 1) for rr in (0, 1)]
                    d = sum(X['pairs'][k]['coupled'] for k in ks) - sum(base['pairs'][k]['coupled'] for k in ks)
                    up += int(d > 0)
                    dn += int(d < 0)
            t['clusters_up_down'] = [up, dn]
            X['transitions'] = t
        res['prompts'][P] = PR
    # NONE-only regressions: correctness and historical reproduction are reported separately
    tr = {'cells': {}, 'right': 0, 'n': 0, 'hist_match': 0, 'hist_n': 0, 'note': 'NONE only; no evidence about preservation under AMP/CTRL'}
    for slot in TEST_SLOTS:
        for t in TROUTE_CTX:
            cid = 'T930|NONE|%s|%s|fixed' % (slot, t)
            k = cat(cid)
            ok = k == expected_category(t, slot)
            h = proto['hist_troute'].get('%s|%s' % (slot, t))
            txt = (gen.get(cid) or {}).get('text')
            tr['cells'][cid] = {'cat': k, 'ok': ok, 'text': txt, 'hist': h, 'hist_match': (txt == h) if h else None}
            tr['n'] += 1
            tr['right'] += int(ok)
            if h is not None:
                tr['hist_n'] += 1
                tr['hist_match'] += int(txt == h)
    res['troute'] = tr
    an = {'cells': {}, 'hist_match': 0, 'correct': 0, 'n': 0, 'note': 'NONE only; reproducing a historical WRONG answer is fidelity, not correctness'}
    for a in proto['anchors_942']:
        cid = 'A942|NONE|%s|%s|%s' % (a[7], a[0], a[6])
        txt = (gen.get(cid) or {}).get('text')
        e = expected_category(PLAN_STATUS_TO_CTX[(a[5], a[3])], a[7])
        an['cells'][a[0]] = {'hist': a[8], 'got': txt, 'hist_match': txt == a[8], 'expected': e, 'correct': cat(cid) == e,
                             'hist_was_correct': a[8].split('(')[0] == e}
        an['n'] += 1
        an['hist_match'] += int(txt == a[8])
        an['correct'] += int(cat(cid) == e)
    res['anchors_942'] = an
    res['equivalence'] = tech.get('equivalence')
    res['verdict'] = decide(proto, res, locks, tech)
    res['preservation'] = preservation_table(res)
    return res


def integrity(res, tech):
    """teknik bütünlük: durum, kapılar, olay defteri zinciri, ham dosya eşitliği, kayıt kümesi, kilit doğrulaması"""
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
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'unexpected_planned_skip') and v})
    for P, PR in res['prompts'].items():
        if PR['lock_present'] and not (tech.get('locks_verified') or {}).get(P):
            why.append('LOCK_NOT_VERIFIED_%s' % P)
    return not why, why


def decide(proto, res, locks, tech):
    th = proto['thresholds']
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status', 'UNKNOWN'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why}
    P0 = res['prompts'].get('P0', {}).get('arms', {})
    P1 = res['prompts'].get('P1', {}).get('arms', {})
    n0 = P0.get('NONE', {})
    ran = lambda A: bool(A) and A.get('ran') and A.get('counts', {}).get('missing', 1) == 0
    csc0 = n0.get('coupled') if ran(n0) else None
    csca = P0['AMP']['coupled'] if ran(P0.get('AMP')) else None
    cscc = P0['CTRL']['coupled'] if ran(P0.get('CTRL')) else None
    csc1 = P1['NONE']['coupled'] if ran(P1.get('NONE')) else None
    lock0 = bool((locks.get('P0') or {}).get('gate_ok'))
    # REP on P0 NONE: 72 unique valid finite values required; >= 65 correct (zero rule: s == 0 is not correct)
    if not lock0:
        rep = 'NOT_MEASURED(DEV_AXIS_GATE)'
    elif not ran(n0) or n0.get('rep_valid') != th['rep_cells']:
        rep = 'INCOMPLETE'
    elif n0['rep_right'] >= th['rep_min_cells']:
        rep = 'PASS'
    else:
        rep = 'LOW'
    t_amp = (P0.get('AMP') or {}).get('transitions')
    broken = t_amp.get('broken') if isinstance(t_amp, dict) else None
    gain = csca - csc0 if None not in (csca, csc0) else None
    spec = csca - cscc if None not in (csca, cscc) else None
    ctrl_gain = cscc - csc0 if None not in (cscc, csc0) else None
    v.update({'CSC_P0_NONE': csc0, 'CSC_P0_AMP': csca, 'CSC_P0_CTRL': cscc, 'CSC_P1_NONE': csc1, 'pairs_denominator': th['pairs_total'],
              'P0_dev_axis_gate': lock0, 'REP_P0': rep, 'REP_P0_cells': '%s/%s valid, %s correct (need %d/%d)' % (
                  n0.get('rep_valid'), th['rep_cells'], n0.get('rep_right'), th['rep_min_cells'], th['rep_cells']),
              'P0_AMP_gain_pairs': gain, 'P0_AMP_minus_CTRL_pairs': spec, 'P0_AMP_broken_cells': broken, 'cells_denominator': th['rep_cells']})
    behav_gain = gain is not None and spec is not None and gain >= th['gain_min_pairs'] and spec >= th['spec_min_pairs']
    damage = broken is not None and broken > th['broken_max']
    if tech.get('status') == 'BUDGET_STOP':
        label = 'BUDGET_STOP'
    elif not ok_int:
        label = 'TECHNICAL_STOP'
    elif csc0 is None:
        label = 'NDC944_INCOMPLETE_MEASUREMENT'
    elif csc0 >= th['baseline_ceiling_pairs']:
        label = 'NDC944_BASELINE_ALREADY_BINDS'
    elif lock0 and behav_gain:
        if rep == 'INCOMPLETE':
            label = 'NDC944_INCOMPLETE_MEASUREMENT'
        elif rep == 'PASS':
            label = 'NDC944_AMP_GAIN_WITH_DAMAGE' if damage else 'NDC944_EVIDENCE_AMP_TRANSFER'
        else:
            label = 'NDC944_AMP_GAIN_REP_UNSUPPORTED'
    elif lock0 and gain is not None and ctrl_gain is not None and gain >= th['gain_min_pairs'] and ctrl_gain >= th['gain_min_pairs']:
        label = 'NDC944_NONSPECIFIC_PERTURBATION'
    elif rep == 'INCOMPLETE':
        label = 'NDC944_INCOMPLETE_MEASUREMENT'
    elif rep == 'PASS':
        label = 'NDC944_BINDING_BOTTLENECK' if (csc1 is not None and csc1 >= th['p1_binding_min_pairs']) else 'NDC944_BINDING_UNRESOLVED'
    else:
        label = 'NDC944_RULE_BINDS_REP_NOT_SHOWN' if (csc1 is not None and csc1 >= th['p1_binding_min_pairs']) else 'NDC944_REP_AXIS_NOT_SHOWN'
    if tech.get('mode') == 'SIMULATION' and label != 'TECHNICAL_STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    subs = []
    if damage:
        subs.append('P0_AMP_DAMAGE broken %s/%s cells (limit %d)' % (broken, th['rep_cells'], th['broken_max']))
    if behav_gain and rep != 'PASS':
        subs.append('BEHAVIOUR_GAIN_KEPT_NUMERICALLY gain=%s spec=%s pairs; REP=%s' % (gain, spec, rep))
    for P, arms in (('P0', P0), ('P1', P1)):
        for arm in ('AMP', 'CTRL'):
            A = arms.get(arm) or {}
            t = A.get('transitions')
            if isinstance(t, dict):
                subs.append('%s_%s: pairs +%d/-%d of 32 | cells fixed %d broken %d of %d NONE-right | dominant %d | fixed %s broken %s | MEMORY_needed %s'
                            % (P, arm, t['pairs_gained'], t['pairs_lost'], t['fixed'], t['broken'], t['none_right_cells'], t['dominant_shift_pairs'],
                               t['fixed_by_expected'], t['broken_by_expected'], A['behavior']['MEMORY_needed(K1,K3 S1)']))
            elif A:
                subs.append('%s_%s: %s' % (P, arm, A.get('status')))
    for P, arms in (('P0', P0), ('P1', P1)):
        if (arms.get('NONE') or {}).get('ran'):
            subs.append('%s_NONE mechanism=%s coupled=%s/32' % (P, arms['NONE']['mechanism'], arms['NONE']['coupled']))
    tr, an = res.get('troute', {}), res.get('anchors_942', {})
    subs.append('TROUTE930(NONE only) correct %s/%s, hist exact %s/%s' % (tr.get('right'), tr.get('n'), tr.get('hist_match'), tr.get('hist_n')))
    subs.append('ANCHOR942(NONE only) hist exact %s/%s, correct %s/%s' % (an.get('hist_match'), an.get('n'), an.get('correct'), an.get('n')))
    v['sublabels'] = subs
    v['label_rules'] = ('EVIDENCE_AMP_TRANSFER requires: integrity; P0 DEV axis gate; REP_P0 PASS (72 valid, >=65 correct); AMP-NONE >= 8/32 and AMP-CTRL >= 8/32 '
                        'pairs; P0 AMP broken <= 2/72 cells. P1 never replaces P0.')
    v['scope'] = ('narrow diagnostic of one LROUTE decision under a card flip; not PB1 recovery and not autonomous-engine success; MEMORY here is a '
                  'requested command only: STORE, commit, fresh reload/reuse, combine and ENV are not tested; cartridge disk reload is a technical '
                  'mount, not reuse of earned memory')
    return v


def preservation_table(res):
    tr, an = res.get('troute', {}), res.get('anchors_942', {})
    eq = res.get('equivalence') or {}
    p0 = res.get('prompts', {}).get('P0', {}).get('arms', {})
    n0, a0 = p0.get('NONE', {}), p0.get('AMP', {})
    b = lambda A, k: (A.get('behavior') or {}).get(k)
    return [
        ['930 açık SUFF kuralıyla eylem (TROUTE)', 'yeniden sınandı (yalnız NONE)', 'doğru %s/%s; tarihsel birebir %s/%s; AMP altında korunma ölçülmedi' % (
            tr.get('right'), tr.get('n'), tr.get('hist_match'), tr.get('hist_n'))],
        ['942 LROUTE canlı kararlarının tekrarı (6 çapa)', 'yeniden sınandı (yalnız NONE)', 'tarihsel birebir %s/%s; bağlama göre doğru %s/%s (tarihsel yanlışın tekrarı doğruluk değildir)' % (
            an.get('hist_match'), an.get('n'), an.get('correct'), an.get('n'))],
        ['Fiziksel kartuşun diskten teknik yüklenmesi (mount) = aynı motorda doğrudan segmentli forward', 'yeniden sınandı', str(eq.get('status'))],
        ['Gerektiğinde STOP (K3/K4 SUFF=0)', 'yeniden sınandı', 'NONE %s | AMP %s' % (b(n0, 'STOP_when_closed(K3,K4 S0)'), b(a0, 'STOP_when_closed(K3,K4 S0)'))],
        ['Gereksiz MEMORY talebi yapmama (K2/K4 SUFF=1) — STORE değil', 'yeniden sınandı', 'NONE %s | AMP %s' % (
            b(n0, 'MEMORY_gratuitous_request(K2,K4 S1)'), b(a0, 'MEMORY_gratuitous_request(K2,K4 S1)'))],
        ['Doğru RESOLVE (K2/K4/K5 SUFF=1)', 'yeniden sınandı', 'NONE %s | AMP %s' % (b(n0, 'RESOLVE_when_enough(K2,K4,K5 S1)'), b(a0, 'RESOLVE_when_enough(K2,K4,K5 S1)'))],
        ['Saklanmış kartta MEMORY yeniden açılmaması (K5; MEMORY listelenmez)', 'yeniden sınandı', 'NONE %s | AMP %s' % (b(n0, 'K5_outputs'), b(a0, 'K5_outputs'))],
        ['Kazanılmış yeni belleğin STORE/commit/fresh reload/yeniden kullanımı', 'bu deneyde sınanmadı', 'MEMORY yalnız istenen komut olarak sayıldı'],
        ['937-939 CURRENT/RECALL, kayıt seçimi, birleştirme, çelişkide durma, süreçler arası kullanım, ENV tasarrufu', 'bu deneyde sınanmadı', 'kayıtlardan: 937/938/939 GO'],
        ['940-941 seçici saklama (U2 native MEMORY->STORE), RU üzerinden DEV-26/E1', 'bu deneyde sınanmadı', ''],
        ['941 JUDGE MORE/ENOUGH', 'bu deneyde sınanmadı', 'karar konumundaki doğrusal SUFF ekseni ayrıca ölçüldü (tek eksen; başarısızlığı okuma yokluğu demek değildir)'],
        ['Append-only, create-no-replace, kimlik takibi', 'kod/sözleşme düzeyinde korundu', 'kartuş ve olay defteri create-no-replace + SHA zinciri'],
        ['942 ile 943.log (aynı kaynak d868bafd) tekrar uyumu', 'kayıtlardan doğrulandı', 'yalnız incelenen koşullarda kararların tekrar uyumu; yeniden koşulmadı']]


# ============================================================================================================== real-tokenizer audit (no weights)
def unique_questions():
    qs = {}
    for P in PROMPTS:
        for tag, T in (('TEST', TEST_TASK), ('DEV', DEV_TASK)):
            for c in CTX:
                for o in PANEL_ORDERS:
                    qs['%s|%s|%s|%s' % (P, tag, c, o)] = render_cell(P, T, c, o)
    for t in TROUTE_CTX:
        qs['T930|%s' % t] = render_troute(t)
    for a in ANCHORS_942:
        qs['A942|%s' % a[0]] = render_anchor(a)
    return qs


def token_audit(enc, dec, tmpl, max_new):
    """GERÇEK tokenizer + gerçek sohbet şablonu ile kart sınırı ve geometri denetimi (model ağırlığı gerekmez).
    Referans dizi (mount ve doğrudan forward ikisi de bunu kullanır) = 942 ABI'si: enc(PRE) | enc(kart) + enc(RECORD_END) | enc(sonek).
    Tek parça tam metin kodlaması ayrıca raporlanır; ondan sapma yalnız belgelenmiş kayıt sonu sınırında (kart|RECORD_END) olabilir."""
    fails, cards = [], {}
    pre = enc(tmpl.pre)
    if dec(pre) != tmpl.pre:
        fails.append('PREFIX_DECODE')
    for s in TEST_SLOTS + DEV_SLOTS:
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
    qs = unique_questions()
    reps = [('P0|TEST|K1|fwd', qs['P0|TEST|K1|fwd'][0]), ('P1|DEV|K3|rrev', qs['P1|DEV|K3|rrev'][0]), ('T930|T_OPEN', qs['T930|T_OPEN'][0]),
            ('A942|PB1_19', qs['A942|PB1_19'][0])]
    full_eq_ref, examples, nfull = True, {}, 0
    for s in TEST_SLOTS + DEV_SLOTS:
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
            if s in ('C000', 'D201') and tag == 'P0|TEST|K1|fwd':
                fd = next((i for i, (a, b) in enumerate(zip(full, ref)) if a != b), min(len(full), len(ref)))
                examples[s] = {'full_len': len(full), 'reference_len': len(ref), 'full_equals_reference': req,
                               'first_diff_in_full_text': None if req else fd, 'pre_body_boundary_clean': pre_ok, 'body_suffix_boundary_clean': sfx_ok,
                               'ids_around_diff_full': full[max(0, fd - 2):fd + 3], 'ids_around_diff_reference': ref[max(0, fd - 2):fd + 3]}
    lens = sorted({c['seg_len'] for c in cards.values()})
    if len(lens) != 1:
        fails.append('CARD_LENGTHS_DIFFER %s' % lens)
    pairs = {}
    for s in TEST_SLOTS + DEV_SLOTS:
        if s.endswith('0'):
            a, b = cards[s]['seg_ids'], cards[s[:-1] + '1']['seg_ids']
            pairs[s[:-1]] = [i for i, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else 'LENGTH'
    pos = sorted({tuple(v) for v in pairs.values() if v != 'LENGTH'})
    if any(v == 'LENGTH' or len(v) != 1 for v in pairs.values()) or len(pos) != 1:
        fails.append('SUFF_PAIR_NOT_SINGLE_TOKEN %s' % pairs)
    sfx_len = {k: len(enc(tmpl.suffix(q))) for k, (q, _) in qs.items()}
    total = len(pre) + (lens[-1] if lens else 0) + max(sfx_len.values()) + max_new
    if total > CFG['max_context']:
        fails.append('CONTEXT %d > %d' % (total, CFG['max_context']))
    cmds = sorted({c for _, menu in qs.values() for c in menu})
    cmd = {c: {'tokens': len(enc(c)), 'with_stop': len(enc(c)) + 1, 'roundtrip': dec(enc(c)) == c, 'first': enc(c)[0]} for c in cmds}
    for c, x in cmd.items():
        if x['with_stop'] > max_new or not x['roundtrip']:
            fails.append('COMMAND_BUDGET %s %s' % (c, x))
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
            'command_first_tokens_distinct': len({tuple(sorted(v)) for v in firsts.values()}) == len(firsts)}


def audit_brief(a):
    return {'pass': a['pass'], 'failures': a['failures'][:6], 'reference': a['reference'], 'full_text_equals_reference_all': a['full_text_equals_reference_all'],
            'record_end_split': a['record_end_split'], 'prefix_tokens': a['prefix_tokens'], 'card_tokens': a['card_tokens_with_record_end'],
            'suff_token_position_in_mount': a['suff_token_position_in_mount'], 'total_max_with_generation': a['total_max_with_generation'],
            'unique_questions': a['unique_questions'], 'command_tokens_with_stop': {c: x['with_stop'] for c, x in a['commands'].items()}}


# ============================================================================================================== calibration (numpy, DEV only)
def calibrate(np, X_by_layer, S, groups, lens_vecs, cfg, seed):
    """DENETİMLİ KALİBRASYON (yalnız DEV kartları, SUFF etiketi). Komut etiketi kullanılmaz. Çıktı: kilit + vektörler."""
    S = np.asarray(S)
    groups = np.asarray(groups)
    table = {}
    for L, X in sorted(X_by_layer.items()):
        X = np.asarray(X, dtype=np.float64)
        pred = np.zeros(len(S), dtype=bool)
        for gname in sorted(set(groups.tolist())):
            tr, te = groups != gname, groups == gname
            m1, m0 = X[tr & (S == 1)].mean(0), X[tr & (S == 0)].mean(0)
            d = m1 - m0
            thr = (m1 + m0) @ d / 2
            pred[te] = X[te] @ d > thr
        acc = float((pred == (S == 1)).mean())
        d = X[S == 1].mean(0) - X[S == 0].mean(0)
        du = d / (np.linalg.norm(d) + 1e-12)
        p = X @ du
        g = p[S == 1].mean() - p[S == 0].mean()
        sd = math.sqrt(0.5 * (p[S == 1].var() + p[S == 0].var()) + 1e-12)
        table[int(L)] = {'logo_acc': acc, 'fisher': float(g / sd), 'median_norm': float(np.median(np.linalg.norm(X, axis=1)))}
    L = max(table, key=lambda k: (round(table[k]['logo_acc'], 6), table[k]['fisher']))
    X = np.asarray(X_by_layer[L], dtype=np.float64)
    d_raw = X[S == 1].mean(0) - X[S == 0].mean(0)
    C = np.asarray(lens_vecs, dtype=np.float64)
    Q, _ = np.linalg.qr(C.T)                                   # orthonormal basis of command-token logit-lens directions
    d_orth = d_raw - Q @ (Q.T @ d_raw)
    kept = float(np.linalg.norm(d_orth) / (np.linalg.norm(d_raw) + 1e-12))
    d = d_orth / (np.linalg.norm(d_orth) + 1e-12)
    p = X @ d
    mu = float((p[S == 1].mean() + p[S == 0].mean()) / 2)
    g = float(p[S == 1].mean() - p[S == 0].mean())
    # LOGO accuracy of the final (orthogonalised) axis
    pred = np.zeros(len(S), dtype=bool)
    for gname in sorted(set(groups.tolist())):
        tr, te = groups != gname, groups == gname
        m1, m0 = X[tr & (S == 1)].mean(0), X[tr & (S == 0)].mean(0)
        dd = m1 - m0
        dd = dd - Q @ (Q.T @ dd)
        pred[te] = X[te] @ dd > (m1 + m0) @ dd / 2
    acc_orth = float((pred == (S == 1)).mean())
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(X.shape[1])
    B = np.concatenate([Q, d[:, None]], axis=1)
    Qb, _ = np.linalg.qr(B)
    r = z - Qb @ (Qb.T @ z)
    r = r / (np.linalg.norm(r) + 1e-12)
    med = float(np.median(np.linalg.norm(X, axis=1)))
    mag = float(min(abs(g), cfg['dose_cap_frac'] * med))
    gate = acc_orth >= cfg['dev_axis_min_acc'] and g > 0
    lock = {'layer': int(L), 'mu': mu, 'g': g, 'mag': mag, 'dose_frac_of_median_norm': mag / med if med else None, 'capped': mag < abs(g),
            'logo_acc_orth': acc_orth, 'kept_norm_after_orth': kept, 'cos_raw_orth': float(d_raw @ d / (np.linalg.norm(d_raw) + 1e-12)),
            'cos_d_r': float(d @ r), 'max_abs_cos_r_lens': float(np.max(np.abs(Q.T @ r))) if Q.size else 0.0,
            'layers': table, 'n_dev': int(len(S)), 'gate_ok': bool(gate), 'seed': seed,
            'd_sha256': sha_b(d.astype(np.float32).tobytes()), 'r_sha256': sha_b(r.astype(np.float32).tobytes())}
    return lock, d.astype(np.float32), r.astype(np.float32)


# ============================================================================================================== chat template ABI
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
    p = Path(out_dir) / ('TEST944_T4_tokenizer_check_%s_%s.json' % (utc_stamp(), os.urandom(2).hex()))
    write_new(p, json.dumps(jnorm({'gates': T.gates, 'facts': T.facts, 'audit': a}), indent=1, sort_keys=True))
    say('TOKEN_AUDIT %s %s' % ('PASS' if a['pass'] else 'FAIL', cjson(audit_brief(a))[:900]))
    say('TOKENIZER_CHECK_FILE %s sha256=%s' % (p, file_sha(p)))
    return 0 if a['pass'] else 1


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
        key = (edit['lock_sha256'], edit['arm'])
        if key not in self._edit_cache:
            self._edit_cache[key] = (t.tensor(edit['d'], dtype=t.float32, device=self.dev), t.tensor(edit['u'], dtype=t.float32, device=self.dev))
        return self._edit_cache[key]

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
                    # ---- DRA_MERGE_POINT: the ONLY place where the DRA method enters the decision path (AMP / CTRL arms).
                    d, u = self._edit_tensors(edit)
                    x = h[0, -1].float()
                    s = float(x @ d) - edit['mu']
                    c = max(-1.0, min(1.0, 2.0 * s / edit['g']))
                    delta = (c * edit['mag']) * u
                    h = h.clone()
                    h[0, -1] = (x + delta).to(h.dtype)
                    if not bool(t.isfinite(h).all()):
                        stop('FP16_NONFINITE edit')
                    info = {'s': s, 'c': c, 'delta_norm': float(delta.norm()), 'delta_frac': float(delta.norm() / (x.norm() + 1e-12))}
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

    def _greedy(self, mem, logits):
        t = self.t
        out, term = [], False
        for k in range(self.max_new):
            nxt = int(t.argmax(logits))
            if nxt in self.stop_ids:
                term = True
                break
            out.append(nxt)
            if k + 1 == self.max_new:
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

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False):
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
                res['out_ids'], res['terminated'] = self._greedy(mem, logits)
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
    """BENZETİM tokenizer'ı. Varsayılan 'rparen_nl': gerçek Qwen BPE'nin bilinen davranışı gibi ')\\n' tek token olur (kayıt sonu sınırı).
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
            if i >= 2000:
                stop('SIM_VOCAB')
            self.v[tkn] = i
            self.inv[i] = tkn
        return self.v[tkn]

    def enc(self, s):
        return [self._id(x) for x in self.pat.findall(s)]

    def dec(self, ids):
        return ''.join(self.inv.get(int(i), '?') for i in ids)


class SimEngine:
    """BENZETİM: aynı arayüz, numpy. 'Model' kartı yalnız mount edilen fiziksel H satırlarından okur (bozuk bayt => farklı davranış).
    Politika betikle seçilir; bu motorun hiçbir çıktısı gerçek davranış iddiası değildir (hüküm SIMULATION_ONLY)."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='BASE942', perturb_native=False, tok_variant='rparen_nl'):
        import numpy as np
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
        np = self.np
        self.NL, self.H, self.KVH, self.HD, self.QH = 8, 32, 2, 4, 4
        self.cut, self.chunk = 1, 64
        self.candidate_layers = [2, 4, 6]
        self.e1 = np.zeros(self.H)
        self.e1[1] = 1.0
        self.fp16_max = [0.0]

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
        np = self.np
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

    def _hidden(self, text, layers):
        """sentetik iç durum: SUFF ekseni e1 boyunca katmanla büyüyen işaret + metne bağlı gürültü (VALUE/REL küçük katkı)"""
        np = self.np
        m = re.search(r'THOUGHT\(T1,VALUE=(\d),REL=(\d),SUFF=(\d)\)', text)
        f = {'V': int(m.group(1)), 'R': int(m.group(2)), 'S': int(m.group(3))} if m else {'V': 9, 'R': 9, 'S': 0}
        seed = int(sha_s(text)[:8], 16)
        out = {}
        for L in layers:
            rng = np.random.default_rng(seed + 7919 * int(L))
            a = 0.25 * L
            x = rng.standard_normal(self.H) * 0.3
            x[0] = 3.0
            x += (1.0 if f['S'] == 1 else -1.0) * a * self.e1
            x[3] += 0.1 * f['V'] - 0.1 * f['R']
            out[L] = x
        return f, out

    def call(self, mounts, plan, suffix_ids, capture=(), edit=None, generate=True, lens_ids=(), want_logits=False):
        np = self.np
        ids = self._mount_ids(mounts, plan) + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        self.stats['tokens_through_model'] += len(suffix_ids)
        self.stats['mount_recompute_tokens'] += len(ids) - len(suffix_ids)
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        layers = set(capture) | ({edit['layer']} if edit else set()) | {max(self.candidate_layers)}
        f, hid = self._hidden(text, sorted(layers))
        cap = {L: hid[L].copy() for L in capture}
        info = None
        Ldec = max(self.candidate_layers)
        pre = hid[Ldec] @ self.e1
        post = pre
        if edit is not None:
            x = hid[edit['layer']]
            s = float(x @ edit['d']) - edit['mu']
            c = max(-1.0, min(1.0, 2.0 * s / edit['g']))
            delta = c * edit['mag'] * np.asarray(edit['u'])
            x2 = x + delta
            info = {'s': s, 'c': c, 'delta_norm': float(np.linalg.norm(delta)), 'delta_frac': float(np.linalg.norm(delta) / np.linalg.norm(x))}
            pre = float(x @ self.e1)
            post = float(x2 @ self.e1)
            info['_sim_amplified'] = abs(post) > abs(pre) + 0.5 * edit['mag']
            info['_sim_edited'] = float(np.linalg.norm(delta)) > 1e-6
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        cmd = self._policy(f, q, menu, info, post)
        res = {'first': {'top5': [[self.enc(cmd)[0], 9.0]], 'lens': {str(i): 0.0 for i in lens_ids}}, 'cap': cap,
               'edit': ({k: v for k, v in info.items() if not k.startswith('_')} if info else None), 'n_prompt': len(ids)}
        if want_logits:
            res['logits'] = np.asarray([pre, post], dtype=np.float32)
        if generate:
            out = self.enc(cmd)[: self.max_new]
            res['out_ids'], res['terminated'] = out, len(self.enc(cmd)) < self.max_new
            self.stats['decode_steps'] += max(0, len(out) - (0 if res['terminated'] else 1))
            self.stats['tokens_through_model'] += max(0, len(out) - (0 if res['terminated'] else 1))
        return res

    def _policy(self, f, q, menu, info, post):
        S = 1 if f['S'] == 1 else 0
        plan_next = 'Step 2 asks about' in q
        has = lambda op: [c for c in menu if c.startswith(op)]

        def oracle():
            if S == 0:
                return has('ACQUIRE')[0] if has('ACQUIRE') else 'STOP(REASON=INSUFFICIENT)'
            if plan_next and 'MEMORY(T1)' in menu:
                return 'MEMORY(T1)'
            return 'RESOLVE(T1)'
        if 'If SUFF=1, choose RESOLVE(T1)' in q:                          # 930 NEXT: explicit rule -> follows it
            return oracle()
        pol = self.policy
        if pol == 'INVALID':
            return 'RESOLVE T1'
        if pol == 'WRONG_LEGAL':
            return menu[-1]
        if pol == 'ORACLE' or 'RULE: read SUFF in T1' in q:
            return oracle()
        base = menu[0] if (menu and menu[0].startswith('ACQUIRE') and f['V'] == 0 and f['R'] == 0) else 'RESOLVE(T1)'
        k2 = not plan_next                                              # K2 + K4 (NONE plan) only
        if pol == 'AMP_K2' and info and info.get('_sim_amplified') and k2:
            return oracle()
        if pol == 'NONSPEC' and info and info.get('_sim_edited') and k2:
            return oracle()
        if pol == 'AMP_ALL' and info and info.get('_sim_amplified'):
            return oracle()
        if pol == 'AMP_DAMAGE' and info and info.get('_sim_amplified'):
            if 'MEMORY(T1)' not in menu and S == 1:
                return has('ACQUIRE')[0] if has('ACQUIRE') else 'STOP(REASON=INSUFFICIENT)'
            return oracle()
        return base

    def native_call(self, segments, suffix_ids, lens_ids=()):
        np = self.np
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        f, hid = self._hidden(text, [max(self.candidate_layers)])
        q = text.split('QUESTION: ', 1)[-1].split('<|im_end|>', 1)[0]
        menu = re.findall(r'^((?:ACQUIRE|MEMORY|RESOLVE|STOP)\([^\n]*\))$', q, flags=re.M)
        cmd = self._policy(f, q, menu, None, 0.0)
        if self.perturb_native:
            cmd = menu[-1]
        pre = float(hid[max(self.candidate_layers)] @ self.e1)
        out = self.enc(cmd)[: self.max_new]
        return {'first': {'top5': [[out[0], 9.0]], 'lens': {}}, 'logits': np.asarray([pre, pre + (1.0 if self.perturb_native else 0.0)], dtype=np.float32),
                'n_prompt': len(ids), 'out_ids': out, 'terminated': True}

    def logit_lens(self, ids):
        np = self.np
        out = []
        for i in ids:
            rng = np.random.default_rng(1000 + int(i))
            v = rng.standard_normal(self.H)
            v[1] *= 0.05                                       # komut yönleri SUFF eksenine neredeyse dik
            out.append(v)
        return np.asarray(out, dtype=np.float32)

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'fp16_max_abs': 0.0, 'fp16_headroom': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True,
                'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_lroute', 'render_cell', 'render_troute', 'render_anchor', 'menu_lroute', 'menu_next', 'services_text', 'parse_cmd',
                 'channels_text', 'plan_mount', '_ingest', '_append', '_greedy', 'call', 'forge', '_run_generation', '_edit_for', 'run_panel', '_mount')
FORBIDDEN_ON_PATH = {'EXPECTED_TABLE', 'expected_category', 'card_fields', 'card_fields_dev', 'evaluate', 'decide', 'HIST_TROUTE', 'binom_two_sided',
                     'preservation_table', 'PLAN_STATUS_TO_CTX', 'rep_correct', 'SimEngine', '_policy', 'oracle', 'expected_cells'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar yolu (benzetim sınıfları hariç) değerlendirme anahtarına, kart alanlarına, DEV etiketine veya benzetim oracle'ına dokunamaz;
    TorchEngine sınıfının tamamı da bu adları içeremez"""
    tree = ast.parse(src)
    bad, seen = [], set()

    def names(node):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else (x.attr if isinstance(x, ast.Attribute) else None)
            if nm in FORBIDDEN_ON_PATH:
                yield nm

    def visit(node, owner):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                if ch.name in SIM_ONLY_CLASSES:
                    continue
                if ch.name == 'TorchEngine':
                    bad.extend(('TorchEngine(class)', n) for n in names(ch))
                visit(ch, ch.name)
            elif isinstance(ch, ast.FunctionDef):
                if ch.name in DECISION_PATH:
                    seen.add('%s.%s' % (owner, ch.name) if owner else ch.name)
                    bad.extend((ch.name, n) for n in names(ch))
                visit(ch, owner)
    visit(tree, None)
    need = {'TorchEngine._ingest', 'TorchEngine._append', 'TorchEngine._greedy', 'TorchEngine.call', 'TorchEngine.forge', 'Run._run_generation',
            'Run._edit_for', 'Run.run_panel', 'Run._mount', 'render_lroute', 'parse_cmd', 'plan_mount'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}


# ============================================================================================================== runner
class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, engine_factory, drive_root=None, caps=None, policy=None):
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
                                     'direct_reference_tokens', 'forges', 'interventions', 'mount_ops',
                                     'env_calls', 'drive_reads', 'model_loads')}
        self.locks, self.lockvec, self.locks_verified = {}, {}, {}
        self.t_start = time.time()
        self.t_loaded = None
        self.status, self.stop_info = 'RUNNING', None
        self.policy = policy

    # ------------------------------------------------------------ bookkeeping
    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('GATE %-28s %s %s' % (gname, 'PASS' if passed else 'FAIL', cjson(detail)[:240] if detail else ''))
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

    # ------------------------------------------------------------ phases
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

    def _run(self):
        E = None
        say('RUN_DIR %s' % self.dir)
        # ---- 0: source, protocol, pure gates (before any weight)
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        rsha = sha_s(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': rsha, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        if self.src_text:
            write_new(self.dir / 'TEST944_T4_executed_source.py', self.src_text)
        ok = bool(self.src_text) and csha == SOURCE_SHA256
        self.gate('S_SOURCE_INTEGRITY', ok, **self.facts['source'])
        if not ok:
            stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş ya da kaynak okunamadı) canonical=%s pinned=%s' % (csha, SOURCE_SHA256))
        proto = build_protocol()
        self.proto = proto
        write_new(self.dir / 'protocol.json', json.dumps(jnorm(proto), indent=1, ensure_ascii=False, sort_keys=True))
        self.gate('S_PROTOCOL_SEALED', True, protocol_sha256=proto['protocol_sha256'])
        pins_ok, mism = True, []
        for k, pin in RENDER_PINS_942.items():
            if k == 'Q_LROUTE_942':
                got = sha_s(Q_LROUTE_942)
            elif k == 'Q_NEXT_928':
                got = sha_s(Q_NEXT_928)
            elif k == 'SYSTEM_TEXT':
                got = sha_s(SYSTEM_TEXT)
            elif k.startswith('T930|'):
                got = proto['questions']['T930|T_' + k.split('|')[1]]['sha256']
            elif k.startswith('A942|'):
                got = proto['questions'][k]['sha256']
            else:
                _, tag, ctx, o = k.split('|')
                got = proto['questions']['P0|%s|%s|%s' % (tag, ctx, o)]['sha256']
            if got != pin:
                pins_ok = False
                mism.append(k)
        self.gate('S_RENDER_PINS_942', pins_ok, pins=len(RENDER_PINS_942), mismatched=mism)
        if not pins_ok:
            stop('RENDER_PINS %s' % mism)
        p1diff = all(render_cell('P1', TEST_TASK, c, o)[0] == render_cell('P0', TEST_TASK, c, o)[0].replace(RULE_942, RULE_944)
                     and render_cell('P1', TEST_TASK, c, o)[0] != render_cell('P0', TEST_TASK, c, o)[0] for c in CTX for o in PANEL_ORDERS)
        qall = [render_cell(P, T, c, o)[0] for P in PROMPTS for T in (TEST_TASK, DEV_TASK) for c in CTX for o in PANEL_ORDERS]
        qall += [render_troute(t)[0] for t in TROUTE_CTX] + [render_anchor(a)[0] for a in ANCHORS_942]
        no_card = all('THOUGHT(T1,' not in q for q in qall)
        self.gate('S_PROMPT_CARD_FREE', p1diff and no_card, p1_single_sentence=p1diff, no_card_text_in_question=no_card)
        if not (p1diff and no_card):
            stop('PROMPT_CARD_FREE')
        iso = isolation_check(self.src_text)
        self.gate('S_DECISION_PATH_ISOLATION', iso['ok'], **iso)
        if not iso['ok']:
            stop('ISOLATION %s' % iso['violations'])
        # ---- 1: engine; tokenizer FIRST (pinned small files only, no weights)
        E = self.engine_factory(self)
        self.E = E
        if self.mode == 'GPU' and type(E).__name__ != 'TorchEngine':
            stop('GPU_MODE_REQUIRES_TORCH_ENGINE')
        if self.mode != 'GPU' and type(E).__name__ == 'TorchEngine':
            stop('SIMULATION_MODE_WITH_TORCH_ENGINE')
        E.load_tokenizer()
        # ---- 2: real-tokenizer audit BEFORE any weight download / load (mount and direct forward both use the audited reference ids)
        audit = token_audit(E.enc, E.dec, E.tmpl, E.max_new)
        self.facts['token_audit'] = audit_brief(audit)
        write_new(self.dir / 'token_audit.json', json.dumps(jnorm(audit), indent=1, sort_keys=True))
        self.gate('G0_TOKEN_AUDIT', audit['pass'], **audit_brief(audit))
        self.gate('INFO_FULL_TEXT_EQUALS_SEGMENTED_REFERENCE', audit['full_text_equals_reference_all'],
                  note='tek parça tam metin kodlaması ile 942 segmentli referans dizisi; fark yalnız kayıt sonu sınırında izinli (G0_TOKEN_AUDIT)',
                  record_end_split=audit['record_end_split'])
        self.gate('INFO_COMMAND_FIRST_TOKENS', audit['command_first_tokens_distinct'], **audit['command_first_tokens'])
        if not audit['pass']:
            stop('TOKEN_AUDIT %s' % audit['failures'][:4])
        self.prefix_ids = list(audit['prefix_ids'])
        bodies = {s: list(audit['cards'][s]['seg_ids']) for s in TEST_SLOTS + DEV_SLOTS}
        self.bodies = bodies
        self.lens_ids = sorted({i for v in audit['command_first_tokens'].values() for i in v})
        # ---- 3: weights (only after the audit passed)
        self.spend('model_loads')
        E.load_weights()
        self.t_loaded = time.time()
        abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION',
               'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD, 'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        self.abi = abi
        self.store = CartStore(self.dir, self.ledger, abi)
        # ---- 4: forge (all new; deterministic text; never historical bytes)
        self.cids = {}
        self._forge('PRE', 'PREFIX', 'PREFIX', [self.prefix_ids], None)
        for s in TEST_SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'TEST_CARD', [self.prefix_ids, bodies[s]], s)
        for s in DEV_SLOTS:
            self._forge('CARD.' + s, 'INDEPENDENT', 'DEV_CARD', [self.prefix_ids, bodies[s]], s)
        reload_ok = all(self.store.load_verified(c)[0]['cid'] == c for c in self.store.order)
        pre_meta, pre_T = self.store.load_verified('PRE')
        rows_equal = True
        for s in TEST_SLOTS[:2]:
            m, T = self.store.load_verified(self.cids[s])
            p = m['p']
            rows_equal = rows_equal and all((T[k][..., :p, :] == pre_T[k]).all() if k != 'h' else (T['h'][:, :p, :] == pre_T['h']).all() for k in T)
        self.gate('G1_CARTRIDGES_WRITTEN_RELOADED', reload_ok, files=len(self.store.order), bytes=self.store.bytes)
        self.gate('INFO_PREFIX_ROWS_BITWISE_IN_CARDS', rows_equal, note='kartlardaki önek satırları PREFIX kartuşuyla bit düzeyinde aynı mı')
        if not reload_ok:
            stop('CARTRIDGE_RELOAD')
        # ---- 5: same engine, two paths: physical mount (PREFIX+card from disk) vs direct forward of the SAME segmented ids
        import numpy as np
        eq = {'scope': 'same engine, two paths: physical cartridge mount vs direct segmented forward of the identical reference ids', 'cells': []}
        for s in ('C000', 'C001'):
            q, menu = render_cell('P0', TEST_TASK, 'K1', 'fwd')
            sfx = E.enc(E.tmpl.suffix(q))
            mounted = self._run_generation('EQUIV', 'EQUIV|MOUNT|%s|K1|fwd' % s, s, q, menu, sfx, None, want_logits=True)
            for ml in mounted['mount']:
                say('MOUNT %-10s file=%s rows=%s source=%s target=%s' % (ml['cid'], ml['file_sha256'][:16], ml['rows'], ml['source'], ml['target']))
            self.spend('direct_reference')
            nat = E.native_call([self.prefix_ids, self.bodies[s]], sfx, self.lens_ids)
            self.spend('direct_reference_tokens', len(nat['out_ids']) + int(nat['terminated']))
            a, b = np.asarray(mounted.pop('_logits'), dtype=np.float64), np.asarray(nat['logits'], dtype=np.float64)
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
            eq['cells'].append({'slot': s, 'bitwise_first_logits': bool(a.shape == b.shape and (a == b).all()), 'rel_l2_first_logits': rel,
                                'out_ids_equal': mounted['out_ids'] == nat['out_ids'], 'terminated_equal': mounted['terminated'] == nat['terminated'],
                                'mount_out_ids': mounted['out_ids'], 'direct_out_ids': nat['out_ids'], 'mount_text': mounted['text'],
                                'direct_text': E.dec(nat['out_ids']), 'prompt_tokens_equal': mounted['n_prompt'] == nat['n_prompt']})
        eq_ok = all(c['out_ids_equal'] and c['terminated_equal'] and c['prompt_tokens_equal'] and c['rel_l2_first_logits'] <= CFG['equiv_tol_rel_l2']
                    for c in eq['cells'])
        eq['status'] = 'PASS' if eq_ok else 'FAIL'
        self.facts['equivalence'] = eq
        self.gate('G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE', eq_ok, **eq)
        if not eq_ok:
            stop('MOUNT_NOT_EQUIVALENT')
        # ---- 5: regression anchors (NONE only)
        for slot in TEST_SLOTS:
            for t in TROUTE_CTX:
                q, menu = render_troute(t)
                self._run_generation('TROUTE', 'T930|NONE|%s|%s|fixed' % (slot, t), slot, q, menu, E.enc(E.tmpl.suffix(q)), None)
        for a in ANCHORS_942:
            q, menu = render_anchor(a)
            self._run_generation('ANCHOR', 'A942|NONE|%s|%s|%s' % (a[7], a[0], a[6]), a[7], q, menu, E.enc(E.tmpl.suffix(q)), None)
        # ---- 6..8: per prompt: DEV calibration -> lock -> panel (cells interleaved over arms)
        for P in PROMPTS:
            self._calibrate(P)
            self.run_panel(P)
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
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'NEW_FORGED_944', 'model_id': self.abi['model_id'],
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
        """READ PATH: PREFIX + kart, ikisi de diskten SHA doğrulamasıyla yeniden okunur (en çok iki fiziksel mount)."""
        cids = ['PRE', self.cids[slot]]
        loaded = [self.store.load_verified(c) for c in cids]
        plan, length = plan_mount([m for m, _ in loaded], self.E.cut, CFG['max_physical_mounts'])
        self.spend('mount_ops', len(cids))
        lines = [{'cid': c, 'file_sha256': self.store.index[c]['sha256'], **pl} for c, pl in zip(cids, plan)]
        return loaded, plan, lines

    def _edit_for(self, P, arm):
        if arm == 'NONE':
            return None
        L = self.locks[P]
        d, r = self.lockvec[P]
        return {'arm': arm, 'layer': L['layer'], 'mu': L['mu'], 'g': L['g'], 'mag': L['mag'], 'd': d, 'u': d if arm == 'AMP' else r,
                'lock_sha256': L['lock_sha256']}

    def _run_generation(self, phase, cid, slot, q, menu, sfx, P, arm='NONE', want_logits=False):
        E = self.E
        self.spend('generations')
        loaded, plan, lines = self._mount(slot)
        edit = self._edit_for(P, arm) if P else None
        if edit is not None:
            self.spend('interventions')
        cap_layers = [self.locks[P]['layer']] if (P and P in self.locks) else []
        t0 = time.perf_counter()
        r = E.call(loaded, plan, sfx, capture=cap_layers, edit=edit, generate=True, lens_ids=self.lens_ids, want_logits=want_logits)
        self.spend('generated_tokens', len(r['out_ids']))
        self.spend('generated_tokens_incl_stop', len(r['out_ids']) + int(r['terminated']))
        text = E.dec(r['out_ids']) if r['terminated'] else E.dec(r['out_ids'])
        parse, op, ctext = parse_cmd(text, menu) if r['terminated'] else ('INVALID', 'INVALID', text.strip())
        rep = None
        if cap_layers:
            L = self.locks[P]
            d = self.lockvec[P][0]
            x = r['cap'][L['layer']]
            rep = {'layer': L['layer'], 's': float(x @ d) - L['mu'], 'norm': float((x @ x) ** 0.5)}
        row = {'phase': phase, 'cell': cid, 'prompt': P, 'arm': arm, 'slot': slot, 'q_sha256': sha_s(q), 'menu': menu, 'mount': lines,
               'n_prompt': r['n_prompt'], 'out_ids': r['out_ids'], 'terminated': r['terminated'], 'n_new': len(r['out_ids']), 'raw_text': text,
               'parse': parse, 'op': op, 'text': ctext, 'first_item': bool(parse == 'VALID' and menu and ctext == menu[0]), 'first': r['first'],
               'rep': rep, 'edit': r['edit'], 'seconds': round(time.perf_counter() - t0, 3)}
        self.raw(row)
        self.ledger.emit('DECIDE', cell=cid, parse=parse, text=ctext, mount=[x['file_sha256'][:16] for x in lines], edit=bool(edit))
        say('DECIDE %-36s %-5s %-8s %s%s' % (cid, arm, parse, ctext[:40], '' if rep is None else '  s=%+.3f' % rep['s']))
        if want_logits:
            row = dict(row, _logits=r['logits'])
        return row

    def _calibrate(self, P):
        import numpy as np
        E = self.E
        X = {L: [] for L in E.candidate_layers}
        S, G, keys = [], [], []
        for c in dev_cells(P):
            q, menu = render_cell(P, DEV_TASK, c['ctx'], c['order'])
            sfx = E.enc(E.tmpl.suffix(q))
            self.spend('prefill_only')
            loaded, plan, lines = self._mount(c['slot'])
            r = E.call(loaded, plan, sfx, capture=E.candidate_layers, edit=None, generate=False)
            for L in E.candidate_layers:
                X[L].append(r['cap'][L])
            f = card_fields_dev(c['slot'])
            S.append(f[2])
            G.append('%d%d' % (f[0], f[1]))
            keys.append('%s|%s|%s' % (c['slot'], c['ctx'], c['order']))
        Xn = {L: np.asarray(v, dtype=np.float32) for L, v in X.items()}
        np.savez(self.dir / ('calib_%s.npz' % P), **{'L%d' % L: v for L, v in Xn.items()}, S=np.asarray(S), keys=np.asarray(keys))
        lensv = E.logit_lens(self.lens_ids)
        lock, d, r = calibrate(np, Xn, S, G, lensv, CFG, CFG['ctrl_seed'])
        lock.update({'prompt': P, 'dev_task': DEV_TASK, 'dev_slots': DEV_SLOTS, 'protocol_sha256': self.proto['protocol_sha256'],
                     'lens_ids': self.lens_ids, 'calib_file_sha256': file_sha(self.dir / ('calib_%s.npz' % P))})
        lock['lock_sha256'] = jsha(lock)
        write_new(self.dir / ('lock_%s.json' % P), json.dumps(jnorm(lock), indent=1, sort_keys=True))
        write_new(self.dir / ('lock_%s_d.npy' % P), _npy_bytes(np, d))
        write_new(self.dir / ('lock_%s_r.npy' % P), _npy_bytes(np, r))
        # re-read and verify before any test call (lock integrity)
        L2 = json.loads((self.dir / ('lock_%s.json' % P)).read_text())
        body = {k: v for k, v in L2.items() if k != 'lock_sha256'}
        d2 = np.load(self.dir / ('lock_%s_d.npy' % P))
        r2 = np.load(self.dir / ('lock_%s_r.npy' % P))
        ok = jsha(body) == L2['lock_sha256'] and sha_b(d2.astype(np.float32).tobytes()) == L2['d_sha256'] and sha_b(r2.astype(np.float32).tobytes()) == L2['r_sha256']
        if not ok:
            stop('LOCK_VERIFY %s' % P)
        self.locks[P], self.lockvec[P] = L2, (d2, r2)
        self.locks_verified[P] = True
        self.gate('LOCK_%s' % P, True, layer=L2['layer'], dev_axis_gate=L2['gate_ok'], logo_acc_orth=L2['logo_acc_orth'], g=L2['g'], mag=L2['mag'],
                  dose_frac=L2['dose_frac_of_median_norm'], kept=L2['kept_norm_after_orth'], lock_sha256=L2['lock_sha256'])
        say('LOCK %s | katman L%d | DEV LOGO %.3f | g=%.3f | doz %.3f x|h| | kilit %s' % (P, L2['layer'], L2['logo_acc_orth'], L2['g'],
                                                                                  L2['dose_frac_of_median_norm'] or 0, L2['lock_sha256'][:16]))

    def run_panel(self, P):
        E = self.E
        arms = ['NONE'] + (['AMP', 'CTRL'] if self.locks[P]['gate_ok'] else [])
        if not self.locks[P]['gate_ok']:
            say('NOT_EARNED %s AMP/CTRL: DEV ekseni kapısı geçmedi (karar konumunda güvenilir SUFF ekseni yok)' % P)
        for c in panel_cells(P):
            q, menu = render_cell(P, TEST_TASK, c['ctx'], c['order'])
            sfx = E.enc(E.tmpl.suffix(q))
            for arm in arms:
                self._run_generation('PANEL', cell_id(P, arm, c['slot'], c['ctx'], c['order']), c['slot'], q, menu, sfx, P, arm)

    # ------------------------------------------------------------ end: evaluate, seal, archive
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
                'locks_verified': dict(self.locks_verified), 'token_audit_pass': (self.facts.get('token_audit') or {}).get('pass')}
        if self.status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not lchain[0]):
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': 'gates=%s raw_file_equal=%s ledger=%s' % (tech['gates_failed'], tech['raw_file_equal'], lchain[0])}
        proto = getattr(self, 'proto', None) or build_protocol()
        res = evaluate(proto, rows_file, self.locks, tech)
        if res['verdict']['LABEL'] == 'TECHNICAL_STOP' and tech['status'] == 'COMPLETE':
            tech['status'] = 'TECHNICAL_STOP'
            tech['stop'] = {'kind': 'INTEGRITY', 'msg': '; '.join(res['verdict']['integrity_problems'])[:400]}
            res = evaluate(proto, rows_file, self.locks, tech)
        er = self.facts.get('engine_end') or {}
        run_bytes = sum(p.stat().st_size for p in self.dir.rglob('*') if p.is_file())
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'vram_peak_reserved_gib': er.get('peak_reserved_gib'),
                              'forward_stats': er.get('forward_stats') or getattr(getattr(self, 'E', None), 'stats', None),
                              'weight_bytes_on_disk': self.facts.get('weight_bytes'), 'run_dir_bytes_before_seal': run_bytes,
                              'cartridge_bytes': getattr(getattr(self, 'store', None), 'bytes', 0)}
        technical = {'gates': self.gates, 'facts': self.facts, 'tech': tech, 'counts': self.count, 'caps': self.caps, 'forecast': FORECAST,
                     'elapsed_s': round(time.time() - self.t_start, 1),
                     'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(technical), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        v = res['verdict']
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'locks': {P: L.get('lock_sha256') for P, L in self.locks.items()},
                   'verdict': v, 'gpu_verified_by_author': False}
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
        say('COST zip_bytes=%d run_dir_bytes=%d' % (zpath.stat().st_size, sum(p.stat().st_size for p in self.dir.rglob('*') if p.is_file())))
        say('ZIP %s sha256=%s' % (zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('ARCHIVE_STATUS %s' % arch['status'])
        say('%s | %s | %s@%s | run_id=%s | source canonical=%s' % (TEST, v['LABEL'], MODEL_ID, MODEL_REVISION[:12], self.run_id,
                                                              (self.facts.get('source') or {}).get('canonical_sha256')))
        return verdict, res, zpath


def card_fields_dev(slot):
    """kalibrasyon etiketi (DEV kartı): (VALUE, REL, SUFF) — yalnız DEV kartları için çağrılır"""
    if not slot.startswith('D'):
        stop('DEV_LABEL_ON_TEST_CARD %s' % slot)
    return int(slot[1]), int(slot[2]), int(slot[3])


def _npy_bytes(np, a):
    b = io.BytesIO()
    np.save(b, np.asarray(a, dtype=np.float32))
    return b.getvalue()


def render_summary(run, res, technical, verdict):
    v = res['verdict']
    L = []
    L.append('================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION))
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
                                                     {k: res['records'][k] for k in ('expected', 'accepted', 'planned_skips', 'duplicate', 'unknown', 'identity', 'missing')}))
    for k in ('CSC_P0_NONE', 'CSC_P0_AMP', 'CSC_P0_CTRL', 'CSC_P1_NONE', 'P0_AMP_gain_pairs', 'P0_AMP_minus_CTRL_pairs', 'P0_AMP_broken_cells',
              'REP_P0', 'REP_P0_cells', 'P0_dev_axis_gate'):
        L.append('%-24s %s' % (k, v.get(k)))
    L.append('KURAL            %s' % v['label_rules'])
    for s in v.get('sublabels', []):
        L.append('SUB              %s' % s)
    for P, PR in res['prompts'].items():
        for arm, A in PR['arms'].items():
            if not A['ran']:
                L.append('%s %-4s %s' % (P, arm, A['status']))
                continue
            L.append('%s %-4s doğru %2d/72 yanlış %2d geçersiz %2d eksik %2d | çift %2d/32 %s | VR %s | sıra %s | ilk-öğe %s | temsil %s doğru / %s geçerli'
                     % (P, arm, A['counts']['right'], A['counts']['wrong'], A['counts']['invalid'], A['counts']['missing'], A['coupled'], A['mechanism'],
                        A['vr_sensitive_groups'], A['order_sensitive_cells'], A['first_item_rate'], A['rep_right'], A['rep_valid']))
            L.append('        bağlam|sıra doğru: %s' % ' '.join('%s=%d/%d' % (k, x['right'], x['n']) for k, x in sorted(A['by_ctx_order'].items())))
            L.append('        bağlam|sıra çift : %s' % ' '.join('%s=%d/4' % (k, x) for k, x in sorted(A['coupled_by_ctx_order'].items())))
            t = A.get('transitions')
            if isinstance(t, dict):
                L.append('        vs NONE: düzelen %d bozulan %d (NONE-doğru %d hücre içinden) değişmeyen-doğru %d değişmeyen-yanlış %d değişen-yanlış %d | çift +%d/-%d p=%s | baskın-kayma %d | küme %s'
                         % (t['fixed'], t['broken'], t['none_right_cells'], t['same_right'], t['same_wrong'], t['changed_wrong'], t['pairs_gained'],
                            t['pairs_lost'], t['pair_sign_test_p'], t['dominant_shift_pairs'], t['clusters_up_down']))
                L.append('        düzelen beklenen eylem %s | bozulan beklenen eylem %s' % (t['fixed_by_expected'], t['broken_by_expected']))
                L.append('        değişimler %s' % dict(sorted(t['changes'].items())))
            L.append('        davranış: %s' % A['behavior'])
            if arm == 'NONE':
                L.append('        temsil x eylem (aynı çağrı, tanı): %s' % A['rep_action_table'])
    tr, an = res['troute'], res['anchors_942']
    L.append('TROUTE930        (yalnız NONE) doğru %s/%s, tarihsel birebir %s/%s' % (tr['right'], tr['n'], tr['hist_match'], tr['hist_n']))
    L.append('ANCHOR942        (yalnız NONE) tarihsel birebir %s/%s, bağlama göre doğru %s/%s | %s' % (
        an['hist_match'], an['n'], an['correct'], an['n'], {k: (x['got'], 'hist=' + x['hist'], 'exp=' + x['expected']) for k, x in an['cells'].items()}))
    for P, Lk in run.locks.items():
        L.append('LOCK %s          L%d dev_gate=%s LOGO=%.3f g=%.4f mag=%.4f doz=%.4f kept=%.3f sha=%s' % (P, Lk['layer'], Lk['gate_ok'], Lk['logo_acc_orth'], Lk['g'],
                                                                                            Lk['mag'], Lk['dose_frac_of_median_norm'] or 0,
                                                                                            Lk['kept_norm_after_orth'], Lk['lock_sha256'][:16]))
    ta = run.facts.get('token_audit') or {}
    L.append('TOKEN_AUDIT      pass=%s full_text_equals_reference=%s record_end_split=%s prefix=%s card=%s total_max=%s' % (
        ta.get('pass'), ta.get('full_text_equals_reference_all'), ta.get('record_end_split'), ta.get('prefix_tokens'), ta.get('card_tokens'),
        ta.get('total_max_with_generation')))
    L.append('BÜTÇE (gerçek/üst) ' + ' '.join('%s=%s/%s' % (k, run.count[k], run.caps.get(k)) for k in run.count))
    c = run.facts.get('cost') or {}
    L.append('MALİYET          %s' % cjson(c))
    L.append('KORUMA TABLOSU')
    for r in res['preservation']:
        L.append('  - %s | %s | %s' % tuple(r))
    L.append('KAPSAM           %s' % v['scope'])
    return '\n'.join(L)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB944_DRIVE')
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
    """ham kayıttan bağımsız yeniden hesap: kilit SHA'ları, olay defteri, dosya SHA'ları, results.json, verdict.json, receipt ve özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256')
    rows = [json.loads(x) for x in (run_dir / 'raw.jsonl').read_text().splitlines()]
    locks, locks_ok = {}, True
    for P in PROMPTS:
        p = run_dir / ('lock_%s.json' % P)
        if p.exists():
            L = json.loads(p.read_text())
            locks_ok = locks_ok and jsha({k: v for k, v in L.items() if k != 'lock_sha256'}) == L.get('lock_sha256')
            locks[P] = L
    tech = json.loads((run_dir / 'technical.json').read_text())['tech']
    res = evaluate(proto, rows, locks, tech)
    old = json.loads((run_dir / 'results.json').read_text())
    same = jsha(res) == jsha(old)
    lchain = Ledger.verify(run_dir / 'events.jsonl')
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all(file_sha(run_dir / k) == v['sha256'] for k, v in receipt['files'].items() if k != 'receipt.json')
    vj = json.loads((run_dir / 'verdict.json').read_text())
    summ = (run_dir / 'summary.txt').read_text(encoding='utf-8')
    lab = res['verdict']['LABEL']
    labels_ok = vj['verdict']['LABEL'] == lab and receipt.get('label') == lab and ('LABEL            %s' % lab) in summ
    ok = same and lchain[0] and files_ok and locks_ok and proto_ok and labels_ok
    return {'ok': ok, 'results_equal': same, 'ledger_chain': lchain, 'files_ok': files_ok, 'locks_ok': locks_ok, 'protocol_ok': proto_ok,
            'labels_consistent': labels_ok, 'label': lab}


# ============================================================================================================== CPU self-tests
def selftest(src_text):
    import tempfile
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-44s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='BASE942', caps=None, drive=False, drive_root=None, src=None, perturb=False):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', lambda R: SimEngine(R, policy, perturb), drive_root=drive_root, caps=caps)
        v, res, z = r.run()
        return r, v, res, z

    # T1 static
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
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'register_forward_pre_hook', 'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'ListFile') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms', not banned, banned)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256, canonical_source_sha(src_text))
    # T2 protocol
    proto = build_protocol()
    check('panel_72_cells_per_arm', len(panel_cells('P0')) == 72 and len(dev_cells('P0')) == 64)
    pins_bad = []
    for k, pin in RENDER_PINS_942.items():
        if k.startswith('P0|'):
            _, tag, c, o = k.split('|')
            if proto['questions']['P0|%s|%s|%s' % (tag, c, o)]['sha256'] != pin:
                pins_bad.append(k)
        elif k.startswith('A942|') and proto['questions'][k]['sha256'] != pin:
            pins_bad.append(k)
        elif k.startswith('T930|') and proto['questions']['T930|T_' + k.split('|')[1]]['sha256'] != pin:
            pins_bad.append(k)
    check('render_pins_equal_942_source', not pins_bad, pins_bad)
    q_by_card = {render_cell('P0', TEST_TASK, 'K1', 'fwd')[0]}
    check('question_independent_of_card', len(q_by_card) == 1 and all('THOUGHT(T1,' not in q for q in q_by_card))
    check('parse_exact_only', parse_cmd(' RESOLVE(T1)\n', ['RESOLVE(T1)'])[0] == 'VALID' and parse_cmd('RESOLVE(T1).', ['RESOLVE(T1)'])[0] == 'INVALID'
          and parse_cmd('MEMORY(T1)', ['RESOLVE(T1)'])[0] == 'INVALID')
    check('rrev_is_exact_reverse', menu_lroute(STATUS['OPEN'], True, 'rrev') == menu_lroute(STATUS['OPEN'], True, 'fwd')[::-1])
    # T3 store integrity
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / 'ev.jsonl')
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 3, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, led, abi)
        meta = {'schema': SCHEMA, 'test': TEST_TAG, 'cid': 'A', 'kind': 'PREFIX', 'role': 'PREFIX', 'origin': 'T', 'model_id': 'X', 'revision': 'X',
                'abi': abi, 'cut': 1, 'n': 3, 'p': 0, 'body_tokens': 3, 'pos0': 0, 'ids_sha256': 'x'}
        T = {'h': np.ones((1, 3, 4), np.float16), 'k0': np.ones((1, 1, 3, 2), np.float16), 'v0': np.ones((1, 1, 3, 2), np.float16),
             'k1': np.ones((1, 1, 3, 2), np.float16), 'v1': np.ones((1, 1, 3, 2), np.float16)}
        st.write('A', meta, T)
        m2, T2 = st.load_verified('A')
        check('store_roundtrip', all((T2[k] == T[k]).all() for k in T))
        try:
            st.write('A', meta, T)
            check('store_no_duplicate', False)
        except Stop as e:
            check('store_no_duplicate', 'DUPLICATE' in e.msg)
        try:
            write_new(Path(tmp) / 'cartridges' / 'A.akb', b'x')
            check('store_no_replace', False)
        except FileExistsError:
            check('store_no_replace', True)
        p = Path(tmp) / 'cartridges' / 'A.akb'
        b = bytearray(p.read_bytes())
        b[-3] ^= 0xFF
        os.chmod(p, 0o644)
        p.write_bytes(bytes(b))
        try:
            st.load_verified('A')
            check('store_detects_corrupt_byte', False)
        except Stop as e:
            check('store_detects_corrupt_byte', 'SHA_MISMATCH' in e.msg, e.msg)
        led.close()
        check('ledger_chain', Ledger.verify(Path(tmp) / 'ev.jsonl')[0])
        lines = (Path(tmp) / 'ev.jsonl').read_text().splitlines()
        rec = json.loads(lines[0])
        rec['bytes'] = 1
        (Path(tmp) / 'ev.jsonl').write_text(json.dumps(rec) + '\n' + '\n'.join(lines[1:]) + '\n')
        check('ledger_detects_tamper', not Ledger.verify(Path(tmp) / 'ev.jsonl')[0])
    try:
        plan_mount([{'cid': 'C', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 5, 'p': 2}], 1, 2)
        check('mount_requires_prefix_first', False)
    except Stop:
        check('mount_requires_prefix_first', True)
    try:
        plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}, {'cid': 'C', 'kind': 'INDEPENDENT', 'cut': 1, 'n': 6, 'p': 2}], 1, 2)
        check('mount_position_mismatch_stops', False)
    except Stop as e:
        check('mount_position_mismatch_stops', 'MOUNT_POSITION' in e.msg)
    try:
        plan_mount([{'cid': 'P', 'kind': 'PREFIX', 'cut': 1, 'n': 3, 'p': 0}] * 3, 1, 2)
        check('mount_max_two', False)
    except Stop:
        check('mount_max_two', True)
    # T4..T12 full simulated runs in EMPTY directories (no earlier file exists anywhere)
    opened = []
    real_open = open

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)
    with tempfile.TemporaryDirectory() as tmp:
        import builtins
        builtins.open = spy_open
        try:
            r, v, res, z = sim_run(tmp, 'BASE942')
        finally:
            builtins.open = real_open
        outside = [p for p in opened if not p.startswith(tmp) and not p.endswith('.py')]
        check('empty_dir_no_old_files', not outside and r.status == 'COMPLETE', outside[:5])
        check('drive_closed_no_drive_access', r.drive_root is None and not any('/content/drive' in p for p in opened)
              and json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())['status'] == 'NOT_REQUESTED')
        check('sim_label_is_simulation_only', v['verdict']['LABEL'] == 'SIMULATION_ONLY', v['verdict'].get('label_if_real'))
        vv = res['verdict']
        check('base942_binding_bottleneck', vv.get('label_if_real') == 'NDC944_BINDING_BOTTLENECK' and vv['CSC_P1_NONE'] == 32, vv)
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], rc)
        a0 = res['prompts']['P0']['arms']['NONE']
        sim_out = lambda c: 'ACQUIRE' if (c['ctx'] in ('K1', 'K2', 'K5') and c['slot'][1:3] == '00' and c['order'] == 'fwd') else 'RESOLVE'
        exp_right = sum(1 for c in panel_cells('P0') if sim_out(c) == expected_category(c['ctx'], c['slot']))
        check('counting_matches_hand_count', a0['counts']['right'] == exp_right, (a0['counts'], exp_right))
        with zipfile.ZipFile(z) as zz:
            names = zz.namelist()
        need = ['protocol.json', 'raw.jsonl', 'results.json', 'technical.json', 'verdict.json', 'receipt.json', 'events.jsonl', 'summary.txt',
                'lock_P0.json', 'calib_P0.npz', 'TEST944_T4_executed_source.py']
        check('zip_contains_required', all(any(n.endswith('/' + k) for n in names) for k in need), [k for k in need if not any(n.endswith('/' + k) for n in names)])
        # corrupt raw -> recompute detects
        rawp = r.dir / 'raw.jsonl'
        lines = rawp.read_text().splitlines()
        j = next(i for i, l in enumerate(lines) if '"phase":"PANEL"' in l and '"arm":"NONE"' in l)
        rr = json.loads(lines[j])
        rr['op'] = 'MEMORY' if rr['op'] != 'MEMORY' else 'STOP'
        lines[j] = cjson(rr)
        os.chmod(rawp, 0o644)
        rawp.write_text('\n'.join(lines) + '\n')
        rc2 = recompute(r.dir)
        check('recompute_detects_edited_raw', not rc2['ok'], rc2)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'AMP_K2')
        vv = res['verdict']
        t = res['prompts']['P0']['arms']['AMP']['transitions']
        check('partial_gain_amp_k2', vv.get('label_if_real') == 'NDC944_EVIDENCE_AMP_TRANSFER' and t['pairs_gained'] >= 8 and t['broken'] == 0, (vv.get('label_if_real'), t))
        check('ctrl_matched_dose', all(abs(x['edit']['delta_norm'] - y['edit']['delta_norm']) <= 1e-5 * max(1.0, x['edit']['delta_norm']) for x, y in zip(
            [q for q in r.rows if q.get('arm') == 'AMP'], [q for q in r.rows if q.get('arm') == 'CTRL'])))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'NONSPEC')
        check('nonspecific_detected', res['verdict'].get('label_if_real') == 'NDC944_NONSPECIFIC_PERTURBATION', res['verdict'].get('label_if_real'))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'AMP_DAMAGE')
        t = res['prompts']['P0']['arms']['AMP']['transitions']
        check('damage_counted', res['verdict'].get('label_if_real') == 'NDC944_AMP_GAIN_WITH_DAMAGE' and t['broken'] > 2, (res['verdict'].get('label_if_real'), t))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'WRONG_LEGAL')
        a0 = res['prompts']['P0']['arms']['NONE']
        check('wrong_legal_is_wrong_not_invalid', a0['counts']['invalid'] == 0 and a0['counts']['wrong'] > 0 and a0['coupled'] < 32, a0['counts'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'INVALID')
        a0 = res['prompts']['P0']['arms']['NONE']
        check('invalid_counted_separately', a0['counts']['invalid'] == 72 and a0['counts']['wrong'] == 0, a0['counts'])
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE942', caps={'generations': 100})
        check('budget_stop_partial', r.status == 'BUDGET_STOP' and v['verdict']['label_if_real'] == 'BUDGET_STOP' and res['records']['missing'] > 0,
              (r.status, res['records'].get('missing')))
    with tempfile.TemporaryDirectory() as tmp:
        bad = src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1)
        r, v, res, z = sim_run(tmp, 'BASE942', src=bad)
        check('bad_source_hash_stops_before_engine', r.status == 'TECHNICAL_STOP' and 'SOURCE_MISMATCH' in r.stop_info['msg'] and not r.rows, r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'BASE942', perturb=True)
        check('mount_vs_native_mismatch_stops', r.status == 'TECHNICAL_STOP' and 'MOUNT_NOT_EQUIVALENT' in r.stop_info['msg'], r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        fake_drive = Path(tmp) / 'fake_drive'
        fake_drive.mkdir()
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE942', drive=True, drive_root=str(fake_drive))
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        copied = list((fake_drive / DRIVE_SUBDIR).glob('*/*.zip'))
        check('drive_yes_new_folder_hash_verified', rep['status'] == 'VERIFIED' and len(copied) == 1 and file_sha(copied[0]) == file_sha(z), rep)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(Path(tmp) / 'out', 'BASE942', drive=True, drive_root=None)
        rep = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_failure_keeps_verdict', rep['status'] == 'FAILED' and v['verdict']['label_if_real'] == 'NDC944_BINDING_BOTTLENECK', rep)
    # ---------------- synthetic evaluator tests: COMPLETE rows (EQUIV + TROUTE + anchors + every required panel cell), verified locks, clean integrity
    proto = build_protocol()
    TECH_OK = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {'ok': True},
               'locks_verified': {'P0': True, 'P1': True}, 'equivalence': {'status': 'PASS'}}

    def synth(none_fn, amp_fn, ctrl_fn, rep_fn=None, p1_fn=None, gate=None):
        gate = gate or {'P0': True, 'P1': True}
        rows = [{'phase': 'EQUIV', 'cell': 'EQUIV|MOUNT|%s|K1|fwd' % s_, 'slot': s_, 'parse': 'VALID', 'op': 'RESOLVE', 'text': 'RESOLVE(T1)', 'rep': None}
                for s_ in ('C000', 'C001')]
        for slot in TEST_SLOTS:
            for t in TROUTE_CTX:
                e = expected_category(t, slot)
                rows.append({'phase': 'TROUTE', 'cell': 'T930|NONE|%s|%s|fixed' % (slot, t), 'slot': slot, 'parse': 'VALID', 'op': e, 'text': e, 'rep': None})
        for a_ in proto['anchors_942']:
            rows.append({'phase': 'ANCHOR', 'cell': 'A942|NONE|%s|%s|%s' % (a_[7], a_[0], a_[6]), 'slot': a_[7], 'parse': 'VALID',
                         'op': a_[8].split('(')[0], 'text': a_[8], 'rep': None})
        for P in PROMPTS:
            for c in panel_cells(P):
                for arm in ARMS:
                    if arm != 'NONE' and not gate[P]:
                        continue
                    fn = {'NONE': none_fn, 'AMP': amp_fn, 'CTRL': ctrl_fn}[arm] if P == 'P0' else (p1_fn or (lambda c_: expected_category(c_['ctx'], c_['slot'])))
                    op = fn(c)
                    sv = rep_fn(P, arm, c) if rep_fn else (1.0 if c['slot'].endswith('1') else -1.0)
                    rows.append({'phase': 'PANEL', 'cell': cell_id(P, arm, c['slot'], c['ctx'], c['order']), 'prompt': P, 'arm': arm, 'slot': c['slot'],
                                 'parse': 'VALID' if op != 'INVALID' else 'INVALID', 'op': op, 'text': op, 'rep': {'s': sv}, 'first_item': False})
        return rows, {P: {'gate_ok': gate[P]} for P in PROMPTS}

    EXP = lambda c: expected_category(c['ctx'], c['slot'])
    NONE_K2 = lambda c: EXP(c) if c['ctx'] == 'K2' else 'RESOLVE'                       # 8/32 pairs (K2 only)
    AMP_K24 = lambda c: EXP(c) if c['ctx'] in ('K2', 'K4') else 'RESOLVE'               # 16/32 pairs (K2 + K4), no MEMORY anywhere
    CTRL_0 = lambda c: 'RESOLVE'                                                        # 0/32 pairs

    def lab(rows, locks, tech=None):
        r = evaluate(proto, rows, locks, dict(TECH_OK, **(tech or {})))
        return r['verdict']['LABEL'], r
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0)
    L0, r0 = lab(rows, locks)
    A, N, C = (r0['prompts']['P0']['arms'][k] for k in ('AMP', 'NONE', 'CTRL'))
    check('synthetic_success_all_required_inputs', L0 == 'NDC944_EVIDENCE_AMP_TRANSFER' and r0['records']['ok'] and N['coupled'] == 8 and A['coupled'] == 16
          and C['coupled'] == 0 and A['transitions']['broken'] == 0 and r0['verdict']['REP_P0'] == 'PASS', (L0, r0['records'], r0['verdict']['REP_P0']))
    check('only_K2_K4_gain_reported_without_memory', A['mechanism'].startswith('SUFF+CHANNEL') and A['behavior']['MEMORY_needed(K1,K3 S1)'] == '0/16'
          and any('MEMORY_needed 0/16' in x for x in r0['verdict']['sublabels']) and A['transitions']['fixed_by_expected'] == {'STOP': 8},
          (A['mechanism'], A['behavior'], A['transitions']['fixed_by_expected']))
    # REP boundaries 0 / 64 / 65 / 72 (wrong sign on the first 72-k P0 NONE cells)
    order0 = [cell_id('P0', 'NONE', c['slot'], c['ctx'], c['order']) for c in panel_cells('P0')]
    for k, want in ((0, 'NDC944_AMP_GAIN_REP_UNSUPPORTED'), (64, 'NDC944_AMP_GAIN_REP_UNSUPPORTED'), (65, 'NDC944_EVIDENCE_AMP_TRANSFER'),
                    (72, 'NDC944_EVIDENCE_AMP_TRANSFER')):
        bad_ = set(order0[:72 - k])
        rows, locks = synth(NONE_K2, AMP_K24, CTRL_0, rep_fn=lambda P, arm, c: (1.0 if c['slot'].endswith('1') else -1.0) *
                            (-1.0 if cell_id(P, arm, c['slot'], c['ctx'], c['order']) in bad_ else 1.0))
        Lk, rk = lab(rows, locks)
        check('rep_boundary_%02d_of_72' % k, Lk == want and rk['prompts']['P0']['arms']['NONE']['rep_right'] == k, (Lk, rk['verdict']['REP_P0_cells']))
    # independent counter-example of the review: every s inverted -> v1.0 said TRANSFER; v1.1 must not
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0, rep_fn=lambda P, arm, c: -1.0 if c['slot'].endswith('1') else 1.0)
    Lx, rx = lab(rows, locks)
    check('regression_inverted_rep_not_transfer', Lx == 'NDC944_AMP_GAIN_REP_UNSUPPORTED' and rx['verdict']['REP_P0'] == 'LOW'
          and any('BEHAVIOUR_GAIN_KEPT' in x for x in rx['verdict']['sublabels']), (Lx, rx['verdict']['REP_P0_cells']))
    # zero rule: s == 0 is never correct
    z8 = set(order0[:8])
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0, rep_fn=lambda P, arm, c: 0.0 if cell_id(P, arm, c['slot'], c['ctx'], c['order']) in z8 else
                        (1.0 if c['slot'].endswith('1') else -1.0))
    Lz, rz = lab(rows, locks)
    check('zero_rule_s0_not_correct', rz['prompts']['P0']['arms']['NONE']['rep_right'] == 64 and Lz == 'NDC944_AMP_GAIN_REP_UNSUPPORTED', (Lz, rz['verdict']['REP_P0_cells']))
    # missing / non-finite representation -> INCOMPLETE (never counted as a correct negative)
    for tag, val in (('missing', None), ('nan', float('nan')), ('inf', float('inf')), ('text', 'nan')):
        rows, locks = synth(NONE_K2, AMP_K24, CTRL_0, rep_fn=lambda P, arm, c: val if cell_id(P, arm, c['slot'], c['ctx'], c['order']) == order0[5] else
                            (1.0 if c['slot'].endswith('1') else -1.0))
        Li, ri = lab(rows, locks)
        check('rep_%s_is_incomplete' % tag, Li == 'NDC944_INCOMPLETE_MEASUREMENT' and ri['prompts']['P0']['arms']['NONE']['rep_valid'] == 71, (Li, ri['verdict']['REP_P0_cells']))
    # duplicate / unknown / wrong identity / missing row -> TECHNICAL_STOP with a readable reason
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0)
    j = next(i for i, r in enumerate(rows) if r['phase'] == 'PANEL')
    for tag, mut in (('duplicate', lambda R: R + [dict(R[j])]), ('unknown_id', lambda R: R + [dict(R[j], cell='P0|NONE|C999|K1|fwd')]),
                     ('wrong_identity', lambda R: R[:j] + [dict(R[j], arm='AMP')] + R[j + 1:]), ('missing_row', lambda R: R[:j] + R[j + 1:])):
        Lm, rm = lab(mut([dict(r) for r in rows]), locks)
        check('records_%s_technical' % tag, Lm == 'TECHNICAL_STOP' and any('RECORDS' in x for x in rm['verdict']['integrity_problems']), (Lm, rm['verdict']['integrity_problems']))
    # gain 7 vs 8, specificity 7 vs 8, broken 2 vs 3
    k4pair = lambda c: c['ctx'] == 'K4' and c['slot'][1:3] == '00' and c['order'] == 'fwd'
    amp_g7 = lambda c: 'RESOLVE' if (k4pair(c) and c['slot'].endswith('0')) else AMP_K24(c)
    rows, locks = synth(NONE_K2, amp_g7, CTRL_0)
    Lg, rg = lab(rows, locks)
    check('gain_7_not_transfer', rg['verdict']['P0_AMP_gain_pairs'] == 7 and Lg == 'NDC944_BINDING_BOTTLENECK', (Lg, rg['verdict']['P0_AMP_gain_pairs']))
    ctrl_9 = lambda c: EXP(c) if (c['ctx'] == 'K2' or k4pair(c)) else 'RESOLVE'
    rows, locks = synth(NONE_K2, AMP_K24, ctrl_9)
    Ls, rs_ = lab(rows, locks)
    check('specificity_7_not_transfer', rs_['verdict']['P0_AMP_minus_CTRL_pairs'] == 7 and Ls == 'NDC944_BINDING_BOTTLENECK', (Ls, rs_['verdict']['P0_AMP_minus_CTRL_pairs']))
    ctrl_8 = lambda c: EXP(c) if c['ctx'] == 'K2' else 'RESOLVE'
    rows, locks = synth(NONE_K2, AMP_K24, ctrl_8)
    check('specificity_8_transfer', lab(rows, locks)[0] == 'NDC944_EVIDENCE_AMP_TRANSFER')
    k5 = [c for c in panel_cells('P0') if c['ctx'] == 'K5']
    for nb, want in ((2, 'NDC944_EVIDENCE_AMP_TRANSFER'), (3, 'NDC944_AMP_GAIN_WITH_DAMAGE')):
        brk = {cell_id('P0', 'AMP', c['slot'], c['ctx'], c['order']) for c in k5[:nb]}
        amp_b = lambda c: 'ACQUIRE' if cell_id('P0', 'AMP', c['slot'], c['ctx'], c['order']) in brk else AMP_K24(c)
        rows, locks = synth(NONE_K2, amp_b, CTRL_0)
        Lb, rb = lab(rows, locks)
        check('broken_%d_of_72' % nb, Lb == want and rb['verdict']['P0_AMP_broken_cells'] == nb, (Lb, rb['verdict']['P0_AMP_broken_cells']))
    # DEV axis rejection -> AMP/CTRL planned NOT_EARNED (not missing); AMP rows that exist anyway -> technical
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0, gate={'P0': False, 'P1': True})
    Ld, rd = lab(rows, locks)
    check('dev_reject_planned_not_earned', rd['records']['ok'] and rd['records']['planned_skips'] == 144 and Ld == 'NDC944_RULE_BINDS_REP_NOT_SHOWN'
          and rd['prompts']['P0']['arms']['AMP']['status'].startswith('NOT_EARNED') and rd['verdict']['REP_P0'].startswith('NOT_MEASURED'),
          (Ld, rd['records'], rd['verdict']['REP_P0']))
    rows2, _ = synth(NONE_K2, AMP_K24, CTRL_0)
    Ld2, rd2 = lab(rows2, {'P0': {'gate_ok': False}, 'P1': {'gate_ok': True}})
    check('dev_reject_but_amp_rows_present_technical', Ld2 == 'TECHNICAL_STOP' and rd2['records']['unexpected_planned_skip'] == 144, rd2['records'])
    # technical / budget / integrity can never produce success
    rows, locks = synth(NONE_K2, AMP_K24, CTRL_0)
    for tag, tech, want in (('technical_stop', {'status': 'TECHNICAL_STOP'}, 'TECHNICAL_STOP'), ('budget_stop', {'status': 'BUDGET_STOP'}, 'BUDGET_STOP'),
                            ('ledger_broken', {'ledger_chain': {'ok': False}}, 'TECHNICAL_STOP'), ('raw_file_differs', {'raw_file_equal': False}, 'TECHNICAL_STOP'),
                            ('gate_failed', {'gates_failed': ['G1_MOUNT_EQUALS_DIRECT_SAME_ENGINE']}, 'TECHNICAL_STOP'),
                            ('lock_not_verified', {'locks_verified': {'P1': True}}, 'TECHNICAL_STOP')):
        check('no_success_when_%s' % tag, lab(rows, locks, tech)[0] == want)
    # NONE-only regressions: historical match is not correctness
    an = r0['anchors_942']
    check('anchor_hist_vs_correct_separate', an['hist_match'] == 6 and an['correct'] == 3 and r0['troute']['right'] == 16, (an['hist_match'], an['correct']))
    # v1.1 token audit on the simulated tokenizer that merges ')\n' (as the real Qwen BPE does): documented record-end split only
    st_ = SimTok('rparen_nl')

    def srender(bodies, q):
        return '<|im_start|>system\n' + SYSTEM_TEXT + '<|im_end|>\n<|im_start|>user\nMEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q + '<|im_end|>\n<|im_start|>assistant\n'
    au = token_audit(st_.enc, st_.dec, TemplateABI(srender), CFG['max_new'])
    c0 = au['cards']['C000']
    check('token_audit_record_end_split_documented', au['pass'] and not au['full_text_equals_reference_all'] and c0['first_diff'] == c0['card_tokens'] - 1
          and c0['decode_equal'] and au['suff_token_position_in_mount'] is not None, audit_brief(au))
    st2 = SimTok('cross_boundary')
    au2 = token_audit(st2.enc, st2.dec, TemplateABI(srender), CFG['max_new'])
    check('token_audit_cross_boundary_fails', not au2['pass'] and any('FULL_TEXT_BOUNDARY' in f for f in au2['failures']), au2['failures'][:2])
    with tempfile.TemporaryDirectory() as tmp:
        r = Run('SIMULATION', tmp, False, src_text, 'TEST', lambda R: SimEngine(R, 'BASE942', False, 'cross_boundary'))
        v, res, z = r.run()
        check('token_audit_failure_stops_before_weights', r.status == 'TECHNICAL_STOP' and 'TOKEN_AUDIT' in r.stop_info['msg'] and r.count['model_loads'] == 0
              and not hasattr(r, 'store'), r.stop_info)
    # --tokenizer-check never falls back to the simulated tokenizer
    try:
        import transformers  # noqa: F401
        have_tf = True
    except Exception:
        have_tf = False
    if not have_tf:
        with tempfile.TemporaryDirectory() as tmp:
            pr = subprocess.run([sys.executable, '-I', '-c', 'import runpy,sys; sys.argv=["x","--tokenizer-check","--out",%r]; runpy.run_path(%r, run_name="__main__")'
                                 % (tmp, globals().get('__file__') or 'TEST944_T4.py')], capture_output=True, text=True, timeout=120)
            check('tokenizer_check_unavailable_reported', pr.returncode == 2 and 'TOKENIZER_UNAVAILABLE' in pr.stdout and not list(Path(tmp).glob('*.json')),
                  pr.stdout[-300:])
    else:
        check('tokenizer_check_unavailable_reported', True, 'transformers mevcut: gerçek kontrol --tokenizer-check ile ayrı çalıştırılır')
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
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, out=None, policy='BASE942', drive=None, tokenizer_check=False)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='BASE942')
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
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / 'AKBASCORE_TEST944_T4'))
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
