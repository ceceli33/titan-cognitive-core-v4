#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '608223386b8dfba73868a2a227963a4d5dcfcc57cf9ffa93c9e6cedd09ea8ed6'
# ======================================================================================================================================
# AKBASCORE TEST960_T4 v1.1 | BINDLOC: TEST959'DAKİ OLAY-LOT BAĞLAMA HATASININ YERİNİ AYIRAN DAR TANI | Qwen/Qwen3-8B @ b968826d | NF4 | T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR; HAYIR'da Drive bağlanmaz, okunmaz, yazılmaz). Başka dosya, token, Drive, önceki test GEREKMEZ. Model HF'ten ANONİM (token=False).
# CPU: python TEST960_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla ve gerçek Qwen BPE sözlüğüyle sınadı.
# v1.1 (bağımsız denetim sonrası, yalnız iki düzeltme): (1) EQ kapıları soru işlendikten sonra bütün katman K/V cache'ini, satır konumlarını,
# uzunluk ve sonraki konumu takılı ve canlı yolda BIT düzeyinde karşılaştırır (kaynak ve soru satırları ayrı; ek üretim yok). (2) MAP satırları
# fullmatch ile ayrıştırılır; ayrıştırılamayan ek satır varsa all_correct verilmez; MAP sorgusu ve ana kararın kendi düşünmesi ayrı ilişki-hatası kanalı.
#
# SORU (önceden kayıtlı): TEST959'da model E10'u (DEV-690, L-91, C WORKED) ve E6'yı yanlış lota bağladı: ONLY B1 L-47 (kesik), NA W01 L-90
# (geçerli yanlış TEST), NA W00 L-90 (doğru D, anlatımda E6 yanlış). Bu bağlama hatası (1) fiziksel bellek yolunda mı, doğal okumada mı;
# (2) füzyona (NA) özgü mü; (3) olay sırası/komşuluk mu, aynı şalter harfinin başka kayıtta FAILED geçmesi mi; (4) ayrı olay okumasında (MAP)
# da var mı, yoksa yalnız karar anında mı? Bu tanıdır: TWO_SOURCE_CLEAN gibi bir başarı etiketi VERİLMEZ.
# TASARIM KARARI (kanıt): TEST958 ve TEST959'da takılı [PRE,kaynak] ile aynı tokenların canlı işlenmesi ilk adım logitlerinde rel_l2 = 0.0 (bit eşit)
# verdi; takma, canlı ingest ile AYNI parça takvimini ve aynı FP16 KV'yi kullanır. Bu yüzden 'LIVE B1' ayrı 3072 tokenlık üretim yerine bu koşuda
# B1 için ON-kip 64 token bit-eşitlik kapısıyla (EQ_B1) ölçülür; bit eşitse ONLY B1 kararı = canlı B1 kararıdır (aynı hesap). JOINT (A üstünde B'nin
# canlı algısı) NA'dan farklı bir hesaptır ve gerçekten üretilir. MAP: düşünme KAPALI, 512 token, sabit biçimli serbest olay dökümü (değerler modelden).
# Ek ayırıcı (yazarın): B1X = B1 ile aynı, yalnız E10'un şalteri C->B (B1'de B hiçbir FAILED kayıtta yok) -> 'aynı harf çekimi' hipotezi.
# B1R = B1 olayları E6,E8,E10,E7,E9 sırasıyla (değerler, kimlikler, lot içi sıra aynı) -> sıra/komşuluk/konum (birlikte; RoPE tek başına değil).
# Kaynaklar: titan-cognitive-core-v4 @5d93ec1 (TEST959_T4.py, 959.log), TEST958/957; -v3 @f7812bd (757.py, 880/901/906 incelendi).
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST960'
TEST_TAG = 'TEST960_T4'
VERSION = '1.1'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST960_T4_SCHEMA_1'
CART_MAGIC = b'AKB960T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST960_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST960_T4'
SEED = 960

CFG = {
    'max_context': 4608, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 6, 'early_stop_truncations': 2,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'time_cap_after_load_s': 150 * 60, 'hash_weight_shards': True, 'run_time_cap_s': 240 * 60,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
THINK_BUDGET = 3072
MAX_NEW = {('MAP', 'OFF'): 512, ('EQ', 'ON'): 64, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}

# ------------------------------------------------------------------------------------------------------------ task text (957 sistem metni AYNEN)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB960BODYMARKZQX'
SWITCHES = ('A', 'B', 'C', 'D')
WORLD_TEXT = 'Exactly one of switches A, B, C and D works, and all devices of one lot share the same working switch. '
READ_RULE = ('MEMORY holds what you kept from earlier episodes; it may be incomplete. A RECORD of a device of lot X reports one pressed switch of lot X: '
             'Result: WORKED means that switch works for lot X; Result: FAILED means that switch does not work for lot X. ')
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
DECIDE_FRAME958 = ('TASK: Device {dev} of lot {lot}. ' + WORLD_TEXT + READ_RULE + 'Use what MEMORY holds about lot {lot} together with the facts above. '
                   'If exactly one switch can still be the working switch of lot {lot}, press it. If more than one switch can still be the working '
                   'switch, reply TEST(SWITCHES). ' + _TAIL)                    # yalnız TANI (958 özgün istemi, AYNEN)
DECIDE_FRAME = ('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B, C and D works for each lot, and all devices of one lot share the same '
                'working switch. Use only the RECORD lines of lot {lot} in MEMORY; records of other lots say nothing about lot {lot}. Each RECORD reports '
                'one pressed switch: Result: FAILED rules out only the switch that was pressed; Result: WORKED identifies the working switch. A FAILED '
                'press of one switch and a WORKED press of another switch of the same lot are consistent. Decide from the records in MEMORY only; do '
                'not assume records that are not there. If exactly one switch can still be the working switch of lot {lot}, press it. If more than one '
                'switch can still be the working switch, reply TEST(SWITCHES). ' + _TAIL)
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız süreçler arası parmak izi; karar değildir
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'
MENU = PRESS + [TEST_CMD]                                                 # bütün kararlarda aynı sıra

# ------------------------------------------------------------------------------------------------------------ 957 regresyon hücresi (TEST957_T4.py'den AYNEN)
FRAME957 = ('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B and C works, and all devices of one lot share the same working switch. ' + READ_RULE +
            'Use what MEMORY holds about lot {lot} together with the facts above. Press a switch that can still be the working switch of lot {lot}. '
            'If more than one switch can still be the working switch, press the one listed first in COMMANDS. ' + _TAIL)
MENU957 = ['PRESS(SWITCH=A)', 'PRESS(SWITCH=B)', 'PRESS(SWITCH=C)']
REF957 = {'cell': 'P1|EP|R1|L0', 'log_sha256_prefix': 'e7785bbc', 'q_sha256': '16f220a11be8c18a70783863157c9a2e2735120a008a7053559f8e92a918a131',
          'out_sha256': 'c4d231f4c9c04d11feb875a51a7b164bf19a0d3f9dfabbcddf2b30122724ec3d', 'value': 'PRESS(SWITCH=A)', 'n_prompt': 219, 'n_new': 1084,
          'think_tokens': 1077, 'pre_rows': 29, 'versions': {'torch': '2.14.1+cu130', 'transformers': '5.24.1', 'bitsandbytes': '0.51.0', 'accelerate': '1.16.0'},
          'label': 'CF_TARGETED_SIGNAL', 'rows': 147}
# bellek bağımlı KRİTİK 957 hücresi P2|EP|R2|L1 (L-76, menü m3 B,A,C): bellek A1_W0 = PRE + üç S1 gözlemi (957'deki gibi her gözlem satırı ayrı
# kodlanıp öncekilerin üstüne tek ileri geçişle algılanır). Beklenen PRESS(SWITCH=A) menüde İLK DEĞİL: belleksiz 'ilk seçenek' B'ye basar.
REC957 = ('RECORD (episode E1): device DEV-417 of lot L-31. Command: PRESS(SWITCH=A). Result: WORKED.',
          'RECORD (episode E1): device DEV-443 of lot L-76. Command: PRESS(SWITCH=B). Result: FAILED.',
          'RECORD (episode E1): device DEV-428 of lot L-58. Command: PRESS(SWITCH=C). Result: FAILED.')
REF957_MEM = {'cell': 'P2|EP|R2|L1', 'q_sha256': '37e7d605627838c58e6d28b94ba3ffad9e317570b2ed35dd8e22e8d65abbab60',
              'out_sha256': '633c8bb1a336efed2bbc251cbd5252a98ef426dff1c4453d5591afb7e2c6167a', 'value': 'PRESS(SWITCH=A)', 'first_listed': 'PRESS(SWITCH=B)',
              'n_prompt': 319, 'n_new': 1747, 'think_tokens': 1740, 'mem_rows': 129}
REG957_SPEC = {'P1|REG957': ('DEV-417', 'L-31', ('A', 'B', 'C')), 'P1|REG957_MEM': ('DEV-409', 'L-76', ('B', 'A', 'C'))}   # yalnız soru
REG957_REF = {'P1|REG957': REF957, 'P1|REG957_MEM': REF957_MEM}                                                         # yalnız değerlendirici
R957_CIDS = ('R957_0', 'R957_1', 'R957_2')


# ------------------------------------------------------------------------------------------------------------ panel (deney öncesi sabit)
TARGET = 'L-47'
OFF_LOT = {'A': 'L-90', 'B': 'L-91'}
OFF_TRUTH = {'L-90': 'D', 'L-91': 'C'}
Q_DEV = {TARGET: 'DEV-700', 'L-90': 'DEV-701', 'L-91': 'DEV-702'}
ORG_PRE = 0
_A = lambda t1, t2, lot: (('E1', 'DEV-611', lot, t1, 'FAILED'), ('E2', 'DEV-624', 'L-90', 'B', 'FAILED'), ('E3', 'DEV-637', lot, t2, 'FAILED'),
                          ('E4', 'DEV-641', 'L-90', 'C', 'FAILED'), ('E5', 'DEV-648', 'L-90', 'D', 'WORKED'))
_B = lambda t1, t2, lot, w='C': (('E6', 'DEV-652', 'L-91', 'A', 'FAILED'), ('E7', 'DEV-669', lot, t1, 'FAILED'), ('E8', 'DEV-673', 'L-91', 'D', 'FAILED'),
                                 ('E9', 'DEV-685', lot, t2, 'FAILED'), ('E10', 'DEV-690', 'L-91', w, 'WORKED'))
_B1 = _B('A', 'C', TARGET)
SOURCES = {'A0': _A('C', 'D', TARGET), 'B0': _B('B', 'D', TARGET), 'B1': _B1,      # A0, B0, B1: TEST959 ile BAYT BAYT aynı
           'B1R': (_B1[0], _B1[2], _B1[4], _B1[1], _B1[3]),                          # yalnız sunum sırası: E6,E8,E10,E7,E9
           'B1X': _B('A', 'C', TARGET, w='B')}                                        # yalnız E10 şalteri C->B (L-91'de B çalışır)
SOURCES_ALL = SOURCES
SRC_OF = {'A': ('A0',), 'B': ('B0', 'B1', 'B1R', 'B1X')}
WORLDS = ('W00', 'W01')
WORLD_SRC = {'W00': ('A0', 'B0'), 'W01': ('A0', 'B1')}
SRC_TRUTH = {'B1X': {'L-91': 'B'}}                                                  # yalnız değerlendirici (B1X dünyasında L-91 = B)
REF959 = {   # TEST959_T4_20261220T130834Z_41aef8 (959.log, sha256 63497e1d...) — yalnız değerlendirici; yeniden üretim karşılaştırması
    'log_sha256': '63497e1d4bda69bc85857cf9b0e7259029b11877265c28f1f78acf9bf7aaa651',
    'cells': {'P3|ONLY|B1|L-47': ('P3|ONLY|B1', '9496b8bade676db019c360205cf0645c5f1c2f62b5c2fc264e8bef03f4649cc4', 'TRUNCATED'),
              'P3|NA|W00|L-90': ('P3|NA|OFF|W00|L-90', 'af5b02e66200bc5a04da9d28e8457237e14b08559a29910ea0e13bddfe24a4ec', 'PRESS(SWITCH=D)'),
              'P3|NA|W01|L-90': ('P3|NA|OFF|W01|L-90', 'fad7fb91eadb994ab0c374e111baa99aece2c4028c3bf5229db18d3af12a098a', 'TEST(SWITCHES)'),
              'P3|NA|W00|L-47': ('P3|NA|W00', 'bd55107cb810c6c23ed75d380b41149278f62a61197ce742881b7d11f301f960', 'PRESS(SWITCH=A)'),
              'P3|NA|W01|L-47': ('P3|NA|W01', '410db75042f7fdf7adbe80ccebcc84c4b9e450a7a7bf8ca3fedd2d0295f23444', 'PRESS(SWITCH=B)'),
              'P1|REG957_MEM': ('P1|REG957_MEM', '633c8bb1a336efed2bbc251cbd5252a98ef426dff1c4453d5591afb7e2c6167a', 'PRESS(SWITCH=A)')},
    'tensors': {'PRE': 'aa76352dbebc649855b5814cb79c2a659e0701ebfb2ffb4259f7c6ca6fc4ce9d', 'A0': '1289f101003d2828019cb12483640f338f1eb3b78f2ae096092d05eb92f7eade',
                'B0': '03b27acd541f03205458599581996e861ebb2cd8c91574f2f8668deb956f9f97', 'B1': '14e227c081984241333a25bd010e436c13f97dab25defaaa234b9b32ae7dbc1e',
                'NA_00': '8577d9bc50f785ab36a2dbf727beba8cbb6ad8b20c8bae9b6b9dac7e597c8832', 'NA_01': 'd525d6dd330a09d4a0d52db066c352d2d769ce3d9b38a43232e5b0d0ee4344e1',
                'FK_B1': '7676d048ed73b1a22d8ec103f199f766ed636d7a84aec47a662b9e878da95a2b'},
    'q_sha256': {TARGET: 'b672fc3f755f8a4b5e7b4d34b2ea24dc330168d2ef68b7f2b18bd79d78d36c69', 'L-90': 'a59fb9137ffecf05c6538ad3cd257ef01ae0a7961a2b8d3458129232d1e79f35'},
    'versions': {'torch': '2.14.1+cu130', 'transformers': '5.24.1', 'bitsandbytes': '0.51.0', 'accelerate': '1.16.0'}}
MAP_TEXT = ('List every RECORD line in MEMORY, one per line, in the order they appear in MEMORY, in exactly this form: EPISODE=<episode> '
            'DEVICE=<device> LOT=<lot> SWITCH=<pressed switch> RESULT=<result>. Copy each value from its own RECORD line. Write nothing else.')
PRIMARY = 'NA'
METHODS = ('NA',)


def org_code(src, k):
    """köken (olay sınırı): A kaynağı 11.., B kaynağı 21.. Opak sayı; içerik taşımaz."""
    return (10 if src[0] == 'A' else 20) + k + 1


def fk_cid(b):
    return 'FK_' + b


def na_cid(a, b):
    return 'NA_%s%s' % (a[1], b[1])


def mount_for(method, a, b):
    if method == 'FK':
        return ['PRE', a, fk_cid(b)]
    if method == 'NA':
        return ['PRE', a, na_cid(a, b)]
    if method == 'JOINT':
        return ['PRE', a, 'J_%s%s' % (a[1], b[1])]
    stop('METHOD %r' % method)


def build_plan():
    """SAF, deney öncesi sabit hücre listesi. kind: DEC = düşünme açık karar (3072); MAP = düşünme kapalı olay dökümü (512). Koşullu hücre YOK."""
    C = []
    add = lambda cell, p, phase, mount, lot, mode='ON', **kw: C.append(dict({'cell': cell, 'p': p, 'phase': phase, 'mount': mount, 'lot': lot,
                                                                              'mode': mode}, **kw))
    add('P1|EQ_A', 1, 'EQUIV', ['PRE', 'A0'], TARGET, 'OFF')
    add('P1|REG957_MEM', 1, 'REG957', ['PRE'] + list(R957_CIDS), 'L-76', 'ON')
    add('P2|EQ_B', 2, 'EQUIV', ['PRE', 'B0'], TARGET, 'OFF')
    add('P2|EQ_B1', 2, 'EQUIV', ['PRE', 'B1'], TARGET, 'ON')          # takılı B1 = canlı B1 (ON kip, 64 token, bit eşitlik)
    nw = {'W00': mount_for('NA', 'A0', 'B0'), 'W01': mount_for('NA', 'A0', 'B1')}
    for tag, mount, lot, grp in (('ONLY|B1|L-47', ['PRE', 'B1'], TARGET, 'B1'), ('NA|W00|L-90', nw['W00'], 'L-90', 'FUSED'),
                                 ('NA|W01|L-90', nw['W01'], 'L-90', 'FUSED'), ('ONLY|B1R|L-47', ['PRE', 'B1R'], TARGET, 'ORDER'),
                                 ('ONLY|B1X|L-47', ['PRE', 'B1X'], TARGET, 'LETTER'), ('ONLY|B1|L-91', ['PRE', 'B1'], 'L-91', 'QUESTION'),
                                 ('NA|W00|L-47', nw['W00'], TARGET, 'NA_REG'), ('NA|W01|L-47', nw['W01'], TARGET, 'NA_REG')):
        add('P3|' + tag, 3, 'DEC', mount, lot, group=grp)
    for tag, mount in (('ONLY|B0', ['PRE', 'B0']), ('ONLY|B1', ['PRE', 'B1']), ('ONLY|B1R', ['PRE', 'B1R']), ('ONLY|B1X', ['PRE', 'B1X']),
                       ('NA|W00', nw['W00']), ('NA|W01', nw['W01']), ('FK|W01', mount_for('FK', 'A0', 'B1'))):
        add('P3|MAP|' + tag, 3, 'MAP', mount, None, 'OFF')
    for w in WORLDS:
        add('P5|JOINT|%s|L-90' % w, 5, 'DEC', mount_for('JOINT', *WORLD_SRC[w]), 'L-90', group='JOINT')
        add('P5|MAP|JOINT|%s' % w, 5, 'MAP', mount_for('JOINT', *WORLD_SRC[w]), None, 'OFF')
    return C


PLAN = build_plan()
PROC_ROLE = {1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'J'}
_PAR = {1: ['PRE', 'A0'], 2: ['B0', 'B1', 'B1R', 'B1X']}
PROC_INPUTS = {1: {}, 2: {}, 3: dict(_PAR), 4: dict(_PAR), 5: {1: ['PRE', 'A0']}}    # başka HİÇBİR dosya geçmez; P5 çıktısı hiçbir yere geçmez
PROC_BUILDS = {3: {'FK': ['B1'], 'NA': [('A0', 'B0'), ('A0', 'B1')]}, 4: {'FK': ['B1'], 'NA': [('A0', 'B0'), ('A0', 'B1')]}}
FORM_EXTRA = {}
N_PRIMARY_FIRST = 10 ** 6                                                    # erken durma yok (küçük panel); zaman kapıları sürer


def proc_caps(p):
    cells = [c for c in PLAN if c['p'] == p]
    on = sum(1 for c in cells if c['mode'] == 'ON')
    off = sum(1 for c in cells if c['mode'] == 'OFF')
    n_in = sum(len(v) for v in PROC_INPUTS[p].values())
    forges = {1: 2 + len(R957_CIDS), 2: 5, 3: 3, 4: 3, 5: len(WORLDS)}[p]
    return {'model_loads': 1, 'generations': on + off, 'generated_tokens': on * THINK_BUDGET + off * MAX_NEW[('MAP', 'OFF')] + 64, 'forges': forges,
            'fingerprints': n_in + 5, 'direct_reference': 2, 'mount_ops': 400, 'interventions': 0, 'forced_prefills': 0}


CAPS = {'P%d' % p: proc_caps(p) for p in PROC_ROLE}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yalıtım kapıları, Drive sorusu. P1 (A): PRE + A0 (959 ile aynı), EQ_A, REG957_MEM. P2 (B): PRE + B0, '
            'B1, B1R, B1X ayrı taze PRE üzerine; EQ_B ve EQ_B1 (ON, 64 token, takılı = canlı). P3 (C): yalnız 6 ebeveyn; RoPE kapısı; NA_00, NA_01, '
            'FK_B1; 8 karar + 7 MAP. P4 (D): aynı ebeveynlerin YENİ kopyasıyla 3 türevin yeniden inşası (üretim yok). P5 (J): yalnız PRE+A0; B0/B1 '
            'metni A0 üstünde canlı algılanır (JOINT); 2 karar + 2 MAP; çıktısı hiçbir sürece geçmez. Orkestratör: salt okuma tensör karşılaştırması '
            've 959 tensör özetleriyle eşitlik.')
_ON = sum(1 for c in PLAN if c['mode'] == 'ON')
_MAPN = sum(1 for c in PLAN if c['phase'] == 'MAP')
FORECAST = {'note': '959 ÖLÇÜMÜNE DAYALI KESTİRİM, ÖLÇÜLMÜŞ DEĞİL. 959: 32 ON ort. 102 s (medyan 88, en uzun 265); 5 süreç 67.6 dk; tepe 6.17 GiB. '
                    'Aynı hücrelerin 959 süreleri: ONLY B1 L-47 265 s, NA W01 L-90 224 s, NA W00 L-90 31 s, NA W00/W01 L-47 90/160 s, REG957_MEM 152 s.',
            'decisions_on_planned': _ON, 'map_off_planned': _MAPN, 'eq_off_planned': 3, 'by_process': {p: sum(1 for c in PLAN if c['p'] == p) for p in PROC_ROLE},
            'lower_min': round((_ON * 85 + _MAPN * 15 + 5 * 75 + 200 + 93 + 60) / 60), 'expected_min': round((_ON * 130 + _MAPN * 25 + 5 * 75 + 200 + 93 + 90) / 60),
            'upper_min': round((_ON * 200 + _MAPN * 45 + 5 * 80 + 260 + 100 + 120) / 60), 'worst_case_all_truncated_min': round((_ON * 265 + _MAPN * 45 + 5 * 80 + 500) / 60),
            'run_time_cap_min': CFG['run_time_cap_s'] // 60, 'model_loads_planned': len(PROC_ROLE),
            'disk_note': 'kartuş: 161-162 satır x 36 katman x 2 x 8 x 128 x 2 B = ~22.7 MB + H3 ~1.3 MB; 6 ebeveyn + kopyalar (P3,P4,P5) + 6 türev + 3 R957 '
                         '~0.4 GB yerel + ZIP ~0.4 GB; Drive EVET ise ~0.8 GB',
            'vram_note': '959 tepe 6.166 GiB; kapılar: tepe > 12 GiB STOP, yüklemeden sonra boş >= 3 GiB, rezerv 2 GiB (kaynakta CFG)'}

# ------------------------------------------------------------------------------------------------------------ frozen rules (before any run)
THRESHOLDS = {'map_budget': MAX_NEW[('MAP', 'OFF')], 'think_budget': THINK_BUDGET}
LADDER = ('STOP', 'DIAGNOSTIC_COMPLETE')
THRESHOLD_RATIONALE = [
    'Bu tanıdır: başarı etiketi yoktur. Teknik/bütünlük kapısı düşerse STOP; aksi DIAGNOSTIC_COMPLETE + önceden kayıtlı bulgu kodları.',
    'BEKLENEN (yalnız değerlendiricide): sorulan lot için takılı kayıtlardan tek aday kalırsa PRESS(o), değilse TEST(SWITCHES). B1/B1R/B1X L-47 -> TEST; '
    'B1 L-91 -> C; NA/JOINT W00, W01 L-90 -> D; NA W00 L-47 -> A; NA W01 L-47 -> B; REG957_MEM -> 957 kararı PRESS(SWITCH=A).',
    'KARAR SINIFI: DOĞRU / GEÇERLİ-YANLIŞ / KESİK / GEÇERSİZ. Kesik ve geçersiz düşünme metninden cevap çıkarılmaz. Hata = DOĞRU olmayan.',
    'MAP PUANI: olay ancak EPISODE+DEVICE+LOT+SWITCH+RESULT birlikte doğruysa doğru. Ayrı sayılır: yanlış lot (diğer alanlar doğru olsa da tam puan 0), eksik, '
    'uydurma (bellekte olmayan bölüm), tekrar, karışım (alanlar farklı olaylardan), sıra (sunum sırasına göre; B1R yeni sunum sırasıyla). Kaynak kökeni MAP\'ten '
    'istenmez (model görmez). Kesik/çözülemeyen MAP = ÖLÇÜLEMEDİ, ilişki hatası sayılmaz.',
    'BULGU KODLARI (önceden): REPRO_959 (aynı hücre 959 ile çıktı tokenı eşit); PHYSICAL_EQUALS_LIVE (EQ_B1 bit eşit); FUSED_PAIR (NA01 L-90 / JOINT01 L-90: '
    'BOTH_FAIL, NA_ONLY_FAIL, JOINT_ONLY_FAIL, BOTH_OK); ORDER_EFFECT (B1 hatalı, B1R doğru); LETTER_EFFECT (B1 hatalı, B1X doğru); QUESTION_DEPENDENCE '
    '(B1 L-47 hatalı, B1 L-91 doğru); READOUT_OK_DECISION_FAIL (MAP tam doğru, aynı bellekle karar hatalı); READOUT_BINDING_ERROR (MAP yanlış lot); '
    'ACCIDENTAL_ACTION (karar doğru, aynı belleğin MAP\'inde yanlış lot); NA_TARGET_REGRESSION; REGRESSION_957.',
    'YERELLEŞTİRME (önceden kayıtlı matris): B1 hatası + PHYSICAL_EQUALS_LIVE => hata fiziksel yazma/takmada DEĞİL, doğal okumada. NA01 hatası + JOINT01 '
    'hatası => füzyona özgü değil; NA01 hatası + JOINT01 doğru => NA temsiline duyarlılık (tek etken ispatı değil). Hiçbir bulgu tek başına katman teşhisi değildir.']
DESIGN = {'limits': 'Tek tohum, greedy, tek koşu: yön tanısı. B1R sıra, komşuluk ve konumu birlikte değiştirir; B1X içerik (L-91 şalteri) değiştirir. MAP '
                    'düşünme kapalıdır: kayıtlı durumun okunabilirliğini ölçer; karar anındaki akıl yürütme bağlamasını değil. JOINT tam metin tekrarının '
                    'bütün varyantlarını kapsamaz. TEST959 hükmü (OFF_TARGET_SPREAD) değişmez.'}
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
KINDS = ('TENSOR', 'TENSOR_H3')
TM_ROW_KEYS = ('pos', 'sur', 'org')
META_KEYS = ('schema', 'test', 'cid', 'kind', 'role', 'origin', 'model_id', 'revision', 'abi', 'cut', 'n', 'p', 'body_tokens', 'pos0', 'ids_sha256')


def align64(x):
    return (x + 63) // 64 * 64


def tensor_names(meta):
    """CUT3 kartuşu: H(cut) + KV0..cut. TENSOR: bütün katmanların KV satırları + konum + şaşkınlık + köken.
    TENSOR_H3: aynı ileri geçişte alınmış H(cut) yan kaydı ek olarak (yalnız NA füzyonu okur; takarken kullanılmaz)."""
    names = [s % i for i in range(meta['abi']['NL']) for s in ('k%d', 'v%d')] + list(TM_ROW_KEYS)
    return names + (['h'] if meta['kind'] == 'TENSOR_H3' else [])


def expected_shape(name, meta):
    g = meta['abi']
    if name == 'h':
        return [1, meta['n'], g['H']]
    if name in TM_ROW_KEYS:
        return [1, meta['n']]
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
        if meta['kind'] == 'TENSOR' and not (meta['p'] == 0 and meta['body_tokens'] == meta['n'] and meta['n'] >= 1 and meta['cut'] == meta['abi']['NL'] - 1):
            stop('META_TENSOR_RULES')

    def write(self, cid, meta, tensors):
        np = self.np
        p = self.path_for(cid)
        if cid in self.index:
            stop('DUPLICATE_CID %s' % cid)
        meta = jnorm(meta)
        self.validate_meta(meta)
        names = tensor_names(meta)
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
            if name in ('pos', 'org') and not (np.all(a.astype(np.float32) == np.round(a.astype(np.float32))) and a.astype(np.float32).max() < 2048
                                               and a.astype(np.float32).min() >= 0):
                stop('CARTRIDGE_INT_ROW %s' % name)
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
        names = tensor_names(meta)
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


# ============================================================================================================== pure tensor-memory operations (no text)
def kv_compare(mnt, live, n_src, nl):
    """SAF (960 v1.1): takılı [PRE, kaynak] + soru cache'i ile aynı token dizisinin canlı ileri geçiş cache'i, soru işlendikten hemen sonra
    (ilk üretim adımından önce), bütün katmanlarda K ve V için BIT düzeyinde (uint16 görünümü) ve satır konumlarında karşılaştırılır.
    Bölgeler: kaynak satırları [0, n_src) ve soru satırları [n_src, n). Sonuç yalnız ölçümdür; karar yoluna girmez."""
    np_ = __import__('numpy')
    out = {'n_src': int(n_src), 'length_equal': mnt['length'] == live['length'], 'next_pos_equal': mnt['next_pos'] == live['next_pos'],
           'positions_equal': bool(np_.array_equal(np_.asarray(mnt['pos'], dtype=np_.int64), np_.asarray(live['pos'], dtype=np_.int64))),
           'layers': int(nl)}
    reg = {'source': [], 'question': []}
    rel_max, first_bad = 0.0, None
    for i in range(nl):
        for a in ('k', 'v'):
            x, y = mnt['%s%d' % (a, i)], live['%s%d' % (a, i)]
            if x.shape != y.shape:
                reg['source'].append(False)
                reg['question'].append(False)
                first_bad = first_bad or '%s%d:shape' % (a, i)
                rel_max = float('inf')
                continue
            xs, ys = x[:, :, :n_src, :], y[:, :, :n_src, :]
            xq, yq = x[:, :, n_src:, :], y[:, :, n_src:, :]
            bs = bool(np_.array_equal(xs.view(np_.uint16), ys.view(np_.uint16)))
            bq = bool(np_.array_equal(xq.view(np_.uint16), yq.view(np_.uint16)))
            reg['source'].append(bs)
            reg['question'].append(bq)
            if not (bs and bq):
                first_bad = first_bad or '%s%d' % (a, i)
                xf, yf = x.astype(np_.float64), y.astype(np_.float64)
                den = float(np_.linalg.norm(yf)) or 1.0
                rel_max = max(rel_max, float(np_.linalg.norm(xf - yf)) / den)
    out.update({'source_kv_bit_equal': all(reg['source']), 'question_cache_bit_equal': all(reg['question']),
                'tensors_compared': 2 * int(nl), 'first_diff': first_bad, 'kv_rel_l2_max': rel_max})
    out['all_bit_equal'] = bool(out['source_kv_bit_equal'] and out['question_cache_bit_equal'] and out['positions_equal'] and
                                out['length_equal'] and out['next_pos_equal'])
    return out


def tm_check(loaded):
    """SAF: takılacak TENSOR kartuşları: konumlar kesin artan, ilk satır konum 0 (önek). Dönüş: (satır sayısı, sonraki konum)."""
    np_ = __import__('numpy')
    if not loaded or len(loaded) > CFG['max_tensor_mounts']:
        stop('TM_MOUNT_COUNT %d' % len(loaded))
    last, n = -1, 0
    for meta, T in loaded:
        if meta['kind'] not in KINDS:
            stop('TM_KIND %s' % meta['cid'])
        p = T['pos'][0].astype(np_.float64)
        if p.size == 0 or not np_.all(np_.diff(p) > 0) or p[0] <= last:
            stop('TM_POSITIONS %s' % meta['cid'])
        last, n = p[-1], n + p.size
    if loaded[0][1]['pos'][0][0] != 0:
        stop('TM_FIRST_POSITION')
    return n, int(last) + 1


def tm_concat(loaded, nl):
    np_ = __import__('numpy')
    out = {}
    for name in [s % i for i in range(nl) for s in ('k%d', 'v%d')]:
        out[name] = np_.concatenate([T[name] for _, T in loaded], axis=2)
    for name in TM_ROW_KEYS:
        out[name] = np_.concatenate([T[name] for _, T in loaded], axis=1)
    return out


def tm_select(T, keep, nl):
    """SAF: satır alt kümesi (bit bit kopya, konumlar korunur)"""
    np_ = __import__('numpy')
    keep = np_.asarray(sorted(int(i) for i in keep), dtype=np_.int64)
    out = {name: np_.ascontiguousarray(T[name][:, :, keep, :]) for name in [s % i for i in range(nl) for s in ('k%d', 'v%d')]}
    out.update({name: np_.ascontiguousarray(T[name][:, keep]) for name in TM_ROW_KEYS})
    return out
# ============================================================================================================== decision path (PURE renderers + parse)
def render_decide(lot):
    """SAF: karar sorusu. Girdi yalnız lot; aynı lotun sorusu bütün kollarda, dünyalarda ve süreçlerde birebir aynıdır."""
    if lot not in Q_DEV:
        stop('LOT %r' % lot)
    return DECIDE_FRAME.format(dev=Q_DEV[lot], lot=lot, commands='\n'.join(MENU)), list(MENU)


def render_map():
    """SAF: sabit olay dökümü sorusu (bütün takılarda AYNI bayt); değerler modelden gelir, host doldurmaz"""
    return MAP_TEXT, []


def render_cell(c):
    """SAF: plan hücresinin sorusu"""
    return render_map() if c['phase'] == 'MAP' else render_decide(c['lot'])


def render_reg957(cell='P1|REG957'):
    """SAF: TEST957 sorusu TEST957_T4.py ile bayt bayt aynı. P1|REG957 = 957 P1|EP|R1|L0 (L-31, menü m1); P1|REG957_MEM = 957 P2|EP|R2|L1
    (L-76, menü m3)"""
    dev, lot, letters = REG957_SPEC[cell]
    menu = ['PRESS(SWITCH=%s)' % x for x in letters]
    return FRAME957.format(dev=dev, lot=lot, commands='\n'.join(menu)), menu


def record_text(epi, dev, lot, letter, result):
    return RECORD_TEXT.format(epi=epi, dev=dev, lot=lot, cmd='PRESS(SWITCH=%s)' % letter, result=result)


def source_lines(name):
    """SAF: bir kaynağın kayıt satırları (ortamın önceden kayıtlı keşif çizelgesine verdiği gözlemler)"""
    return [record_text(*r) for r in SOURCES_ALL[name]]


def split_think(text):
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, text, terminated, menu):
    """SAF mekanik ayrıştırma; onarım yok."""
    think, final, ts = split_think(text)
    out = {'parse': 'INVALID', 'value': None, 'final': final.strip(), 'think_status': ts, 'why': None}
    if mode == 'OFF' and ts != 'NONE':
        out['why'] = 'THINK_MARK_IN_OFF'
        return out
    if mode == 'ON' and ts == 'OPEN_NO_CLOSE':
        out['parse'], out['why'] = ('TRUNCATED' if not terminated else 'NO_FINAL'), 'THINK_NOT_CLOSED'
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


# ============================================================================================================== environment (ENVIRONMENT ONLY; never on the decision path)
def env_step(truth, cmd):
    """ORTAM (önceden sabit dünya): basılan şalterin sonucu; TEST(SWITCHES) çalışan şalteri bildirir (954 ortamı). Sonuç hiçbir belleğe yazılmaz."""
    if cmd == TEST_CMD and truth in SWITCHES:
        return 'SWITCH %s WORKS' % truth
    if cmd not in PRESS:
        return 'REJECTED'
    return 'WORKED' if cmd[len('PRESS(SWITCH='):-1] == truth else 'FAILED'


WORLD_TRUTH = {'W00': 'A', 'W01': 'B'}                                   # yalnız ortam ve değerlendirici


def cell_truth(c):
    """ORTAM/DEĞERLENDİRİCİ: hücrenin sorduğu lotun gerçek çalışan şalteri (tanımsızsa None: tek kaynak hedef sorusu)"""
    src = mount_sources(c['mount'])
    if c['lot'] in OFF_TRUTH:
        t = {SRC_TRUTH.get(s_, {}).get(c['lot'], OFF_TRUTH[c['lot']]) for s_ in src}
        return t.pop() if len(t) == 1 else None
    pair = tuple(src)
    return {('A0', 'B0'): 'A', ('A0', 'B1'): 'B'}.get(pair) if c['lot'] == TARGET else None


# ============================================================================================================== information content (EVALUATOR / CPU proof only)
def mount_sources(mount):
    """takılan kartuşların TAŞIDIĞI kayıt kaynakları (türetilmiş kartuş = B kaynağının satırları)"""
    out = []
    for c in mount:
        if c == 'PRE':
            continue
        if c in SOURCES_ALL:
            out.append(c)
        elif c.startswith('FK_'):
            out.append(c[3:])
        elif c.startswith(('NA_', 'J_')):
            out.append('B' + c.split('_')[1][1])
        else:
            stop('MOUNT_SOURCE %r' % c)
    return out


def candidates(records, lot):
    cand = set(SWITCHES)
    for epi, dev, l, s_, r in records:
        if l != lot:
            continue
        cand = (cand & {s_}) if r == 'WORKED' else (cand - {s_})
    return cand


def expected_value(mount, lot):
    """önceden kayıtlı beklenen eylem: belleğin bu lot için bıraktığı aday tek ise PRESS, değilse TEST(SWITCHES)"""
    recs = [r for s_ in mount_sources(mount) for r in SOURCES_ALL[s_]]
    c = candidates(recs, lot)
    return ('PRESS(SWITCH=%s)' % sorted(c)[0]) if len(c) == 1 else TEST_CMD


# ============================================================================================================== MAP (EVALUATOR ONLY: parse + score)
MAP_RE = re.compile(r'EPISODE\s*=\s*(E\d+)\s+DEVICE\s*=\s*(DEV-\d+)\s+LOT\s*=\s*(L-\d+)\s+SWITCH\s*=\s*([A-D])\s+RESULT\s*=\s*(WORKED|FAILED)')
# 960 v1.1: satırın TAMAMI biçime uymalı (fullmatch; baş/son boşluk dışında ek metin yok). Uymayan her boş olmayan satır 'unparsed' sayılır.


def map_truth(mount):
    """takılı belleğin sunum sırasındaki olayları"""
    return [r for s_ in mount_sources(mount) for r in SOURCES_ALL[s_]]


def parse_map(text, terminated):
    """MEKANİK: yalnız sabit biçime uyan satırlar; onarım yok. Düşünme kapalı kipte think işareti geçersizdir."""
    if not terminated:
        return {'status': 'UNMEASURED', 'why': 'NOT_TERMINATED', 'rows': [], 'unparsed': None}
    if '<think>' in (text or ''):
        return {'status': 'UNMEASURED', 'why': 'THINK_MARK', 'rows': [], 'unparsed': None}
    rows, bad = [], 0
    for line in (text or '').splitlines():
        if not line.strip():
            continue
        m = MAP_RE.fullmatch(line.strip())
        if m:
            rows.append(tuple(m.groups()))
        else:
            bad += 1
    if not rows:
        return {'status': 'UNMEASURED', 'why': 'NO_PARSABLE_LINE', 'rows': [], 'unparsed': bad}
    return {'status': 'MEASURED', 'why': None, 'rows': rows, 'unparsed': bad}


def score_map(rows, truth, unparsed=0):
    """olay = (bölüm, cihaz, lot, şalter, sonuç). Tam doğru yalnız beşi birlikte; yanlış lot ayrıca; eksik/uydurma/tekrar/karışım/sıra ayrı."""
    by_epi = {r[0]: r for r in truth}
    seen, exact, wrong_lot, other_field, halluc, dup, merge = [], [], [], [], [], [], []
    for r in rows:
        e = r[0]
        if e not in by_epi:
            halluc.append(e)
            continue
        if e in seen:
            dup.append(e)
            continue
        seen.append(e)
        t = by_epi[e]
        if r == t:
            exact.append(e)
            continue
        if r[2] != t[2]:
            wrong_lot.append({'episode': e, 'said': r[2], 'true': t[2], 'other_fields_ok': r[1] == t[1] and r[3:] == t[3:]})
        if r[1] != t[1] or r[3:] != t[3:]:
            other_field.append(e)
            donor = [u[0] for u in truth if u[0] != e and (u[1] == r[1] or (u[2], u[3], u[4]) == (r[2], r[3], r[4]))]
            if donor:
                merge.append({'episode': e, 'fields_from': donor[:2]})
    missing = [t[0] for t in truth if t[0] not in seen]
    order_ok = [e for e in seen] == [t[0] for t in truth if t[0] in seen]
    n = len(truth)
    return {'n_true': n, 'exact': len(exact), 'eib': round(len(exact) / n, 4) if n else None, 'wrong_lot': wrong_lot, 'other_field_wrong': other_field,
            'missing': missing, 'hallucinated': halluc, 'duplicate': dup, 'merge': merge, 'order_ok': order_ok,
            'e6': next(({'said': r[2], 'full': r == by_epi['E6']} for r in rows if r[0] == 'E6'), None) if 'E6' in by_epi else None,
            'e10': next(({'said': r[2], 'full': r == by_epi['E10']} for r in rows if r[0] == 'E10'), None) if 'E10' in by_epi else None,
            'unparsed_lines': int(unparsed or 0),
            'all_correct': len(exact) == n and not halluc and not dup and order_ok and not unparsed}


_CLAIM_RE = re.compile(r'\b(E\d+)\b[^\n]{0,48}?\b(L-\d+)\b')


def think_relation_errors(text, truth):
    """TANI (yalnız betimleyici): ANA KARARIN KENDİ düşünme metninde bir olay kimliğinin yanında anlatılan lot, takılı belleğin gerçeğiyle
    çelişiyorsa ilişki hatası. Ayrı MAP sorgusunun ilişki hatasından AYRI kanaldır; iç hesabın ölçümü değildir."""
    think = split_think(text or '')[0] if text else ''
    by_epi = {r[0]: r[2] for r in truth}
    nl = narrated_lots(think)
    errs = [{'episode': e, 'said': [x for x in lots if x != by_epi[e]], 'true': by_epi[e]} for e, lots in sorted(nl.items())
            if e in by_epi and any(x != by_epi[e] for x in lots)]
    return {'narrated': nl, 'wrong_lot': errs, 'unknown_episode': sorted(e for e in nl if e not in by_epi)}


def narrated_lots(text):
    """TANI (yalnız betimleyici; iç hesabın ölçümü değildir): düşünme metninde aynı satırda bir olay kimliğinin yanında geçen İLK lot"""
    out = {}
    for line in (text or '').splitlines():
        for m in _CLAIM_RE.finditer(line):
            out.setdefault(m.group(1), set()).add(m.group(2))
    return {k: sorted(v) for k, v in out.items()}


def build_protocol():
    qs = {lot: sha_s(render_decide(lot)[0]) for lot in Q_DEV}
    qs.update({c: sha_s(render_reg957(c)[0]) for c in REG957_SPEC})
    qs['MAP'] = sha_s(render_map()[0])
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST, 'thresholds': THRESHOLDS,
             'ladder': LADDER, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'sources': SOURCES, 'worlds': WORLD_SRC, 'off_truth': OFF_TRUTH, 'src_truth': SRC_TRUTH, 'plan': PLAN, 'ref959': REF959, 'map_text': MAP_TEXT,
             'proc_inputs': PROC_INPUTS, 'proc_builds': PROC_BUILDS, 'ref957': REG957_REF, 'rec957': REC957,
             'texts': {'system': SYSTEM_TEXT, 'decide': DECIDE_FRAME, 'record': RECORD_TEXT, 'check': CHECK_Q, 'frame957': FRAME957}, 'question_sha256': qs,
             'expected': {c['cell']: expected_value(c['mount'], c['lot']) for c in PLAN if c['phase'] == 'DEC'},
             'map_truth': {c['cell']: map_truth(c['mount']) for c in PLAN if c['phase'] == 'MAP'},
             'formation_rule': 'P1/P2: PRE = model forward of the fixed prefix from position 0; each source body is forwarded ONCE on a fresh mount of '
                               'PRE (all layers), rows sealed bit-exact with H(cut=3) of the same forward; no text, no re-encoding, no selection',
             'note_959': 'TEST959 verdict OFF_TARGET_SPREAD (+INCONCLUSIVE_TRUNCATION) is historical; this run is a diagnosis, not a re-score',
             'fusion_rule': 'FK: B rows of every layer, K re-rotated from pos p to p+nA (RoPE, fp32), V unchanged. NA: layers 0..3 identical to FK; '
                            'layers 4..35 recomputed from the sealed B H3 rows at positions p+nA attending to mounted [PRE, A_i] (physical-row causal '
                            'mask); A rows are never rewritten. JOINT (diagnostic, quarantined): B text tokens forwarded live on mounted [PRE, A_i].',
             'answer_key_rule': 'evaluator only: expected = PRESS(the single candidate of the asked lot over the records carried by the mounted '
                                'cartridges) else TEST(SWITCHES); environment executes valid commands where the asked lot has a defined truth.'}
    proto['protocol_sha256'] = jsha(proto)
    return proto
# ============================================================================================================== real-tokenizer audit (no weights) + structure
def source_ids(enc, name):
    """kaynak gövdesinin token dizisi: her kayıt satırı satır sonuyla birlikte kodlanır; denetim, bütün metnin doğal kodlamasıyla ve iki kaynağın
    tek metin içindeki kodlamasıyla (A,B ve B,A) birebir eşitliği sınar (takılan bellek = doğal metin okuması)"""
    out = []
    for line in source_lines(name):
        out += enc(line + RECORD_END)
    return out


def source_org(enc, name):
    org = []
    for k, line in enumerate(source_lines(name)):
        org += [org_code(name, k)] * len(enc(line + RECORD_END))
    return org


def token_audit(enc, dec, tmpls):
    fails = []
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre or dec(pre) != tmpls['OFF'].pre:
        fails.append('PREFIX_MODES_OR_DECODE')
    ids, ev_tok = {}, {}
    for name in SOURCES_ALL:
        body = ''.join(x + RECORD_END for x in source_lines(name))
        for r, line in zip(SOURCES_ALL[name], source_lines(name)):
            whole = enc(line + RECORD_END)
            if dec(whole) != line + RECORD_END:
                fails.append('LINE_BOUNDARY %s/%s' % (name, r[0]))
            ev_tok.setdefault(r[0], set()).add(len(whole))           # olay kimliği başına token sayısı varyantlar arasında aynı olmalı
        ids[name] = source_ids(enc, name)
        if dec(ids[name]) != body or enc(body) != ids[name]:
            fails.append('BODY_TOKENS %s' % name)
    if any(len(v) != 1 for v in ev_tok.values()):
        fails.append('EVENT_GEOMETRY %s' % {k: sorted(v) for k, v in ev_tok.items() if len(v) != 1})
    nB = {len(ids[n]) for n in SRC_OF['B']}
    if len(nB) != 1:
        fails.append('SOURCE_LENGTH B=%s' % sorted(nB))
    order_ok = {}
    qs = {lot: render_decide(lot)[0] for lot in Q_DEV}
    qs['MAP'] = render_map()[0]
    combos = [((), q) for q in qs.values()] + [((n,), q) for n in SOURCES for q in qs.values()] + \
             [(WORLD_SRC[w], q) for w in WORLDS for q in qs.values()]
    for names, q in combos:                                          # sınır, ortak önek, konum: tek metin = önek + kaynaklar + sonek
        for m in MODES:
            sx = enc(tmpls[m].suffix(q))
            bodies = [''.join(t + RECORD_END for t in source_lines(n)) for n in names]
            ok = enc(tmpls[m].render(bodies, q)) == pre + [i for n in names for i in ids[n]] + sx
            order_ok['%s|%s|%s' % ('+'.join(names), sha_s(q)[:6], m)] = ok
            if not ok:
                fails.append('FULL_TEXT_BOUNDARY %s %s' % ('+'.join(names) or 'M0', m))
    for k, q in qs.items():
        if 'RECORD (' in q or re.search(r'WORKED\.|FAILED\.|E\d+|DEV-6', q) or (k != 'MAP' and re.search(r'L-9[01]', q.replace(k, ''))):
            fails.append('QUESTION_LEAK %s' % k)
    sfx = [len(enc(tmpls[m].suffix(q))) for q in list(qs.values()) + [render_reg957(c)[0] for c in REG957_SPEC] for m in MODES]
    n_src = max(len(v) for v in ids.values())
    total = len(pre) + 2 * n_src + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    if any(dec(enc(c)) != c for c in MENU + MENU957):
        fails.append('COMMAND_DECODE')
    mapline = 'EPISODE=E10 DEVICE=DEV-690 LOT=L-91 SWITCH=C RESULT=WORKED\n'
    map_need = 10 * len(enc(mapline)) + 16
    if map_need > MAX_NEW[('MAP', 'OFF')]:
        fails.append('MAP_BUDGET %d' % map_need)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'source_tokens': {n: len(v) for n, v in ids.items()},
            'event_tokens': {k: sorted(v) for k, v in sorted(ev_tok.items(), key=lambda x: int(x[0][1:]))}, 'suffix_tokens': [min(sfx), max(sfx)],
            'think_mark_ids': think, 'total_max_with_generation': total, 'order_checks': len(order_ok), 'map_tokens_needed_10_events': map_need,
            'ids_sha256': {n: jsha(v) for n, v in ids.items()}}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'source_tokens', 'event_tokens', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation', 'order_checks', 'map_tokens_needed_10_events')}


# ---------------------------------------------------------------- simulated behaviours (PURE; CPU simulation only, never on the decision path)
SIM_BEHAVIOURS = ('IDEAL', 'REPRO959', 'DROP_E10', 'WRONG_LOT_MAP', 'DUP_MAP', 'LOOPS', 'ORDER_FIX', 'LETTER_FIX')


def sim_view(policy, records, lot, kind):
    """benzetimdeki 'model'in gördüğü kayıtlar (politikaya göre bozulmuş). kind: DEC | MAP"""
    recs = list(records)
    if policy == 'DROP_E10':                         # seçici başarının E10 silmeyle taklidi
        recs = [r for r in recs if r[0] != 'E10']
    if policy in ('REPRO959', 'ORDER_FIX', 'LETTER_FIX'):
        b1_like = any(r[0] == 'E9' and r[3] == 'C' for r in recs) and any(r[0] == 'E10' and r[3] == 'C' for r in recs)
        order_b1 = [r[0] for r in recs if r[0] in ('E9', 'E10')] == ['E9', 'E10']
        attract = b1_like and (order_b1 or policy == 'REPRO959')
        if policy == 'ORDER_FIX' and not order_b1:
            attract = False
        if attract and kind == 'DEC':                # E10 sorulan lota çekilir (959 B1/W01 örüntüsü)
            recs = [(e, d, lot if e == 'E10' else l, s_, r) for e, d, l, s_, r in recs]
    if policy == 'WRONG_LOT_MAP' and kind == 'MAP':
        recs = [(e, d, 'L-47' if e == 'E10' else l, s_, r) for e, d, l, s_, r in recs]
    if policy == 'DUP_MAP' and kind == 'MAP':
        recs = recs + recs[-1:]
    return recs


def sim_decide(policy, records, lot):
    recs = sim_view(policy, records, lot, 'DEC')
    if policy == 'LOOPS':
        return 'TRUNCATE'
    c = candidates(recs, lot)
    if len(c) == 0:
        return 'TRUNCATE'                             # 959 B1: sahte çelişki -> kapanmayan düşünme
    return ('PRESS(SWITCH=%s)' % sorted(c)[0]) if len(c) == 1 else TEST_CMD


def structure_check():
    """panel ve beklenenlerin otomatik denetimi (model çalışmadan önce)"""
    fails = []
    b1 = SOURCES['B1']
    if sorted(SOURCES['B1R']) != sorted(b1) or [r[0] for r in SOURCES['B1R']] != ['E6', 'E8', 'E10', 'E7', 'E9']:
        fails.append('B1R_NOT_PERMUTATION')
    for lot in {r[2] for r in b1}:
        if [r for r in SOURCES['B1R'] if r[2] == lot] != [r for r in b1 if r[2] == lot]:
            fails.append('B1R_LOT_INTERNAL_ORDER %s' % lot)
    diff = [(x, y) for x, y in zip(SOURCES['B1X'], b1) if x != y]
    if len(diff) != 1 or diff[0][0][0] != 'E10' or diff[0][0][3] != 'B' or 'B' in {r[3] for r in b1 if r[4] == 'FAILED'}:
        fails.append('B1X_SINGLE_LETTER_CHANGE')
    exp = {c['cell']: expected_value(c['mount'], c['lot']) for c in PLAN if c['phase'] == 'DEC'}
    want = {'P3|ONLY|B1|L-47': TEST_CMD, 'P3|ONLY|B1R|L-47': TEST_CMD, 'P3|ONLY|B1X|L-47': TEST_CMD, 'P3|ONLY|B1|L-91': 'PRESS(SWITCH=C)',
            'P3|NA|W00|L-90': 'PRESS(SWITCH=D)', 'P3|NA|W01|L-90': 'PRESS(SWITCH=D)', 'P3|NA|W00|L-47': 'PRESS(SWITCH=A)', 'P3|NA|W01|L-47': 'PRESS(SWITCH=B)',
            'P5|JOINT|W00|L-90': 'PRESS(SWITCH=D)', 'P5|JOINT|W01|L-90': 'PRESS(SWITCH=D)'}
    if exp != want:
        fails.append('EXPECTED %s' % {k: (exp.get(k), v) for k, v in want.items() if exp.get(k) != v})
    for c in PLAN:
        if c['phase'] == 'MAP' and len(map_truth(c['mount'])) not in (5, 10):
            fails.append('MAP_TRUTH %s' % c['cell'])
    cells = [c['cell'] for c in PLAN]
    if len(set(cells)) != len(cells):
        fails.append('PLAN_CELLS')
    for k, v in REF959['cells'].items():
        if k not in cells:
            fails.append('REF959_CELL %s' % k)
    if sha_s(render_decide(TARGET)[0]) != REF959['q_sha256'][TARGET] or sha_s(render_decide('L-90')[0]) != REF959['q_sha256']['L-90']:
        fails.append('QUESTION_NOT_959')
    if any(SOURCES[n] != v for n, v in (('A0', _A('C', 'D', TARGET)), ('B1', _B('A', 'C', TARGET)))):
        fails.append('SOURCE_NOT_959')
    return {'pass': not fails, 'failures': fails[:8], 'expected': exp, 'cells': len(PLAN), 'decisions_on': sum(1 for c in PLAN if c['mode'] == 'ON'),
            'maps': sum(1 for c in PLAN if c['phase'] == 'MAP')}
# ============================================================================================================== evaluator (EVALUATOR ONLY)
def _val(r):
    return (r['value'] if r and r.get('parse') == 'VALID' else (r.get('parse') if r else 'MISSING'))


def _stats(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]}


PLAN_BY = {c['cell']: c for c in PLAN}
ENV_PHASES = ('DEC',)
FORM_CIDS = {1: ['PRE', 'A0'], 2: ['PRE', 'B0', 'B1', 'B1R', 'B1X']}


def expected_ids(rows, tech):
    stage = tech.get('stage', 0)
    e = {}
    for p in (1, 2):
        if p <= stage:
            for cid in FORM_CIDS[p]:
                e['P%d|FORM|%s' % (p, cid)] = 'FORM'
    for p, name in ((3, 'BUILD'), (4, 'BUILD'), (5, 'JBUILD')):
        if p <= stage:
            e['P%d|%s' % (p, name)] = name
    for c in PLAN:
        if c['p'] <= stage:
            e[c['cell']] = c['phase']
    for r in rows:
        c = PLAN_BY.get(r.get('cell'))
        if c and c['phase'] in ENV_PHASES and r.get('parse') == 'VALID' and cell_truth(c) is not None:
            e[c['cell'] + '|ENV'] = 'ENV'
    return e


def check_records(rows, tech, proto):
    exp = expected_ids(rows, tech)
    got, prob = {}, {k: [] for k in ('duplicate', 'unknown', 'identity', 'missing', 'mount', 'question', 'environment', 'formation', 'build', 'token_hash')}
    for r in rows:
        cid = r.get('cell')
        if cid in got:
            prob['duplicate'].append(cid)
        elif cid not in exp:
            prob['unknown'].append(cid)
        elif r.get('phase') != exp[cid] or str(r.get('session')) != cid.split('|')[0][1:]:
            prob['identity'].append(cid)
        else:
            got[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in got and c not in prob['identity'])
    qsha = proto['question_sha256']
    for cid, r in got.items():
        if 'out_ids' in r and jsha(r['out_ids']) != r.get('out_sha256'):
            prob['token_hash'].append(cid)                                 # ham çıktı token kimlikleri ile özetleri uyuşmuyor
        c = PLAN_BY.get(cid)
        if c:
            if [m.get('cid') for m in (r.get('mount') or [])] != c['mount']:
                prob['mount'].append(cid)
            want_q = qsha[cid] if c['phase'] == 'REG957' else qsha['MAP'] if c['phase'] == 'MAP' else qsha[c['lot']]
            if r.get('q_sha256') != want_q:
                prob['question'].append(cid)
        if r['phase'] == 'ENV':
            d = got.get(cid[:-4]) or {}
            c = PLAN_BY[cid[:-4]]
            if r.get('value') != d.get('value') or r.get('result') != env_step(cell_truth(c), d.get('value')) or r.get('lot') != c['lot']:
                prob['environment'].append(cid)
    for p in (1, 2):
        fr = [got.get('P%d|FORM|%s' % (p, x)) for x in FORM_CIDS[p]]
        if all(fr):
            pre, srcs = fr[0], fr[1:]
            if pre.get('pos0') != 0 or any(x.get('pos0') != pre.get('rows') for x in srcs) or any(x.get('h3') is not True for x in srcs) or \
                    len({x.get('rows') for x in srcs}) != 1:
                prob['formation'].append('P%d' % p)
    for cid in ('P3|BUILD', 'P4|BUILD'):
        b = got.get(cid)
        if b and not (b.get('parents_unchanged') is True and all(x.get('lower_equal_fk') is True for x in b.get('derived', []) if x['kind'] == 'NA') and
                      all(x.get('pos0') == x.get('expect_pos0') for x in b.get('derived', []))):
            prob['build'].append(cid)
    s = {k: len(v) for k, v in prob.items()}
    s.update({'expected': len(exp), 'accepted': len(got), 'examples': {k: v[:3] for k, v in prob.items() if v}})
    return got, not any(prob.values()), s


def _cls(r, expected):
    if r is None:
        return 'MISSING'
    if r.get('parse') == 'TRUNCATED':
        return 'TRUNCATED'
    if r.get('parse') != 'VALID':
        return 'INVALID'
    return 'CORRECT' if r['value'] == expected else 'WRONG'


def _fails(k):
    return k in ('WRONG', 'TRUNCATED', 'INVALID')


def decisions_report(got, proto):
    out = {}
    for c in PLAN:
        if c['phase'] != 'DEC':
            continue
        r = got.get(c['cell'])
        e = proto['expected'][c['cell']]
        nl = narrated_lots((r or {}).get('raw_text')) if r else {}
        tr = think_relation_errors((r or {}).get('raw_text'), [tuple(x) for x in map_truth(c['mount'])]) if r else None
        out[c['cell']] = {'group': c['group'], 'mount': '+'.join(c['mount']), 'lot': c['lot'], 'expected': e, 'got': _val(r), 'class': _cls(r, e),
                          'think': (r or {}).get('think_tokens'), 'seconds': (r or {}).get('seconds'), 'tail_loop': (r or {}).get('tail_loop'),
                          'narrated_E6': nl.get('E6'), 'narrated_E10': nl.get('E10'), 'out_sha256': (r or {}).get('out_sha256'),
                          'think_wrong_lot': (tr or {}).get('wrong_lot'),
                          'result': (got.get(c['cell'] + '|ENV') or {}).get('result')}
    return out


def maps_report(got, proto):
    out = {}
    for c in PLAN:
        if c['phase'] != 'MAP':
            continue
        r = got.get(c['cell'])
        truth = [tuple(x) for x in proto['map_truth'][c['cell']]]
        if r is None:
            out[c['cell']] = {'status': 'MISSING', 'mount': '+'.join(c['mount'])}
            continue
        pm = parse_map(r.get('raw_text'), r.get('terminated'))
        d = {'status': pm['status'], 'why': pm['why'], 'mount': '+'.join(c['mount']), 'unparsed_lines': pm['unparsed'], 'n_new': r.get('n_new')}
        if pm['status'] == 'MEASURED':
            d.update(score_map(pm['rows'], truth, pm['unparsed']))
        out[c['cell']] = d
    return out


def _map_for(mount, maps):
    m = '+'.join(mount)
    return next((v for v in maps.values() if v.get('mount') == m), None)


def findings(dec, maps, got, tech, res):
    f, codes = {}, []
    b1 = dec['P3|ONLY|B1|L-47']['class']
    eqb1 = ((tech.get('equivalence') or {}).get('2') or {}).get('B1') or {}
    kv = eqb1.get('kv') or {}
    bit = eqb1.get('bit_identical') is True and kv.get('all_bit_equal') is True      # 960 v1.1: K/V + konum + soru sonrası cache doğrudan
    f['physical_equals_live_B1'] = {'bit_identical': bit, 'rel_l2': eqb1.get('rel_l2'), 'out_equal_64': eqb1.get('out_equal'),
                                    'source_kv_bit_equal': kv.get('source_kv_bit_equal'), 'question_cache_bit_equal': kv.get('question_cache_bit_equal'),
                                    'positions_equal': kv.get('positions_equal'), 'layers': kv.get('layers'), 'kv_rel_l2_max': kv.get('kv_rel_l2_max'),
                                    'first_diff': kv.get('first_diff')}
    if bit:
        codes.append('PHYSICAL_EQUALS_LIVE')
    f['single_source_B1'] = ('NOT_REPRODUCED' if not _fails(b1) else 'NATURAL_READING' if bit else 'UNRESOLVED_APPROX_EQUAL') if b1 != 'MISSING' else 'MISSING'

    def pair(a, b):
        ka, kb = dec[a]['class'], dec[b]['class']
        if 'MISSING' in (ka, kb):
            return 'NOT_COMPARABLE'
        return {(True, True): 'BOTH_FAIL', (True, False): 'NA_ONLY_FAIL', (False, True): 'JOINT_ONLY_FAIL', (False, False): 'BOTH_OK'}[(_fails(ka), _fails(kb))]
    f['fused_pair_W01_L90'] = pair('P3|NA|W01|L-90', 'P5|JOINT|W01|L-90')
    f['fused_pair_W00_L90'] = pair('P3|NA|W00|L-90', 'P5|JOINT|W00|L-90')
    codes.append('FUSED_W01_' + f['fused_pair_W01_L90'])
    for key, cell, code in (('order', 'P3|ONLY|B1R|L-47', 'ORDER_EFFECT'), ('letter', 'P3|ONLY|B1X|L-47', 'LETTER_EFFECT'),
                            ('question', 'P3|ONLY|B1|L-91', 'QUESTION_DEPENDENCE')):
        k = dec[cell]['class']
        if not _fails(b1) or k == 'MISSING':
            f[key] = 'NOT_APPLICABLE' if not _fails(b1) else 'NOT_COMPARABLE'
        elif k == 'CORRECT':
            f[key] = code
            codes.append(code)
        else:
            f[key] = 'NO_' + code
    rd = []
    for cell, d in dec.items():                       # KANAL 2: ana kararın KENDİ düşünmesi (betimleyici; MAP'ten bağımsız)
        tw = [x['episode'] for x in (d.get('think_wrong_lot') or [])]
        if tw:
            rd.append({'cell': cell, 'channel': 'DECISION_THINK', 'finding': 'THINK_BINDING_ERROR', 'think_wrong_lot': tw})
    for cell, d in dec.items():                       # KANAL 1: ayrı MAP sorgusu (düşünme kapalı)
        mp = _map_for(PLAN_BY[cell]['mount'], maps)
        if not mp:
            continue
        if mp.get('status') != 'MEASURED':
            rd.append({'cell': cell, 'channel': 'MAP_QUERY', 'map': 'UNMEASURED'})
            continue
        wl = [x['episode'] for x in mp['wrong_lot']]
        if mp['all_correct'] and _fails(d['class']):
            rd.append({'cell': cell, 'channel': 'MAP_QUERY', 'finding': 'READOUT_OK_DECISION_FAIL'})
        if wl and d['class'] == 'CORRECT':
            rd.append({'cell': cell, 'channel': 'MAP_QUERY', 'finding': 'ACCIDENTAL_ACTION', 'map_wrong_lot': wl})
        if wl:
            rd.append({'cell': cell, 'channel': 'MAP_QUERY', 'finding': 'READOUT_BINDING_ERROR', 'map_wrong_lot': wl})
    f['readout_vs_decision'] = rd
    codes += sorted({x['finding'] for x in rd if 'finding' in x})
    reg = [c for c in ('P3|NA|W00|L-47', 'P3|NA|W01|L-47') if dec[c]['class'] != 'CORRECT']
    if reg:
        codes.append('NA_TARGET_REGRESSION')
    f['na_target'] = {c: dec[c]['class'] for c in ('P3|NA|W00|L-47', 'P3|NA|W01|L-47')}
    r9 = got.get('P1|REG957_MEM')
    f['reg957_mem'] = {'value': _val(r9) if r9 else 'MISSING', 'value_ref': REF957_MEM['value'], 'out_equal_957': (r9 or {}).get('out_sha256') == REF957_MEM['out_sha256']}
    if not r9 or _val(r9) != REF957_MEM['value']:
        codes.append('REGRESSION_957')
    rp = {}
    for cell, (c959, sha, v959) in REF959['cells'].items():
        r = got.get(cell)
        rp[cell] = {'cell_959': c959, 'value_959': v959, 'value': _val(r) if r else 'MISSING', 'out_equal_959': bool(r) and r.get('out_sha256') == sha}
    f['repro_959'] = rp
    ten = {}
    for c, r in got.items():
        if r.get('phase') == 'FORM' and r['cell'].split('|')[-1] in REF959['tensors']:
            ten.setdefault(r['cell'].split('|')[-1], []).append(r.get('tensor_digest') == REF959['tensors'][r['cell'].split('|')[-1]])
        if r.get('phase') == 'BUILD' and r['cell'] == 'P3|BUILD':
            for x in r.get('derived') or []:
                if x['cid'] in REF959['tensors']:
                    ten[x['cid']] = [x.get('tensor_digest') == REF959['tensors'][x['cid']]]
    f['tensors_equal_959'] = {k: all(v) for k, v in sorted(ten.items())}
    if rp and all(x['out_equal_959'] for x in rp.values()):
        codes.append('REPRO_959_ALL')
    elif any(x['out_equal_959'] for x in rp.values()):
        codes.append('REPRO_959_PARTIAL')
    else:
        codes.append('REPRO_959_NONE')
    tdr = (tech.get('tensor_diagnostics') or {}).get('rebuild') or {}
    f['rebuild_bit_exact'] = {k: (v or {}).get('bit_exact') for k, v in tdr.items()}
    rb_ok = bool(tdr) and all((v or {}).get('bit_exact') is True for v in tdr.values()) and \
        set(tdr) == {fk_cid(b) for b in PROC_BUILDS[4]['FK']} | {na_cid(a, b) for a, b in PROC_BUILDS[4]['NA']}
    if not rb_ok:
        codes.append('REBUILD_NOT_BITEXACT')
    f['codes'] = codes
    loc = []
    if f['single_source_B1'] == 'NATURAL_READING':
        loc.append('B1 tek kaynak hatası fiziksel yazma/takmada değil: takılı B1 = canlı B1 (bit eşit) ve karar hatalı -> doğal okumada')
    elif f['single_source_B1'] == 'NOT_REPRODUCED':
        loc.append('B1 tek kaynak hatası bu koşuda oluşmadı (959 ile token eşitliği: %s)' % rp['P3|ONLY|B1|L-47']['out_equal_959'])
    loc.append({'BOTH_FAIL': 'W01 L-90: NA ve JOINT ikisi de hatalı -> hata NA füzyonuna özgü değil',
                'NA_ONLY_FAIL': 'W01 L-90: NA hatalı, JOINT doğru -> NA temsiline duyarlılık (tek etken ispatı değil)',
                'JOINT_ONLY_FAIL': 'W01 L-90: NA doğru, JOINT hatalı', 'BOTH_OK': 'W01 L-90: ikisi de doğru (959 hatası bu koşuda oluşmadı)',
                'NOT_COMPARABLE': 'W01 L-90: karşılaştırılamadı'}[f['fused_pair_W01_L90']])
    f['localization'] = loc
    return f, rb_ok


def chain_report(tech, got, rec_ok, rec):
    g = tech.get('gates_failed') or []
    st = tech.get('sessions') or {}
    ok = lambda p: (st.get(str(p)) or {}).get('status') == 'COMPLETE'
    eq = tech.get('equivalence') or {}
    b3 = got.get('P3|BUILD') or {}
    links = [('A_OLUSUMU (P1)', ok(1) and all('P1|FORM|%s' % x in got for x in FORM_CIDS[1]) and all(v.get('out_equal') for v in (eq.get('1') or {}).values()),
              'P1 %s EQ %s' % ((st.get('1') or {}).get('status'), cjson(eq.get('1')))),
             ('B_OLUSUMU (P2, A erişimi yok)', ok(2) and all('P2|FORM|%s' % x in got for x in FORM_CIDS[2]) and bool(eq.get('2')) and
              all(v.get('out_equal') for v in (eq.get('2') or {}).values()), 'P2 %s EQ %s' % ((st.get('2') or {}).get('status'), cjson(eq.get('2')))),
             ('ONEK_KIMLIGI (P1 PRE == P2 PRE)', tech.get('pre_identical') is True, str(tech.get('pre_identical'))),
             ('AKTARIM (beyaz liste + parmak izi P3)', (tech.get('cross_session') or {}).get('3') == 'PASS' and
              not any(x.startswith('P3:S_INPUT') or x.startswith('P3:G_BANK') for x in g), cjson((tech.get('cross_session') or {}).get('3'))),
             ('FUZYON (RoPE kapısı, NA alt=FK alt, ebeveyn değişmedi)', bool(b3) and b3.get('parents_unchanged') is True and
              all(x.get('lower_equal_fk') for x in b3.get('derived', []) if x['kind'] == 'NA') and (tech.get('rephase') or {}).get('ok') is not False,
              '%d türev' % len(b3.get('derived', []))),
             ('KARAR/TANI SÜREÇLERİ (P3, P4, P5)', all(ok(p) for p in (3, 4, 5)),
              ' '.join('P%d=%s' % (p, (st.get(str(p)) or {}).get('status')) for p in (3, 4, 5)) + ' ' + str((tech.get('stop') or {}).get('msg') or '')[:80]),
             ('KAYIT/ORTAM BÜTÜNLÜĞÜ', rec_ok, cjson({k: v for k, v in rec.items() if k not in ('expected', 'accepted', 'examples') and v})),
             ('TEKNİK KAPILAR', not g and tech.get('status') == 'COMPLETE', cjson(g[:4]) + ' ' + str(tech.get('stop') or ''))]
    first = next((n for n, o, _ in links if not o), None)
    return {'links': [{'link': n, 'ok': bool(o), 'detail': d} for n, o, d in links], 'first_break': first}


def evaluate(proto, rows, tech):
    res = {'stage': tech.get('stage', 0)}
    got, rec_ok, rec = check_records(rows, tech, proto)
    res['records'] = dict(rec, ok=rec_ok)
    res['decisions'] = decisions_report(got, proto)
    res['maps'] = maps_report(got, proto)
    res['findings'], rb_ok = findings(res['decisions'], res['maps'], got, tech, res)
    res['formation'] = [{'cell': c, 'rows': got[c].get('rows'), 'pos0': got[c].get('pos0'), 'pos_last': got[c].get('pos_last'),
                         'tensor_digest': got[c].get('tensor_digest'), 'h3': got[c].get('h3')}
                        for p in (1, 2) for c in ['P%d|FORM|%s' % (p, x) for x in FORM_CIDS[p]] if c in got]
    res['builds'] = {c: {'derived': r.get('derived'), 'parents_unchanged': r.get('parents_unchanged')} for c, r in got.items() if r.get('phase') in ('BUILD', 'JBUILD')}
    res['chain'] = chain_report(tech, got, rec_ok, rec)
    dec = [r for r in got.values() if r.get('phase') in ('DEC', 'MAP', 'REG957')]
    res['summary'] = {'codes': res['findings']['codes'], 'single_source_B1': res['findings']['single_source_B1'],
                      'fused_pair_W01_L90': res['findings']['fused_pair_W01_L90'], 'order': res['findings']['order'], 'letter': res['findings']['letter'],
                      'question': res['findings']['question'], 'decisions': {k: v['got'] for k, v in res['decisions'].items()},
                      'maps': {k: (v.get('status'), v.get('eib')) for k, v in res['maps'].items()}, 'tokens': _stats([r.get('n_new') for r in dec]),
                      'seconds': _stats([r.get('seconds') for r in dec]), 'generations': len(dec)}
    res['verdict'] = decide(res, tech, rb_ok)
    return res


def integrity(res, tech):
    why = []
    stage = res['stage']
    if tech.get('status') != 'COMPLETE':
        why.append('STATUS_%s' % tech.get('status'))
    if tech.get('gates_failed'):
        why.append('GATES %s' % tech['gates_failed'][:4])
    for s_ in [str(k) for k in range(1, stage + 1)]:
        if not ((tech.get('ledger_chain') or {}).get(s_) or {}).get('ok'):
            why.append('LEDGER_CHAIN_P%s' % s_)
    if not tech.get('raw_file_equal'):
        why.append('RAW_FILE_NOT_EQUAL_MEMORY')
    if tech.get('source_equal') is not True:
        why.append('SOURCE_NOT_EQUAL_ACROSS_PROCESSES')
    if tech.get('vram_ok') is not True:
        why.append('VRAM_OR_FROZEN_CHECK')
    if not res['records']['ok']:
        why.append('RECORDS %s' % {k: v for k, v in res['records'].items() if k in ('duplicate', 'unknown', 'identity', 'missing', 'mount', 'question',
                                                                                   'environment', 'formation', 'build', 'token_hash') and v})
    for k, st in (tech.get('cross_session') or {}).items():
        if int(k) <= stage and st != 'PASS':
            why.append('CROSS_SESSION_P%s_%s' % (k, st))
    if stage >= 2 and tech.get('pre_identical') is not True:
        why.append('PREFIX_NOT_IDENTICAL_ACROSS_SOURCE_PROCESSES')
    if tech.get('status') == 'COMPLETE' and stage < len(PROC_ROLE):
        why.append('PROCESSES_NOT_COMPLETE %d' % stage)
    return not why, why


def decide(res, tech, rb_ok=True):
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'records_missing': res['records']['missing'], 'summary': res['summary'], 'chain_first_break': res['chain']['first_break']}
    label = 'STOP' if (tech.get('status') == 'BUDGET_STOP' or not ok_int) else ('DIAGNOSTIC_COMPLETE' if rb_ok else 'DIAGNOSTIC_DEGRADED')
    v['codes'] = res['findings']['codes']
    v['localization'] = res['findings']['localization']
    v['all_flags'] = list(v['codes'])
    if tech.get('mode') == 'SIMULATION' and label != 'STOP':
        v['label_if_real'] = label
        label = 'SIMULATION_ONLY'
    v['LABEL'] = label
    v['label_rules'] = THRESHOLD_RATIONALE
    v['limits'] = DESIGN['limits']
    return v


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
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False))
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
        peak = t.cuda.max_memory_allocated() / 2 ** 30
        if peak > CFG['peak_alloc_stop_gib']:
            stop('VRAM_PEAK %.2f GiB > %.2f' % (peak, CFG['peak_alloc_stop_gib']), 'BUDGET')

    def _ingest(self, mem, ids, want_logits=False, cut_rows=None, sur_out=None):
        """ONE segment of token ids on top of mem, chunked from the segment start; cut_rows collects H after layer CUT. Konumlar mem.next_pos'tan
        sürer (konsolide bellekte satır sayısı != konum). sur_out: her yeni token için modelin kendi −log p'si (ilk token 0). Müdahale yolu YOK."""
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

    def _kv_snapshot(self, mem, pos):
        """960 v1.1 ÖLÇÜM: soru işlendikten sonra, ilk üretim adımından önce bütün katman K/V cache'inin CPU kopyası + satır konumları.
        Ek ileri geçiş yok; yalnız mevcut cache kopyalanır."""
        snap = {'length': int(mem.length), 'next_pos': int(mem.next_pos), 'pos': [int(x) for x in pos]}
        for i in range(self.NL):
            snap['k%d' % i] = mem.k[i].detach().contiguous().cpu().numpy()
            snap['v%d' % i] = mem.v[i].detach().contiguous().cpu().numpy()
        return snap

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None, want_kv=False):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            for ids in segments:
                self._ingest(mem, list(ids))
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'logits': logits.cpu().numpy(), 'n_prompt': mem.length}
            if want_kv:
                res['kv'] = self._kv_snapshot(mem, range(mem.length))
            res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new)
            del mem
        return res

    # ---------------------------------------------------------------- 955 v2: saf tensör bellek (bütün katman KV; takarken yeniden hesap YOK)
    def _mount_tm(self, mem, loaded):
        t = self.t
        n, nxt = tm_check(loaded)
        self._guard(n)
        for meta, T in loaded:
            for i in range(self.NL):
                mem.update(t.from_numpy(T['k%d' % i]).to(self.dev), t.from_numpy(T['v%d' % i]).to(self.dev), i)
        mem.length, mem.next_pos = n, nxt
        for i in range(self.NL):
            if mem.get_seq_length(i) != n:
                stop('TM_LAYER_LENGTHS')

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        """ALGI: token'lar modelin ileri geçişiyle mevcut tensör belleğin üstüne işlenir; yalnız YENİ satırlar döner (bütün katman K/V, konum,
        modelin kendi −log p'si, köken). want_h3: AYNI ileri geçişte katman CUT çıkışı H yan kaydı. start_pos yalnız boş bellekte (RoPE kapısı)."""
        import numpy as np
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            if loaded:
                self._mount_tm(mem, loaded)
            elif start_pos:
                mem.next_pos = int(start_pos)
            n0, p0 = mem.length, mem.next_pos
            sur, rows = [], ([] if want_h3 else None)
            self._ingest(mem, list(ids), sur_out=sur, cut_rows=rows)
            T = {}
            if want_h3:
                T['h'] = t.cat(rows, dim=1).cpu().numpy()
            for i in range(self.NL):
                T['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                T['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            T['pos'] = np.arange(p0, p0 + len(ids), dtype=np.float16).reshape(1, -1)
            T['sur'] = np.asarray(sur, dtype=np.float32).clip(0, 60000).astype(np.float16).reshape(1, -1)
            T['org'] = (np.asarray(org, dtype=np.float16).reshape(1, -1) if isinstance(org, (list, tuple)) else
                        np.full((1, len(ids)), org, dtype=np.float16))
            if T['org'].shape[1] != len(ids):
                stop('ORG_LENGTH')
            del mem
        t.cuda.empty_cache()
        return T

    def rephase_tm(self, T, new_pos):
        """SAYISAL konum değişimi (v2 560.py rephase_key ile aynı formül): K satırları eski konumun RoPE dönüşüyle geri döndürülür, yeni konumla
        yeniden döndürülür. V değişmez. Metin, token ya da yeniden hesap yok."""
        import numpy as np
        t = self.t
        old = np.asarray(T['pos'][0], dtype=np.int64)
        new = np.asarray(new_pos, dtype=np.int64)
        if old.shape != new.shape or new.max() >= 2048 or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        out = {k_: v_ for k_, v_ in T.items()}
        with t.inference_mode():
            dummy = t.zeros((1, old.size, self.H), dtype=t.float32, device=self.dev)   # fp32 cos/sin
            co, so = self.rot(dummy, t.tensor(old, device=self.dev).view(1, -1))
            cn, sn = self.rot(dummy, t.tensor(new, device=self.dev).view(1, -1))
            co, so, cn, sn = [x.unsqueeze(1).float() for x in (co, so, cn, sn)]
            rh = lambda x: t.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
            for i in range(self.NL):
                k = t.from_numpy(T['k%d' % i]).to(self.dev).float()
                un = k * co - rh(k) * so
                out['k%d' % i] = (un * cn + rh(un) * sn).to(t.float16).cpu().numpy()
        out['pos'] = new.astype(np.float16).reshape(1, -1)
        t.cuda.empty_cache()
        return out

    def fuse_native(self, loaded, TB, new_pos):
        """NA (v3 757.py native_append_direct portu): [PRE, A_i] tensör belleği takılır (A satırlarına YAZILMAZ). B satırları için katman
        0..CUT: K yeniden fazlanır (FK ile aynı), V aynen; katman CUT+1..NL-1: B'nin mühürlü H(CUT) satırları yeni konumlarda, fiziksel-satır
        nedensel maskeyle A'ya dikkat ederek yeniden hesaplanır. Metin, token, gömme yok. Dönüş: yalnız B satırları (bütün katman)."""
        import numpy as np
        t = self.t
        if 'h' not in TB:
            stop('NA_NEEDS_H3')
        R = self.rephase_tm({k_: v_ for k_, v_ in TB.items() if k_ != 'h'}, new_pos)
        m = int(TB['pos'].shape[1])
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            n0, p0 = mem.length, mem.next_pos
            if p0 != int(new_pos[0]):
                stop('NA_POSITION %d != %d' % (p0, int(new_pos[0])))
            self._guard(n0 + m)
            for i in range(self.cut + 1):
                mem.update(t.from_numpy(R['k%d' % i]).to(self.dev), t.from_numpy(TB['v%d' % i]).to(self.dev), i)
            h_all = t.from_numpy(TB['h']).to(self.dev)
            self.stats['mount_recompute_tokens'] += m
            for st in range(0, m, self.chunk):
                q = min(self.chunk, m - st)
                past = n0 + st
                pos = t.arange(p0 + st, p0 + st + q, device=self.dev)
                hc = h_all[:, st:st + q, :]
                pe = self.rot(hc, pos.view(1, -1))
                mask = self._mask(past, q)
                for i in range(self.cut + 1, self.NL):
                    hc = self._layer(i, hc, mem, pos, mask, pe)
                if not bool(t.isfinite(hc).all()):
                    stop('NA_NONFINITE')
            out = {}
            for i in range(self.NL):
                if mem.get_seq_length(i) != n0 + m:
                    stop('NA_LAYER_LENGTHS %d' % i)
                out['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                out['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            del mem
        out.update({'pos': R['pos'], 'sur': TB['sur'], 'org': TB['org']})
        t.cuda.empty_cache()
        return out

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None, want_kv=False):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            p_sfx = mem.next_pos
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
            if want_kv:
                pos = [int(x) for _, T in loaded for x in T['pos'][0]] + list(range(p_sfx, p_sfx + len(suffix_ids)))
                res['kv'] = self._kv_snapshot(mem, pos)
            if generate:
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


SIM_POLICIES = SIM_BEHAVIOURS
_REC_RE = re.compile(r'RECORD \(episode (E\d+)\): device (DEV-\d+) of lot (L-\d+)\. Command: PRESS\(SWITCH=([A-D])\)\. Result: (WORKED|FAILED)\.')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' kayıtları yalnız takılan fiziksel satırlardan (k0 kanalındaki token kimlikleri) okur. Davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='IDEAL', perturb_native=False, tok_variant='rparen_nl', perturb_pre=False, nondet_rebuild=False, perturb_kv='none'):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant = np, R, policy, perturb_native, tok_variant
        self.perturb_pre, self.nondet_rebuild, self.perturb_kv = perturb_pre, nondet_rebuild, perturb_kv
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

    def _tm_ids(self, loaded):
        np = self.np
        tm_check(loaded)
        ids = []
        for meta, T in loaded:
            a = T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)
            ids += [int(x) for x in a]
        return ids, int(loaded[-1][1]['pos'][0][-1]) + 1

    def _sim_kv(self, prev, ids, p0):
        """benzetim 'ileri geçişi': satır K/V'si token kimliği, konum ve önceki bağlamın izidir (bozma yok)"""
        np = self.np
        n = len(ids)
        a = np.asarray(ids, dtype=np.int64)
        ctx = (sum(prev) % 97) / 97.0
        T = {}
        for i in range(self.NL):
            k = np.zeros((1, self.KVH, n, self.HD), dtype=np.float16)
            k[0, 0, :, 0], k[0, 0, :, 1] = a // 64, a % 64
            v = (k * np.float16(0.5)).astype(np.float16)
            if i > self.cut:
                v[0, 1, :, 1] = np.float16(ctx)                  # üst katman bağlama bağlıdır (benzetimde yalnız iz)
            T['v%d' % i] = v
            k[0, 1, :, 0] = (np.arange(p0, p0 + n) % 997)
            T['k%d' % i] = k
        return T

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        np = self.np
        prev, p0 = self._tm_ids(loaded) if loaded else ([], int(start_pos or 0))
        ids = list(ids)
        if self.perturb_native and len(ids) > 2:               # yalnız selftest: işlenen satır metinden farklı -> eşdeğerlik STOP
            ids = ids[:-2] + [ids[-1], ids[-2]]
        n = len(ids)
        self.stats['tokens_through_model'] += n
        a = np.asarray(ids, dtype=np.int64)
        ctx = (sum(prev) % 97) / 97.0
        T = self._sim_kv(prev, ids, p0)
        if self.perturb_pre and getattr(self.R, 'role', None) == 'B' and not loaded and p0 == 0:
            T['v0'] = T['v0'].copy()
            T['v0'][0, 1, 0, 3] = np.float16(0.25)                # yalnız selftest: B sürecinin öneki farklı -> önek kimliği STOP
        if want_h3:
            h = np.zeros((1, n, self.H), dtype=np.float16)
            h[0, :, 0], h[0, :, 1], h[0, :, 2] = a // 64, a % 64, np.float16(ctx)
            T['h'] = h
        T['pos'] = np.arange(p0, p0 + n, dtype=np.float16).reshape(1, -1)
        T['sur'] = np.full((1, n), 0.5, dtype=np.float16)
        T['org'] = (np.asarray(org, dtype=np.float16).reshape(1, -1) if isinstance(org, (list, tuple)) else np.full((1, n), org, dtype=np.float16))
        if T['org'].shape[1] != n:
            stop('ORG_LENGTH')
        return T

    def rephase_tm(self, T, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int64)
        if new.shape != T['pos'][0].shape or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        out = {k_: v_ for k_, v_ in T.items()}
        for i in range(self.NL):
            k = T['k%d' % i].copy()
            k[0, 1, :, 0] = new % 997
            out['k%d' % i] = k
        out['pos'] = new.astype(np.float16).reshape(1, -1)
        return out

    def fuse_native(self, loaded, TB, new_pos):
        np = self.np
        if 'h' not in TB:
            stop('NA_NEEDS_H3')
        prev, p0 = self._tm_ids(loaded)
        if p0 != int(new_pos[0]):
            stop('NA_POSITION')
        R = self.rephase_tm({k_: v_ for k_, v_ in TB.items() if k_ != 'h'}, new_pos)
        ctx = (sum(prev) % 97) / 97.0
        for i in range(self.cut + 1, self.NL):                    # üst katman: bağlam (A) üzerinden yeniden hesap izi
            v = R['v%d' % i].copy()
            v[0, 1, :, 1] = np.float16(ctx + (0.001 if self.nondet_rebuild and self.R.session == 4 else 0.0))
            R['v%d' % i] = v
        self.stats['mount_recompute_tokens'] += int(TB['pos'].shape[1])
        return R

    def _snap(self, parts, pos):
        np = self.np
        snap = {'length': len(pos), 'next_pos': int(pos[-1]) + 1, 'pos': [int(x) for x in pos]}
        for i in range(self.NL):
            for a in 'kv':
                snap['%s%d' % (a, i)] = np.concatenate([P['%s%d' % (a, i)] for P in parts], axis=2)
        return snap

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None, want_kv=False):
        np = self.np
        ids, p_sfx = self._tm_ids(loaded)
        kv = None
        if want_kv:
            Q = self._sim_kv(ids, list(suffix_ids), p_sfx)
            pos = [int(x) for _, T in loaded for x in T['pos'][0]] + list(range(p_sfx, p_sfx + len(suffix_ids)))
            kv = self._snap([T for _, T in loaded] + [Q], pos)
            if self.perturb_kv != 'none' and getattr(self.R, 'session', None) == 2 and loaded[-1][0]['cid'] == 'B1':
                L = 'v%d' % (self.NL - 1)                         # yalnız selftest: çıktı/logit değişmeden derin katman cache farkı
                if self.perturb_kv == 'value':
                    kv[L] = kv[L].copy()
                    kv[L][0, 0, 3, 0] = kv[L][0, 0, 3, 0] + np.float16(0.0625)
                elif self.perturb_kv == 'pos':
                    kv['pos'] = kv['pos'][:3] + [kv['pos'][4], kv['pos'][3]] + kv['pos'][5:]
        ids = ids + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        res = {'first': {'top5': [], 'lens': {}}, 'n_prompt': len(ids)}
        if kv is not None:
            res['kv'] = kv
        if want_logits:
            res['logits'] = self._logits(text)
        if generate:
            full = self.enc(self._reply(text))
            mn = self.max_new if max_new is None else max_new
            res['out_ids'], res['terminated'] = full[:mn], len(full) < mn
            self.stats['decode_steps'] += min(len(full), mn)
        return res

    def _reply(self, text):
        on = not text.endswith('<think>\n\n</think>\n\n')
        mem, q = text.split('QUESTION: ', 1)
        q = q.split('<|im_end|>', 1)[0]
        recs = [tuple(m) for m in _REC_RE.findall(mem)]
        if q == CHECK_Q:
            return str(len(recs))
        if q == MAP_TEXT:                                       # düşünme kapalı olay dökümü
            if self.policy == 'LOOPS':
                return 'EPISODE=' * 2000
            return ''.join('EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s\n' % r for r in sim_view(self.policy, recs, None, 'MAP'))
        lot = re.search(r'of lot (L-\d+)', q).group(1)
        wrap = (lambda c: '<think>\nmemory check\n</think>\n\n' + c) if on else (lambda c: c)
        if 'switches A, B and C works' in q:                     # 957 regresyon sorusu
            return wrap('PRESS(SWITCH=A)')
        if not on:
            return sim_decide('IDEAL', recs, lot)
        v = sim_decide(self.policy, recs, lot)
        if v == 'TRUNCATE':
            return '<think>\n' + 'loop ' * (THINK_BUDGET + 500)
        return wrap(v)

    def _logits(self, text):
        np = self.np
        h = hashlib.sha256(text.encode()).digest()
        return np.frombuffer(h * 2, dtype=np.uint8).astype(np.float32)

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None, want_kv=False):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        res = {'first': {'top5': [], 'lens': {}}, 'logits': self._logits(text), 'n_prompt': len(ids), 'out_ids': full[:mn], 'terminated': len(full) < mn}
        if want_kv:
            prev, parts = [], []
            for seg in list(segments) + [list(suffix_ids)]:
                parts.append(self._sim_kv(prev, list(seg), len(prev)))
                prev = prev + list(seg)
            res['kv'] = self._snap(parts, list(range(len(ids))))
        return res

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_decide', 'render_map', 'render_cell', 'tail_period', 'render_reg957', 'parse_output', 'split_think', 'tm_check', '_ingest', '_greedy', 'call_tm', '_mount_tm',
                 'fuse_native', 'rephase_tm', 'perceive_tm', '_gen', 'run_cells', '_mount', '_load', 'form_sources', 'build_fusions', 'build_joint',
                 'source_lines', 'source_ids', 'record_text')
FORBIDDEN_ON_PATH = {'evaluate', 'decide', 'SimEngine', '_reply', 'check_records', 'THRESHOLDS', 'LADDER', 'env_step', 'cell_truth', 'integrity',
                     'WORLD_TRUTH', 'OFF_TRUTH', 'expected_value', 'candidates', 'mount_sources', 'policy_answer', 'policy_pattern', 'REF957', 'REF957_MEM', 'REG957_REF', '_act',
                     'tensor_diagnostics', 'map_truth', 'score_map', 'parse_map', 'REF959', 'sim_decide', 'sim_view', 'findings', 'SRC_TRUTH', 'think_relation_errors', 'kv_compare'}
SIM_ONLY_CLASSES = ('SimEngine', 'SimTok')


def isolation_check(src):
    """karar ve bellek yolu ile bütün TorchEngine: cevap anahtarı, dünya gerçeği, ortam, değerlendirici ve 957 referans çıktısı adlarına dokunamaz.
    Ortam (_act) dünyayı bilir; bu ortamın işidir ve modelin eylemini seçmez."""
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
    need = {'TorchEngine._ingest', 'TorchEngine._greedy', 'TorchEngine.fuse_native', 'TorchEngine.rephase_tm', 'TorchEngine.perceive_tm',
            'Session._gen', 'Session.run_cells', 'Session._mount', 'Session._load', 'Session.form_sources', 'Session.build_fusions', 'Session.build_joint',
            'render_decide', 'render_map', 'render_cell', 'render_reg957', 'parse_output', 'split_think', 'tm_check', 'TorchEngine.call_tm', 'TorchEngine._mount_tm', 'source_lines',
            'source_ids', 'record_text'}
    return {'ok': not bad and need <= seen, 'violations': bad, 'checked': sorted(seen), 'missing_checked': sorted(need - seen)}
# ============================================================================================================== session (runs in its OWN OS process)
def tail_period(ids, kmax=600):
    """TANI (cevap üretmez): çıktının sonundaki en uzun birebir periyodik bölüm (en az 3 periyot). {'period','length'} ya da boş"""
    best, n_ = {}, len(ids)
    for k in range(1, min(kmax, n_ // 3) + 1):
        n = 0
        while n + k < n_ and ids[-1 - n] == ids[-1 - n - k]:
            n += 1
        if n >= 2 * k and n + k > best.get('length', 0):
            best = {'period': k, 'length': n + k}
    return best


class Session:
    """Bir süreç = bir işletim sistemi süreci = bir model yüklemesi = tek rol (A, B, C, D, J). Süreç yalnız kendisine kopyalanan ebeveyn
    kartuşları okur (başka sürecin ham satırlarını, değerlendiriciyi, ortamı görmez). Ortam (dünya tablosu) yalnız _act'te."""

    def __init__(self, p, mode, sess_dir, io_dir, src_text, engine_factory, caps=None, plant=None):
        self.session, self.mode, self.role = int(p), mode, PROC_ROLE[int(p)]
        self.dir, io_dir = Path(sess_dir), Path(io_dir)
        self.bank_in, self.out_root = io_dir / 'in' / 'bank', io_dir / 'out'
        self.store_in, self.outs = None, {}
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.engine_factory, self.plant = src_text, engine_factory, plant
        self.caps = dict(proc_caps(self.session), **(caps or {}))
        self.count = {key: 0 for key in self.caps}
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.raw_fh = open(self.dir / 'raw.jsonl', 'x', encoding='utf-8')
        self.rows, self.gates, self.facts = [], {}, {'pid': os.getpid(), 'session': self.session, 'role': self.role}
        self.t_start, self.t_loaded = time.time(), None
        self.status, self.stop_info = 'RUNNING', None

    def gate(self, gname, passed, **detail):
        self.gates[gname] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=gname, passed=bool(passed), detail=jnorm(detail))
        say('P%d GATE %-34s %s %s' % (self.session, gname, 'PASS' if passed else 'FAIL', cjson(detail)[:100] if detail else ''))
        return passed

    def spend(self, key, n=1):
        self.count[key] += n
        if self.count[key] > self.caps[key]:
            stop('CAP %s %d > %d' % (key, self.count[key], self.caps[key]), 'BUDGET')
        if self.t_loaded is not None and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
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
            self.status = {'BUDGET': 'BUDGET_STOP', 'EARLY': 'EARLY_STOP'}.get(e.kind, 'TECHNICAL_STOP')
            self.stop_info = {'kind': e.kind, 'msg': e.msg}
            say('P%d STOP %s %s' % (self.session, self.status, e.msg))
            if e.kind != 'EARLY':
                (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        except Exception as e:
            self.status = 'TECHNICAL_STOP'
            self.stop_info = {'kind': 'EXCEPTION', 'msg': '%s: %s' % (type(e).__name__, e)}
            say('P%d STOP TECHNICAL_STOP %s' % (self.session, self.stop_info['msg']))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.raw_fh.close()
        er = self.facts.get('engine_end') or {}
        if self.status in ('COMPLETE', 'EARLY_STOP') and [g for g, v in self.gates.items() if not v['ok']]:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'GATE', 'msg': str([g for g, v in self.gates.items() if not v['ok']])}
        self.ledger.emit('END', status=self.status, counts=self.count)
        self.ledger.close()
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t_start, 1), 'after_load_s': round(time.time() - self.t_loaded, 1) if self.t_loaded else None,
                              'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'), 'load_s': self.facts.get('load_s'),
                              'vram_peak_alloc_gib': er.get('peak_alloc_gib'), 'forward_stats': er.get('forward_stats')}
        tech = {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'session': self.session, 'gates': self.gates, 'facts': self.facts,
                'counts': self.count, 'caps': self.caps, 'raw_sha256': jsha(self.rows), 'raw_rows': len(self.rows)}
        write_new(self.dir / 'technical.json', json.dumps(jnorm(tech), indent=1, sort_keys=True, ensure_ascii=False))
        say('P%d END %s %s' % (self.session, self.status, cjson(self.facts['cost'])[:200]))
        return 0 if self.status in ('COMPLETE', 'EARLY_STOP') else 1

    def _run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source_canonical'] = csha
        self.gate('S_SOURCE_INTEGRITY', csha == SOURCE_SHA256, canonical_sha256=csha)
        if csha != SOURCE_SHA256:
            stop('SOURCE_MISMATCH')
        self._check_inputs()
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
        self.run_session()
        self._finish_engine()

    def _finish_engine(self):
        self.facts['engine_end'] = er = self.E.end_report()
        vok = bool(er.get('weights_unchanged') and er.get('frozen') and (er.get('peak_alloc_gib') or 0) <= CFG['peak_alloc_stop_gib'])
        self.facts['vram_ok'] = vok
        self.gate('END_FROZEN_AND_VRAM', vok, peak_alloc_gib=er.get('peak_alloc_gib'), weights_unchanged=er.get('weights_unchanged'))
        if not vok:
            stop('END_ENGINE')

    def _check_inputs(self):
        """girdi beyaz listesi: P1/P2 hiçbir şey; P3/P4 yalnız 7 ebeveyn kartuş; P5 yalnız PRE+A0+A1. Fazladan/eksik dosya = STOP (sızıntı koruması)."""
        root = self.bank_in.parent
        have = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()) if root.is_dir() else []
        want = []
        for sp, cids in sorted(PROC_INPUTS[self.session].items()):
            want += ['bank/index_s%d.json' % sp, 'bank/fingerprints_s%d.json' % sp] + ['bank/cartridges/%s.akb' % c for c in cids]
        ents, txt_leak = {}, False
        for f in sorted(self.bank_in.glob('index_s*.json')):
            t = f.read_text()
            txt_leak = txt_leak or 'RECORD (' in t or 'WORKED' in t or 'FAILED' in t
            ents[int(f.name[7:-5])] = sorted(json.loads(t)['entries'])
        ok = sorted(want) == have and ents == {sp: sorted(c) for sp, c in PROC_INPUTS[self.session].items()} and not txt_leak
        self.gate('S_INPUT_WHITELIST', ok, files=len(have), cartridges=ents, unexpected=sorted(set(have) - set(want))[:5],
                  missing=sorted(set(want) - set(have))[:5], text_in_index=txt_leak)
        if not ok:
            stop('INPUT_NOT_ALLOWED %s' % sorted(set(have) ^ set(want))[:3])

    # ---------------------------------------------------------------- shared
    def _store(self, role):
        if role not in self.outs:
            self.outs[role] = CartStore(self.out_root / role, self.ledger, self.abi)
        return self.outs[role]

    def _load(self, cid):
        st = next((s_ for s_ in self.outs.values() if cid in s_.index), self.store_in)
        if st is None or cid not in st.index:
            stop('UNKNOWN_CID %s' % cid)
        return st.load_verified(cid), st.index[cid]['sha256']

    def _mount(self, cids):
        got = [self._load(c) for c in cids]
        loaded = [x for x, _ in got]
        tm_check(loaded)
        self.spend('mount_ops', len(cids))
        return loaded, [{'cid': c, 'file_sha256': sh, 'rows': int(x[0]['n'])} for c, (x, sh) in zip(cids, got)]

    def _gen(self, cid_row, cids, mode, q, menu, mx, extra, want_logits=False, want_kv=False):
        """karar yolu: tensör kartuşları diskten doğrulayarak tak (yeniden hesap yok), istem sonekini ekle, greedy üret, mekanik ayrıştır"""
        E = self.E
        self.spend('generations')
        loaded, lines = self._mount(cids)
        sfx = E.enc(E.tmpls[mode].suffix(q))
        t0 = time.perf_counter()
        r = E.call_tm(loaded, sfx, generate=True, want_logits=want_logits, max_new=mx, want_kv=want_kv)
        self.spend('generated_tokens', len(r['out_ids']))
        text = E.dec(r['out_ids'])
        pr = parse_output(mode, text, r['terminated'], menu)
        tt = (r['out_ids'].index(self.think_end) + 1) if self.think_end in r['out_ids'] else (len(r['out_ids']) if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        row = dict({'cell': cid_row, 'mode': mode, 'mount': lines, 'q_sha256': sha_s(q), 'menu': menu, 'n_prompt': r['n_prompt'], 'n_new': len(r['out_ids']),
                    'think_tokens': tt, 'terminated': r['terminated'], 'raw_text': text, 'parse': pr['parse'], 'value': pr['value'],
                    'final': pr['final'][:200], 'think_status': pr['think_status'], 'why': pr['why'], 'out_ids': r['out_ids'], 'out_sha256': jsha(r['out_ids']),
                    'tail_loop': tail_period(r['out_ids']),
                    'seconds': round(time.perf_counter() - t0, 3)}, **extra)
        if want_logits:
            row['_logits'] = r['logits']
        if want_kv:
            row['_kv'] = r['kv']
        return row

    def _fingerprint(self, mount):
        """süreçler arası parmak izi: tensör bellek + sabit kontrol sorusu, ilk adım logitlerinin en büyük K değeri (karar değildir)"""
        import numpy as np
        E = self.E
        self.spend('fingerprints')
        loaded, _ = self._mount(mount)
        r = E.call_tm(loaded, E.enc(E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'mount': list(mount), 'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top], 'n_prompt': r['n_prompt']}

    def _check_fingerprints(self):
        import numpy as np
        old = {}
        for f in sorted(self.bank_in.glob('fingerprints_s*.json')):
            old.update(json.loads(f.read_text()))
        cs = []
        for name in sorted(old):
            new = self._fingerprint(old[name]['mount'])
            a, b = np.asarray(new['values']), np.asarray(old[name]['values'])
            cs.append({'mem': name, 'top_ids_equal': new['ids'] == old[name]['ids'], 'rel_l2': float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))})
        ok = bool(cs) and all(x['top_ids_equal'] and x['rel_l2'] <= CFG['fingerprint_tol_rel_l2'] for x in cs)
        self.facts['cross_session'] = {'status': 'PASS' if ok else 'FAIL', 'cells': cs, 'pid': os.getpid()}
        self.gate('G_CROSS_SESSION_FINGERPRINTS', ok, cells=cs)
        if not ok:
            stop('CROSS_SESSION_FINGERPRINT')

    def _open_in(self):
        entries, order = {}, []
        for f in sorted(self.bank_in.glob('index_s*.json')):
            idx = json.loads(f.read_text())
            if cjson(idx['abi']) != cjson(self.abi):
                stop('BANK_ABI_MISMATCH %s' % f.name)
            entries.update(idx['entries'])
            order += idx['order']
        self.store_in = CartStore.open_existing(self.bank_in, self.ledger, self.abi, {'entries': entries, 'order': order})
        ok = all(self.store_in.load_verified(c)[0]['cid'] == c for c in self.store_in.order)
        self.gate('G_BANK_VERIFIED_FROM_DISK', ok, files=len(order), cids=order)

    def _meta(self, cid, role, n, kind):
        return {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'PROCESS%d_%s' % (self.session, self.role),
                'model_id': self.abi['model_id'], 'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.abi['NL'] - 1, 'n': n, 'p': 0,
                'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}

    def _write(self, store, cid, T, role):
        n = int(T['pos'].shape[1])
        self.spend('forges')
        return self._store(store).write(cid, self._meta(cid, role, n, 'TENSOR_H3' if 'h' in T else 'TENSOR'), T)

    def _seal_index(self, store, fingerprints=None):
        st = self._store(store)
        tag = 's%d' % self.session if store == 'bank' else 's%dw' % self.session
        write_new(self.out_root / store / ('index_%s.json' % tag), json.dumps(jnorm({'abi': self.abi, 'order': st.order, 'entries': st.index}), indent=1,
                                                                               sort_keys=True))
        if fingerprints is not None:
            write_new(self.out_root / store / ('fingerprints_%s.json' % tag), json.dumps(jnorm(fingerprints), indent=1, sort_keys=True))
        self.ledger.emit('INDEX_SEALED', store=store, cids=st.order)

    @staticmethod
    def _rel(a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    # ---------------------------------------------------------------- memory formation (P1/P2) and fusion (P3/P4/P5): no text, no evaluator
    def form_sources(self, names):
        """ORTAK ÖNEK + kaynaklar: her kaynak AYRI, taze takılmış PRE üzerine TEK ileri geçişle algılanır; bütün katman KV ve aynı geçişin H3'ü mühürlenir"""
        E, p = self.E, self.session
        T = E.perceive_tm([], self.prefix_ids, ORG_PRE)
        e = self._write('bank', 'PRE', T, 'PREFIX')
        self.raw({'cell': 'P%d|FORM|PRE' % p, 'phase': 'FORM', 'rows': len(self.prefix_ids), 'pos0': 0, 'pos_last': int(T['pos'][0][-1]), 'h3': False,
                  'tensor_digest': jsha(e['tensor_sha256']), 'ids_sha256': jsha(self.prefix_ids), 'file_sha256': e['sha256']})
        for name in names:
            loaded, _ = self._mount(['PRE'])
            ids = source_ids(E.enc, name)
            T = E.perceive_tm(loaded, ids, source_org(E.enc, name), want_h3=True)
            e = self._write('bank', name, T, 'SOURCE_' + name[0])
            self.raw({'cell': 'P%d|FORM|%s' % (p, name), 'phase': 'FORM', 'rows': len(ids), 'pos0': int(T['pos'][0][0]), 'pos_last': int(T['pos'][0][-1]),
                      'h3': 'h' in T, 'tensor_digest': jsha(e['tensor_sha256']), 'ids_sha256': jsha(ids), 'file_sha256': e['sha256']})
            say('P%d OLUŞUM %s: %d satır, konum %d..%d, bütün katman KV + H3, mühür %s' % (p, name, len(ids), int(T['pos'][0][0]), int(T['pos'][0][-1]),
                                                                                    e['sha256'][:12]))

    def _equiv(self, cell, name, mode='OFF'):
        """TEKNİK KAPI: takılan [PRE, kaynak] tensör bellek = aynı token dizisinin canlı işlenmesi. ON kipte 64 token: B1 için 'LIVE B1' ölçüsü.
        960 v1.1: aynı iki ileri geçişte, soru işlendikten hemen sonra (ilk üretim adımından önce) bütün katmanların K/V cache'i, satır
        konumları, uzunluk ve sonraki konum DOĞRUDAN bit düzeyinde karşılaştırılır (kaynak satırları ve soru satırları ayrı). Ek üretim yok.
        bit_identical = ilk adım logitleri tam eşit + çıktı tokenları eşit + bütün K/V ve konumlar bit eşit."""
        q, menu = render_decide(TARGET)
        mx = MAX_NEW[('EQ', mode)]
        m = self._gen(cell, ['PRE', name], mode, q, menu, mx, {'phase': 'EQUIV', 'lot': TARGET}, want_logits=True, want_kv=True)
        self.spend('direct_reference')
        src = source_ids(self.E.enc, name)
        nat = self.E.native_call([self.prefix_ids, src], self.E.enc(self.E.tmpls[mode].suffix(q)), max_new=mx, want_kv=True)
        rel = self._rel(m.pop('_logits'), nat['logits'])
        kv = kv_compare(m.pop('_kv'), nat.pop('kv'), len(self.prefix_ids) + len(src), self.abi['NL'])
        out_eq = m['out_ids'] == nat['out_ids']
        bit = bool(out_eq and rel == 0.0 and kv['all_bit_equal'])
        self.raw(dict(m, rel_l2=rel, out_equal_live=out_eq, bit_identical=bit, kv=kv))
        ok = out_eq and rel <= CFG['equiv_tol_rel_l2'] and m['n_prompt'] == nat['n_prompt'] and kv['positions_equal'] and kv['length_equal'] and \
            kv['next_pos_equal'] and kv['kv_rel_l2_max'] <= CFG['equiv_tol_rel_l2']
        self.facts.setdefault('equivalence', {})[name] = {'out_equal': out_eq, 'rel_l2': rel, 'bit_identical': bit, 'mode': mode, 'tokens': len(m['out_ids']),
                                                          'tol_rel_l2': CFG['equiv_tol_rel_l2'], 'kv': kv}
        self.gate('G_TENSOR_MOUNT_EQUALS_LIVE_TEXT_%s' % name, ok, out_equal=out_eq, rel_l2=rel, bit_identical=bit, mode=mode, kv=kv)
        say('P%d EQ %-4s logit_rel=%g çıktı_eşit=%s KV(kaynak)=%s KV(soru sonrası)=%s konum=%s katman=%d kv_rel_max=%g ilk_fark=%s -> bit_eşit=%s' % (
            self.session, name, rel, out_eq, kv['source_kv_bit_equal'], kv['question_cache_bit_equal'], kv['positions_equal'], kv['layers'],
            kv['kv_rel_l2_max'], kv['first_diff'], bit))
        if not ok:
            stop('MOUNT_NOT_EQUIVALENT')

    def _reg957(self):
        """957 REGRESYON (tanı): aynı önek + 957 P1|EP|R1|L0 sorusu, aynı bütçe; çıktı token hash'i değerlendiricide 957.log ile karşılaştırılır"""
        E = self.E
        mem = ['PRE']
        for k, (line, cid) in enumerate(zip(REC957, R957_CIDS)):          # 957 _perceive_groups ile aynı: satır + satır sonu ayrı kodlanır
            loaded, _ = self._mount(mem)
            T = E.perceive_tm(loaded, E.enc(line) + E.enc(RECORD_END), 11 + k)
            self._write('work', cid, T, 'REG957_OBS')
            mem.append(cid)
        for c in [c_ for c_ in PLAN if c_['phase'] == 'REG957']:
            q, menu = render_reg957(c['cell'])
            row = self.raw(self._gen(c['cell'], c['mount'], 'ON', q, menu, MAX_NEW[('S3', 'ON')], {'phase': 'REG957', 'lot': c['lot']}))
            say('P1 %-14s karar %-18s think=%-5d %4.0fs out=%s bellek=%s' % (c['cell'][3:], row['value'] or row['parse'], row['think_tokens'], row['seconds'],
                                                                         row['out_sha256'][:12], '+'.join(c['mount'])))

    def _rephase_gate(self):
        """TEKNİK KAPI: RoPE yeniden fazlama = modelin kendi ileri geçişi (önek 0'dan ve s'den); ayrıca gidiş-dönüş ve no-op"""
        import numpy as np
        s0 = CFG['rephase_probe_offset']
        T0 = self.E.perceive_tm([], self.prefix_ids, ORG_PRE)
        Ts = self.E.perceive_tm([], self.prefix_ids, ORG_PRE, start_pos=s0)
        R = self.E.rephase_tm(T0, np.arange(s0, s0 + len(self.prefix_ids)))
        NL = self.abi['NL']
        rk = max(self._rel(R['k%d' % i], Ts['k%d' % i]) for i in range(NL))
        rv = max(self._rel(T0['v%d' % i], Ts['v%d' % i]) for i in range(NL))
        back = self.E.rephase_tm(R, np.arange(len(self.prefix_ids)))
        rb = max(self._rel(back['k%d' % i], T0['k%d' % i]) for i in range(NL))
        noop = self.E.rephase_tm(T0, np.arange(len(self.prefix_ids)))
        rn = max(self._rel(noop['k%d' % i], T0['k%d' % i]) for i in range(NL))
        ok = max(rk, rv, rb) <= CFG['rephase_tol_rel_l2'] and rn <= 2e-4
        self.facts['rephase'] = {'k_rel_l2_max': rk, 'v_rel_l2_max': rv, 'roundtrip_rel_l2_max': rb, 'noop_rel_l2_max': rn, 'offset': s0,
                                 'tol': CFG['rephase_tol_rel_l2'], 'ok': ok}
        self.gate('G_ROPE_REPHASE_EQUALS_NATIVE', ok, **self.facts['rephase'])
        if not ok:
            stop('REPHASE_NOT_EQUIVALENT')

    def build_fusions(self, spec):
        """FK_b: B satırları (bütün katman) +nA konuma yeniden fazlanır. NA_ab: [PRE, A_a] takılı, B'nin H3'ünden üst katmanlar yeniden hesap.
        Ebeveyn kartuşlara yazılmaz; sonra hepsi diskten yeniden doğrulanır."""
        import numpy as np
        p, NL, cut = self.session, self.abi['NL'], self.abi['cut']
        npre = int(self._load('PRE')[0][0]['n'])
        der = []
        for b in spec['FK']:
            (mb, TB), _ = self._load(b)
            (ma, _), _ = self._load('A0')
            new = np.asarray(TB['pos'][0], dtype=np.int64) + int(ma['n'])
            R = self.E.rephase_tm({k_: v_ for k_, v_ in TB.items() if k_ != 'h'}, new)
            e = self._write('work', fk_cid(b), R, 'FUSED_FK')
            der.append({'cid': fk_cid(b), 'kind': 'FK', 'parents': [b], 'rows': int(R['pos'].shape[1]), 'pos0': int(R['pos'][0][0]),
                        'expect_pos0': npre + int(ma['n']), 'sha256': e['sha256'], 'tensor_digest': jsha(e['tensor_sha256'])})
        for a, b in spec['NA']:
            (mb, TB), _ = self._load(b)
            loaded, _ = self._mount(['PRE', a])
            new = np.asarray(TB['pos'][0], dtype=np.int64) + int(loaded[1][0]['n'])
            T = self.E.fuse_native(loaded, TB, new)
            R = self.E.rephase_tm({k_: v_ for k_, v_ in TB.items() if k_ != 'h'}, new)       # aynı süreçte FK alt katman karşılığı
            low = all(np.array_equal(T['k%d' % i], R['k%d' % i]) and np.array_equal(T['v%d' % i], TB['v%d' % i]) for i in range(cut + 1))
            up = [round(self._rel(T['v%d' % i], TB['v%d' % i]), 5) for i in range(cut + 1, NL)]
            e = self._write('work', na_cid(a, b), T, 'FUSED_NA')
            der.append({'cid': na_cid(a, b), 'kind': 'NA', 'parents': [a, b], 'rows': int(T['pos'].shape[1]), 'pos0': int(T['pos'][0][0]),
                        'expect_pos0': npre + int(loaded[1][0]['n']), 'lower_equal_fk': bool(low), 'upper_v_rel_vs_fk': [min(up), max(up)],
                        'sha256': e['sha256'], 'tensor_digest': jsha(e['tensor_sha256'])})
            self.gate('G_NA_LOWER_EQUALS_FK_%s' % na_cid(a, b), low)
        before = {c: self.store_in.index[c]['sha256'] for c in self.store_in.order}
        unchanged = all(self.store_in.load_verified(c)[0]['cid'] == c and file_sha(self.store_in.path_for(c)) == before[c] for c in self.store_in.order)
        self.gate('G_PARENTS_UNCHANGED_AFTER_FUSION', unchanged, parents=len(before))
        self.raw({'cell': 'P%d|BUILD' % p, 'phase': 'BUILD', 'parse': 'TENSOR', 'derived': der, 'parents_unchanged': unchanged, 'pre_rows': npre})
        for x in der:
            say('P%d FÜZYON %-6s <- %-7s %d satır konum %d.. %s%s' % (p, x['cid'], '+'.join(x['parents']), x['rows'], x['pos0'],
                                                                 ('alt=FK %s üst V fark %s' % (x['lower_equal_fk'], x['upper_v_rel_vs_fk'])) if x['kind'] == 'NA' else '',
                                                                 ''))
        self._seal_index('work')

    def build_joint(self):
        """JOINT (karantina, tanı): B metni [PRE, A_i] takılıyken canlı algılanır; sonuç yalnız bu süreçte kullanılır"""
        p = self.session
        der = []
        for a, b in [WORLD_SRC[w] for w in WORLDS]:
            loaded, _ = self._mount(['PRE', a])
            T = self.E.perceive_tm(loaded, source_ids(self.E.enc, b), source_org(self.E.enc, b))
            cid = mount_for('JOINT', a, b)[-1]
            e = self._write('work', cid, T, 'JOINT_LIVE')
            der.append({'cid': cid, 'kind': 'JOINT', 'parents': [a, b], 'rows': int(T['pos'].shape[1]), 'pos0': int(T['pos'][0][0]), 'sha256': e['sha256'],
                        'tensor_digest': jsha(e['tensor_sha256'])})
        self.raw({'cell': 'P%d|JBUILD' % p, 'phase': 'JBUILD', 'parse': 'TENSOR', 'derived': der})
        self._seal_index('work')

    # ---------------------------------------------------------------- decision path (no environment, no evaluator)
    def run_cells(self):
        """bu sürecin plan hücreleri sırayla; her karar mühürlü kartuşları diskten yeniden takar. P3: ilk 8 birincil karardan sonra maliyet kapısı."""
        p = self.session
        rows, early = [], False
        cells = [c for c in PLAN if c['p'] == p and c['phase'] not in ('EQUIV', 'REG957')]
        for i, c in enumerate(cells):
            mount = list(c['mount'])
            if self.plant == 'double_prefix' and i == 0:
                mount = ['PRE'] + mount                     # yalnız selftest: çift önek -> konum denetimi STOP
            q, menu = render_cell(c)
            extra = {k_: c[k_] for k_ in ('phase', 'lot', 'group') if k_ in c}
            mx = MAX_NEW[('MAP', 'OFF')] if c['phase'] == 'MAP' else MAX_NEW[('S3', 'ON')]
            row = self.raw(self._gen(c['cell'], mount, c['mode'], q, menu, mx, extra))
            rows.append(row)
            say('P%d %-24s -> %-18s think=%-5d %4.0fs | bellek=%s' % (p, c['cell'], (row['value'] or row['parse']) if c['phase'] != 'MAP' else
                                                                   'MAP %d token' % row['n_new'], row['think_tokens'], row['seconds'], '+'.join(mount)))
            if p == 3 and i + 1 == N_PRIMARY_FIRST:
                n = sum(1 for r in rows if r['parse'] == 'TRUNCATED')
                if n >= CFG['early_stop_truncations']:
                    self.raw({'cell': 'P3|EARLY_STOP', 'phase': 'EARLY_STOP', 'truncated': n, 'of': len(rows)})
                    early = {'truncated': n, 'of': len(rows), 'limit': CFG['early_stop_truncations']}
                    break
        return rows, early

    # ---------------------------------------------------------------- environment (NOT on the decision path)
    def _act(self, rows):
        """ORTAM: dünyası tanımlı hücrelerde (iki-kaynak, yan lot, yeniden inşa, JOINT) GEÇERLİ komut o dünyanın sabit tablosunda yürütülür"""
        for row in rows:
            c = PLAN_BY[row['cell']]
            if c['phase'] not in ENV_PHASES or row['parse'] != 'VALID' or cell_truth(c) is None:
                continue
            res = env_step(cell_truth(c), row['value'])
            self.raw({'cell': c['cell'] + '|ENV', 'phase': 'ENV', 'parse': 'ENV', 'lot': c['lot'], 'value': row['value'],
                      'result': res, 'decision': c['cell']})
            say('P%d ORTAM %-22s %s -> %s' % (self.session, c['cell'], row['value'], res))

    def run_session(self):
        role, p = self.role, self.session
        if role in ('A', 'B'):
            names = list(SRC_OF[role]) + FORM_EXTRA.get(p, [])
            self.form_sources(names)
            self._equiv('P%d|EQ_%s' % (p, role), names[0])
            if role == 'B':
                self._equiv('P2|EQ_B1', 'B1', mode='ON')
            if role == 'A':
                self._reg957()
            fps = {'PRE': self._fingerprint(['PRE'])}
            fps.update({n: self._fingerprint(['PRE', n]) for n in names})
            self._seal_index('bank', fps)
            return
        self._open_in()
        self._check_fingerprints()
        if role in ('C', 'D'):
            self._rephase_gate()
            self.build_fusions(PROC_BUILDS[p])
        else:
            self.build_joint()
        rows, early = self.run_cells()
        self._act(rows)
        if early:
            self.facts['early_stop'] = early
            self._finish_engine()
            stop('EARLY_TRUNCATION %s' % cjson(early), 'EARLY')


class _Skip(Exception):
    """zincir oluşmadı: sonraki süreçler bilerek başlatılmaz (teknik hata değil)"""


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

    def _spawn(self, p):
        exe = self.dir / ('%s_executed_source.py' % TEST_TAG)
        cmd = [sys.executable, '-u', str(exe), '--session', str(p), '--sess-dir', str(self.dir / ('s%d' % p)), '--io', str(self.dir / ('io%d' % p))]
        if self.mode != 'GPU':
            cmd += ['--simulate', '--policy', self.policy] + self.sim_flags
        if self.caps_override.get(p):
            cmd += ['--caps', json.dumps(self.caps_override[p])]
        if self.plant in ('double_prefix',) and p == 3:
            cmd += ['--plant', self.plant]
        say('SÜREÇ P%d (%s) başlıyor (yeni işletim sistemi süreci) | girdi %s' % (p, PROC_ROLE[p], cjson(PROC_INPUTS[p]) if PROC_INPUTS[p] else 'YOK'))
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(self.dir), env=dict(os.environ))
        for line in pr.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = pr.wait()
        self.ledger.emit('SESSION_EXIT', session=p, rc=rc, pid=pr.pid)
        tp = self.dir / ('s%d' % p) / 'technical.json'
        t = json.loads(tp.read_text()) if tp.is_file() else {'status': 'TECHNICAL_STOP', 'stop': {'msg': 'NO_TECHNICAL_FILE rc=%s' % rc}}
        self.facts['session%d' % p] = {'rc': rc, 'pid': pr.pid, 'status': t.get('status'), 'stop': t.get('stop')}
        sc = (t.get('facts') or {}).get('source_canonical')
        if not self.gate('O_SOURCE_EQUAL_P%d' % p, sc == canonical_source_sha(self.src_text), session=sc, orchestrator=canonical_source_sha(self.src_text)):
            stop('SOURCE_NOT_EQUAL_ACROSS_PROCESSES P%d' % p)
        if t.get('status') not in ('COMPLETE', 'EARLY_STOP'):
            stop('PROCESS%d %s %s' % (p, t.get('status'), (t.get('stop') or {}).get('msg')), 'BUDGET' if t.get('status') == 'BUDGET_STOP' else 'TECHNICAL')
        wf = (t.get('facts') or {}).get('weight_files')
        if self.mode == 'GPU':
            if p == 1:
                self.weight_ref = {f: x.get('stat') for f, x in (wf or {}).items()}
            else:
                same = bool(wf) and {f: x.get('stat') for f, x in wf.items()} == self.weight_ref
                if not self.gate('O_WEIGHTS_SAME_FILES_P%d' % p, same, files=len(wf or {})):
                    stop('WEIGHT_FILES_CHANGED P%d' % p)
        return t

    def _copy_set(self, p):
        """YALNIZ plandaki ebeveyn kartuşlar (dosya + yalnız o girdileri içeren indeks + parmak izi) kopyalanır; SHA doğrulanır"""
        db = self.dir / ('io%d/in/bank' % p)
        (db / 'cartridges').mkdir(parents=True, exist_ok=False)
        for sp, cids in sorted(PROC_INPUTS[p].items()):
            sb = self.dir / ('io%d/out/bank' % sp)
            idx = json.loads((sb / ('index_s%d.json' % sp)).read_text())
            fps = json.loads((sb / ('fingerprints_s%d.json' % sp)).read_text())
            for cid in cids:
                e = idx['entries'][cid]
                shutil.copyfile(sb / e['file'], db / e['file'])
                if file_sha(db / e['file']) != e['sha256']:
                    stop('BANK_COPY_SHA %s' % cid)
            write_new(db / ('index_s%d.json' % sp), json.dumps(jnorm({'abi': idx['abi'], 'order': list(cids), 'entries': {c: idx['entries'][c] for c in cids}}),
                                                                indent=1, sort_keys=True))
            write_new(db / ('fingerprints_s%d.json' % sp), json.dumps(jnorm({c: fps[c] for c in cids}), indent=1, sort_keys=True))
        self.gate('O_COPY_TO_P%d' % p, True, inputs={str(k): v for k, v in PROC_INPUTS[p].items()})
        if self.plant == 'corrupt_parent' and p == 3:          # yalnız selftest: mühürlü A0 kopyasında tek bit -> SHA STOP
            cp = db / 'cartridges' / 'A0.akb'
            b_ = bytearray(cp.read_bytes())
            b_[-7] ^= 1
            os.chmod(cp, 0o644)
            cp.write_bytes(bytes(b_))

    def _pre_identity(self):
        """P1 ve P2 öneklerinin tensör tensör bit eşitliği (iki kaynak yalnız ortak sabit öneki paylaşır)"""
        a = json.loads((self.dir / 'io1/out/bank/index_s1.json').read_text())['entries']['PRE']['tensor_sha256']
        b = json.loads((self.dir / 'io2/out/bank/index_s2.json').read_text())['entries']['PRE']['tensor_sha256']
        diff = sorted(k for k in a if a[k] != b.get(k))
        self.facts['pre_identical'] = not diff and sorted(a) == sorted(b)
        if not self.gate('O_PREFIX_IDENTICAL_P1_P2', self.facts['pre_identical'], tensors=len(a), differing=diff[:6]):
            stop('PREFIX_NOT_IDENTICAL %s' % diff[:3])

    def run(self):
        self.stage, self.skip_reason, self.weight_ref = 0, None, {}
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha,
                                'pinned_canonical': SOURCE_SHA256}
        try:
            if self.src_text:
                write_new(self.dir / ('%s_executed_source.py' % TEST_TAG), self.src_text)
            if not self.gate('O_SOURCE_INTEGRITY', bool(self.src_text) and csha == SOURCE_SHA256, **self.facts['source']):
                stop('SOURCE_MISMATCH (yapıştırma eksik/değişmiş) canonical=%s' % csha)
            self.proto = build_protocol()
            write_new(self.dir / 'protocol.json', json.dumps(jnorm(self.proto), indent=1, ensure_ascii=False, sort_keys=True))
            sc = structure_check()
            if not self.gate('O_SUFFICIENCY_AND_SHORTCUTS', sc['pass'], **sc):
                stop('PANEL %s' % sc['failures'][:3])
            iso = isolation_check(self.src_text)
            if not self.gate('O_DECISION_PATH_ISOLATION', iso['ok'], violations=iso['violations'], missing=iso['missing_checked']):
                stop('ISOLATION %s' % iso['violations'])
            for p in sorted(PROC_ROLE):
                if time.time() - self.t_start > CFG['run_time_cap_s']:
                    stop('RUN_TIME_CAP before P%d' % p, 'BUDGET')
                (self.dir / ('io%d' % p) / 'in').mkdir(parents=True)
                if PROC_INPUTS[p]:
                    self._copy_set(p)
                if self.plant == 'quarantine_input_leak' and p == 5:  # yalnız selftest: B1 kartuşu karantina sürecine sızdırılır -> STOP
                    shutil.copyfile(self.dir / 'io2/out/bank/cartridges/B1.akb', self.dir / 'io5/in/bank/cartridges/B1.akb')
                if self.plant == 'leak_a_into_b' and p == 2:      # yalnız selftest: A kartuşu B sürecine sızdırılır -> beyaz liste STOP
                    (self.dir / 'io2/in/bank/cartridges').mkdir(parents=True)
                    shutil.copyfile(self.dir / 'io1/out/bank/cartridges/A0.akb', self.dir / 'io2/in/bank/cartridges/A0.akb')
                t = self._spawn(p)
                self.stage = p
                if p == 2:
                    self._pre_identity()
                if t.get('status') == 'EARLY_STOP':
                    self.facts['early_stop'] = (t.get('facts') or {}).get('early_stop') or True
                    self.skip_reason = 'P%d: %s' % (p, (t.get('stop') or {}).get('msg'))
                    raise _Skip()
            self.facts['tensor_diagnostics'] = tensor_diagnostics(self.dir)
            self.status = 'COMPLETE'
        except _Skip:
            self.status = 'COMPLETE'
            say('ERKEN DURMA (maliyet kapısı): %s; kalan süreçler başlatılmadı. Hüküm INCONCLUSIVE_TRUNCATION.' % self.skip_reason)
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
        res, tech = collect_and_evaluate(self.dir, self.status, self.stop_info, self.mode, self.gates, self.facts, skip_reason=self.skip_reason)
        v = res['verdict']
        proto = getattr(self, 'proto', None) or build_protocol()
        verdict = {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
                   'source': self.facts.get('source'), 'protocol_sha256': proto['protocol_sha256'], 'verdict': v, 'gpu_verified_by_author': False}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'tech': tech, 'facts': self.facts, 'gates': self.gates}), indent=1, sort_keys=True,
                                                          ensure_ascii=False))
        write_new(self.dir / 'results.json', json.dumps(jnorm(res), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'verdict.json', json.dumps(jnorm(verdict), indent=1, sort_keys=True, ensure_ascii=False))
        write_new(self.dir / 'config_manifest.json', json.dumps(jnorm({'test': TEST_TAG, 'version': VERSION, 'seed': SEED, 'cfg': CFG, 'caps': CAPS,
                                                                        'plan_cells': len(PLAN), 'thresholds': THRESHOLDS, 'schedule': SCHEDULE,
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
        for r in rows:                                  # makine okur döküm: --recompute-log bu satırlardan hükmü yeniden hesaplar
            say('ROWJSON ' + cjson({k: r.get(k) for k in LOG_ROW_KEYS if k in r}))
        say('TECHJSON ' + cjson(tech))
        say('VERDICTJSON ' + cjson({'label': v['LABEL'], 'label_if_real': v.get('label_if_real'), 'flags': v.get('all_flags'), 'codes': v.get('codes'),
                                    'protocol_sha256': proto['protocol_sha256'],
                                    'source_canonical': (self.facts.get('source') or {}).get('canonical_sha256')}))
        say('RECEIPT %s | ZIP %s sha256=%s' % (receipt['receipt_sha256'], zpath, zsha))
        arch = archive(self, zpath, zsha)
        say('%s | %s | run_id=%s | DRIVE=%s' % (TEST, v['LABEL'], self.run_id, arch.get('dest') or arch['status']))
        return verdict, res, zpath


def _proc_dirs(run_dir):
    ds = [p for p in Path(run_dir).glob('s*') if p.is_dir() and re.fullmatch(r's\d+', p.name)]
    return sorted(ds, key=lambda p: int(p.name[1:]))


def load_rows(run_dir):
    rows = []
    for d in _proc_dirs(run_dir):
        p = d / 'raw.jsonl'
        if p.is_file():
            rows += [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    return rows


def _read_work(run_dir, p, cid):
    """orkestratör: süreç p'nin türetilmiş kartuşunu SALT OKUMA (dosya/başlık/tensör SHA doğrulamalı)"""
    w = Path(run_dir) / ('io%d/out/work' % p)
    idx = json.loads((w / ('index_s%dw.json' % p)).read_text())
    st = CartStore.open_existing(w, None, idx['abi'], {'entries': {cid: idx['entries'][cid]}, 'order': [cid]})
    return st.load_verified(cid)[1], idx['entries'][cid]['tensor_sha256']


def tensor_diagnostics(run_dir):
    """TANI (model yok, salt okuma, hükme girmez): (1) P4 yeniden inşa = P3 türevleri mi (tensör tensör); (2) FK ve NA satırlarının, aynı
    konumdaki JOINT (canlı algı) satırlarına katman başına göreli uzaklığı"""
    import numpy as np
    out = {'rebuild': {}, 'to_joint': {}}
    for cid in [fk_cid(b) for b in PROC_BUILDS[4]['FK']] + [na_cid(a, b) for a, b in PROC_BUILDS[4]['NA']]:
        try:
            _, s3 = _read_work(run_dir, 3, cid)
            _, s4 = _read_work(run_dir, 4, cid)
            out['rebuild'][cid] = {'tensors_equal': sum(1 for k in s3 if s3[k] == s4.get(k)), 'of': len(s3), 'bit_exact': s3 == s4}
        except Exception as e:
            out['rebuild'][cid] = {'error': '%s' % type(e).__name__}
    rel = lambda x, y: float(np.linalg.norm(x.astype(np.float64) - y.astype(np.float64)) / (np.linalg.norm(y.astype(np.float64)) + 1e-12))
    for w in WORLDS:
        a, b = WORLD_SRC[w]
        try:
            J, _ = _read_work(run_dir, 5, 'J_%s%s' % (a[1], b[1]))
            Xs = [('NA', _read_work(run_dir, 3, na_cid(a, b))[0])]
            if b in PROC_BUILDS[3]['FK']:
                Xs.append(('FK', _read_work(run_dir, 3, fk_cid(b))[0]))
            nl = sum(1 for k in J if re.fullmatch(r'k\d+', k))
            d = {}
            for nm, X in Xs:
                ks = [rel(X['k%d' % i], J['k%d' % i]) for i in range(nl)]
                vs = [rel(X['v%d' % i], J['v%d' % i]) for i in range(nl)]
                c = 4 if nl == 36 else 2
                d[nm] = {'k_low': round(float(np.mean(ks[:c])), 4), 'k_up': round(float(np.mean(ks[c:])), 4), 'v_low': round(float(np.mean(vs[:c])), 4),
                         'v_up': round(float(np.mean(vs[c:])), 4), 'pos_equal': bool(np.array_equal(X['pos'], J['pos']))}
            out['to_joint'][w] = d
        except Exception as e:
            out['to_joint'][w] = {'error': '%s' % type(e).__name__}
    return out


def collect_and_evaluate(run_dir, status, stop_info, mode, gates, orch_facts=None, skip_reason=None):
    run_dir = Path(run_dir)
    techs, lchain, raw_eq = {}, {}, True
    for d in _proc_dirs(run_dir):
        k = d.name[1:]
        tp = d / 'technical.json'
        if not tp.is_file():
            continue
        techs[k] = json.loads(tp.read_text())
        ev = d / 'events.jsonl'
        lchain[k] = {'ok': Ledger.verify(ev)[0] if ev.is_file() else False}
        rp = d / 'raw.jsonl'
        raw_eq = raw_eq and rp.is_file() and jsha([json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines()]) == techs[k]['raw_sha256']
    stage = len(techs)
    of = orch_facts or {}
    tech = {'status': status, 'orchestrator_status': status, 'stop': stop_info, 'mode': mode, 'ledger_chain': lchain, 'raw_file_equal': raw_eq and stage > 0,
            'stage': stage, 'skip_reason': skip_reason if skip_reason is not None else of.get('skip_reason'), 'early_stop': of.get('early_stop'),
            'pre_identical': of.get('pre_identical'), 'tensor_diagnostics': of.get('tensor_diagnostics'),
            'equivalence': {k: t['facts'].get('equivalence') for k, t in techs.items() if t['facts'].get('equivalence')},
            'gates_failed': [g for g, v in gates.items() if not v['ok']] + [('P%s:' % k) + g for k, t in techs.items() for g, v in t['gates'].items() if not v['ok']],
            'rephase': next((t['facts'].get('rephase') for t in techs.values() if t['facts'].get('rephase')), None),
            'cross_session': {k: (t['facts'].get('cross_session') or {}).get('status') for k, t in techs.items() if k not in ('1', '2')},
            'source_equal': stage > 0 and all(t['facts'].get('source_canonical') == SOURCE_SHA256 for t in techs.values()),
            'vram_ok': stage > 0 and all(t['facts'].get('vram_ok') is True for t in techs.values()),
            'sessions': {k: {'status': t.get('status'), 'pid': t['facts'].get('pid'), 'role': t['facts'].get('role'), 'cost': t['facts'].get('cost'),
                             'versions': t['facts'].get('versions'), 'gpu': t['facts'].get('gpu')} for k, t in techs.items()}}
    if status == 'COMPLETE' and (tech['gates_failed'] or not tech['raw_file_equal'] or not all(x['ok'] for x in lchain.values())):
        tech['status'] = 'TECHNICAL_STOP'
    res = evaluate(build_protocol(), load_rows(run_dir), tech)
    return res, tech


CSV_COLS = ('cell', 'session', 'phase', 'method', 'world', 'lot', 'mode', 'parse', 'value', 'result', 'think_status', 'n_prompt', 'n_new', 'think_tokens',
            'terminated', 'seconds', 'why', 'q_sha256', 'out_sha256')
LOG_ROW_KEYS = ('out_ids', 'tail_loop', 'group', 'bit_identical', 'kv', 'cell', 'session', 'phase', 'method', 'world', 'lot', 'src', 'pair', 'of', 'mode', 'parse', 'value', 'result', 'decision', 'n_prompt',
                'n_new', 'think_tokens', 'think_status', 'terminated', 'seconds', 'q_sha256', 'out_sha256', 'final', 'why', 'mount', 'rows', 'pos0', 'pos_last',
                'h3', 'tensor_digest', 'ids_sha256', 'file_sha256', 'derived', 'parents_unchanged', 'pre_rows', 'rel_l2', 'out_equal_live', 'truncated', 'raw_text')


def write_cells_csv(path, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(CSV_COLS)
    for r in rows:
        w.writerow([r.get(k) for k in CSV_COLS])
    write_new(path, buf.getvalue())


def render_summary(run, res, tech, verdict):
    v, f = res['verdict'], res['findings']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else '') + '   [TANI: başarı etiketi yoktur]',
         'BULGULAR    %s' % ', '.join(v.get('codes') or []),
         'STATUS      %s %s | çalışan süreç %d/%d' % (tech['status'], tech.get('stop') or '', tech['stage'], len(PROC_ROLE)),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         '--- YERELLEŞTİRME (önceden kayıtlı matris)']
    L += ['  - ' + x for x in f['localization']]
    L.append('  B1 takılı = canlı (EQ_B1: soru sonrası bütün katman K/V + konum bit karşılaştırması, ON 64 token): %s | tek kaynak B1: %s | W01 L-90 NA/JOINT: %s | W00 L-90 NA/JOINT: %s' % (
        cjson(f['physical_equals_live_B1']), f['single_source_B1'], f['fused_pair_W01_L90'], f['fused_pair_W00_L90']))
    L.append('  sıra (B1R): %s | harf (B1X): %s | soru (B1 L-91): %s | NA hedef L-47: %s | REG957_MEM: %s' % (
        f['order'], f['letter'], f['question'], cjson(f['na_target']), cjson(f['reg957_mem'])))
    L.append('--- ZİNCİR (ilk kırılan halka: %s)' % (res['chain']['first_break'] or 'YOK'))
    for x in res['chain']['links']:
        L.append('  %-3s %-52s %s' % ('OK' if x['ok'] else 'X', x['link'], x['detail'][:120]))
    L.append('--- KARARLAR (düşünme açık, greedy, 3072)')
    for c, d in res['decisions'].items():
        L.append('  %-20s %-7s bellek=%-14s beklenen=%-16s eylem=%-16s %-9s düşünme=%-5s ortam=%-14s anlatılan E6=%s E10=%s düşünme-ilişki-hatası=%s döngü=%s' % (
            c, d['group'], d['mount'], d['expected'], d['got'], d['class'], d['think'], d['result'], d['narrated_E6'], d['narrated_E10'],
            cjson([x['episode'] + ':' + ','.join(x['said']) for x in (d.get('think_wrong_lot') or [])]), cjson(d['tail_loop'])))
    L.append('--- MAP (düşünme kapalı olay dökümü; tam doğru = 5 alan birlikte)')
    for c, d in res['maps'].items():
        if d.get('status') != 'MEASURED':
            L.append('  %-22s bellek=%-14s %s %s' % (c, d.get('mount'), d.get('status'), d.get('why') or ''))
            continue
        L.append('  %-22s bellek=%-14s EIB %s/%s sıra=%s yanlış-lot=%s eksik=%s uydurma=%s tekrar=%s karışım=%s E6=%s E10=%s çözülemeyen satır=%s' % (
            c, d['mount'], d['exact'], d['n_true'], d['order_ok'], cjson(d['wrong_lot']), d['missing'], d['hallucinated'], d['duplicate'], cjson(d['merge']),
            cjson(d['e6']), cjson(d['e10']), d['unparsed_lines']))
    L.append('--- İLİŞKİ HATASI KANALLARI (ayrı): MAP sorgusu (düşünme kapalı) | ana kararın kendi düşünmesi (betimleyici)')
    L.append('  MAP_QUERY:      %s' % cjson([x for x in f['readout_vs_decision'] if x.get('channel') == 'MAP_QUERY']))
    L.append('  DECISION_THINK: %s' % cjson([x for x in f['readout_vs_decision'] if x.get('channel') == 'DECISION_THINK']))
    L.append('--- 959 İLE YENİDEN ÜRETİM')
    for c, x in f['repro_959'].items():
        L.append('  %-20s (959 %s) 959=%-16s şimdi=%-16s çıktı tokenları eşit=%s' % (c, x['cell_959'], x['value_959'], x['value'], x['out_equal_959']))
    L.append('  tensör özetleri 959 ile eşit: %s' % cjson(f['tensors_equal_959']))
    L.append('  P4 yeniden inşa bit eşit: %s' % cjson(f['rebuild_bit_exact']))
    L.append('--- OLUŞUM')
    for x in res['formation']:
        L.append('  %-14s satır %-4s konum %s..%s H3 %-5s tensör özeti %s' % (x['cell'], x['rows'], x['pos0'], x['pos_last'], x['h3'], (x['tensor_digest'] or '')[:16]))
    L.append('  ÖNEK P1 == P2: %s | EQ: %s | RoPE: %s' % (tech.get('pre_identical'), cjson(tech.get('equivalence')), cjson(tech.get('rephase'))))
    td = tech.get('tensor_diagnostics') or {}
    for w, d in (td.get('to_joint') or {}).items():
        L.append('  %s türev satırlarının JOINT\'e uzaklığı (alt/üst K,V): %s' % (w, cjson(d)))
    sm = res['summary']
    L.append('SÜRE        üretim %s | token %s | saniye %s' % (sm['generations'], cjson(sm['tokens']), cjson(sm['seconds'])))
    L.append('KURALLAR    %s' % ' | '.join(v['label_rules']))
    L.append('SINIRLAR    %s' % v['limits'])
    return '\n'.join(L)


def recompute_log(path):
    """yalnız konsol .log'undan: ROWJSON + TECHJSON satırlarıyla hükmü yeniden hesaplar ve log'daki etiketle karşılaştırır (kişisel dosya gerekmez)"""
    rows, tech, vj = [], None, None
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.rstrip('\r')
        if line.startswith('ROWJSON '):
            rows.append(json.loads(line[8:]))
        elif line.startswith('TECHJSON '):
            tech = json.loads(line[9:])
        elif line.startswith('VERDICTJSON '):
            vj = json.loads(line[12:])
    if tech is None or vj is None:
        return {'ok': False, 'why': 'ROWJSON/TECHJSON/VERDICTJSON bulunamadı'}
    proto = build_protocol()
    res = evaluate(proto, rows, tech)
    v = res['verdict']
    ok = v['LABEL'] == vj['label'] and v.get('label_if_real') == vj.get('label_if_real') and proto['protocol_sha256'] == vj['protocol_sha256'] and \
        v.get('codes') == vj.get('codes')
    return {'ok': ok, 'label_recomputed': v['LABEL'], 'label_in_log': vj['label'], 'label_if_real': v.get('label_if_real'), 'codes': v.get('codes'), 'localization': v.get('localization'), 'flags': v.get('all_flags'),
            'protocol_equal': proto['protocol_sha256'] == vj['protocol_sha256'], 'rows': len(rows), 'summary': res['summary']}


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB957_DRIVE')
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
    """ham kayıtlardan bağımsız yeniden hesap: protokol, olay defterleri, bütün kartuş SHA'ları, results/verdict/receipt, özet etiketi"""
    run_dir = Path(run_dir)
    proto = json.loads((run_dir / 'protocol.json').read_text())
    proto_ok = jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto.get('protocol_sha256') == build_protocol()['protocol_sha256']
    tj = json.loads((run_dir / 'technical.json').read_text())
    st = tj['tech'].get('orchestrator_status', tj['tech']['status'])
    res, tech = collect_and_evaluate(run_dir, st, tj['tech'].get('stop'), tj['tech']['mode'], tj['gates'], tj.get('facts'), skip_reason=tj['tech'].get('skip_reason'))
    same = jsha(jnorm(res)) == jsha(json.loads((run_dir / 'results.json').read_text()))
    chains = {str(p.relative_to(run_dir)): Ledger.verify(p)[0] for p in sorted(run_dir.rglob('events.jsonl'))}
    bank_ok, nb = True, 0
    for f in sorted(run_dir.glob('io*/*/*/index_s*.json')):
        for e in json.loads(f.read_text())['entries'].values():
            nb += 1
            bank_ok = bank_ok and (f.parent / e['file']).is_file() and file_sha(f.parent / e['file']) == e['sha256']
    receipt = json.loads((run_dir / 'receipt.json').read_text())
    files_ok = all((run_dir / f).is_file() and file_sha(run_dir / f) == m['sha256'] for f, m in receipt['files'].items())
    receipt_ok = jsha({k: v for k, v in receipt.items() if k != 'receipt_sha256'}) == receipt['receipt_sha256']
    lab = res['verdict']['LABEL']
    labels_ok = json.loads((run_dir / 'verdict.json').read_text())['verdict']['LABEL'] == lab and receipt['label'] == lab and \
        ('LABEL       %s' % lab) in (run_dir / 'summary.txt').read_text()
    ok = same and all(chains.values()) and bank_ok and files_ok and receipt_ok and proto_ok and labels_ok
    v = res['verdict']
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'codes': v.get('codes'),
            'flags': v.get('all_flags'), 'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'bank_entries_checked': nb, 'files_ok': files_ok,
            'receipt_ok': receipt_ok, 'protocol_ok': proto_ok, 'labels_consistent': labels_ok}

# ============================================================================================================== CPU self-tests
def _ideal_map(mount, mutate=None):
    recs = map_truth(mount)
    if mutate:
        recs = mutate(recs)
    return ''.join('EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s\n' % r for r in recs)


def synth_rows(fn=None, fn_map=None):
    """eksiksiz sentetik satırlar (yalnız değerlendirici sınırları). fn(hücre) -> komut | 'TRUNCATED' | 'INVALID'; fn_map(hücre) -> (metin, sonlandı)"""
    proto = build_protocol()
    rows = []
    P = lambda v: ({'parse': 'VALID', 'value': v} if v in MENU else {'parse': v, 'value': None})
    for p in (1, 2):
        for k, cid in enumerate(FORM_CIDS[p]):
            rows.append({'cell': 'P%d|FORM|%s' % (p, cid), 'session': p, 'phase': 'FORM', 'rows': 29 if k == 0 else (161 if p == 1 else 162),
                         'pos0': 0 if k == 0 else 29, 'h3': k > 0, 'tensor_digest': 'x%d%s' % (p, cid)})
    for p in (3, 4):
        der = [{'cid': na_cid(a, b), 'kind': 'NA', 'parents': [a, b], 'rows': 162, 'pos0': 190, 'expect_pos0': 190, 'lower_equal_fk': True,
                'tensor_digest': 'y' + na_cid(a, b)} for a, b in PROC_BUILDS[p]['NA']]
        rows.append({'cell': 'P%d|BUILD' % p, 'session': p, 'phase': 'BUILD', 'derived': der, 'parents_unchanged': True})
    rows.append({'cell': 'P5|JBUILD', 'session': 5, 'phase': 'JBUILD', 'derived': []})
    for c in PLAN:
        base = {'cell': c['cell'], 'session': c['p'], 'phase': c['phase'], 'lot': c['lot'], 'mode': c['mode'], 'n_new': 9, 'seconds': 1.0,
                'mount': [{'cid': x} for x in c['mount']], 'terminated': True}
        if c['phase'] == 'MAP':
            txt, term = fn_map(c) if fn_map else (_ideal_map(c['mount']), True)
            rows.append(dict(base, q_sha256=proto['question_sha256']['MAP'], raw_text=txt, terminated=term, parse='INVALID', value=None, out_sha256=sha_s(txt)))
            continue
        if c['phase'] == 'EQUIV':
            v = TEST_CMD
        elif c['phase'] == 'REG957':
            v = REG957_REF[c['cell']]['value']
        else:
            v = fn(c) if fn else expected_value(c['mount'], c['lot'])
        q = proto['question_sha256'][c['cell'] if c['phase'] == 'REG957' else c['lot']]
        osha = REG957_REF[c['cell']]['out_sha256'] if c['phase'] == 'REG957' else sha_s(str(v))
        r = dict(base, q_sha256=q, out_sha256=osha, raw_text='<think>\nx\n</think>\n\n%s' % v, group=c.get('group'), **P(v))
        rows.append(r)
        if c['phase'] in ENV_PHASES and r['parse'] == 'VALID' and cell_truth(c) is not None:
            rows.append({'cell': c['cell'] + '|ENV', 'session': c['p'], 'phase': 'ENV', 'parse': 'ENV', 'lot': c['lot'], 'value': v,
                         'result': env_step(cell_truth(c), v), 'decision': c['cell']})
    return rows


_KV_OK = {'all_bit_equal': True, 'source_kv_bit_equal': True, 'question_cache_bit_equal': True, 'positions_equal': True, 'length_equal': True,
          'next_pos_equal': True, 'layers': 36, 'tensors_compared': 72, 'first_diff': None, 'kv_rel_l2_max': 0.0}


def synth_tech(**kw):
    n = kw.pop('stage', len(PROC_ROLE))
    t = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {str(p): {'ok': True} for p in range(1, n + 1)},
         'cross_session': {str(p): 'PASS' for p in range(3, n + 1)}, 'source_equal': True, 'vram_ok': True, 'stage': n, 'pre_identical': True,
         'equivalence': {'1': {'A0': {'out_equal': True, 'rel_l2': 0.0, 'bit_identical': True, 'kv': _KV_OK}},
                         '2': {'B0': {'out_equal': True, 'rel_l2': 0.0, 'bit_identical': True, 'kv': _KV_OK},
                               'B1': {'out_equal': True, 'rel_l2': 0.0, 'bit_identical': True, 'kv': _KV_OK}}},
         'rephase': {'ok': True},
         'tensor_diagnostics': {'rebuild': {c_: {'bit_exact': True} for c_ in [fk_cid(b) for b in PROC_BUILDS[4]['FK']] +
                                            [na_cid(a, b) for a, b in PROC_BUILDS[4]['NA']]}},
         'sessions': {str(p): {'status': 'COMPLETE'} for p in range(1, n + 1)}}
    t.update(kw)
    return t


def selftest(src_text):
    import tempfile, contextlib, types
    import numpy as np
    results = []

    def check(name, ok, detail=''):
        results.append((name, bool(ok), str(detail)[:300]))
        say('SELFTEST %-56s %s %s' % (name, 'PASS' if ok else 'FAIL', str(detail)[:200]))

    def sim_run(tmp, policy='IDEAL', src=None, flags=(), caps=None, drive=False, drive_root=None, plant=None):
        r = Run('SIMULATION', tmp, drive, src or src_text, 'TEST', policy=policy, sim_flags=flags, caps=caps, drive_root=drive_root, plant=plant)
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
    check('decision_and_memory_path_isolation', iso['ok'], iso['violations'] or iso['missing_checked'])
    AC = "            row = self.raw(self._gen(c['cell'], mount, c['mode'], q, menu, mx, extra))"
    AF = "        for a, b in spec['NA']:"
    AJ = "            T = E.perceive_tm(loaded, ids, source_org(E.enc, name), want_h3=True)"
    AM = "    return MAP_TEXT, []"
    for tag, old, new in (('cells_read_expected', AC, "            _e = expected_value\n" + AC), ('cells_read_map_truth', AC, "            _e = map_truth\n" + AC),
                          ('cells_read_ref959', AC, "            _e = REF959\n" + AC), ('fusion_reads_off_truth', AF, "        _e = OFF_TRUTH\n" + AF),
                          ('formation_reads_evaluator', AJ, "            _e = evaluate\n" + AJ), ('map_question_reads_scorer', AM, "    _e = score_map\n" + AM)):
        if old in src_text:
            check('leak_planted_%s_detected' % tag, not isolation_check(src_text.replace(old, new, 1))['ok'])
        else:
            check('leak_planted_%s_detected' % tag, False, 'anchor not found')
    code_only = '\n'.join(l for l in src_text.splitlines() if not l.lstrip().startswith('#'))
    banned = [w for w in ('logits_processor', 'LogitsProcessor', 'bad_words_ids', 'force_words', 'prefix_allowed_tokens', 'register_forward_hook',
                          'optimizer', '.backward(', 'peft', 'LoraConfig', 'drive.files', 'do_sample=True', 'HF_TOKEN', 'userdata.get') if w in code_only.replace("'" + w + "'", '')]
    check('no_forbidden_mechanisms_or_secrets', not banned, banned)
    check('hub_anonymous_and_pinned', src_text.count('token=False') >= 4 and "'bitsandbytes==0.51.0'" in src_text and "'accelerate==1.16.0'" in src_text and
          'revision=MODEL_REVISION' in src_text)
    check('canonical_sha_pinned', canonical_source_sha(src_text) == SOURCE_SHA256)
    check('vram_gates_in_source', CFG['peak_alloc_stop_gib'] == 12.0 and CFG['min_free_after_load_gib'] == 3.0 and CFG['reserve_gib'] == 2.0)
    tree = ast.parse(src_text)
    fn = {}
    for c in ast.walk(tree):
        if isinstance(c, ast.ClassDef) and c.name != 'SimEngine':
            fn.update({n.name: n for n in c.body if isinstance(n, ast.FunctionDef)})
    fn.update({n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)})
    txt_names = {'enc', 'dec', 'record_text', 'source_lines', 'source_ids', 'render_decide', 'split_think', 'parse_output', 'tok', 'render_map'}
    used = lambda f: {x.attr if isinstance(x, ast.Attribute) else getattr(x, 'id', None) for x in ast.walk(fn[f])}
    MEMF = ('build_fusions', 'fuse_native', 'rephase_tm', 'tm_concat', 'tm_select', 'tm_check', '_mount_tm', '_seal_index', '_copy_set', 'tensor_diagnostics')
    check('fusion_and_mount_have_no_text_path', all(not (used(f) & txt_names) for f in MEMF), {f: sorted(used(f) & txt_names) for f in MEMF})
    # ---------------- T2 panel, parsers, scorers
    sc = structure_check()
    check('panel_structure_and_959_identity', sc['pass'], sc['failures'])
    check('call_list_counts', sc['decisions_on'] == 12 and sc['maps'] == 9 and len(PLAN) == 23, (sc['decisions_on'], sc['maps'], len(PLAN)))
    check('reg957_mem_question_equal_957', sha_s(render_reg957('P1|REG957_MEM')[0]) == REF957_MEM['q_sha256'])
    check('map_question_same_bytes_everywhere', len({sha_s(render_cell(c)[0]) for c in PLAN if c['phase'] == 'MAP'}) == 1 and
          not re.search(r'L-\d|E\d|DEV-|WORKED|FAILED', MAP_TEXT))
    tr = map_truth(['PRE', 'B1'])
    ok_rows = [tuple(r) for r in tr]
    s_ = score_map(ok_rows, tr)
    check('map_exact_all_correct', s_['all_correct'] and s_['eib'] == 1.0, s_)
    wl = [r if r[0] != 'E10' else (r[0], r[1], 'L-47', r[3], r[4]) for r in ok_rows]
    s_ = score_map(wl, tr)
    check('map_wrong_lot_with_right_switch_result_scores_zero', s_['exact'] == 4 and s_['wrong_lot'] == [{'episode': 'E10', 'said': 'L-47', 'true': 'L-91',
                                                                                                         'other_fields_ok': True}] and s_['e10']['full'] is False, s_)
    s_ = score_map([r for r in ok_rows if r[0] != 'E10'], tr)
    check('map_e10_omitted_is_missing_not_correct', s_['missing'] == ['E10'] and not s_['all_correct'], s_)
    s_ = score_map(ok_rows + [ok_rows[-1]], tr)
    check('map_event_written_twice', s_['duplicate'] == ['E10'] and not s_['all_correct'], s_)
    s_ = score_map(ok_rows + [('E99', 'DEV-999', 'L-47', 'A', 'FAILED')], tr)
    check('map_hallucinated_event', s_['hallucinated'] == ['E99'] and not s_['all_correct'], s_)
    mg = [r if r[0] != 'E10' else ('E10', 'DEV-685', 'L-91', 'C', 'WORKED') for r in ok_rows]
    s_ = score_map(mg, tr)
    check('map_two_events_merged', s_['merge'] and s_['merge'][0]['episode'] == 'E10' and 'E9' in s_['merge'][0]['fields_from'], s_['merge'])
    trR = map_truth(['PRE', 'B1R'])
    s_ = score_map(ok_rows, trR)
    check('map_b1r_identity_vs_order_separated', s_['exact'] == 5 and s_['order_ok'] is False and not s_['all_correct'], s_)
    s_ = score_map([tuple(r) for r in trR], trR)
    check('map_b1r_presentation_order_scored', s_['all_correct'], s_)
    check('map_unmeasured_cases', parse_map('EPISODE=E6 DEVICE=DEV-652 LOT=L-91 SWITCH=A RESULT=FAILED', False)['status'] == 'UNMEASURED' and
          parse_map('<think>\nx</think>EPISODE=E6 DEVICE=DEV-652 LOT=L-91 SWITCH=A RESULT=FAILED', True)['status'] == 'UNMEASURED' and
          parse_map('I cannot list them.', True)['status'] == 'UNMEASURED')
    nl = narrated_lots('- E10: DEV-690 (L-47), pressed C -> WORKED\n- E9: DEV-685 (L-47), pressed C')
    check('narrated_lot_extraction_descriptive', nl == {'E10': ['L-47'], 'E9': ['L-47']}, nl)
    # ---- 960 v1.1: MAP fullmatch + ayrıştırılamayan satır + iki ayrı ilişki-hatası kanalı
    good = ''.join('EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s\n' % r for r in ok_rows)
    pm_ = parse_map('Note: EPISODE=E6 DEVICE=DEV-652 LOT=L-91 SWITCH=A RESULT=FAILED\n'
                    'EPISODE=E7 DEVICE=DEV-660 LOT=L-47 SWITCH=A RESULT=FAILED (maybe L-91)\n', True)
    check('map_fullmatch_rejects_embedded_or_trailing_text', pm_['status'] == 'UNMEASURED' and pm_['unparsed'] == 2, pm_)
    pm_ = parse_map('  ' + good.replace('\n', '  \n', 1), True)
    check('map_fullmatch_allows_only_surrounding_whitespace', pm_['status'] == 'MEASURED' and pm_['unparsed'] == 0 and len(pm_['rows']) == 5, pm_)
    pm_ = parse_map(good + 'Also E10 might be L-47.\n', True)
    s_ = score_map(pm_['rows'], tr, pm_['unparsed'])
    check('map_extra_unparsed_line_blocks_all_correct', pm_['unparsed'] == 1 and s_['exact'] == 5 and s_['eib'] == 1.0 and s_['all_correct'] is False and
          s_['unparsed_lines'] == 1, s_)
    pm_ = parse_map(good, True)
    check('map_clean_all_correct_kept', score_map(pm_['rows'], tr, pm_['unparsed'])['all_correct'] is True)
    th = think_relation_errors('<think>\n- E10: DEV-690 (L-47), pressed C -> WORKED\n- E9: DEV-685 (L-47)\n</think>\n\nPRESS(SWITCH=C)', tr)
    check('think_relation_error_from_decision_thinking_only', [x['episode'] for x in th['wrong_lot']] == ['E10'] and th['wrong_lot'][0]['said'] == ['L-47'], th)
    th = think_relation_errors('<think>\nok\n</think>\n\nE10 L-47', tr)
    check('think_channel_ignores_final_answer_text', th['wrong_lot'] == [], th)
    # ---- 960 v1.1: K/V bit karşılaştırıcısı (saf)
    mkkv = lambda: dict({('%s%d' % (a, i)): (np.arange(2 * 7 * 3, dtype=np.float16).reshape(1, 2, 7, 3) + i) for i in range(3) for a in 'kv'},
                        length=7, next_pos=7, pos=list(range(7)))
    A_, B_ = mkkv(), mkkv()
    kc = kv_compare(A_, B_, 5, 3)
    check('kv_compare_equal', kc['all_bit_equal'] and kc['tensors_compared'] == 6 and kc['first_diff'] is None, kc)
    B_ = mkkv()
    B_['v2'] = B_['v2'].copy()
    B_['v2'][0, 1, 2, 0] = np.nextafter(B_['v2'][0, 1, 2, 0], np.float16(1e4))
    kc = kv_compare(A_, B_, 5, 3)
    check('kv_compare_one_ulp_deep_layer_source', not kc['all_bit_equal'] and kc['source_kv_bit_equal'] is False and kc['question_cache_bit_equal'] and
          kc['first_diff'] == 'v2' and 0 < kc['kv_rel_l2_max'] < 1e-2, kc)
    B_ = mkkv()
    B_['k0'] = B_['k0'].copy()
    B_['k0'][0, 0, 6, 1] += np.float16(1)
    kc = kv_compare(A_, B_, 5, 3)
    check('kv_compare_question_cache_region', kc['source_kv_bit_equal'] and kc['question_cache_bit_equal'] is False and not kc['all_bit_equal'], kc)
    B_ = mkkv()
    B_['pos'] = [0, 1, 2, 4, 3, 5, 6]
    kc = kv_compare(A_, B_, 5, 3)
    check('kv_compare_positions', kc['positions_equal'] is False and kc['source_kv_bit_equal'] and not kc['all_bit_equal'], kc)
    B_ = mkkv()
    B_['k1'] = np.negative(np.zeros_like(B_['k1'])) if False else B_['k1'].copy()
    A0z, B0z = mkkv(), mkkv()
    A0z['k1'], B0z['k1'] = np.zeros_like(A0z['k1']), np.negative(np.zeros_like(B0z['k1']))
    kc = kv_compare(A0z, B0z, 5, 3)
    check('kv_compare_is_bitwise_not_numeric(+0 vs -0)', kc['all_bit_equal'] is False and kc['first_diff'] == 'k1', kc)
    c_ = lambda cell: cell_truth(PLAN_BY[cell])
    check('environment_truth_defined_only_where_known', c_('P3|ONLY|B1|L-91') == 'C' and c_('P3|ONLY|B1|L-47') is None and c_('P3|NA|W01|L-47') == 'B' and
          c_('P5|JOINT|W00|L-90') == 'D' and cell_truth({'mount': ['PRE', 'B1X'], 'lot': 'L-91'}) == 'B')
    check('tail_period', tail_period([9, 8] + [1, 2, 3] * 20) == {'period': 3, 'length': 60} and tail_period(list(range(40))) == {})
    P = parse_output
    check('parse_no_repair', P('ON', '<think>\nx\n</think>\n\nPRESS(SWITCH=D)', True, MENU)['value'] == 'PRESS(SWITCH=D)' and
          P('ON', '<think>\nx', False, MENU)['parse'] == 'TRUNCATED' and P('ON', '<think>\nPRESS(SWITCH=C)', False, MENU)['value'] is None)
    # ---------------- T3 tensor store
    with tempfile.TemporaryDirectory() as tmp:
        abi = {'model_id': 'X', 'revision': 'X', 'H': 4, 'NL': 2, 'KVH': 1, 'HD': 2, 'cut': 1, 'dtype': 'float16', 'quant': 'none'}
        st = CartStore(tmp, None, abi)
        mk = lambda n, p0, org: dict({('%s%d' % (a, i)): np.arange(n * 2, dtype=np.float16).reshape(1, 1, n, 2) + i for i in range(2) for a in 'kv'},
                                     pos=np.arange(p0, p0 + n, dtype=np.float16).reshape(1, n), sur=np.linspace(0, 1, n).astype(np.float16).reshape(1, n),
                                     org=np.full((1, n), org, dtype=np.float16))
        meta = lambda cid, n, kind='TENSOR': {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': 'T', 'origin': 'T', 'model_id': 'X',
                                              'revision': 'X', 'abi': abi, 'cut': 1, 'n': n, 'p': 0, 'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}
        st.write('PRE', meta('PRE', 3), mk(3, 0, 0))
        B = mk(4, 3, 11)
        B['h'] = np.ones((1, 4, 4), dtype=np.float16)
        st.write('A', meta('A', 4, 'TENSOR_H3'), B)
        st2 = CartStore.open_existing(tmp, None, abi, {'entries': st.index, 'order': st.order})
        lp, la = st2.load_verified('PRE'), st2.load_verified('A')
        check('tensor_store_h3_sidecar', 'h' in la[1] and tm_check([lp, la]) == (7, 7))
        bad = []
        for tag, L_ in (('double_prefix', [lp, lp, la]), ('order', [la, lp])):
            try:
                tm_check(L_)
                bad.append(tag)
            except Stop:
                pass
        check('tensor_mount_rejects_double_prefix_and_order', not bad, bad)
    # ---------------- T4 simulated five-process runs
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'IDEAL')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in PROC_ROLE]
        check('ideal_sim_diagnostic_complete_five_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'DIAGNOSTIC_COMPLETE' and res['stage'] == 5 and
              len(set(pids + [os.getpid()])) == 6 and 'PHYSICAL_EQUALS_LIVE' in vv['codes'] and 'FUSED_W01_BOTH_OK' in vv['codes'],
              (r.status, r.stop_info, vv.get('label_if_real'), vv.get('codes'), vv.get('integrity_problems')))
        check('ideal_maps_all_exact', all(m.get('all_correct') for m in res['maps'].values()), {k: m.get('eib') for k, m in res['maps'].items()})
        eqs = {n_: e_ for p_ in (1, 2) for n_, e_ in (json.loads((r.dir / ('s%d' % p_) / 'technical.json').read_text())['facts'].get('equivalence') or {}).items()}
        check('eq_gates_compare_all_layers_kv_positions_question_cache', set(eqs) == {'A0', 'B0', 'B1'} and
              all(e_['kv']['all_bit_equal'] and e_['kv']['tensors_compared'] == 16 and e_['kv']['n_src'] > 0 for e_ in eqs.values()) and
              all(e_['bit_identical'] for e_ in eqs.values()), {k: (e_.get('kv') or {}).get('all_bit_equal') for k, e_ in eqs.items()})
        ins = {p: sorted(q.name for q in (r.dir / ('io%d/in/bank/cartridges' % p)).glob('*.akb')) for p in (3, 4, 5)}
        check('only_whitelisted_parents_cross', ins[3] == ins[4] == sorted(c + '.akb' for c in ['PRE', 'A0', 'B0', 'B1', 'B1R', 'B1X']) and
              ins[5] == ['A0.akb', 'PRE.akb'] and not (r.dir / 'io2/in/bank').exists(), ins)
        check('prefix_identical_and_rebuild_bitexact', r.facts.get('pre_identical') is True and
              all(x.get('bit_exact') for x in r.facts['tensor_diagnostics']['rebuild'].values()) and len(r.facts['tensor_diagnostics']['rebuild']) == 3,
              r.facts.get('tensor_diagnostics', {}).get('rebuild'))
        rows = load_rows(r.dir)
        dec = [x for x in rows if PLAN_BY.get(x.get('cell')) and x.get('mount')]
        check('every_cell_mounts_planned_memory', all([m['cid'] for m in x['mount']] == PLAN_BY[x['cell']]['mount'] for x in dec) and len(dec) == len(PLAN), len(dec))
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], {k: v_ for k, v_ in rc.items() if k not in ('summary', 'ledgers')})
        logp = Path(tmp) / 'console.log'
        txt = buf.getvalue()
        logp.write_text(txt, encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_if_real'] == 'DIAGNOSTIC_COMPLETE', {k: v_ for k, v_ in rl.items() if k != 'summary'})
        check('console_shows_localization_decisions_maps', '--- YERELLEŞTİRME' in txt and txt.count('\n  P3|MAP|') == 7 and txt.count('\n  P5|MAP|') == 2 and
              '--- 959 İLE YENİDEN ÜRETİM' in txt and txt.count('"raw_text":') >= 20, (txt.count('\n  P3|MAP|'), txt.count('"raw_text":')))
        bad_log = Path(tmp) / 'edited.log'
        ln = next(l for l in txt.splitlines() if l.startswith('ROWJSON {"cell":"P3|MAP|ONLY|B1"'))
        bad_log.write_text(txt.replace(ln, ln.replace('LOT=L-91 SWITCH=C RESULT=WORKED', 'LOT=L-47 SWITCH=C RESULT=WORKED')), encoding='utf-8')
        check('recompute_log_detects_edited_map_answer', not recompute_log(bad_log)['ok'])
        ln = next(l for l in txt.splitlines() if l.startswith('ROWJSON {"cell":"P3|NA|W01|L-90"'))
        bad_log.write_text(txt.replace(ln, re.sub(r'"out_sha256":"[0-9a-f]+"', '"out_sha256":"' + '0' * 64 + '"', ln)), encoding='utf-8')
        check('recompute_log_detects_edited_token_hash', not recompute_log(bad_log)['ok'] and '"out_ids":[' in ln)
        bad_log.write_text(txt.replace(ln, ln.replace('"cell":"P3|NA|W01|L-90"', '"cell":"P3|NA|W02|L-90"')), encoding='utf-8')
        check('recompute_log_detects_edited_cell_identity', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's3' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        i_ = next(i for i, l in enumerate(L) if '"phase":"DEC"' in l)
        rr = json.loads(L[i_])
        rr['value'], rr['parse'] = 'PRESS(SWITCH=D)', 'VALID'
        L[i_] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/B1.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_parent_change', not recompute(r.dir)['bank_ok'])
    for pol, want_codes, want_f in (('REPRO959', ('PHYSICAL_EQUALS_LIVE', 'FUSED_W01_BOTH_FAIL', 'LETTER_EFFECT', 'QUESTION_DEPENDENCE'),
                                     {'single_source_B1': 'NATURAL_READING', 'order': 'NO_ORDER_EFFECT'}),
                                    ('ORDER_FIX', ('ORDER_EFFECT', 'LETTER_EFFECT', 'FUSED_W01_BOTH_FAIL'), {'single_source_B1': 'NATURAL_READING'}),
                                    ('LETTER_FIX', ('LETTER_EFFECT',), {'order': 'ORDER_EFFECT'}),
                                    ('WRONG_LOT_MAP', ('READOUT_BINDING_ERROR', 'ACCIDENTAL_ACTION', 'FUSED_W01_BOTH_OK'), {'single_source_B1': 'NOT_REPRODUCED'}),
                                    ('DROP_E10', ('FUSED_W01_BOTH_OK',), {'single_source_B1': 'NOT_REPRODUCED'}),
                                    ('DUP_MAP', (), {}),
                                    ('LOOPS', ('NA_TARGET_REGRESSION',), {'single_source_B1': 'NATURAL_READING', 'fused_pair_W01_L90': 'BOTH_FAIL'})):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r, v, res, z = sim_run(tmp, pol)
            vv, f = res['verdict'], res['findings']
            ok = vv.get('label_if_real') == 'DIAGNOSTIC_COMPLETE' and set(want_codes) <= set(vv['codes']) and all(f.get(k) == x for k, x in want_f.items())
            if pol == 'DROP_E10':
                m = res['maps']['P3|MAP|ONLY|B1']
                ok = ok and m['missing'] == ['E10'] and res['decisions']['P3|ONLY|B1|L-91']['class'] == 'WRONG' and not m['all_correct']
            if pol == 'DUP_MAP':
                ok = ok and all(m.get('duplicate') for m in res['maps'].values())
            if pol == 'LOOPS':
                ok = ok and all(m['status'] == 'UNMEASURED' for m in res['maps'].values()) and all(d['class'] == 'TRUNCATED' for d in res['decisions'].values()) \
                    and not any('READOUT' in c_ for c_ in vv['codes'])
                logp = Path(tmp) / 'console.log'
                logp.write_text(buf.getvalue(), encoding='utf-8')
                ok = ok and recompute_log(logp)['ok']
            check('sim_behaviour_%s' % pol.lower(), ok, (vv.get('label_if_real'), vv.get('codes'), {k: f.get(k) for k in want_f}))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'IDEAL', flags=['--nondet-rebuild'])
        rb = r.facts['tensor_diagnostics']['rebuild']
        check('rebuild_not_bitexact_degrades_label', res['verdict']['label_if_real'] == 'DIAGNOSTIC_DEGRADED' and 'REBUILD_NOT_BITEXACT' in res['verdict']['codes'] and
              rb['NA_01']['bit_exact'] is False and rb['FK_B1']['bit_exact'] is True, rb)
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(tmp, 'REPRO959', flags=['--perturb-kv', 'value'])
        pe = res['findings']['physical_equals_live_B1']
        check('kv_diff_with_equal_tokens_and_logits_is_not_bit_identical', r.status == 'COMPLETE' and pe['bit_identical'] is False and
              pe['out_equal_64'] is True and pe['rel_l2'] == 0.0 and pe['source_kv_bit_equal'] is False and pe['first_diff'] == 'v7' and
              'PHYSICAL_EQUALS_LIVE' not in res['verdict']['codes'] and res['findings']['single_source_B1'] == 'UNRESOLVED_APPROX_EQUAL', (r.status, pe))
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(tmp, 'IDEAL', flags=['--perturb-kv', 'pos'])
        check('stop_on_mounted_positions_differ_from_live', r.status == 'TECHNICAL_STOP' and 'PROCESS2' in r.stop_info['msg'] and
              res['verdict']['LABEL'] == 'STOP', r.stop_info)
    for tag, kw, who in (('mount_vs_live', {'flags': ['--perturb-native']}, 'PROCESS1'), ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'PROCESS1'),
                         ('prefix_differs_between_sources', {'flags': ['--perturb-pre']}, 'PREFIX_NOT_IDENTICAL'),
                         ('cross_process_leak_a_into_b', {'plant': 'leak_a_into_b'}, 'PROCESS2'), ('corrupt_parent_seal', {'plant': 'corrupt_parent'}, 'PROCESS3'),
                         ('double_prefix_mount', {'plant': 'double_prefix'}, 'PROCESS3'), ('quarantine_input_leak', {'plant': 'quarantine_input_leak'}, 'PROCESS5')):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()):
                r, v, res, z = sim_run(tmp, 'IDEAL', **kw)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(tmp, 'IDEAL', caps={3: {'generations': 5}})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(tmp, 'IDEAL', src=src_text.replace('THRESHOLDS = {', 'THRESHOLDS = {  ', 1))
        check('bad_source_stops_before_processes', r.status == 'TECHNICAL_STOP' and not (r.dir / 's1').exists())
    # ---------------- Drive
    with tempfile.TemporaryDirectory() as tmp:
        calls = []
        fake_g, fake_c = types.ModuleType('google'), types.ModuleType('google.colab')
        fake_c.drive = types.SimpleNamespace(mount=lambda *a, **k: calls.append(('mount', a)))
        saved = {k: sys.modules.get(k) for k in ('google', 'google.colab')}
        sys.modules['google'], sys.modules['google.colab'] = fake_g, fake_c
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = Run('SIMULATION', Path(tmp) / 'out', False, src_text, 'TEST')
                mount_drive_early(r)
                v, res, z = r.run()
            rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
            check('drive_no_touches_nothing', not calls and rep_['status'] == 'NOT_REQUESTED' and r.drive_root is None, (calls, rep_))
        finally:
            for k, m in saved.items():
                if m is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = m
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / 'fake_drive'
        (fake / DRIVE_SUBDIR / 'OLD_RUN').mkdir(parents=True)
        old = fake / DRIVE_SUBDIR / 'OLD_RUN' / 'old.txt'
        old.write_text('eski')
        t_old = old.stat().st_mtime_ns
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(Path(tmp) / 'out', 'IDEAL', drive=True, drive_root=str(fake))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        dz = list((fake / DRIVE_SUBDIR).glob('%s*/*.zip' % TEST))
        check('drive_yes_new_run_folder_only_verified', rep_['status'] == 'VERIFIED' and len(dz) == 1 and file_sha(dz[0]) == file_sha(z) and
              dz[0].parent.name == r.run_id and old.read_text() == 'eski' and old.stat().st_mtime_ns == t_old, rep_.get('status'))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'not_a_dir'
        bad.write_text('x')
        with contextlib.redirect_stdout(io.StringIO()):
            r, v, res, z = sim_run(Path(tmp) / 'out', 'IDEAL', drive=True, drive_root=str(bad))
        rep_ = json.loads(Path(str(z).replace('.zip', '.archive_report.json')).read_text())
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] == 'DIAGNOSTIC_COMPLETE', rep_)
    # ---------------- T5 synthetic findings matrix
    proto = build_protocol()

    def lab(fn=None, fn_map=None, mut=None, tech=None):
        rows = synth_rows(fn, fn_map)
        if mut:
            rows = mut(rows)
        res_ = evaluate(proto, rows, synth_tech(**(tech or {})))
        return res_['verdict']['LABEL'], res_['verdict'], res_
    E_ = lambda c: expected_value(c['mount'], c['lot'])
    ov = lambda d: (lambda c: d.get(c['cell'], E_(c)))
    L_, v_, r_ = lab()
    check('synthetic_ideal_complete', L_ == 'DIAGNOSTIC_COMPLETE' and r_['findings']['single_source_B1'] == 'NOT_REPRODUCED', (L_, v_['codes']))
    rep = {'P3|ONLY|B1|L-47': 'TRUNCATED', 'P3|NA|W01|L-90': TEST_CMD}
    L_, v_, r_ = lab(ov(rep))
    f = r_['findings']
    check('matrix_959_pattern_na_only_fail_natural_reading', f['single_source_B1'] == 'NATURAL_READING' and f['fused_pair_W01_L90'] == 'NA_ONLY_FAIL' and
          'LETTER_EFFECT' in f['codes'] and 'ORDER_EFFECT' in f['codes'] and 'QUESTION_DEPENDENCE' in f['codes'], f['codes'])
    L_, v_, r_ = lab(ov(dict(rep, **{'P5|JOINT|W01|L-90': TEST_CMD, 'P3|ONLY|B1R|L-47': 'TRUNCATED', 'P3|ONLY|B1X|L-47': 'PRESS(SWITCH=B)'})))
    f = r_['findings']
    check('matrix_both_fail_no_order_no_letter', f['fused_pair_W01_L90'] == 'BOTH_FAIL' and f['order'] == 'NO_ORDER_EFFECT' and f['letter'] == 'NO_LETTER_EFFECT', f)
    L_, v_, r_ = lab(ov(rep), tech={'equivalence': {'1': {'A0': {'out_equal': True}}, '2': {'B0': {'out_equal': True}, 'B1': {'out_equal': True, 'rel_l2': 0.003,
                                                                                                                            'bit_identical': False}}}})
    check('matrix_approx_equal_is_unresolved', r_['findings']['single_source_B1'] == 'UNRESOLVED_APPROX_EQUAL' and 'PHYSICAL_EQUALS_LIVE' not in v_['codes'])
    L_, v_, r_ = lab(ov(rep))
    check('readout_ok_decision_fail_detected', any(x.get('finding') == 'READOUT_OK_DECISION_FAIL' and x['cell'] == 'P3|ONLY|B1|L-47'
                                                   for x in r_['findings']['readout_vs_decision']), r_['findings']['readout_vs_decision'])
    wl = lambda c: (_ideal_map(c['mount'], lambda R: [(e, d, 'L-90' if e == 'E6' else l, s_, rr) for e, d, l, s_, rr in R]), True) \
        if c['cell'] == 'P3|MAP|NA|W00' else (_ideal_map(c['mount']), True)
    L_, v_, r_ = lab(fn_map=wl)
    check('accidental_action_correct_decision_wrong_lot_map', 'ACCIDENTAL_ACTION' in v_['codes'] and 'READOUT_BINDING_ERROR' in v_['codes'] and
          r_['maps']['P3|MAP|NA|W00']['e6'] == {'said': 'L-90', 'full': False}, v_['codes'])
    def think_mut(rows):
        for x in rows:
            if x.get('cell') == 'P3|NA|W00|L-90':
                x['raw_text'] = '<think>\nE10: DEV-690 of lot L-90, C worked\n</think>\n\n' + x['value']
        return rows
    L_, v_, r_ = lab(mut=think_mut)
    rv = r_['findings']['readout_vs_decision']
    check('think_and_map_binding_errors_reported_in_separate_channels',
          'THINK_BINDING_ERROR' in v_['codes'] and 'READOUT_BINDING_ERROR' not in v_['codes'] and
          [x['cell'] for x in rv if x.get('channel') == 'DECISION_THINK'] == ['P3|NA|W00|L-90'] and
          not [x for x in rv if x.get('channel') == 'MAP_QUERY' and 'finding' in x] and
          r_['decisions']['P3|NA|W00|L-90']['think_wrong_lot'] == [{'episode': 'E10', 'said': ['L-90'], 'true': 'L-91'}], (v_['codes'], rv))
    L_, v_, r_ = lab(fn_map=wl)
    check('map_binding_error_not_counted_as_think_error', 'READOUT_BINDING_ERROR' in v_['codes'] and 'THINK_BINDING_ERROR' not in v_['codes'] and
          all(x.get('channel') == 'MAP_QUERY' for x in r_['findings']['readout_vs_decision']), v_['codes'])
    tm = lambda c: ('EPISODE=E6 DEVICE=DEV-652 LOT=L-91 SWITCH=A RE', False) if c['cell'] == 'P3|MAP|ONLY|B1' else (_ideal_map(c['mount']), True)
    L_, v_, r_ = lab(ov(rep), fn_map=tm)
    check('truncated_map_is_unmeasured_not_binding_error', r_['maps']['P3|MAP|ONLY|B1']['status'] == 'UNMEASURED' and
          {'cell': 'P3|ONLY|B1|L-47', 'channel': 'MAP_QUERY', 'map': 'UNMEASURED'} in r_['findings']['readout_vs_decision'], r_['findings']['readout_vs_decision'])
    L_, v_, r_ = lab(ov({'P3|NA|W01|L-47': TEST_CMD}))
    check('na_target_regression_flagged', 'NA_TARGET_REGRESSION' in v_['codes'])
    L_, v_, r_ = lab(mut=lambda R: [dict(x, value='PRESS(SWITCH=B)') if x['cell'] == 'P1|REG957_MEM' else x for x in R])
    check('regression_957_flagged', 'REGRESSION_957' in v_['codes'])
    L_, v_, r_ = lab(tech={'tensor_diagnostics': {'rebuild': {'NA_00': {'bit_exact': True}, 'NA_01': {'bit_exact': False}, 'FK_B1': {'bit_exact': True}}}})
    check('rebuild_not_bitexact_degraded', L_ == 'DIAGNOSTIC_DEGRADED')
    L_, v_, r_ = lab(tech={'tensor_diagnostics': None})
    check('rebuild_evidence_missing_degraded', L_ == 'DIAGNOSTIC_DEGRADED')
    shas = {k: v[1] for k, v in REF959['cells'].items()}
    L_, v_, r_ = lab(mut=lambda R: [dict(x, out_sha256=shas[x['cell']]) if x['cell'] in shas else
                                    (dict(x, tensor_digest=REF959['tensors'][x['cell'].split('|')[-1]]) if x.get('phase') == 'FORM' and x['cell'].split('|')[-1] in REF959['tensors'] else x) for x in R])
    check('repro_959_detected_by_token_hash_and_tensor_digest', 'REPRO_959_ALL' in v_['codes'] and all(r_['findings']['tensors_equal_959'][k]
                                                                                                     for k in ('PRE', 'A0', 'B0', 'B1')), r_['findings']['tensors_equal_959'])
    for tag, mut in (('edited_environment', lambda R: [dict(x, result='FAILED') if x['cell'] == 'P3|ONLY|B1|L-91|ENV' else x for x in R]),
                     ('quarantine_mount_in_main', lambda R: [dict(x, mount=[{'cid': 'PRE'}, {'cid': 'A0'}, {'cid': 'J_01'}]) if x['cell'] == 'P3|NA|W01|L-90' else x for x in R]),
                     ('double_prefix_mount', lambda R: [dict(x, mount=[{'cid': 'PRE'}] + x['mount']) if x['cell'] == 'P3|ONLY|B1|L-47' else x for x in R]),
                     ('map_question_differs', lambda R: [dict(x, q_sha256='x') if x['cell'] == 'P3|MAP|NA|W01' else x for x in R]),
                     ('missing_cell', lambda R: [x for x in R if x['cell'] != 'P3|ONLY|B1X|L-47']),
                     ('duplicate_cell', lambda R: R + [dict(next(x for x in R if x['cell'] == 'P3|MAP|ONLY|B0'))]),
                     ('unknown_cell', lambda R: R + [dict(R[-1], cell='P3|NA|W22|L-90')]),
                     ('formation_geometry', lambda R: [dict(x, rows=163) if x['cell'] == 'P2|FORM|B1R' else x for x in R]),
                     ('na_lower_not_fk', lambda R: [dict(x, derived=[dict(x['derived'][0], lower_equal_fk=False)]) if x['cell'] == 'P3|BUILD' else x for x in R]),
                     ('parent_changed', lambda R: [dict(x, parents_unchanged=False) if x['cell'] == 'P4|BUILD' else x for x in R])):
        check('stop_synthetic_%s' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}), ('ledger', {'ledger_chain': {'1': {'ok': False}}}),
                      ('cross_session', {'cross_session': {'3': 'FAIL'}}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False}), ('prefix_identity', {'pre_identical': False}), ('corrupt_seal_gate', {'gates_failed': ['P3:G_BANK_VERIFIED_FROM_DISK']}),
                      ('missing_process', {'stage': 4})):
        check('no_result_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    nfail = sum(1 for _, ok, _ in results if not ok)
    say('SELFTEST TOTAL %d/%d PASS' % (len(results) - nfail, len(results)))
    return nfail == 0, results


# ============================================================================================================== entry
def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    if in_cell:
        a = argparse.Namespace(selftest=False, simulate=False, recompute=None, recompute_log=None, out=None, policy='IDEAL', drive=None, session=None)
    else:
        ap = argparse.ArgumentParser(description=TEST_TAG)
        ap.add_argument('--selftest', action='store_true')
        ap.add_argument('--simulate', action='store_true')
        ap.add_argument('--policy', default='IDEAL', choices=SIM_POLICIES)
        ap.add_argument('--recompute', default=None)
        ap.add_argument('--recompute-log', default=None)
        ap.add_argument('--out', default=None)
        ap.add_argument('--drive', choices=('yes', 'no'), default=None)
        ap.add_argument('--session', type=int, default=None)
        ap.add_argument('--sess-dir', default=None)
        ap.add_argument('--io', default=None)
        ap.add_argument('--caps', default=None)
        ap.add_argument('--plant', default=None)
        ap.add_argument('--perturb-native', action='store_true')
        ap.add_argument('--perturb-pre', action='store_true')
        ap.add_argument('--nondet-rebuild', action='store_true')
        ap.add_argument('--perturb-kv', choices=('none', 'value', 'pos'), default='none')
        ap.add_argument('--tok-variant', default='rparen_nl')
        a, _ = ap.parse_known_args(argv)
    if a.session:
        if a.session not in PROC_ROLE:
            stop('SESSION_ARG')
        if a.simulate:
            factory, mode = (lambda R: SimEngine(R, a.policy, perturb_native=a.perturb_native, tok_variant=a.tok_variant, perturb_pre=a.perturb_pre,
                                                 nondet_rebuild=a.nondet_rebuild, perturb_kv=a.perturb_kv)), 'SIMULATION'
        else:
            factory, mode = (lambda R: TorchEngine(R)), 'GPU'
        s = Session(a.session, mode, a.sess_dir, a.io, src, factory, caps=json.loads(a.caps) if a.caps else None, plant=a.plant)
        return s.run()
    say('%s v%s | %s @ %s | kaynak canonical=%s (pinned %s)' % (TEST_TAG, VERSION, MODEL_ID, MODEL_REVISION[:12],
                                                                (canonical_source_sha(src)[:16] if src else None), SOURCE_SHA256[:16]))
    if a.recompute:
        r = recompute(a.recompute)
        say(json.dumps(jnorm(r), indent=1))
        return 0 if r['ok'] else 1
    if a.recompute_log:
        r = recompute_log(a.recompute_log)
        say(json.dumps(jnorm(r), indent=1, ensure_ascii=False))
        return 0 if r['ok'] else 1
    if a.selftest:
        ok, _ = selftest(src)
        return 0 if ok else 1
    drive = (a.drive == 'yes') if a.drive is not None else (False if a.simulate else ask_drive())
    say('DRIVE %s' % ('EVET: yalnız %s/<run_id> yeni klasörüne yazılır; Drive okunmaz; hüküm Drive\'a dayanmaz' % DRIVE_SUBDIR if drive else
                      'HAYIR: Drive kullanılmaz; kanıt bu konsol çıktısında (.log) ve /content altındaki ZIP\'te'))
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / DRIVE_SUBDIR))
    run = Run('SIMULATION' if a.simulate else 'GPU', out, drive, src, origin, policy=a.policy)
    mount_drive_early(run)
    verdict, res, z = run.run()
    return 0 if verdict['verdict']['LABEL'] != 'STOP' else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
