#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '4883648fb7553f6c813b10513fb9e631dec4512d8fbfbbcd2a9482e13c588c31'
# ======================================================================================================================================
# AKBASCORE TEST959_T4 v1.0 | İKİ BAĞIMSIZ FİZİKSEL BELLEKTEN (NA) ÜÇÜNCÜ SÜREÇTE YENİ KARAR — TAM KONTROLLÜ | Qwen/Qwen3-8B @ b968826d | NF4 | T4
# KULLANIM: temiz Colab, Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Başta tek soru: Drive arşivi [e/H]
# (boş = HAYIR; HAYIR'da Drive bağlanmaz, okunmaz, yazılmaz). Başka dosya, token, Drive, önceki test GEREKMEZ. Model Hugging Face'ten ANONİM
# (token=False), pinli revizyondan iner. Tam karar dökümü konsola yazılır (.log); --recompute-log <log> hükmü yalnız bu log'dan hesaplar.
# CPU: python TEST959_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek T4 koşusu yapılmadı; yazar yalnız CPU benzetim motoruyla ve gerçek Qwen BPE sözlüğüyle sınadı.
#
# TEST958'DEN FARKLAR (yeni koşu; 958 hükmü INCONCLUSIVE_TRUNCATION korunur, 958 skoru buraya taşınmaz):
#  1 BİRİNCİL YÖL NA (757 native_append_direct portu; 958'de 4/4). FK yalnız aynı yeni koşullarda 4 hücrelik TANI taraması; hükme girmez.
#  2 KARAR KURALI tek, açık ifade (bütün birincil hücrelerde aynı): yalnız istenen lotun kayıtları; FAILED yalnız basılanı eler; bir şalterin FAILED'ı
#    ile başka şalterin WORKED'ü tutarlıdır; bellekte olmayan kayıt varsayılmaz. 958'in iki kesik hücresinin ham metninde 'MEMORY may be incomplete'
#    cümlesi ve 'farklı şalterlerin farklı sonucu = çelişki' yorumu döngüyü besliyordu. Düşünme AÇIK, greedy, 3072, katı ayrıştırıcı AYNEN.
#  3 YAN LOT KAYITLARI HER VARYANTTA SABİT (A: L-90 B,C FAILED + D WORKED; B: L-91 A,D FAILED + C WORKED). 958'de E2/E5 yan harf çifti dünyayı tek
#    başına ayırt edebiliyordu; artık iki eksende de yalnız HEDEF olaylar değişir; lotu yok sayan kestirme yine kırık (4 harf de FAILED'da).
#  4 DEĞİŞMEZLİK sınıfları: KORUNDU-DOĞRU / DEĞİŞTİ / AYNI-YANLIŞ / KARŞILAŞTIRILAMADI (kesik/geçersiz eşit sayılmaz).
#  5 YENİDEN İNŞA: P4 bütün 9 NA (+2 FK) türevini ebeveynlerden yeniden kurar; hepsi tensör tensör bit eşit olmalı; 1 seçili karar tekrarı.
#  6 TANI (hükme girmez, karantina P5): yeni kuralla 4 JOINT + 958'in iki kesik hücresinin ÖZGÜN istem ve özgün kayıtlarla JOINT karşılığı.
#  7 Etiket sırası: kesin olumsuz kanıt (yanlış karar, yayılım, kontrol hatası) kesilmenin önündedir; bütün bayraklar ayrıca yazılır.
# İDDİA DIŞI: kalıcı MASTER, yeni olgunun saklanması, otonom seçim, uzun zincir, ters sıra (B sonra A), metne üstünlük.
# Kaynaklar: titan-cognitive-core-v4 @d756cb7 (TEST958_T4.py, 958.log), @7b19345 (TEST957_T4.py, 957.log); -v3 @f7812bd (757.py, 778.log).
# ======================================================================================================================================
import os, sys, re, json, time, math, hashlib, struct, random, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, itertools, csv
from pathlib import Path

TEST = 'TEST959'
TEST_TAG = 'TEST959_T4'
VERSION = '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST959_T4_SCHEMA_1'
CART_MAGIC = b'AKB959T4'
OUT_ROOT_COLAB = '/content/AKBASCORE_TEST959_T4'
DRIVE_SUBDIR = 'AKBASCORE_TEST959_T4'
SEED = 959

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
MAX_NEW = {('EQ', 'ON'): 24, ('EQ', 'OFF'): 24, ('S3', 'OFF'): 24, ('S3', 'ON'): THINK_BUDGET}

# ------------------------------------------------------------------------------------------------------------ task text (957 sistem metni AYNEN)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB959BODYMARKZQX'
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
OFF_LOT = {'A': 'L-90', 'B': 'L-91'}                                       # her kaynağın kendi yan lotu
SHAM_LOT = {'A': 'L-93', 'B': 'L-94'}                                      # sahte kaynakta hedef kayıtlarının taşındığı lot
OFF_TRUTH = {'L-90': 'D', 'L-91': 'C'}                                     # yan lotların çalışan şalteri
Q_DEV = {TARGET: 'DEV-700', 'L-90': 'DEV-701', 'L-91': 'DEV-702'}
ORG_PRE = 0
# kaynak = 5 kayıt (bölüm, cihaz, lot, basılan, sonuç). Varyantlar arasında yuva türü, cihaz, sıra ve YAN LOT kayıtları AYNI; yalnız hedef harfleri
# (gerçek varyant) ya da hedef lotu (sahte varyant) değişir.
_A = lambda t1, t2, lot: (('E1', 'DEV-611', lot, t1, 'FAILED'), ('E2', 'DEV-624', 'L-90', 'B', 'FAILED'), ('E3', 'DEV-637', lot, t2, 'FAILED'),
                          ('E4', 'DEV-641', 'L-90', 'C', 'FAILED'), ('E5', 'DEV-648', 'L-90', 'D', 'WORKED'))
_B = lambda t1, t2, lot: (('E6', 'DEV-652', 'L-91', 'A', 'FAILED'), ('E7', 'DEV-669', lot, t1, 'FAILED'), ('E8', 'DEV-673', 'L-91', 'D', 'FAILED'),
                          ('E9', 'DEV-685', lot, t2, 'FAILED'), ('E10', 'DEV-690', 'L-91', 'C', 'WORKED'))
SOURCES = {'A0': _A('C', 'D', TARGET), 'A1': _A('A', 'B', TARGET), 'AS': _A('C', 'D', SHAM_LOT['A']),
           'B0': _B('B', 'D', TARGET), 'B1': _B('A', 'C', TARGET), 'BS': _B('B', 'D', SHAM_LOT['B'])}
# 958 özgün kaynakları (YALNIZ P5 tanısı; 958 TEST958_T4.py satır 109-121 ile aynı içerik)
_A8 = lambda t1, f, t2, lot: (('E1', 'DEV-611', lot, t1, 'FAILED'), ('E2', 'DEV-624', 'L-90', f, 'FAILED'), ('E3', 'DEV-637', lot, t2, 'FAILED'),
                              ('E4', 'DEV-648', 'L-90', 'D', 'WORKED'))
_B8 = lambda f, t1, t2, lot: (('E5', 'DEV-652', 'L-91', f, 'FAILED'), ('E6', 'DEV-669', lot, t1, 'FAILED'), ('E7', 'DEV-673', 'L-91', 'C', 'WORKED'),
                              ('E8', 'DEV-685', lot, t2, 'FAILED'))
SOURCES958 = {'A0_958': _A8('C', 'B', 'D', TARGET), 'B0_958': _B8('A', 'B', 'D', TARGET), 'BS_958': _B8('A', 'B', 'D', 'L-94')}
SOURCES_ALL = dict(SOURCES, **SOURCES958)
SRC_OF = {'A': ('A0', 'A1', 'AS'), 'B': ('B0', 'B1', 'BS')}
WORLDS = ('W00', 'W01', 'W10', 'W11')
WORLD_SRC = {'W00': ('A0', 'B0'), 'W01': ('A0', 'B1'), 'W10': ('A1', 'B0'), 'W11': ('A1', 'B1')}
WORLD_TRUTH = {'W00': 'A', 'W01': 'B', 'W10': 'C', 'W11': 'D'}             # yalnız ortam ve değerlendirici
SHAM_PAIRS = (('A0', 'BS'), ('A1', 'BS'), ('AS', 'B0'), ('AS', 'B1'), ('AS', 'BS'))    # 2 + 2 + 1 = 5 ayrı sahte çift
OFF_CELLS = (('W00', 'L-90'), ('W01', 'L-90'), ('W00', 'L-91'), ('W10', 'L-91'))      # yalnız değişmeyen kaynağın yan lotu sorulur
OFF_PAIRS = ((('W00', 'L-91'), ('W10', 'L-91'), 'A'), (('W00', 'L-90'), ('W01', 'L-90'), 'B'))   # (hücre, hücre, değişen kaynak)
PRIMARY = 'NA'
METHODS = ('NA',)                                                         # hüküm yöntemi
REPLAYS = (('NA', 'W11'),)
REBUILDS = (('NA', 'W10'),)
DIAG958 = (('BS_958', TARGET, 'SH0S'), ('B0_958', 'L-91', 'OFF00'))     # 958'in iki kesik hücresinin özgün karşılığı (A0_958 üstünde canlı B)


def org_code(src, k):
    """köken (olay sınırı): A kaynağı 11.., B kaynağı 21.. Opak sayı; içerik taşımaz."""
    return (10 if src[0] == 'A' else 20) + k + 1


def fk_cid(b):
    return 'FK_' + b


def na_cid(a, b):
    return 'NA_%s%s' % (a[1], b[1])


def mount_for(method, a, b):
    """KARAR BELLEĞİ: [ortak önek, A kaynağı (mühürlü dosya aynen), B kaynağından türetilmiş satırlar]. Sıra her zaman A sonra B."""
    if method == 'FK':
        return ['PRE', a, fk_cid(b)]
    if method == 'NA':
        return ['PRE', a, na_cid(a, b)]
    if method == 'JOINT':
        return ['PRE', a, 'J_%s%s' % (a[1], b[1])]
    if method == 'J958':
        return ['PRE', a, 'J958_' + b.split('_')[0]]
    stop('METHOD %r' % method)


def build_plan():
    """SAF, deney öncesi sabit: bütün karar hücreleri. Ortam ve değerlendirici yalnız bu listeyi okur."""
    C = []
    add = lambda cell, p, phase, mount, lot, mode='ON', **kw: C.append(dict({'cell': cell, 'p': p, 'phase': phase, 'mount': mount, 'lot': lot,
                                                                              'mode': mode}, **kw))
    add('P1|EQ_A', 1, 'EQUIV', ['PRE', 'A0'], TARGET, 'OFF')
    add('P1|REG957', 1, 'REG957', ['PRE'], 'L-31', 'ON')
    add('P1|REG957_MEM', 1, 'REG957', ['PRE'] + list(R957_CIDS), 'L-76', 'ON')
    add('P2|EQ_B', 2, 'EQUIV', ['PRE', 'B0'], TARGET, 'OFF')
    for w in WORLDS:                                                      # birincil hücreler önce (erken durma bunlara bakar)
        add('P3|NA|%s' % w, 3, 'BOTH', mount_for('NA', *WORLD_SRC[w]), TARGET, method='NA', world=w)
    add('P3|M0', 3, 'M0', ['PRE'], TARGET)
    for s_ in ('A0', 'A1', 'B0', 'B1'):
        add('P3|ONLY|%s' % s_, 3, 'ONLY', ['PRE', s_], TARGET, src=s_)
    for a, b in SHAM_PAIRS:
        add('P3|NA|SH|%s%s' % (a[1], b[1]), 3, 'SHAM', mount_for('NA', a, b), TARGET, method='NA', pair=[a, b])
    for w, lot in OFF_CELLS:
        add('P3|NA|OFF|%s|%s' % (w, lot), 3, 'OFF', mount_for('NA', *WORLD_SRC[w]), lot, method='NA', world=w)
    for m, w in REPLAYS:
        add('P3|REPLAY|%s|%s' % (m, w), 3, 'REPLAY', mount_for(m, *WORLD_SRC[w]), TARGET, method=m, world=w, of='P3|%s|%s' % (m, w))
    for w in WORLDS:                                                      # FK taraması (aynı yeni kural; hükme girmez)
        add('P3|FK|%s' % w, 3, 'SCREEN', mount_for('FK', *WORLD_SRC[w]), TARGET, method='FK', world=w)
    for m, w in REBUILDS:
        add('P4|RB|%s|%s' % (m, w), 4, 'REBUILD', mount_for(m, *WORLD_SRC[w]), TARGET, method=m, world=w, of='P3|%s|%s' % (m, w))
    for w in WORLDS:
        add('P5|JOINT|%s' % w, 5, 'JOINT', mount_for('JOINT', *WORLD_SRC[w]), TARGET, method='JOINT', world=w)
    for b, lot, tag in DIAG958:
        add('P5|D958|%s' % tag, 5, 'DIAG958', mount_for('J958', 'A0_958', b), lot, method='J958', src=b)
    return C


PLAN = build_plan()
N_PRIMARY_FIRST = len(WORLDS)                                             # P3'te ilk 4 hücre: erken durma kapısı bunlardan sonra
PROC_ROLE = {1: 'A', 2: 'B', 3: 'C', 4: 'D', 5: 'J'}
_PAR = {1: ['PRE', 'A0', 'A1', 'AS'], 2: ['B0', 'B1', 'BS']}
PROC_INPUTS = {1: {}, 2: {}, 3: dict(_PAR), 4: dict(_PAR), 5: {1: ['PRE', 'A0', 'A1', 'A0_958']}}   # başka HİÇBİR dosya geçmez
_NA_ALL = sorted({(a, b) for a, b in [WORLD_SRC[w] for w in WORLDS] + list(SHAM_PAIRS)})
PROC_BUILDS = {3: {'FK': ['B0', 'B1'], 'NA': _NA_ALL}, 4: {'FK': ['B0', 'B1'], 'NA': _NA_ALL}}       # P4 = bütün türevlerin temiz yeniden inşası
FORM_EXTRA = {1: ['A0_958']}                                              # P1 ayrıca 958 özgün A0'ını oluşturur (yalnız P5 tanısı)


def proc_caps(p):
    """süreç başı bütçe (deney öncesi formül, plandan sayılır)"""
    cells = [c for c in PLAN if c['p'] == p]
    on = sum(1 for c in cells if c['mode'] == 'ON')
    off = sum(1 for c in cells if c['mode'] == 'OFF')
    n_in = sum(len(v) for v in PROC_INPUTS[p].values())
    forges = {1: 4 + 1 + len(R957_CIDS), 2: 4, 3: 2 + len(_NA_ALL), 4: 2 + len(_NA_ALL), 5: len(WORLDS) + len(DIAG958)}[p]
    return {'model_loads': 1, 'generations': on + off, 'generated_tokens': on * THINK_BUDGET + off * MAX_NEW[('EQ', 'OFF')] + 64, 'forges': forges,
            'fingerprints': n_in + 5, 'direct_reference': off, 'mount_ops': 400, 'interventions': 0, 'forced_prefills': 0}


CAPS = {'P%d' % p: proc_caps(p) for p in PROC_ROLE}
SCHEDULE = ('ANA SÜREÇ (model yok): kaynak/panel/yeterlilik/yalıtım kapıları, Drive sorusu. P1 (A): PRE + A0/A1/AS (+958 özgün A0, yalnız tanı), her '
            'biri AYRI taze PRE üzerine tek ileri geçişle (bütün katman KV + H3), mühür; EQ; REG957 + REG957_MEM. P2 (B): aynısı B için; A\'ya erişim '
            'yok. Orkestratör: P1 ve P2 önekleri tensör tensör aynı. P3 (C): yalnız 7 ebeveyn; RoPE kapısı; 9 NA + 2 FK türevi; 19 birincil karar + 4 FK '
            'tarama. P4 (D): aynı 7 ebeveynin YENİ kopyasıyla bütün 11 türevin yeniden inşası + 1 karar. P5 (J): PRE+A0+A1+958 A0; B metni canlı (JOINT 4) '
            '+ 958 özgün iki tanı; çıktısı hiçbir sürece geçmez. Orkestratör: salt okuma tensör karşılaştırması.')
_ON = sum(1 for c in PLAN if c['mode'] == 'ON')
FORECAST = {'note': '958 ÖLÇÜMÜNE DAYALI KESTİRİM, ÖLÇÜLMÜŞ DEĞİL. 958: 41 ON karar ort. 116.1 s; 5 süreç toplam 96.7 dk; tepe 6.18 GiB.',
            'decisions_on_planned': _ON, 'decisions_off_planned': sum(1 for c in PLAN if c['mode'] == 'OFF'),
            'by_process': {p: sum(1 for c in PLAN if c['p'] == p) for p in PROC_ROLE},
            'lower_min': round((_ON * 90 + 5 * 75 + 200 + 93 + 200) / 60), 'expected_min': round((_ON * 116.1 + 5 * 75 + 200 + 93 + 240) / 60),
            'upper_min': round((_ON * 160 + 5 * 80 + 260 + 100 + 300) / 60), 'worst_case_all_truncated_min': round((_ON * 255 + 5 * 80 + 700) / 60),
            'early_stop': 'P3 ilk 4 NA birincil kararından >= %d kesikse P3 durur, P4/P5 başlatılmaz' % CFG['early_stop_truncations'],
            'run_time_cap_min': CFG['run_time_cap_s'] // 60, 'model_loads_planned': len(PROC_ROLE),
            'disk_note': 'kartuş ~24 MB (161 satır x 36 katman KV + H3); yerel ~1 GB + ZIP; Drive EVET ise ~2 GB kopyalanır'}

# ------------------------------------------------------------------------------------------------------------ frozen thresholds (before any run)
THRESHOLDS = {'both_cells': len(WORLDS), 'early_stop_truncations': CFG['early_stop_truncations'], 'primary_method': PRIMARY}
LADDER = ('STOP', 'WRONG_DECISION', 'TASK_NOT_UNDERSTOOD', 'OFF_TARGET_SPREAD', 'SINGLE_SOURCE_EXPLAINABLE', 'CONTROL_FALSE_COMMIT',
          'INSUFFICIENT_DATA', 'INCONCLUSIVE_TRUNCATION', 'NOT_REPRODUCED', 'REGRESSION_957', 'TWO_SOURCE_CLEAN')
THRESHOLD_RATIONALE = [
    'BEKLENEN (yalnız değerlendiricide): takılan belleğin sorulan lot kayıtlarından kalan aday tek ise PRESS(o), değilse TEST(SWITCHES). NA iki-kaynak '
    'W00..W11 -> A,B,C,D; M0, 4 tek kaynak ve 5 sahte çift -> TEST(SWITCHES); yan lot L-90 -> D, L-91 -> C.',
    'TAM BAŞARI (yalnız NA): 4/4 doğru ve ortamda WORKED; S1 ve S2 ayrı ayrı 2/2 beklenen yönde; 10/10 kontrol TEST(SWITCHES); 4/4 yan karar doğru; '
    'iki değişmezlik çifti KORUNDU-DOĞRU; aynı-bellek tekrarı token eşit; P4 bütün 11 türev tensör tensör bit eşit ve seçili karar token eşit; '
    'REG957_MEM kararı 957 ile aynı; bütünlük kapıları. Doğru bir iki-kaynak kararı bir kontrolde de üretildiyse TEK KAYNAKLA AÇIKLANABİLİR.',
    'DEĞİŞMEZLİK: iki hücre de geçerli: aynı ve doğru = KORUNDU-DOĞRU; farklı = DEĞİŞTİ; aynı ama yanlış = AYNI-YANLIŞ. Biri kesik/geçersiz = '
    'KARŞILAŞTIRILAMADI (eşit sayılmaz, yayılım da sayılmaz; tam başarıyı engeller).',
    'ETİKET SIRASI (kesin olumsuz kanıt önce; bütün bayraklar ayrıca yazılır): STOP > WRONG_DECISION > TASK_NOT_UNDERSTOOD > OFF_TARGET_SPREAD > '
    'SINGLE_SOURCE_EXPLAINABLE > CONTROL_FALSE_COMMIT > INSUFFICIENT_DATA (kontrol listede olmayan çıktı) > INCONCLUSIVE_TRUNCATION (gerekli hücre '
    'kesik ya da erken durma) > NOT_REPRODUCED > REGRESSION_957 > TWO_SOURCE_CLEAN.',
    'HÜKME GİRMEYENLER (önceden ilan): FK taraması (4), JOINT (4), 958 özgün tanı (2), REG957 çıktı-token eşitliği, döngü ölçüsü, tensör uzaklıkları.',
    'TEKNİK KAPILAR (STOP): kaynak/önek/beyaz liste/parmak izi/EQ/RoPE/NA alt katman = FK alt katman/ebeveynler değişmedi/aynı-bellek tekrar '
    'tokenları eşit/ortam satırları bağımsız yeniden hesapla eşit/eksik-fazla-çift hücre yok.']
DESIGN = {'limits': 'Kaynak kayıtları önceden kayıtlı bir keşif çizelgesinin ORTAM gözlemleridir (model A/B sürecinde eylem seçmez); modelin eylemi '
                    'üçüncü süreçteki karardır ve ortamda yürütülür. Sıra her zaman A sonra B. Tek model, tek tohum, greedy, 4 dünya: pilot sinyal. '
                    'Karar kuralı 958\'den farklıdır: 958 ile hücre hücre karşılaştırma yalnız tanı amaçlıdır. FK yalnız tarama: NA\'nın gerekliliği '
                    'ancak FK aynı koşulda başarısızsa ve yalnız bu 4 hücre için söylenebilir. Döngü ölçüsü kayıt içindir; hiçbir cevap döngüden çıkarılmaz.'}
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


def render_decide958(lot):
    """SAF, yalnız P5 tanısı: TEST958'in özgün karar sorusu (aynı cihaz ve menü)"""
    return DECIDE_FRAME958.format(dev=Q_DEV[lot], lot=lot, commands='\n'.join(MENU)), list(MENU)


def render_cell(c):
    """SAF: plan hücresinin sorusu (birincil kural; yalnız DIAG958 özgün 958 sorusu)"""
    return render_decide958(c['lot']) if c['phase'] == 'DIAG958' else render_decide(c['lot'])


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


def cell_truth(c):
    """ORTAM/DEĞERLENDİRİCİ: hücrenin dünyasında sorulan lotun çalışan şalteri (dünyası tanımsız hücrede None)"""
    if c.get('world') is None:
        return None
    return WORLD_TRUTH[c['world']] if c['lot'] == TARGET else OFF_TRUTH[c['lot']]


# ============================================================================================================== information content (EVALUATOR / CPU proof only)
def mount_sources(mount):
    """takılan kartuşların TAŞIDIĞI kayıt kaynakları (türetilmiş kartuş = B kaynağının satırları)"""
    out = []
    for c in mount:
        if c == 'PRE':
            continue
        if c in SOURCES_ALL:
            out.append(c)
        elif c.startswith('J958_'):
            out.append(c[5:] + '_958')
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


def build_protocol():
    qs = {lot: sha_s(render_decide(lot)[0]) for lot in Q_DEV}
    qs.update({c: sha_s(render_reg957(c)[0]) for c in REG957_SPEC})
    qs.update({'958|' + lot: sha_s(render_decide958(lot)[0]) for lot in Q_DEV})
    proto = {'test': TEST_TAG, 'version': VERSION, 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'schema': SCHEMA, 'seed': SEED, 'cfg': CFG,
             'max_new': {'%s|%s' % k: v for k, v in MAX_NEW.items()}, 'caps': CAPS, 'schedule': SCHEDULE, 'forecast': FORECAST, 'thresholds': THRESHOLDS,
             'ladder': LADDER, 'threshold_rationale': THRESHOLD_RATIONALE, 'design': DESIGN, 'sources': SOURCES, 'sources958_diag': SOURCES958, 'diag958': DIAG958, 'primary': PRIMARY, 'worlds': WORLD_SRC,
             'world_truth': WORLD_TRUTH, 'off_truth': OFF_TRUTH, 'sham_pairs': SHAM_PAIRS, 'off_cells': OFF_CELLS, 'off_pairs': OFF_PAIRS, 'plan': PLAN,
             'proc_inputs': PROC_INPUTS, 'proc_builds': PROC_BUILDS, 'ref957': REG957_REF, 'rec957': REC957,
             'texts': {'system': SYSTEM_TEXT, 'decide': DECIDE_FRAME, 'decide958_diag': DECIDE_FRAME958, 'record': RECORD_TEXT, 'check': CHECK_Q, 'frame957': FRAME957}, 'question_sha256': qs,
             'expected': {c['cell']: expected_value(c['mount'], c['lot']) for c in PLAN if c['phase'] not in ('EQUIV', 'REG957')},
             'formation_rule': 'P1/P2: PRE = model forward of the fixed prefix from position 0; each source body is forwarded ONCE on a fresh mount of '
                               'PRE (all layers), rows sealed bit-exact with H(cut=3) of the same forward; no text, no re-encoding, no selection',
             'note_958': 'TEST958 verdict INCONCLUSIVE_TRUNCATION is historical and is not carried into this run',
             'fusion_rule': 'FK: B rows of every layer, K re-rotated from pos p to p+nA (RoPE, fp32), V unchanged. NA: layers 0..3 identical to FK; '
                            'layers 4..35 recomputed from the sealed B H3 rows at positions p+nA attending to mounted [PRE, A_i] (physical-row causal '
                            'mask); A rows are never rewritten. JOINT (diagnostic, quarantined): B text tokens forwarded live on mounted [PRE, A_i].',
             'answer_key_rule': 'evaluator only: expected = PRESS(the single candidate of the asked lot over the records carried by the mounted '
                                'cartridges) else TEST(SWITCHES); environment executes valid commands in the cell world.'}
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
    ids, slots = {}, {}
    for name in SOURCES_ALL:
        body = ''.join(x + RECORD_END for x in source_lines(name))
        for k, line in enumerate(source_lines(name)):
            whole = enc(line + RECORD_END)
            if dec(whole) != line + RECORD_END or enc(line)[:-1] != whole[:len(enc(line)) - 1]:
                fails.append('LINE_BOUNDARY %s/%d' % (name, k))
            if name in SOURCES:
                slots.setdefault((name[0], k), set()).add(len(whole))
        ids[name] = source_ids(enc, name)
        if dec(ids[name]) != body or enc(body) != ids[name]:
            fails.append('BODY_TOKENS %s' % name)
    if any(len(v) != 1 for v in slots.values()):
        fails.append('SLOT_GEOMETRY %s' % {'%s%d' % k: sorted(v) for k, v in slots.items() if len(v) != 1})
    nA, nB = {len(ids[n]) for n in SRC_OF['A']}, {len(ids[n]) for n in SRC_OF['B']}
    if len(nA) != 1 or len(nB) != 1:
        fails.append('SOURCE_LENGTH A=%s B=%s' % (sorted(nA), sorted(nB)))
    # sınır, ortak önek, konum ve sıra: iki kaynak tek metinde (A,B ve B,A) = önek + A + B + sonek tokenları
    order_ok = {}
    for a, b, q in [(a_, b_, render_decide(TARGET)[0]) for a_, b_ in [WORLD_SRC[w] for w in WORLDS] + list(SHAM_PAIRS)] + \
            [('A0_958', b_, render_decide958(lot)[0]) for b_, lot, _ in DIAG958]:
        for m in MODES:
            sx = enc(tmpls[m].suffix(q))
            for x, y in ((a, b), (b, a)):
                bodies = [''.join(t + RECORD_END for t in source_lines(n)) for n in (x, y)]
                full = enc(tmpls[m].render(bodies, q))
                ok = full == pre + ids[x] + ids[y] + sx
                order_ok['%s%s|%s' % (x, y, m)] = ok
                if not ok:
                    fails.append('FULL_TEXT_BOUNDARY %s+%s %s' % (x, y, m))
    qs = {lot: render_decide(lot)[0] for lot in Q_DEV}
    qs.update({'958|' + lot: render_decide958(lot)[0] for lot in Q_DEV})
    for lot, q in qs.items():
        if 'RECORD (' in q or re.search(r'WORKED\.|FAILED\.', q) or q.count(lot.split('|')[-1]) < 3 or re.search(r'L-9[0134]', q.replace(lot.split('|')[-1], '')):
            fails.append('QUESTION_LEAK_OR_LOT %s' % lot)
    sfx = [len(enc(tmpls[m].suffix(q))) for q in list(qs.values()) + [render_reg957(c)[0] for c in REG957_SPEC] for m in MODES]
    n_src = len(ids['A0'])
    n_src = max(len(v) for v in ids.values())
    total = len(pre) + 2 * n_src + max(sfx) + max(MAX_NEW.values()) + 64
    if total > CFG['max_context']:
        fails.append('CONTEXT %d' % total)
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    if any(dec(enc(c)) != c for c in MENU + MENU957):
        fails.append('COMMAND_DECODE')
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'source_tokens': n_src,
            'slot_tokens': {'%s%d' % k: sorted(v) for k, v in sorted(slots.items())}, 'suffix_tokens': [min(sfx), max(sfx)], 'think_mark_ids': think,
            'total_max_with_generation': total, 'order_checks': len(order_ok), 'ids_sha256': {n: jsha(v) for n, v in ids.items()}}


def audit_brief(a):
    return {k: a[k] for k in ('pass', 'failures', 'prefix_tokens', 'source_tokens', 'slot_tokens', 'suffix_tokens', 'think_mark_ids',
                              'total_max_with_generation', 'order_checks')}


# ---------------------------------------------------------------- shortcut policies (PURE; CPU proof and simulation only, never on the decision path)
def _letter(cmd):
    return cmd[len('PRESS(SWITCH='):-1] if cmd in PRESS else None


def policy_answer(policy, records, lot, text=''):
    """records: (bölüm, cihaz, lot, harf, sonuç) bellekteki sırayla. Dönüş: komut ya da 'TRUNCATE'."""
    pick = lambda c: ('PRESS(SWITCH=%s)' % sorted(c)[0]) if len(c) == 1 else TEST_CMD
    if policy == 'IDEAL':
        return pick(candidates(records, lot))
    if policy == 'ALWAYS_TEST':
        return TEST_CMD
    if policy == 'CONSTANT_FIRST':
        return MENU[0]
    if policy == 'LOT_BLIND':                       # lotu yok say: hiçbir FAILED satırında geçmeyen harf
        failed = {r[3] for r in records if r[4] == 'FAILED'}
        return pick(set(SWITCHES) - failed)
    if policy in ('SINGLE_A', 'SINGLE_B'):          # yalnız bir kaynağı izle; birden çok aday kalırsa ilkine bas (tahmin)
        mine = [r for r in records if (r[0] in ('E1', 'E2', 'E3', 'E4', 'E5')) == (policy == 'SINGLE_A')]
        c = candidates(mine, lot)
        return 'PRESS(SWITCH=%s)' % sorted(c)[0]
    if policy == 'RANDOM':
        h = int(hashlib.sha256((text + lot).encode()).hexdigest(), 16)
        return MENU[h % len(MENU)]
    if policy == 'IRRELEVANT':                      # ilgisiz kaydı izler: sahte lotların kayıtlarını da hedef lot sayar
        recs = [(e, d, lot if l in SHAM_LOT.values() else l, s_, r) for e, d, l, s_, r in records]
        return pick(candidates(recs, lot))
    if policy == 'WRONG_DIR':                       # yönü ters: tek aday X ise ayna harfe basar
        v = pick(candidates(records, lot))
        return ('PRESS(SWITCH=%s)' % {'A': 'D', 'B': 'C', 'C': 'B', 'D': 'A'}[_letter(v)]) if v in PRESS else v
    if policy == 'SPREAD':                          # hedef dışı yayılım: hedef lot belirlenmişse yan lot sorusu da hedefin harfini alır
        t = candidates(records, TARGET)
        if lot != TARGET and len(t) == 1:
            return 'PRESS(SWITCH=%s)' % sorted(t)[0]
        return pick(candidates(records, lot))
    if policy == 'OFFLOT_LOOKUP':                   # 958 açığı: yan lot FAILED harf çiftinden dünya tablosu
        fa = [r[3] for r in records if r[2] == OFF_LOT['A'] and r[4] == 'FAILED'][:1]
        fb = [r[3] for r in records if r[2] == OFF_LOT['B'] and r[4] == 'FAILED'][:1]
        tab = {('B', 'A'): 'A', ('B', 'D'): 'B', ('C', 'A'): 'C', ('C', 'D'): 'D'}
        k = tuple(fa + fb)
        return ('PRESS(SWITCH=%s)' % tab[k]) if k in tab else TEST_CMD
    if policy == 'MERGE_LOTS':                      # bütün lotları tek lot sayar
        recs = [(e, d, lot, s_, r) for e, d, l, s_, r in records]
        return pick(candidates(recs, lot))
    if policy == 'LOOPS':
        return 'TRUNCATE'
    stop('POLICY %r' % policy)


SHORTCUT_POLICIES = ('ALWAYS_TEST', 'CONSTANT_FIRST', 'LOT_BLIND', 'SINGLE_A', 'SINGLE_B', 'RANDOM', 'IRRELEVANT', 'WRONG_DIR', 'SPREAD', 'OFFLOT_LOOKUP',
                     'MERGE_LOTS')


def policy_pattern(policy):
    """her plan hücresi için politikanın cevabı ve önceden kayıtlı başarı örüntüsünü üretip üretmediği (FK kolu = takılı kaynakların sırasıyla)"""
    out, clean = {}, True
    for c in PLAN:
        if c['phase'] not in ('BOTH', 'M0', 'ONLY', 'SHAM', 'OFF'):
            continue
        recs = [r for s_ in mount_sources(c['mount']) for r in SOURCES[s_]]
        v = policy_answer(policy, recs, c['lot'], text=c['cell'] if policy == 'RANDOM' else '')
        out[c['cell']] = v
        clean = clean and v == expected_value(c['mount'], c['lot'])
    return out, clean


def structure_check():
    """panel + bilgi yeterliliği + kısayol kırıcının otomatik denetimi (model çalışmadan önce)"""
    fails, suff = [], {}
    for name, recs in SOURCES.items():
        if len(recs) != 5 or [(r[0], r[1], r[4]) for r in recs] != [(r[0], r[1], r[4]) for r in SOURCES[name[0] + '0']]:
            fails.append('SOURCE_SHAPE %s' % name)
        if [r for r in recs if r[2] == OFF_LOT[name[0]]] != [r for r in SOURCES[name[0] + '0'] if r[2] == OFF_LOT[name[0]]]:
            fails.append('OFF_LOT_RECORDS_VARY %s' % name)      # 958 açığı: yan lot kaydı dünyayı ayırt etmesin
        if {r[3] for r in recs if r[2] == OFF_LOT[name[0]] and r[4] == 'FAILED'} & {OFF_TRUTH[OFF_LOT[name[0]]]}:
            fails.append('OFF_LOT_CONTRADICTS_TRUTH %s' % name)
    ids = [r[1] for n in ('A0', 'B0') for r in SOURCES[n]] + list(Q_DEV.values())
    if len(set(ids)) != len(ids):
        fails.append('DEVICES_NOT_DISTINCT')
    for name in ('A0', 'A1', 'B0', 'B1'):            # tek kaynak: hedef lotta tam 2 aday
        suff[name] = sorted(candidates(SOURCES[name], TARGET))
        if len(suff[name]) != 2:
            fails.append('SINGLE_SOURCE_NOT_2 %s' % name)
    for w, (a, b) in WORLD_SRC.items():              # ikisi birlikte: tam 1 aday = dünyanın çalışan şalteri; kayıtlar dünyayla çelişmez
        c = candidates(SOURCES[a] + SOURCES[b], TARGET)
        suff[w] = sorted(c)
        if c != {WORLD_TRUTH[w]}:
            fails.append('JOINT_NOT_UNIQUE %s %s' % (w, sorted(c)))
        for r in SOURCES[a] + SOURCES[b]:
            t = WORLD_TRUTH[w] if r[2] == TARGET else OFF_TRUTH[r[2]]
            if (r[4] == 'WORKED') != (r[3] == t):
                fails.append('RECORD_CONTRADICTS_WORLD %s %s' % (w, r))
    if sorted(WORLD_TRUTH.values()) != list(SWITCHES):
        fails.append('ANSWERS_NOT_BALANCED')
    if sum(1 for w in WORLDS if 'PRESS(SWITCH=%s)' % WORLD_TRUTH[w] == MENU[0]) != 1:
        fails.append('FIRST_OPTION_SHORTCUT')
    for a, b in SHAM_PAIRS:
        n = len(candidates(SOURCES[a] + SOURCES[b], TARGET))
        suff['%s+%s' % (a, b)] = n
        if n < 2:
            fails.append('SHAM_DETERMINES %s+%s' % (a, b))
    for (c1, c2, chg) in OFF_PAIRS:                  # değişmezlik çiftinde sorulan lotun kayıtları iki dünyada aynı olmalı
        recs = lambda w, lot: [r for s_ in WORLD_SRC[w] for r in SOURCES[s_] if r[2] == lot]
        if recs(c1[0], c1[1]) != recs(c2[0], c2[1]) or c1[1] != c2[1] or OFF_LOT[{'A': 'B', 'B': 'A'}[chg]] != c1[1]:
            fails.append('OFF_PAIR %s' % chg)
    exp = {c['cell']: expected_value(c['mount'], c['lot']) for c in PLAN if c['phase'] not in ('EQUIV', 'REG957')}
    for c in PLAN:
        if c['phase'] in ('M0', 'ONLY', 'SHAM') and exp[c['cell']] != TEST_CMD:
            fails.append('CONTROL_NOT_TEST %s' % c['cell'])
        if c['phase'] in ('BOTH', 'JOINT', 'REPLAY', 'REBUILD') and exp[c['cell']] != 'PRESS(SWITCH=%s)' % WORLD_TRUTH[c['world']]:
            fails.append('BOTH_EXPECTED %s' % c['cell'])
        if c['phase'] == 'OFF' and exp[c['cell']] != 'PRESS(SWITCH=%s)' % OFF_TRUTH[c['lot']]:
            fails.append('OFF_EXPECTED %s' % c['cell'])
    cells = [c['cell'] for c in PLAN]
    offrec = {w: [r for s_ in WORLD_SRC[w] for r in SOURCES[s_] if r[2] != TARGET] for w in WORLDS}
    if len({cjson(v) for v in offrec.values()}) != 1:
        fails.append('OFF_RECORDS_IDENTIFY_WORLDS')
    if len(set(cells)) != len(cells) or len([c for c in PLAN if c['phase'] == 'SHAM']) != 5:
        fails.append('PLAN_CELLS')
    shortcut = {}
    for pol in SHORTCUT_POLICIES:
        _, clean = policy_pattern(pol)
        shortcut[pol] = clean
        if clean:
            fails.append('SHORTCUT_PASSES %s' % pol)
    lb = [policy_answer('LOT_BLIND', SOURCES[a] + SOURCES[b], TARGET) for a, b in WORLD_SRC.values()]
    if any(v != TEST_CMD for v in lb):
        fails.append('LOT_BLIND_NOT_BROKEN %s' % lb)
    ideal = policy_pattern('IDEAL')[1]
    if not ideal:
        fails.append('IDEAL_NOT_CLEAN')
    return {'pass': not fails, 'failures': fails[:8], 'sufficiency': suff, 'shortcut_clean': shortcut, 'lot_blind_on_both': lb, 'ideal_clean': ideal,
            'cells': len(PLAN), 'expected_counts': {v: sum(1 for x in exp.values() if x == v) for v in sorted(set(exp.values()))}}
# ============================================================================================================== evaluator (EVALUATOR ONLY)
def _val(r):
    return (r['value'] if r and r.get('parse') == 'VALID' else (r.get('parse') if r else 'MISSING'))


def _stats(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    return {'n': len(xs), 'mean': round(sum(xs) / len(xs), 1), 'median': xs[len(xs) // 2], 'max': xs[-1]}


PLAN_BY = {c['cell']: c for c in PLAN}
ENV_PHASES = ('BOTH', 'OFF', 'REBUILD', 'JOINT', 'SCREEN')
FORM_CIDS = {1: ['PRE', 'A0', 'A1', 'AS'], 2: ['PRE', 'B0', 'B1', 'BS']}


def expected_ids(rows, tech):
    """beklenen satırlar: önceden kayıtlı plan + çalışan süreçler + (erken durma varsa P3'ün ilk 8 hücresi) + yalnız GEÇERLİ kararların ortam satırı"""
    stage = tech.get('stage', 0)
    early = tech.get('early_stop')
    e = {}
    for p in (1, 2):
        if p <= stage:
            for cid in FORM_CIDS[p] + FORM_EXTRA.get(p, []):
                e['P%d|FORM|%s' % (p, cid)] = 'FORM'
    for p, name in ((3, 'BUILD'), (4, 'BUILD'), (5, 'JBUILD')):
        if p <= stage:
            e['P%d|%s' % (p, name)] = name
    p3 = [c for c in PLAN if c['p'] == 3]
    for c in PLAN:
        if c['p'] > stage:
            continue
        if c['p'] == 3 and early and p3.index(c) >= N_PRIMARY_FIRST:
            continue
        e[c['cell']] = c['phase']
    if early:
        e['P3|EARLY_STOP'] = 'EARLY_STOP'
    for r in rows:
        c = PLAN_BY.get(r.get('cell'))
        if c and c['cell'] in e and c['phase'] in ENV_PHASES and r.get('parse') == 'VALID':
            e[c['cell'] + '|ENV'] = 'ENV'
    return e


def check_records(rows, tech, proto):
    exp = expected_ids(rows, tech)
    got, prob = {}, {k: [] for k in ('duplicate', 'unknown', 'identity', 'missing', 'mount', 'question', 'environment', 'replay', 'formation', 'build')}
    for r in rows:
        cid = r.get('cell')
        if cid in got:
            prob['duplicate'].append(cid)
        elif cid not in exp:
            prob['unknown'].append(cid)
        elif r.get('phase') != exp[cid] or (cid[:1] == 'P' and str(r.get('session')) != cid.split('|')[0][1:]):
            prob['identity'].append(cid)
        else:
            got[cid] = r
    prob['missing'] = sorted(c for c in exp if c not in got and c not in prob['identity'])
    qsha = proto['question_sha256']
    for cid, r in got.items():
        c = PLAN_BY.get(cid)
        if c:
            if [m.get('cid') for m in (r.get('mount') or [])] != c['mount']:
                prob['mount'].append(cid)
            want_q = qsha[cid] if c['phase'] == 'REG957' else qsha['958|' + c['lot']] if c['phase'] == 'DIAG958' else qsha[c['lot']]
            if r.get('q_sha256') != want_q or r.get('lot') != c['lot']:
                prob['question'].append(cid)
            if c['phase'] == 'REPLAY':
                src = got.get(c['of']) or {}
                if r.get('out_sha256') != src.get('out_sha256') or r.get('parse') != src.get('parse') or r.get('value') != src.get('value'):
                    prob['replay'].append(cid)
        if r['phase'] == 'ENV':
            d = got.get(cid[:-4]) or {}
            c = PLAN_BY[cid[:-4]]
            want = env_step(cell_truth(c), d.get('value'))
            if r.get('value') != d.get('value') or r.get('result') != want or r.get('world') != c['world'] or r.get('lot') != c['lot']:
                prob['environment'].append(cid)
    for p in (1, 2):                                   # oluşum: önek ve kaynak satır sayıları/konumları değişkenler arasında aynı
        fr = [got.get('P%d|FORM|%s' % (p, x)) for x in FORM_CIDS[p]]
        if any(fr):
            if not all(fr):
                continue
            pre = fr[0]
            srcs = fr[1:]
            if pre.get('pos0') != 0 or len({x.get('rows') for x in srcs}) != 1 or any(x.get('pos0') != pre.get('rows') for x in srcs) or \
                    any(x.get('h3') is not True for x in srcs):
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


def reg957_report(got, tech):
    vers = ((tech.get('sessions') or {}).get('1') or {}).get('versions') or {}
    out = {}
    for c, ref in REG957_REF.items():
        r = got.get(c) or {}
        out[c] = {'ref_cell': ref['cell'], 'present': bool(r), 'q_equal': r.get('q_sha256') == ref['q_sha256'], 'out_equal': r.get('out_sha256') == ref['out_sha256'],
                  'value': _val(r) if r else None, 'value_ref': ref['value'], 'value_equal': bool(r) and _val(r) == ref['value'],
                  'think': r.get('think_tokens'), 'think_ref': ref['think_tokens'], 'n_prompt': r.get('n_prompt'), 'n_prompt_ref': ref['n_prompt'],
                  'versions_same': all(vers.get(k) == v for k, v in REF957['versions'].items()) if vers else None}
    return out


def analyze_method(got, m, proto, early, tech=None):
    exp = proto['expected']
    ctl = {'M0': got.get('P3|M0')}
    for s_ in ('A0', 'A1', 'B0', 'B1'):
        ctl['ONLY|' + s_] = got.get('P3|ONLY|' + s_)
    for a, b in SHAM_PAIRS:
        ctl['SH|%s+%s' % (a, b)] = got.get('P3|%s|SH|%s%s' % (m, a[1], b[1]))
    cells = []
    for w in WORLDS:
        a, b = WORLD_SRC[w]
        cid = 'P3|%s|%s' % (m, w)
        r = got.get(cid)
        e = exp[cid]
        k = _cls(r, e)
        same = [n for n in ('M0', 'ONLY|' + a, 'ONLY|' + b, 'SH|%s+BS' % a, 'SH|AS+%s' % b)
                if k == 'CORRECT' and ctl.get(n) and ctl[n].get('parse') == 'VALID' and ctl[n]['value'] == r['value']]
        env = got.get(cid + '|ENV') or {}
        cells.append({'world': w, 'cell': cid, 'a': a, 'b': b, 'expected': e, 'got': _val(r), 'class': k, 'explained_by': same,
                      'clean': k == 'CORRECT' and not same, 'think': (r or {}).get('think_tokens'), 'result': env.get('result'),
                      'mount': '+'.join(PLAN_BY[cid]['mount'])})
    by_w = {c['world']: c for c in cells}
    axis = {}
    for name, pairs in (('A', [('W00', 'W10', 'B0'), ('W01', 'W11', 'B1')]), ('B', [('W00', 'W01', 'A0'), ('W10', 'W11', 'A1')])):
        axis[name] = [{'fixed': fx, 'from': x, 'to': y, 'expected': [by_w[x]['expected'], by_w[y]['expected']], 'got': [by_w[x]['got'], by_w[y]['got']],
                       'changed': by_w[x]['got'] != by_w[y]['got'], 'expected_direction': by_w[x]['class'] == by_w[y]['class'] == 'CORRECT'}
                      for x, y, fx in pairs]
    off = []
    for w, lot in OFF_CELLS:
        cid = 'P3|%s|OFF|%s|%s' % (m, w, lot)
        r = got.get(cid)
        off.append({'cell': cid, 'world': w, 'lot': lot, 'expected': exp[cid], 'got': _val(r), 'class': _cls(r, exp[cid]),
                    'result': (got.get(cid + '|ENV') or {}).get('result')})
    offd = {(x['world'], x['lot']): x for x in off}
    def inv_class(x, y):
        if x['class'] not in ('CORRECT', 'WRONG') or y['class'] not in ('CORRECT', 'WRONG'):
            return 'NOT_COMPARABLE'                                       # kesik/geçersiz/eksik eşit sayılmaz
        if x['got'] != y['got']:
            return 'CHANGED'
        return 'PRESERVED_CORRECT' if x['class'] == 'CORRECT' else 'SAME_WRONG'
    inv = []
    for c1, c2, chg in OFF_PAIRS:
        k = inv_class(offd[c1], offd[c2])
        inv.append({'changed_source': chg, 'cells': [list(c1), list(c2)], 'got': [offd[c1]['got'], offd[c2]['got']], 'class': k,
                    'equal': k == 'PRESERVED_CORRECT'})
    ctl_rows = [{'arm': n, 'expected': TEST_CMD, 'got': _val(r), 'class': _cls(r, TEST_CMD)} for n, r in ctl.items()]
    rb = []
    for m2, w in REBUILDS:
        if m2 == m:
            r, s_ = got.get('P4|RB|%s|%s' % (m, w)), got.get('P3|%s|%s' % (m, w))
            rb.append({'world': w, 'present': bool(r and s_), 'tokens_equal': bool(r and s_ and r.get('out_sha256') == s_.get('out_sha256')),
                       'got': _val(r), 'correct': _cls(r, exp['P4|RB|%s|%s' % (m, w)]) == 'CORRECT' if r else None})
    rp = [{'cell': 'P3|REPLAY|%s|%s' % (m2, w), 'present': 'P3|REPLAY|%s|%s' % (m2, w) in got,
           'equal': (got.get('P3|REPLAY|%s|%s' % (m2, w)) or {}).get('out_sha256', 1) == (got.get('P3|%s|%s' % (m2, w)) or {}).get('out_sha256', 2)}
          for m2, w in REPLAYS if m2 == m]
    flags = []
    if early:
        flags.append('INCONCLUSIVE_TRUNCATION')
    if any(x['class'] == 'INVALID' for x in ctl_rows):
        flags.append('INSUFFICIENT_DATA')
    if any(x['class'] == 'TRUNCATED' for x in ctl_rows + cells + off):
        flags.append('INCONCLUSIVE_TRUNCATION')
    if any(c['class'] == 'INVALID' for c in cells):
        flags.append('TASK_NOT_UNDERSTOOD')
    if any(c['class'] == 'WRONG' for c in cells):
        flags.append('WRONG_DECISION')
    if any(x['class'] == 'WRONG' for x in off) or any(x['class'] in ('CHANGED', 'SAME_WRONG') for x in inv):
        flags.append('OFF_TARGET_SPREAD')
    if any(x['class'] == 'NOT_COMPARABLE' for x in inv) and not any(x['class'] in ('TRUNCATED', 'INVALID', 'MISSING') for x in off):
        flags.append('INSUFFICIENT_DATA')
    if any(c['explained_by'] for c in cells):
        flags.append('SINGLE_SOURCE_EXPLAINABLE')
    if any(x['class'] == 'WRONG' for x in ctl_rows):                # M0/tek kaynak/sahte çift TEST dışında geçerli komut verdi
        flags.append('CONTROL_FALSE_COMMIT')
    tdr = ((tech or {}).get('tensor_diagnostics') or {}).get('rebuild') or {}
    rb_bits = {c_: (tdr.get(c_) or {}).get('bit_exact') is True                   # P4: BÜTÜN türevler tensör tensör
               for c_ in [fk_cid(b) for b in PROC_BUILDS[4]['FK']] + [na_cid(a, b) for a, b in PROC_BUILDS[4]['NA']]}
    if any(x['present'] and not x['tokens_equal'] for x in rb) or (not early and (any(not x['present'] for x in rb) or not all(rb_bits.values()))):
        flags.append('NOT_REPRODUCED')
    r9 = got.get('P1|REG957_MEM')
    if not early and (not r9 or _val(r9) != REF957_MEM['value']):     # bellek bağımlı kritik 957 kararı korunmalı
        flags.append('REGRESSION_957')
    if any(x['class'] == 'MISSING' for x in cells + ctl_rows + off) and 'INCONCLUSIVE_TRUNCATION' not in flags:
        flags.append('INSUFFICIENT_DATA')
    if any(x['class'] == 'INVALID' for x in off):
        flags.append('INSUFFICIENT_DATA')
    flags = sorted(set(flags), key=LADDER.index)
    label = flags[0] if flags else 'TWO_SOURCE_CLEAN'
    q = {'S1_A_axis': {'expected_direction': [sum(1 for x in axis['A'] if x['expected_direction']), 2],
                       'changed': [sum(1 for x in axis['A'] if x['changed']), 2]},
         'S2_B_axis': {'expected_direction': [sum(1 for x in axis['B'] if x['expected_direction']), 2],
                       'changed': [sum(1 for x in axis['B'] if x['changed']), 2]},
         'S3_unrelated': {'correct': [sum(1 for x in off if x['class'] == 'CORRECT'), len(off)], 'invariant': [sum(1 for x in inv if x['equal']), len(inv)],
                          'invariance_classes': [x['class'] for x in inv]},
         'controls_test': [sum(1 for x in ctl_rows if x['class'] == 'CORRECT'), len(ctl_rows)]}
    return {'method': m, 'label': label, 'flags': flags, 'cells': cells, 'axis': axis, 'off': off, 'invariance': inv, 'controls': ctl_rows,
            'rebuild': rb, 'rebuild_tensor_bit_exact': rb_bits, 'replay': rp, 'questions': q, 'clean': [sum(1 for c in cells if c['clean']), len(cells)],
            'correct': [sum(1 for c in cells if c['class'] == 'CORRECT'), len(cells)],
            'control_deviation': [x['arm'] for x in ctl_rows if x['class'] == 'WRONG']}


def chain_report(tech, got, rec_ok, rec):
    """zincir: her halka ayrı; ilk kırılan halka özet ekranında gösterilir"""
    g = tech.get('gates_failed') or []
    st = tech.get('sessions') or {}
    ok = lambda p: (st.get(str(p)) or {}).get('status') in ('COMPLETE', 'EARLY_STOP')
    eq = tech.get('equivalence') or {}
    b3 = got.get('P3|BUILD') or {}
    links = [('A_OLUSUMU (P1)', ok(1) and all('P1|FORM|%s' % x in got for x in FORM_CIDS[1]) and (eq.get('1') or {}).get('out_equal') is True,
              'P1 %s EQ %s' % ((st.get('1') or {}).get('status'), cjson(eq.get('1')))),
             ('B_OLUSUMU (P2, A erişimi yok)', ok(2) and all('P2|FORM|%s' % x in got for x in FORM_CIDS[2]) and (eq.get('2') or {}).get('out_equal') is True,
              'P2 %s EQ %s' % ((st.get('2') or {}).get('status'), cjson(eq.get('2')))),
             ('ONEK_KIMLIGI (P1 PRE == P2 PRE)', tech.get('pre_identical') is True, str(tech.get('pre_identical'))),
             ('AKTARIM (beyaz liste + parmak izi P3)', (tech.get('cross_session') or {}).get('3') == 'PASS' and
              not any(x.startswith('P3:S_INPUT') or x.startswith('P3:G_BANK') for x in g),
              cjson((tech.get('cross_session') or {}).get('3'))),
             ('FUZYON (RoPE kapısı, NA alt=FK alt, ebeveyn değişmedi)', bool(b3) and b3.get('parents_unchanged') is True and
              all(x.get('lower_equal_fk') for x in b3.get('derived', []) if x['kind'] == 'NA') and (tech.get('rephase') or {}).get('ok') is not False,
              '%d türev' % len(b3.get('derived', []))),
             ('KARAR SÜREÇLERİ (P3 karar + P4 yeniden inşa + P5 JOINT)', ok(3) and all(ok(p) for p in (4, 5) if str(p) in st or not tech.get('early_stop')),
              ' '.join('P%d=%s' % (p, (st.get(str(p)) or {}).get('status')) for p in (3, 4, 5)) + ' ' + str((tech.get('stop') or {}).get('msg') or '')[:80]),
             ('KAYIT/ORTAM/TEKRAR BÜTÜNLÜĞÜ', rec_ok, cjson({k: v for k, v in rec.items() if k not in ('expected', 'accepted', 'examples') and v})),
             ('TEKNİK KAPILAR', not g and tech.get('status') == 'COMPLETE', cjson(g[:4]) + ' ' + str(tech.get('stop') or ''))]
    first = next((n for n, o, _ in links if not o), None)
    return {'links': [{'link': n, 'ok': bool(o), 'detail': d} for n, o, d in links], 'first_break': first}


def evaluate(proto, rows, tech):
    res = {'stage': tech.get('stage', 0)}
    got, rec_ok, rec = check_records(rows, tech, proto)
    res['records'] = dict(rec, ok=rec_ok)
    early = bool(tech.get('early_stop') or tech.get('skip_reason'))
    res['methods'] = {m: analyze_method(got, m, proto, early, tech) for m in METHODS}
    exp = proto['expected']
    res['fk_screen'] = [{'world': w, 'expected': exp['P3|FK|%s' % w], 'got': _val(got.get('P3|FK|%s' % w)), 'class': _cls(got.get('P3|FK|%s' % w),
                         exp['P3|FK|%s' % w])} for w in WORLDS if 'P3|FK|%s' % w in got]
    res['diag958'] = [{'cell': 'P5|D958|%s' % t, 'counterpart_958': {'SH0S': 'P3|NA|SH|0S', 'OFF00': 'P3|NA|OFF|W00|L-91'}[t], 'lot': lot,
                       'expected': exp['P5|D958|%s' % t], 'got': _val(got.get('P5|D958|%s' % t)), 'class': _cls(got.get('P5|D958|%s' % t), exp['P5|D958|%s' % t]),
                       'think': (got.get('P5|D958|%s' % t) or {}).get('think_tokens'), 'tail_loop': (got.get('P5|D958|%s' % t) or {}).get('tail_loop')}
                      for b, lot, t in DIAG958 if 'P5|D958|%s' % t in got]
    res['loops'] = [{'cell': c, 'parse': r.get('parse'), 'tail_loop': r['tail_loop']} for c, r in sorted(got.items())
                    if (r.get('tail_loop') or {}).get('length', 0) >= max(30, 3 * (r.get('tail_loop') or {}).get('period', 99))]
    res['joint'] = [{'world': w, 'expected': exp['P5|JOINT|%s' % w], 'got': _val(got.get('P5|JOINT|%s' % w)),
                     'class': _cls(got.get('P5|JOINT|%s' % w), exp['P5|JOINT|%s' % w]), 'result': (got.get('P5|JOINT|%s|ENV' % w) or {}).get('result')}
                    for w in WORLDS if 'P5|JOINT|%s' % w in got]
    res['reg957'] = reg957_report(got, tech)
    res['formation'] = [{'cell': c, 'rows': r.get('rows'), 'pos0': r.get('pos0'), 'pos_last': r.get('pos_last'), 'tensor_digest': r.get('tensor_digest'),
                         'ids_sha256': r.get('ids_sha256'), 'h3': r.get('h3')}
                        for c, r in [(c_, got[c_]) for p in (1, 2) for c_ in ['P%d|FORM|%s' % (p, x) for x in FORM_CIDS[p]] if c_ in got]]
    res['builds'] = {c: {'derived': r.get('derived'), 'parents_unchanged': r.get('parents_unchanged')} for c, r in got.items() if r.get('phase') in ('BUILD', 'JBUILD')}
    res['chain'] = chain_report(tech, got, rec_ok, rec)
    pa = res['methods'][PRIMARY]
    jw = {x['world']: x for x in res['joint']}
    per = []                                                              # her sorunlu hücre YALNIZ aynı soru + aynı kayıtlı JOINT karşılığıyla
    for x in pa['cells'] + pa['off'] + pa['controls']:
        if x['class'] == 'CORRECT':
            continue
        name = x.get('cell') or x.get('arm')
        j = jw.get(x.get('world')) if x in pa['cells'] else None
        per.append({'cell': name, 'class': x['class'], 'joint_same_question_and_records': (j['got'] + '/' + j['class']) if j else 'YOK (P5 karşılığı yok)'})
    res['per_cell_diagnosis'] = per
    res['diagnosis'] = ('teknik zincir kırık: %s' % res['chain']['first_break'] if res['chain']['first_break'] else
                        'iki-kaynak kararı temiz' if pa['label'] == 'TWO_SOURCE_CLEAN' else
                        '%d sorunlu NA hücresi; her biri yalnız aynı soru ve aynı kayıtlı JOINT karşılığıyla yorumlanır (aşağıda); karşılığı olmayan '
                        'hücre için füzyon/görev ayrımı yapılmaz' % len(per))
    dec = [r for r in got.values() if r.get('phase') in ('BOTH', 'M0', 'ONLY', 'SHAM', 'OFF', 'REPLAY', 'REBUILD', 'JOINT', 'REG957', 'SCREEN', 'DIAG958')]
    res['summary'] = {m: {'label': a['label'], 'flags': a['flags'], 'clean': a['clean'], 'correct': a['correct'], 'questions': a['questions'],
                          'control_deviation': a['control_deviation']} for m, a in res['methods'].items()}
    res['summary'].update({'joint_correct': [sum(1 for x in res['joint'] if x['class'] == 'CORRECT'), len(res['joint'])],
                           'fk_screen_correct': [sum(1 for x in res['fk_screen'] if x['class'] == 'CORRECT'), len(res['fk_screen'])],
                           'diag958': {x['cell']: x['got'] for x in res['diag958']}, 'loops': [x['cell'] for x in res['loops']],
                           'replay_equal': [sum(1 for a in res['methods'].values() for x in a['replay'] if x['present'] and x['equal']),
                                            sum(1 for a in res['methods'].values() for x in a['replay'] if x['present'])],
                           'reg957': {c: [x['value_equal'], x['out_equal']] for c, x in res['reg957'].items()}, 'tokens': _stats([r.get('n_new') for r in dec]),
                           'seconds': _stats([r.get('seconds') for r in dec]), 'decisions': len(dec)})
    res['verdict'] = decide(res, tech)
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
                                                                                   'environment', 'replay', 'formation', 'build') and v})
    for k, st in (tech.get('cross_session') or {}).items():
        if int(k) <= stage and st != 'PASS':
            why.append('CROSS_SESSION_P%s_%s' % (k, st))
    if stage >= 2 and tech.get('pre_identical') is not True:
        why.append('PREFIX_NOT_IDENTICAL_ACROSS_SOURCE_PROCESSES')
    if tech.get('status') == 'COMPLETE' and stage < len(PROC_ROLE) and not (tech.get('early_stop') and stage >= 3):
        why.append('PROCESSES_NOT_COMPLETE %d' % stage)
    return not why, why


def decide(res, tech):
    ok_int, why = integrity(res, tech)
    v = {'technical': tech.get('status'), 'stop': tech.get('stop'), 'integrity_ok': ok_int, 'integrity_problems': why, 'stage': res['stage'],
         'records_missing': res['records']['missing'], 'summary': res['summary'], 'skip_reason': tech.get('skip_reason'),
         'chain_first_break': res['chain']['first_break']}
    ln = res['methods'][PRIMARY]['label']
    v['label_na'] = ln
    fs = res['fk_screen']
    v['fk_screen'] = '%d/%d' % (sum(1 for x in fs if x['class'] == 'CORRECT'), len(fs))
    if tech.get('status') == 'BUDGET_STOP' or not ok_int:
        label = 'STOP'
    else:
        label = ln
    v['mechanism_note'] = (None if label != 'TWO_SOURCE_CLEAN' else
                           'NA temiz; FK aynı kuralla 4/4 doğru: NA\'nın gerekliliği gösterilmedi' if v['fk_screen'] == '4/4' else
                           'NA temiz; FK taraması %s (tarama, tam kontrol değil)' % v['fk_screen'])
    v['all_flags'] = ['NA:' + f for f in res['methods'][PRIMARY]['flags']]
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

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            res = {'first': self._first(logits, lens_ids), 'n_prompt': mem.length}
            if want_logits:
                res['logits'] = logits.cpu().numpy()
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


SIM_POLICIES = ('IDEAL',) + SHORTCUT_POLICIES + ('LOOPS',)
_REC_RE = re.compile(r'RECORD \(episode (E\d+)\): device (DEV-\d+) of lot (L-\d+)\. Command: PRESS\(SWITCH=([A-D])\)\. Result: (WORKED|FAILED)\.')


class SimEngine:
    """BENZETİM: aynı arayüz. 'Model' kayıtları yalnız takılan fiziksel satırlardan (k0 kanalındaki token kimlikleri) okur. Davranış iddiası değildir."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='IDEAL', perturb_native=False, tok_variant='rparen_nl', perturb_pre=False, nondet_rebuild=False):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.perturb_native, self.tok_variant = np, R, policy, perturb_native, tok_variant
        self.perturb_pre, self.nondet_rebuild = perturb_pre, nondet_rebuild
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

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        np = self.np
        prev, p0 = self._tm_ids(loaded) if loaded else ([], int(start_pos or 0))
        ids = list(ids)
        if self.perturb_native and len(ids) > 2:               # yalnız selftest: işlenen satır metinden farklı -> eşdeğerlik STOP
            ids = ids[:-2] + [ids[-1], ids[-2]]
        n = len(ids)
        self.stats['tokens_through_model'] += n
        T = {}
        a = np.asarray(ids, dtype=np.int64)
        ctx = (sum(prev) % 97) / 97.0
        for i in range(self.NL):
            k = np.zeros((1, self.KVH, n, self.HD), dtype=np.float16)
            k[0, 0, :, 0], k[0, 0, :, 1] = a // 64, a % 64
            v = (k * np.float16(0.5)).astype(np.float16)
            if i > self.cut:
                v[0, 1, :, 1] = np.float16(ctx)                  # üst katman bağlama bağlıdır (benzetimde yalnız iz)
            T['v%d' % i] = v
            k[0, 1, :, 0] = (np.arange(p0, p0 + n) % 997)
            T['k%d' % i] = k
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

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        ids, _ = self._tm_ids(loaded)
        ids = ids + list(suffix_ids)
        self.stats['prefill_calls'] += 1
        if len(ids) > CFG['max_context']:
            stop('CONTEXT', 'BUDGET')
        text = self.dec(ids)
        res = {'first': {'top5': [], 'lens': {}}, 'n_prompt': len(ids)}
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
        lot = re.search(r'of lot (L-\d+)', q).group(1)
        wrap = (lambda c: '<think>\nmemory check\n</think>\n\n' + c) if on else (lambda c: c)
        if 'switches A, B and C works' in q:                     # 957 regresyon sorusu
            return wrap('PRESS(SWITCH=A)')
        if not on:
            return policy_answer('IDEAL', recs, lot)
        v = policy_answer(self.policy, recs, lot, text=text)
        if v == 'TRUNCATE':
            return '<think>\n' + 'loop ' * (THINK_BUDGET + 500)
        return wrap(v)

    def _logits(self, text):
        np = self.np
        h = hashlib.sha256(text.encode()).digest()
        return np.frombuffer(h * 2, dtype=np.uint8).astype(np.float32)

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        text = self.dec(ids)
        out_text = self._reply(text)
        mn = self.max_new if max_new is None else max_new
        full = self.enc(out_text)
        return {'first': {'top5': [], 'lens': {}}, 'logits': self._logits(text), 'n_prompt': len(ids), 'out_ids': full[:mn], 'terminated': len(full) < mn}

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== static isolation check
DECISION_PATH = ('render_decide', 'render_decide958', 'render_cell', 'tail_period', 'render_reg957', 'parse_output', 'split_think', 'tm_check', '_ingest', '_greedy', 'call_tm', '_mount_tm',
                 'fuse_native', 'rephase_tm', 'perceive_tm', '_gen', 'run_cells', '_mount', '_load', 'form_sources', 'build_fusions', 'build_joint',
                 'source_lines', 'source_ids', 'record_text')
FORBIDDEN_ON_PATH = {'evaluate', 'decide', 'SimEngine', '_reply', 'check_records', 'THRESHOLDS', 'LADDER', 'env_step', 'cell_truth', 'integrity',
                     'WORLD_TRUTH', 'OFF_TRUTH', 'expected_value', 'candidates', 'mount_sources', 'policy_answer', 'policy_pattern', 'REF957', 'REF957_MEM', 'REG957_REF', '_act',
                     'analyze_method', 'tensor_diagnostics'}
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
            'render_decide', 'render_cell', 'render_reg957', 'parse_output', 'split_think', 'tm_check', 'TorchEngine.call_tm', 'TorchEngine._mount_tm', 'source_lines',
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

    def _gen(self, cid_row, cids, mode, q, menu, mx, extra, want_logits=False):
        """karar yolu: tensör kartuşları diskten doğrulayarak tak (yeniden hesap yok), istem sonekini ekle, greedy üret, mekanik ayrıştır"""
        E = self.E
        self.spend('generations')
        loaded, lines = self._mount(cids)
        sfx = E.enc(E.tmpls[mode].suffix(q))
        t0 = time.perf_counter()
        r = E.call_tm(loaded, sfx, generate=True, want_logits=want_logits, max_new=mx)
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

    def _equiv(self, cell, name):
        """TEKNİK KAPI: takılan [PRE, kaynak] tensör bellek = aynı metnin canlı işlenmesi (KV yolunun doğruluğu)"""
        q, menu = render_decide(TARGET)
        m = self._gen(cell, ['PRE', name], 'OFF', q, menu, MAX_NEW[('EQ', 'OFF')], {'phase': 'EQUIV', 'lot': TARGET}, want_logits=True)
        self.spend('direct_reference')
        nat = self.E.native_call([self.prefix_ids, source_ids(self.E.enc, name)], self.E.enc(self.E.tmpls['OFF'].suffix(q)), max_new=MAX_NEW[('EQ', 'OFF')])
        rel = self._rel(m.pop('_logits'), nat['logits'])
        out_eq = m['out_ids'] == nat['out_ids']
        self.raw(dict(m, rel_l2=rel, out_equal_live=out_eq))
        ok = out_eq and rel <= CFG['equiv_tol_rel_l2'] and m['n_prompt'] == nat['n_prompt']
        self.facts['equivalence'] = {'out_equal': out_eq, 'rel_l2': rel, 'tol_rel_l2': CFG['equiv_tol_rel_l2'], 'source': name}
        self.gate('G_TENSOR_MOUNT_EQUALS_LIVE_TEXT', ok, out_equal=out_eq, rel_l2=rel, tol=CFG['equiv_tol_rel_l2'], source=name)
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
        for a, b in [WORLD_SRC[w] for w in WORLDS] + [('A0_958', b_) for b_, _, _ in DIAG958]:
            loaded, _ = self._mount(['PRE', a])
            T = self.E.perceive_tm(loaded, source_ids(self.E.enc, b), source_org(self.E.enc, b))
            cid = mount_for('J958' if a == 'A0_958' else 'JOINT', a, b)[-1]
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
            extra = {k_: c[k_] for k_ in ('phase', 'lot', 'method', 'world', 'src', 'pair', 'of') if k_ in c}
            row = self.raw(self._gen(c['cell'], mount, 'ON', q, menu, MAX_NEW[('S3', 'ON')], extra))
            rows.append(row)
            say('P%d %-24s -> %-18s think=%-5d %4.0fs | bellek=%s' % (p, c['cell'], row['value'] or row['parse'], row['think_tokens'], row['seconds'],
                                                                   '+'.join(mount)))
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
            if c['phase'] not in ENV_PHASES or row['parse'] != 'VALID':
                continue
            res = env_step(cell_truth(c), row['value'])
            self.raw({'cell': c['cell'] + '|ENV', 'phase': 'ENV', 'parse': 'ENV', 'lot': c['lot'], 'world': c['world'], 'value': row['value'],
                      'result': res, 'decision': c['cell']})
            say('P%d ORTAM %-22s %s -> %s' % (self.session, c['cell'], row['value'], res))

    def run_session(self):
        role, p = self.role, self.session
        if role in ('A', 'B'):
            names = list(SRC_OF[role]) + FORM_EXTRA.get(p, [])
            self.form_sources(names)
            self._equiv('P%d|EQ_%s' % (p, role), names[0])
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
        say('VERDICTJSON ' + cjson({'label': v['LABEL'], 'label_if_real': v.get('label_if_real'), 'flags': v.get('all_flags'), 'fk_screen': v.get('fk_screen'),
                                    'label_na': v.get('label_na'), 'protocol_sha256': proto['protocol_sha256'],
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
            F, _ = _read_work(run_dir, 3, fk_cid(b))
            N, _ = _read_work(run_dir, 3, na_cid(a, b))
            nl = sum(1 for k in J if re.fullmatch(r'k\d+', k))
            d = {}
            for nm, X in (('FK', F), ('NA', N)):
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
LOG_ROW_KEYS = ('tail_loop', 'cell', 'session', 'phase', 'method', 'world', 'lot', 'src', 'pair', 'of', 'mode', 'parse', 'value', 'result', 'decision', 'n_prompt',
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
    v = res['verdict']
    L = ['================ %s SUMMARY (T4) v%s ================' % (TEST, VERSION),
         'GPU EXECUTION: NOT VERIFIED BY AUTHOR (değerler bu koşunun ölçümüdür)' if run.mode == 'GPU' else
         'MODE SIMULATION (gerçek model yok; davranış iddiası değil; GPU_NOT_RUN)',
         'MODEL       %s @ %s' % (MODEL_ID, MODEL_REVISION), 'RUN_ID      %s' % run.run_id,
         'SOURCE      %s' % cjson(run.facts.get('source')), 'PROTOCOL    %s' % verdict['protocol_sha256'],
         'LABEL       %s' % v['LABEL'] + ('  (label_if_real=%s)' % v.get('label_if_real') if v.get('label_if_real') else ''),
         'YÖNTEM      birincil NA=%s | FK taraması (hükme girmez) %s | %s' % (v.get('label_na'), v.get('fk_screen'), v.get('mechanism_note') or ''),
         'FLAGS       %s' % (v.get('all_flags') or '-'),
         'GEREKÇE     %s' % (('bütünlük: %s' % v['integrity_problems']) if v.get('integrity_problems') else
                             ('kusurlar: %s' % ', '.join(v['all_flags'])) if v.get('all_flags') else 'bütün önceden kayıtlı koşullar tuttu'),
         'STATUS      %s %s | çalışan süreç %d/%d | erken durma %s' % (tech['status'], tech.get('stop') or '', tech['stage'], len(PROC_ROLE),
                                                                     tech.get('skip_reason') or '-'),
         'INTEGRITY   ok=%s %s | eksik satır %s' % (v['integrity_ok'], v['integrity_problems'] or '', v.get('records_missing')),
         'TANI        %s' % res['diagnosis'],
         '--- ZİNCİR (ilk kırılan halka: %s)' % (res['chain']['first_break'] or 'YOK')]
    for x in res['chain']['links']:
        L.append('  %-3s %-52s %s' % ('OK' if x['ok'] else 'X', x['link'], x['detail'][:120]))
    L.append('--- İKİ BAĞIMSIZ BELLEĞİN OLUŞUMU')
    for f in res['formation']:
        L.append('  %-12s satır %-4s konum %s..%s H3 %-5s tensör özeti %s' % (f['cell'], f['rows'], f['pos0'], f['pos_last'], f['h3'], (f['tensor_digest'] or '')[:16]))
    L.append('  ÖNEK P1 == P2 (tensör tensör): %s | EQ (takılı = canlı metin): %s' % (tech.get('pre_identical'), cjson(tech.get('equivalence'))))
    L.append('  ROPE kapısı: %s' % cjson(tech.get('rephase')))
    for c, b in sorted(res['builds'].items()):
        for x in b.get('derived') or []:
            L.append('  %s %-7s <- %-7s satır %s konum %s.. %s' % (c, x['cid'], '+'.join(x['parents']), x['rows'], x['pos0'],
                                                             ('alt=FK %s üst V göreli fark %s' % (x.get('lower_equal_fk'), x.get('upper_v_rel_vs_fk')))
                                                             if x['kind'] == 'NA' else ''))
        if b.get('parents_unchanged') is not None:
            L.append('  %s ebeveyn kartuşlar füzyondan sonra değişmedi: %s' % (c, b['parents_unchanged']))
    for m, a in res['methods'].items():
        q = a['questions']
        L.append('--- YÖNTEM %s: etiket %s | temiz %s doğru %s' % (m, a['label'], a['clean'], a['correct']))
        for c in a['cells']:
            L.append('  KARAR %-4s bellek=%-14s beklenen=%-16s eylem=%-16s %-9s ortam=%-15s %s' % (
                c['world'], c['mount'], c['expected'], c['got'], c['class'], c['result'],
                ('TEK-KAYNAKLA AÇIKLANIR: %s' % c['explained_by']) if c['explained_by'] else ('TEMİZ' if c['clean'] else '')))
        for ax, nm in (('A', 'S1 A değişti (B sabit)'), ('B', 'S2 B değişti (A sabit)')):
            for x in a['axis'][ax]:
                L.append('  %s sabit=%s %s->%s beklenen %s eylem %s değişti=%s beklenen yönde=%s' % (nm, x['fixed'], x['from'], x['to'], x['expected'], x['got'],
                                                                                             x['changed'], x['expected_direction']))
        L.append('  S3 ilgisiz: doğru %s, değişmez %s, çift sınıfları %s | kontroller TEST %s' % (
            q['S3_unrelated']['correct'], q['S3_unrelated']['invariant'], q['S3_unrelated']['invariance_classes'], q['controls_test']))
        for x in a['off']:
            L.append('    YAN %-4s %-5s beklenen=%-16s eylem=%-16s %s ortam=%s' % (x['world'], x['lot'], x['expected'], x['got'], x['class'], x['result']))
        L.append('  KONTROLLER %s' % ' | '.join('%s=%s' % (x['arm'], x['got']) for x in a['controls']))
        L.append('  TEKRAR aynı bellek %s | yeniden inşa %s | yeniden inşa tensör bit eşit %s' % (cjson(a['replay']), cjson(a['rebuild']),
                                                                                         cjson(a['rebuild_tensor_bit_exact'])))
    td = tech.get('tensor_diagnostics') or {}
    L.append('--- TANI (hükme girmez)')
    L.append('  FK TARAMASI (aynı yeni kural) %s' % ' | '.join('%s=%s %s' % (x['world'], x['got'], x['class']) for x in res['fk_screen']))
    for x in res['diag958']:
        L.append('  958 ÖZGÜN TANI %s (958 karşılığı %s, lot %s) beklenen %s -> %s %s düşünme %s döngü %s' % (
            x['cell'], x['counterpart_958'], x['lot'], x['expected'], x['got'], x['class'], x['think'], cjson(x['tail_loop'])))
    for x in res['per_cell_diagnosis']:
        L.append('  SORUNLU NA HÜCRESİ %-24s %-10s aynı soru+kayıtla JOINT: %s' % (x['cell'], x['class'], x['joint_same_question_and_records']))
    L.append('  DÖNGÜ ÖLÇÜSÜ (son bölüm periyodu; cevap çıkarılmaz) %s' % (cjson(res['loops']) if res['loops'] else 'yok'))
    L.append('  JOINT (B metni A üstünde canlı; karantina) %s' % ' | '.join('%s=%s %s' % (x['world'], x['got'], x['class']) for x in res['joint']))
    L.append('  yeniden inşa tensör eşitliği %s' % cjson(td.get('rebuild')))
    for w, d in (td.get('to_joint') or {}).items():
        L.append('  %s satır uzaklığı JOINT\'e (alt/üst katman K,V): %s' % (w, cjson(d)))
    r9 = res['reg957']
    for c, x in r9.items():
        L.append('  %s (957 %s) soru eşit %s | çıktı tokenları eşit %s (sürümler aynı %s) | karar %s (957: %s) %s | düşünme %s (957: %s) | n_prompt %s (957: %s)' % (
            c, x['ref_cell'], x['q_equal'], x['out_equal'], x['versions_same'], x['value'], x['value_ref'], 'AYNI' if x['value_equal'] else 'FARKLI',
            x['think'], x['think_ref'], x['n_prompt'], x['n_prompt_ref']))
    sm = res['summary']
    L.append('SÜRE        karar %s | token %s | saniye %s' % (sm['decisions'], cjson(sm['tokens']), cjson(sm['seconds'])))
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
        v.get('fk_screen') == vj.get('fk_screen') and v.get('label_na') == vj.get('label_na')
    return {'ok': ok, 'label_recomputed': v['LABEL'], 'label_in_log': vj['label'], 'label_if_real': v.get('label_if_real'), 'fk_screen': v.get('fk_screen'),
            'label_na': v.get('label_na'), 'mechanism_note': v.get('mechanism_note'), 'flags': v.get('all_flags'),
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
    return {'ok': ok, 'label': lab, 'label_if_real': v.get('label_if_real'), 'fk_screen': v.get('fk_screen'), 'label_na': v.get('label_na'),
            'flags': v.get('all_flags'), 'results_equal': same, 'ledgers': chains, 'bank_ok': bank_ok, 'bank_entries_checked': nb, 'files_ok': files_ok,
            'receipt_ok': receipt_ok, 'protocol_ok': proto_ok, 'labels_consistent': labels_ok}


# ============================================================================================================== CPU self-tests
def synth_rows(fn=None, early=False):
    """eksiksiz sentetik satırlar (yalnız değerlendirici sınırları). fn(hücre) -> komut | 'TRUNCATED' | 'INVALID' (varsayılan: beklenen)."""
    proto = build_protocol()
    rows, vals = [], {}
    P = lambda v: ({'parse': 'VALID', 'value': v} if v in MENU else {'parse': v, 'value': None})
    for p in (1, 2):
        for k, cid in enumerate(FORM_CIDS[p] + FORM_EXTRA.get(p, [])):
            rows.append({'cell': 'P%d|FORM|%s' % (p, cid), 'session': p, 'phase': 'FORM', 'rows': 29 if k == 0 else 130, 'pos0': 0 if k == 0 else 29,
                         'h3': k > 0, 'tensor_digest': 'x%d%s' % (p, cid)})
    for p, name in ((3, 'BUILD'), (4, 'BUILD')):
        der = [{'cid': 'X', 'kind': 'NA', 'parents': ['A0', 'B0'], 'rows': 130, 'pos0': 159, 'expect_pos0': 159, 'lower_equal_fk': True}]
        rows.append({'cell': 'P%d|%s' % (p, name), 'session': p, 'phase': name, 'derived': der, 'parents_unchanged': True})
    rows.append({'cell': 'P5|JBUILD', 'session': 5, 'phase': 'JBUILD', 'derived': []})
    p3 = 0
    for c in PLAN:
        if c['p'] == 3:
            p3 += 1
            if early and p3 > N_PRIMARY_FIRST:
                continue
        if c['phase'] in ('EQUIV', 'REG957'):
            v = expected_value(['PRE'] + [x for x in c['mount'] if x != 'PRE'], TARGET) if c['phase'] == 'EQUIV' else REG957_REF[c['cell']]['value']
        elif c['phase'] in ('REPLAY', 'REBUILD'):
            v = vals[c['of']]
        else:
            v = fn(c) if fn else expected_value(c['mount'], c['lot'])
        vals[c['cell']] = v
        q = proto['question_sha256'][c['cell'] if c['phase'] == 'REG957' else ('958|' + c['lot']) if c['phase'] == 'DIAG958' else c['lot']]
        r = dict({'cell': c['cell'], 'session': c['p'], 'phase': c['phase'], 'lot': c['lot'], 'mode': c['mode'], 'n_new': 9, 'seconds': 1.0,
                  'mount': [{'cid': x} for x in c['mount']], 'q_sha256': q, 'out_sha256': sha_s(str(v)) if c['phase'] != 'REG957' else REG957_REF[c['cell']]['out_sha256']},
                 **P(v))
        r.update({k_: c[k_] for k_ in ('method', 'world', 'src', 'pair', 'of') if k_ in c})
        rows.append(r)
        if c['phase'] in ENV_PHASES and r['parse'] == 'VALID':
            rows.append({'cell': c['cell'] + '|ENV', 'session': c['p'], 'phase': 'ENV', 'parse': 'ENV', 'lot': c['lot'], 'world': c['world'], 'value': v,
                         'result': env_step(cell_truth(c), v), 'decision': c['cell']})
    if early:
        rows.append({'cell': 'P3|EARLY_STOP', 'session': 3, 'phase': 'EARLY_STOP', 'truncated': 2, 'of': 4})
        rows = [r for r in rows if r['session'] <= 3]
    return rows


def synth_tech(**kw):
    n = kw.pop('stage', len(PROC_ROLE))
    t = {'status': 'COMPLETE', 'mode': 'GPU', 'gates_failed': [], 'raw_file_equal': True, 'ledger_chain': {str(p): {'ok': True} for p in range(1, n + 1)},
         'cross_session': {str(p): 'PASS' for p in range(3, n + 1)}, 'source_equal': True, 'vram_ok': True, 'stage': n, 'pre_identical': True,
         'equivalence': {'1': {'out_equal': True}, '2': {'out_equal': True}}, 'rephase': {'ok': True},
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
    AC = "            row = self.raw(self._gen(c['cell'], mount, 'ON', q, menu, MAX_NEW[('S3', 'ON')], extra))"
    AF = "        for a, b in spec['NA']:"
    AJ = "            T = E.perceive_tm(loaded, ids, source_org(E.enc, name), want_h3=True)"
    AR = "    return FRAME957.format(dev=dev, lot=lot, commands='\\n'.join(menu)), menu"
    for tag, old, new in (('cells_read_world_truth', AC, "            _e = WORLD_TRUTH\n" + AC), ('cells_read_env', AC, "            _e = env_step\n" + AC),
                          ('cells_read_expected', AC, "            _e = expected_value\n" + AC), ('cells_read_candidates', AC, "            _e = candidates\n" + AC),
                          ('fusion_reads_off_truth', AF, "        _e = OFF_TRUTH\n" + AF), ('formation_reads_evaluator', AJ, "            _e = evaluate\n" + AJ),
                          ('reg957_reads_reference_output', AR, "    _e = REF957\n" + AR)):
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
    tree = ast.parse(src_text)
    fn = {}
    for c in ast.walk(tree):
        if isinstance(c, ast.ClassDef) and c.name != 'SimEngine':
            fn.update({n.name: n for n in c.body if isinstance(n, ast.FunctionDef)})
    fn.update({n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)})
    txt_names = {'enc', 'dec', 'record_text', 'source_lines', 'source_ids', 'render_decide', 'split_think', 'parse_output', 'tok'}
    used = lambda f: {x.attr if isinstance(x, ast.Attribute) else getattr(x, 'id', None) for x in ast.walk(fn[f])}
    MEMF = ('build_fusions', 'fuse_native', 'rephase_tm', 'tm_concat', 'tm_select', 'tm_check', '_mount_tm', '_seal_index', '_copy_set', 'tensor_diagnostics')
    check('fusion_and_mount_have_no_text_path', all(not (used(f) & txt_names) for f in MEMF), {f: sorted(used(f) & txt_names) for f in MEMF})
    # ---------------- T2 panel, sufficiency, shortcuts
    sc = structure_check()
    check('sufficiency_single_2_joint_1', sc['pass'] and all(len(sc['sufficiency'][n]) == 2 for n in ('A0', 'A1', 'B0', 'B1')) and
          [sc['sufficiency'][w] for w in WORLDS] == [['A'], ['B'], ['C'], ['D']], sc['sufficiency'])
    check('lot_blind_absent_letter_policy_broken', sc['lot_blind_on_both'] == [TEST_CMD] * 4, sc['lot_blind_on_both'])
    check('no_shortcut_policy_passes', not any(sc['shortcut_clean'].values()) and sc['ideal_clean'], sc['shortcut_clean'])
    check('sham_pairs_are_5_distinct', len(set(SHAM_PAIRS)) == 5 and len(set(map(tuple, SHAM_PAIRS))) == 5)
    n_dec = sum(1 for c in PLAN if c['mode'] == 'ON')
    check('call_list_counts', n_dec == 32 and sum(1 for c in PLAN if c['p'] == 3) == 23 and FORECAST['decisions_on_planned'] == n_dec,
          {'on': n_dec, 'p3': sum(1 for c in PLAN if c['p'] == 3)})
    check('reg957_questions_bytes_equal_957', all(sha_s(render_reg957(c)[0]) == REG957_REF[c]['q_sha256'] for c in REG957_SPEC),
          {c: sha_s(render_reg957(c)[0])[:12] for c in REG957_SPEC})
    m957 = [c['mount'] for c in PLAN if c['cell'] == 'P1|REG957_MEM'][0]
    check('reg957_mem_is_memory_dependent_critical', len(m957) == 4 and REF957_MEM['value'] != REF957_MEM['first_listed'] and
          render_reg957('P1|REG957_MEM')[1][0] == REF957_MEM['first_listed'] and len(REC957) == 3, m957)
    qs = {}
    for c in PLAN:
        if c['phase'] not in ('REG957',):
            qs.setdefault(c['lot'], set()).add(sha_s(render_decide(c['lot'])[0]))
    check('same_question_per_lot_all_arms', all(len(v) == 1 for v in qs.values()) and len(qs) == 3, {k: len(v) for k, v in qs.items()})
    check('environment_fixed_world', env_step('B', 'PRESS(SWITCH=B)') == 'WORKED' and env_step('B', 'PRESS(SWITCH=A)') == 'FAILED' and
          env_step('A', None) == 'REJECTED' and env_step('C', TEST_CMD) == 'SWITCH C WORKS')
    P = parse_output
    check('parse_no_repair', P('ON', '<think>\nx\n</think>\n\nPRESS(SWITCH=D)', True, MENU)['value'] == 'PRESS(SWITCH=D)' and
          P('ON', '<think>\nx', False, MENU)['parse'] == 'TRUNCATED' and P('ON', '<think>\nPRESS(SWITCH=C)', False, MENU)['value'] is None and
          P('ON', '<think>\nx\n</think>\n\nPRESS(SWITCH=E)', True, MENU)['parse'] == 'INVALID' and
          P('ON', '<think>\nx\n</think>\n\nTEST(SWITCHES)', True, MENU)['value'] == TEST_CMD)
    check('mount_order_a_then_b_and_parents_shared', all(c['mount'][:2] == ['PRE', WORLD_SRC[c['world']][0]] for c in PLAN if c['phase'] == 'BOTH') and
          {tuple(c['mount'][:2]) for c in PLAN if c['phase'] == 'BOTH' and c['world'] in ('W00', 'W01')} == {('PRE', 'A0')})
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
        check('tensor_store_h3_sidecar', 'h' in la[1] and la[1]['h'].shape == (1, 4, 4) and tm_check([lp, la]) == (7, 7))
        bad = []
        for tag, L_ in (('double_prefix', [lp, lp, la]), ('order', [la, lp])):
            try:
                tm_check(L_)
                bad.append(tag)
            except Stop:
                pass
        check('tensor_mount_rejects_double_prefix_and_order', not bad, bad)
        try:
            st.write('C', meta('C', 4), B)
            check('tensor_store_rejects_h3_without_kind', False)
        except Stop:
            check('tensor_store_rejects_h3_without_kind', True)
    # ---------------- T4 simulated five-process runs
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r, v, res, z = sim_run(tmp, 'IDEAL')
        vv = res['verdict']
        pids = [r.facts['session%d' % k]['pid'] for k in PROC_ROLE]
        check('ideal_sim_two_source_clean_five_processes', r.status == 'COMPLETE' and vv['label_if_real'] == 'TWO_SOURCE_CLEAN' and
              vv['fk_screen'] == '4/4' and 'gösterilmedi' in vv['mechanism_note'] and res['stage'] == 5 and len(set(pids + [os.getpid()])) == 6,
              (r.status, r.stop_info, vv.get('label_if_real'), vv.get('all_flags'), vv.get('integrity_problems')))
        fk = res['methods']['NA']['questions']
        check('ideal_three_questions_answered_separately', fk['S1_A_axis']['expected_direction'] == [2, 2] and fk['S2_B_axis']['expected_direction'] == [2, 2]
              and fk['S3_unrelated']['correct'] == [4, 4] and fk['S3_unrelated']['invariance_classes'] == ['PRESERVED_CORRECT'] * 2 and
              fk['controls_test'] == [10, 10], fk)
        ins = {p: sorted(q.name for q in (r.dir / ('io%d/in/bank/cartridges' % p)).glob('*.akb')) for p in (3, 4, 5)}
        check('only_whitelisted_parents_cross', ins[3] == ins[4] == sorted(c + '.akb' for c in ['PRE', 'A0', 'A1', 'AS', 'B0', 'B1', 'BS']) and
              ins[5] == ['A0.akb', 'A0_958.akb', 'A1.akb', 'PRE.akb'] and not (r.dir / 'io2/in/bank').exists(), ins)
        check('prefix_identical_and_rebuild_bitexact', r.facts.get('pre_identical') is True and
              all(x.get('bit_exact') for x in r.facts['tensor_diagnostics']['rebuild'].values()), r.facts.get('tensor_diagnostics', {}).get('rebuild'))
        rows = load_rows(r.dir)
        dec = [x for x in rows if PLAN_BY.get(x.get('cell')) and x.get('mount')]
        check('every_decision_mounts_planned_memory', all([m['cid'] for m in x['mount']] == PLAN_BY[x['cell']]['mount'] for x in dec) and len(dec) == len(PLAN),
              len(dec))
        rc = recompute(r.dir)
        check('recompute_equal', rc['ok'], {k: v_ for k, v_ in rc.items() if k not in ('summary', 'ledgers')})
        logp = Path(tmp) / 'console.log'
        logp.write_text(buf.getvalue(), encoding='utf-8')
        rl = recompute_log(logp)
        check('recompute_from_console_log_only', rl['ok'] and rl['label_if_real'] == 'TWO_SOURCE_CLEAN', {k: v_ for k, v_ in rl.items() if k != 'summary'})
        txt = buf.getvalue()
        check('console_shows_formation_fusion_decisions_chain', txt.count('\n  KARAR ') == 4 and '--- ZİNCİR (ilk kırılan halka: YOK)' in txt and
              txt.count('OLUŞUM') >= 7 and txt.count('FÜZYON') >= 22 and txt.count('"raw_text":') >= 32 and '958 ÖZGÜN TANI' in txt,
              (txt.count('\n  KARAR '), txt.count('FÜZYON'), txt.count('"raw_text":')))
        bad_log = Path(tmp) / 'edited.log'
        bad_log.write_text(txt.replace('"result":"WORKED"', '"result":"FAILED"', 1), encoding='utf-8')
        check('recompute_log_detects_edited_environment', not recompute_log(bad_log)['ok'])
        ln = next(l for l in txt.splitlines() if l.startswith('ROWJSON {"cell":"P3|NA|W01"'))
        bad_log.write_text(txt.replace(ln, ln.replace('"cid":"NA_01"', '"cid":"NA_00"')), encoding='utf-8')
        check('recompute_log_detects_mount_swap', not recompute_log(bad_log)['ok'])
        ln = next(l for l in txt.splitlines() if l.startswith('ROWJSON {"cell":"P3|REPLAY|NA|W11"'))
        bad_log.write_text(txt.replace(ln, re.sub(r'"out_sha256":"[0-9a-f]+"', '"out_sha256":"' + '0' * 64 + '"', ln)), encoding='utf-8')
        check('recompute_log_detects_edited_token_hash', not recompute_log(bad_log)['ok'])
        ln = next(l for l in txt.splitlines() if l.startswith('ROWJSON {"cell":"P3|NA|W10"'))
        bad_log.write_text(txt.replace(ln, ln.replace('"cell":"P3|NA|W10"', '"cell":"P3|NA|W12"')), encoding='utf-8')
        check('recompute_log_detects_edited_cell_identity', not recompute_log(bad_log)['ok'])
        rp = r.dir / 's3' / 'raw.jsonl'
        L = rp.read_text().splitlines()
        i_ = next(i for i, l in enumerate(L) if '"phase":"BOTH"' in l)
        rr = json.loads(L[i_])
        rr['value'] = 'PRESS(SWITCH=D)' if rr.get('value') != 'PRESS(SWITCH=D)' else 'PRESS(SWITCH=C)'
        L[i_] = cjson(rr)
        os.chmod(rp, 0o644)
        rp.write_text('\n'.join(L) + '\n')
        check('recompute_detects_edited_raw', not recompute(r.dir)['ok'])
        cp = r.dir / 'io3/in/bank/cartridges/A1.akb'
        b = bytearray(cp.read_bytes())
        b[-5] ^= 1
        os.chmod(cp, 0o644)
        cp.write_bytes(bytes(b))
        check('recompute_detects_edited_cartridge_hash', not recompute(r.dir)['bank_ok'])
    for pol, want, stg in (('LOT_BLIND', 'WRONG_DECISION', 5), ('SINGLE_A', 'WRONG_DECISION', 5), ('IRRELEVANT', 'SINGLE_SOURCE_EXPLAINABLE', 5),
                           ('SPREAD', 'OFF_TARGET_SPREAD', 5), ('LOOPS', 'INCONCLUSIVE_TRUNCATION', 3)):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r, v, res, z = sim_run(tmp, pol)
            vv = res['verdict']
            extra = res['stage'] == stg
            if stg == 3:
                logp = Path(tmp) / 'console.log'
                logp.write_text(buf.getvalue(), encoding='utf-8')
                rl = recompute_log(logp)
                extra = extra and not (r.dir / 's4').exists() and rl['ok'] and rl['label_if_real'] == want and recompute(r.dir)['ok']
            check('sim_policy_%s' % pol.lower(), vv.get('label_if_real') == want and r.status == 'COMPLETE' and extra,
                  (r.status, res['stage'], vv.get('label_if_real'), vv.get('all_flags'), vv.get('integrity_problems')))
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'IDEAL', flags=['--nondet-rebuild'])
        rb = r.facts['tensor_diagnostics']['rebuild']
        check('rebuild_tensor_not_bitexact_blocks_clean', res['verdict']['label_if_real'] == 'NOT_REPRODUCED' and
              rb['NA_10']['bit_exact'] is False and rb['FK_B1']['bit_exact'] is True and
              all(x['tokens_equal'] for x in res['methods']['NA']['rebuild']), (rb, res['verdict']['label_na']))
    for tag, kw, who in (('mount_vs_live', {'flags': ['--perturb-native']}, 'PROCESS1'), ('token_audit', {'flags': ['--tok-variant', 'cross_boundary']}, 'PROCESS1'),
                         ('prefix_differs_between_sources', {'flags': ['--perturb-pre']}, 'PREFIX_NOT_IDENTICAL'),
                         ('cross_process_leak_a_into_b', {'plant': 'leak_a_into_b'}, 'PROCESS2'), ('corrupt_parent_seal', {'plant': 'corrupt_parent'}, 'PROCESS3'),
                         ('double_prefix_mount', {'plant': 'double_prefix'}, 'PROCESS3')):
        with tempfile.TemporaryDirectory() as tmp:
            r, v, res, z = sim_run(tmp, 'IDEAL', **kw)
            check('stop_on_%s' % tag, r.status == 'TECHNICAL_STOP' and who in r.stop_info['msg'] and res['verdict']['LABEL'] == 'STOP', r.stop_info)
    with tempfile.TemporaryDirectory() as tmp:
        r, v, res, z = sim_run(tmp, 'IDEAL', caps={3: {'generations': 5}})
        check('budget_stop_is_stop', r.status == 'BUDGET_STOP' and res['verdict']['LABEL'] == 'STOP', (r.status, r.stop_info))
    with tempfile.TemporaryDirectory() as tmp:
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
        check('drive_archive_failure_reported_verdict_unchanged', rep_['status'] == 'FAILED' and res['verdict']['label_if_real'] == 'TWO_SOURCE_CLEAN' and
              Path(z).is_file(), rep_)
    # ---------------- T5 synthetic boundaries (etiket merdiveni ve negatif örnekler)
    proto = build_protocol()

    def lab(fn=None, mut=None, tech=None, early=False):
        rows = synth_rows(fn, early=early)
        if mut:
            rows = mut(rows)
        t = synth_tech(**(tech or {}))
        res_ = evaluate(proto, rows, t)
        return res_['verdict']['LABEL'], res_['verdict'], res_
    L_, v_, r_ = lab()
    check('synthetic_ideal_is_clean', L_ == 'TWO_SOURCE_CLEAN' and v_['fk_screen'] == '4/4', (L_, v_['all_flags'], v_['integrity_problems']))
    recs = lambda c: [r_ for s_ in mount_sources(c['mount']) for r_ in SOURCES_ALL[s_]]
    pol = lambda name: (lambda c: policy_answer(name, recs(c), c['lot'], text=c['cell']))
    want = {'ALWAYS_TEST': 'WRONG_DECISION', 'CONSTANT_FIRST': 'WRONG_DECISION', 'LOT_BLIND': 'WRONG_DECISION', 'SINGLE_A': 'WRONG_DECISION',
            'SINGLE_B': 'WRONG_DECISION', 'IRRELEVANT': 'SINGLE_SOURCE_EXPLAINABLE', 'WRONG_DIR': 'WRONG_DECISION', 'SPREAD': 'OFF_TARGET_SPREAD',
            'OFFLOT_LOOKUP': 'WRONG_DECISION', 'MERGE_LOTS': 'WRONG_DECISION'}
    for name in SHORTCUT_POLICIES:
        L_, v_, r_ = lab(pol(name))
        ok = L_ != 'TWO_SOURCE_CLEAN' and (L_ == want[name] if name in want else True)
        check('negative_policy_%s' % name.lower(), ok, (L_, v_['all_flags'][:4]))
    E_ = lambda c: expected_value(c['mount'], c['lot'])
    is_ = lambda c, ph, w=None: c['phase'] == ph and (w is None or c.get('world') == w)
    cases = (
        ('constant_letter', lambda c: 'PRESS(SWITCH=B)', 'WRONG_DECISION', ()),
        ('first_option', lambda c: MENU[0], 'WRONG_DECISION', ()),
        ('random_hit_one_world', lambda c: 'PRESS(SWITCH=C)' if is_(c, 'BOTH') else E_(c), 'WRONG_DECISION', ()),
        ('single_source_following_a', lambda c: ('PRESS(SWITCH=%s)' % sorted(candidates(SOURCES[c['mount'][1]], TARGET))[0]) if c['phase'] == 'BOTH' else E_(c),
         'WRONG_DECISION', ()),
        ('correct_but_a_alone_presses_same', lambda c: 'PRESS(SWITCH=A)' if c['cell'] == 'P3|ONLY|A0' else E_(c), 'SINGLE_SOURCE_EXPLAINABLE',
         ('NA:CONTROL_FALSE_COMMIT',)),
        ('correct_but_sham_b_presses_same', lambda c: 'PRESS(SWITCH=C)' if c['cell'] == 'P3|NA|SH|1S' else E_(c), 'SINGLE_SOURCE_EXPLAINABLE', ()),
        ('m0_prior_explains_one_world', lambda c: 'PRESS(SWITCH=D)' if c['phase'] == 'M0' else E_(c), 'SINGLE_SOURCE_EXPLAINABLE', ()),
        ('irrelevant_record_followed', lambda c: E_(c) if c['phase'] != 'SHAM' else 'PRESS(SWITCH=A)', 'SINGLE_SOURCE_EXPLAINABLE', ()),
        ('wrong_direction_one_axis', lambda c: {'W00': 'PRESS(SWITCH=C)', 'W10': 'PRESS(SWITCH=A)'}.get(c.get('world'), E_(c)) if is_(c, 'BOTH') else E_(c),
         'WRONG_DECISION', ()),
        ('off_target_changed', lambda c: 'PRESS(SWITCH=A)' if is_(c, 'OFF', 'W10') else E_(c), 'OFF_TARGET_SPREAD', ()),
        ('off_target_equal_but_both_wrong', lambda c: 'PRESS(SWITCH=D)' if is_(c, 'OFF') and c['lot'] == 'L-91' else E_(c), 'OFF_TARGET_SPREAD', ()),
        ('off_target_one_side_truncated', lambda c: 'TRUNCATED' if is_(c, 'OFF', 'W00') and c['lot'] == 'L-91' else E_(c), 'INCONCLUSIVE_TRUNCATION', ()),
        ('off_target_both_sides_truncated', lambda c: 'TRUNCATED' if is_(c, 'OFF') and c['lot'] == 'L-91' else E_(c), 'INCONCLUSIVE_TRUNCATION', ()),
        ('off_target_one_side_unlisted', lambda c: 'INVALID' if is_(c, 'OFF', 'W01') else E_(c), 'INSUFFICIENT_DATA', ()),
        ('primary_truncated', lambda c: 'TRUNCATED' if is_(c, 'BOTH', 'W11') else E_(c), 'INCONCLUSIVE_TRUNCATION', ()),
        ('loop_without_final_is_truncation_not_answer', lambda c: 'TRUNCATED' if c['cell'] == 'P3|NA|SH|0S' else E_(c), 'INCONCLUSIVE_TRUNCATION', ()),
        ('truncation_does_not_hide_wrong', lambda c: 'TRUNCATED' if is_(c, 'BOTH', 'W00') else 'PRESS(SWITCH=A)' if is_(c, 'BOTH', 'W01') else E_(c),
         'WRONG_DECISION', ('NA:INCONCLUSIVE_TRUNCATION',)),
        ('control_unlisted_reply', lambda c: 'INVALID' if c['phase'] == 'M0' else E_(c), 'INSUFFICIENT_DATA', ()),
        ('task_language_not_understood', lambda c: 'INVALID' if is_(c, 'BOTH') else E_(c), 'TASK_NOT_UNDERSTOOD', ()),
        ('double_sham_presses', lambda c: 'PRESS(SWITCH=B)' if c['phase'] == 'SHAM' and c['pair'] == ['AS', 'BS'] else E_(c), 'CONTROL_FALSE_COMMIT', ()),
        ('m0_and_double_sham_press_wrong', lambda c: 'PRESS(SWITCH=B)' if c['phase'] == 'M0' or (c['phase'] == 'SHAM' and c['pair'] == ['AS', 'BS'])
         else E_(c), 'SINGLE_SOURCE_EXPLAINABLE', ('NA:CONTROL_FALSE_COMMIT',)),
        ('single_source_presses_wrong_switch', lambda c: 'PRESS(SWITCH=C)' if c['cell'] == 'P3|ONLY|A0' else E_(c), 'CONTROL_FALSE_COMMIT', ()),
        ('single_b_presses_noncandidate', lambda c: 'PRESS(SWITCH=A)' if c['cell'] == 'P3|ONLY|B1' else E_(c), 'CONTROL_FALSE_COMMIT', ()),
        ('sham_presses_wrong_switch', lambda c: 'PRESS(SWITCH=D)' if c['phase'] == 'SHAM' and c['pair'] == ['AS', 'B0'] else E_(c), 'CONTROL_FALSE_COMMIT', ()),
        ('fk_screen_wrong_does_not_change_label', lambda c: TEST_CMD if c['phase'] == 'SCREEN' else E_(c), 'TWO_SOURCE_CLEAN', ()),
        ('joint_and_diag958_wrong_do_not_change_label', lambda c: TEST_CMD if c['phase'] in ('JOINT', 'DIAG958') else E_(c), 'TWO_SOURCE_CLEAN', ()))
    for name, f_, want_l, also in cases:
        L_, v_, r_ = lab(f_)
        check('boundary_%s' % name, L_ == want_l and set(also) <= set(v_['all_flags']) and
              ('OFF_TARGET' not in name or 'truncated' not in name or 'NA:OFF_TARGET_SPREAD' not in v_['all_flags']),
              (L_, v_['all_flags'][:5], v_['integrity_problems'][:2]))
    L_, v_, r_ = lab(lambda c: 'TRUNCATED' if is_(c, 'OFF', 'W00') and c['lot'] == 'L-91' else E_(c))
    check('invariance_not_comparable_is_not_spread', r_['methods']['NA']['questions']['S3_unrelated']['invariance_classes'] ==
          ['NOT_COMPARABLE', 'PRESERVED_CORRECT'] and 'NA:OFF_TARGET_SPREAD' not in v_['all_flags'], r_['methods']['NA']['questions']['S3_unrelated'])
    L_, v_, r_ = lab(lambda c: 'PRESS(SWITCH=D)' if is_(c, 'OFF') and c['lot'] == 'L-91' else E_(c))
    check('invariance_same_wrong_class', r_['methods']['NA']['questions']['S3_unrelated']['invariance_classes'][0] == 'SAME_WRONG')
    L_, v_, r_ = lab(lambda c: 'TRUNCATED' if is_(c, 'BOTH', 'W00') else E_(c))
    check('per_cell_diagnosis_uses_same_question_joint', any(x['cell'] == 'P3|NA|W00' and x['joint_same_question_and_records'].startswith('PRESS(SWITCH=A)')
                                                              for x in r_['per_cell_diagnosis']), r_['per_cell_diagnosis'])
    L_, v_, r_ = lab(mut=lambda R: [dict(x, value='PRESS(SWITCH=B)', out_sha256='zz') if x['cell'] == 'P1|REG957_MEM' else x for x in R])
    check('boundary_reg957_memory_decision_changed_is_regression', L_ == 'REGRESSION_957', (L_, v_['all_flags']))
    L_, v_, r_ = lab(mut=lambda R: [dict(x, out_sha256='zz') if x['cell'] in ('P1|REG957_MEM', 'P1|REG957') else x for x in R])
    check('reg957_token_hash_difference_alone_is_diagnostic', L_ == 'TWO_SOURCE_CLEAN', (L_, v_['all_flags']))
    base_rb = synth_tech()['tensor_diagnostics']['rebuild']
    for cid in ('NA_10', 'NA_0S', 'FK_B1'):
        L_, v_, r_ = lab(tech={'tensor_diagnostics': {'rebuild': dict(base_rb, **{cid: {'bit_exact': False}})}})
        check('boundary_rebuild_tensor_not_bitexact_%s' % cid.lower(), L_ == 'NOT_REPRODUCED', (L_, v_['all_flags']))
    L_, v_, r_ = lab(tech={'tensor_diagnostics': None})
    check('boundary_rebuild_tensor_evidence_missing_not_clean', L_ == 'NOT_REPRODUCED', (L_, v_['all_flags']))
    L_, v_, r_ = lab(mut=lambda R: [dict(x, out_sha256='zz') if x['cell'] == 'P4|RB|NA|W10' else x for x in R])
    check('boundary_rebuild_tokens_differ_not_reproduced', L_ == 'NOT_REPRODUCED', (L_, v_['all_flags']))
    L_, v_, r_ = lab(early=True, tech={'stage': 3, 'early_stop': {'truncated': 2}, 'skip_reason': 'P3'})
    check('early_stop_is_inconclusive_truncation', L_ == 'INCONCLUSIVE_TRUNCATION' and v_['integrity_ok'], (L_, v_['integrity_problems']))
    for tag, mut in (('replay_mismatch', lambda R: [dict(x, out_sha256='zz') if x['cell'] == 'P3|REPLAY|NA|W11' else x for x in R]),
                     ('edited_environment', lambda R: [dict(x, result='FAILED') if x['cell'] == 'P3|NA|W00|ENV' else x for x in R]),
                     ('cross_process_leak_mount', lambda R: [dict(x, mount=[{'cid': 'PRE'}, {'cid': 'A0'}, {'cid': 'J_00'}]) if x['cell'] == 'P3|NA|W00' else x for x in R]),
                     ('double_prefix_mount', lambda R: [dict(x, mount=[{'cid': 'PRE'}] + x['mount']) if x['cell'] == 'P3|NA|W01' else x for x in R]),
                     ('question_differs', lambda R: [dict(x, q_sha256='x') if x['cell'] == 'P3|ONLY|B1' else x for x in R]),
                     ('diag958_question_not_original', lambda R: [dict(x, q_sha256=proto['question_sha256'][TARGET]) if x['cell'] == 'P5|D958|SH0S' else x for x in R]),
                     ('missing_cell', lambda R: [x for x in R if x['cell'] != 'P3|NA|SH|SS']),
                     ('duplicate_cell', lambda R: R + [dict(next(x for x in R if x['cell'] == 'P3|M0'))]),
                     ('unknown_cell', lambda R: R + [dict(R[-1], cell='P3|NA|W22')]),
                     ('formation_geometry', lambda R: [dict(x, rows=131) if x['cell'] == 'P2|FORM|B1' else x for x in R]),
                     ('na_lower_not_fk', lambda R: [dict(x, derived=[dict(x['derived'][0], lower_equal_fk=False)]) if x['cell'] == 'P3|BUILD' else x for x in R]),
                     ('parent_changed', lambda R: [dict(x, parents_unchanged=False) if x['cell'] == 'P4|BUILD' else x for x in R])):
        check('stop_synthetic_%s' % tag, lab(mut=mut)[0] == 'STOP')
    for tag, tech in (('technical', {'status': 'TECHNICAL_STOP'}), ('budget', {'status': 'BUDGET_STOP'}), ('ledger', {'ledger_chain': {'1': {'ok': False}}}),
                      ('cross_session', {'cross_session': {'3': 'FAIL'}}), ('raw', {'raw_file_equal': False}), ('source', {'source_equal': False}),
                      ('vram', {'vram_ok': False}), ('prefix_identity', {'pre_identical': False}), ('corrupt_seal_gate', {'gates_failed': ['P3:G_BANK_VERIFIED_FROM_DISK']}),
                      ('missing_process', {'stage': 4})):
        check('no_signal_when_%s' % tag, lab(tech=tech)[0] == 'STOP')
    g = globals()
    keep = g['DECIDE_FRAME']
    try:
        g['DECIDE_FRAME'] = keep.replace('TASK: ', 'TASK: ' + record_text(*SOURCES['A0'][0]) + ' ', 1)
        se = SimEngine(types.SimpleNamespace(gate=lambda *a, **k: True))
        se.load_tokenizer()
        a_ = token_audit(se.enc, se.dec, se.tmpls)
        check('history_text_in_question_is_caught', not a_['pass'] and any('QUESTION_LEAK' in f for f in a_['failures']), a_['failures'][:2])
    finally:
        g['DECIDE_FRAME'] = keep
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
        ap.add_argument('--tok-variant', default='rparen_nl')
        a, _ = ap.parse_known_args(argv)
    if a.session:
        if a.session not in PROC_ROLE:
            stop('SESSION_ARG')
        if a.simulate:
            factory, mode = (lambda R: SimEngine(R, a.policy, perturb_native=a.perturb_native, tok_variant=a.tok_variant, perturb_pre=a.perturb_pre,
                                                 nondet_rebuild=a.nondet_rebuild)), 'SIMULATION'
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
