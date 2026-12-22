#!/usr/bin/env python3
# -*- coding: utf-8 -*-
SOURCE_SHA256 = '682a0ac1ee8fe54fe72daa8dc98e2bfefebd183e998de67fb202e39caea95ef4'
# ==========================================================================================================
# AKBASCORE TEST961_T4 v1.1 | KSO (Kaynak Sınırlı Eylemsiz Okuma) DAR PİLOTU | Qwen/Qwen3-8B @ b968826d | NF4 | tek T4
# v1.1 | Yalnız çevrimdışı puanlama ve CPU testleri düzeltildi. GPU üretim yolu ve panel aynı.
# NONE tek satır olmalı. Yabancı ek metin veya tekrar içeren KSO raporu geçmez.
# BAŞLATMA: temiz Colab > Çalışma zamanı > T4 GPU; dosyanın TAMAMINI tek hücreye yapıştırıp çalıştırın. Tek soru: Drive arşivi [e/H].
#   Boş = HAYIR: Drive'a hiç dokunulmaz. Başka dosya, anahtar, hesap veya önceki koşu gerekmez; model anonim indirilir (token=False).
#   Teknik kesintide aynı hücre yeniden çalıştırılırsa mühürlü cevaplar korunup sürer; baştan yeni koşu için ortam değişkeni AKB961_NEW=1.
#   CPU: python TEST961_T4.py --selftest | --simulate [--policy P] | --recompute <koşu_dizini> | --recompute-log <machine.log>
# GPU EXECUTION: NOT VERIFIED BY AUTHOR. Gerçek model ve T4 ile koşulmadı; GPU kapıları başlangıçta kullanıcının koşusunda çalışır.
# GERÇEKTEN GEÇEN CPU KONTROLLERİ (yazar, 22.12.2026; hiçbiri GPU sonucu değildir):
#   v1.0 --selftest 89/89 PASS: sözdizimi, panel ve beklenenler, izin listeleri, cevap sızıntısı, kaynak/iz takası, ebeveyn ve PRE değişimi, çift PRE,
#     bir token kayması, 2047/2048/2049 ve 8192 tavanı, eksik/yanlış rapor, yanlış NONE, FINAL ve <answer> reddi, kesilme, blok ve bütçe duruşu,
#     kontrol noktasından sürdürme, erken hata, kurulum gürültüsü, ZIP ve logdan aynı hükmün yeniden hesabı.
#   TorchEngine'in yakalama ve iz adaptörü kodu, numpy tabanlı küçük bir torch vekili ve rastgele ağırlıklı modelle sınandı; Qwen3/CUDA sınanmadı.
#   Token sınırları Qwen BPE sözlüğünün bağımsız kopyasıyla denetlendi: kaynak token dizileri 960 GPU kaydıyla aynı (PRE 29, A0 161, B 162 satır).
# KAYNAK DENETİMİ (yalnız geliştirme sırasında, salt okuma; çalışma zamanında HİÇBİRİ gerekmez):
#   Taban: TEST960_T4_executed_source.py ham sha256 6dc92cf92d55ade32546c08add4fa01f2fae791fac6ce3be1caaedd33201a175 (doğrulandı).
#   960 (koşu d9cb2a): protocol, results, verdict, technical, cells.csv ve s1-s5 kayıtları receipt.json özetleriyle eşleşti; giriş izinleri,
#     ebeveyn mühürleri, P3=P4 yeniden inşası (75/75 tensör bit eşit) ve altı referans hücre oradan okundu.
#   959 (koşu 41aef8): summary, protocol, results, verdict, technical, cells.csv ve s1-s5 ham satırları receipt.json ile eşleşti.
#   DRA-36/37 hükümleri; DRA-44..47 özet, hüküm, satır ve çalıştırılmış kaynakları (note_set, swap_notes, flow, parse) incelendi.
#   Eksik: 959/960 kartuş ikilileri indirilmedi (yalnız kayıtlardaki özetleri okundu); DRA-36/37 ham satır ve kartuşları açılmadı.
# ==========================================================================================================
import os, sys, re, json, time, math, hashlib, struct, platform, traceback, zipfile, shutil, argparse, ast, subprocess, io, csv, threading, textwrap, queue
from pathlib import Path

TEST, TEST_TAG, VERSION = 'TEST961', 'TEST961_T4', '1.0'
MODEL_ID = 'Qwen/Qwen3-8B'
MODEL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SCHEMA = 'AKBASCORE_TEST961_T4_SCHEMA_1'
CART_MAGIC, TRACE_MAGIC = b'AKB961T4', b'AKB961TR'
TRACE_SCHEMA, TRACE_ADAPTER = 'AKBASCORE_TEST961_TRACE_1', 'AKB961_TRACE_ADAPTER_1'
OUT_ROOT_COLAB, DRIVE_SUBDIR = '/content/AKBASCORE_TEST961_T4', 'AKBASCORE_TEST961_T4'

CFG = {
    'max_context': 8192, 'max_new': 24, 'chunk': 64, 'cut': 3, 'max_tensor_mounts': 6,
    'peak_alloc_stop_gib': 12.0, 'min_free_after_load_gib': 3.0, 'reserve_gib': 2.0,
    'stop_tokens': ['<|im_end|>', '<|endoftext|>'], 'stop_ids_expected': [151645, 151643], 'think_tokens': ['<think>', '</think>'],
    'expected': {'layers': 36, 'hidden': 4096, 'heads': 32, 'kv_heads': 8, 'head_dim': 128, 'vocab': 151936},
    'equiv_tol_rel_l2': 0.01, 'fingerprint_tol_rel_l2': 0.01, 'fingerprint_top': 20, 'rephase_tol_rel_l2': 0.02, 'rephase_probe_offset': 37,
    'rephase_probe_high': 2040, 'row_tol_rel_l2': 0.02, 'row_shift_min': 0.1, 'capture_probe_tokens': 24,
    'gen_budget_s': 60 * 60, 'time_cap_after_load_s': 150 * 60, 'run_time_cap_s': 240 * 60, 'hash_weight_shards': True, 'heartbeat_s': 75,
    'min_versions': {'transformers': '4.51.0', 'torch': '2.1.0', 'bitsandbytes': '0.43.0', 'accelerate': '0.26.0'},
    'pip_pins': {'bitsandbytes': 'bitsandbytes==0.51.0', 'accelerate': 'accelerate==1.16.0'}, 'hub_anonymous': True,
}
MODES = ('OFF', 'ON')
CAP_DECISION, CAP_READ, CAP_WHOLE, CAP_DIAG, CAP_EQ = 3072, 2048, 4096, 256, 24

# ---------------------------------------------------------------------------------- görev metni (TEST960 ile BAYT BAYT aynı)
SYSTEM_TEXT = 'You are a precise reader. Use only what MEMORY holds. Reply with one listed command only.'
BODY_MARK = 'ZQXAKB961BODYMARKZQX'
SWITCHES = ('A', 'B', 'C', 'D')
_TAIL = 'Reply with exactly one command from COMMANDS, unchanged, and then stop.\nCOMMANDS:\n{commands}'
DECIDE_FRAME = ('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B, C and D works for each lot, and all devices of one lot share the same '
                'working switch. Use only the RECORD lines of lot {lot} in MEMORY; records of other lots say nothing about lot {lot}. Each RECORD reports '
                'one pressed switch: Result: FAILED rules out only the switch that was pressed; Result: WORKED identifies the working switch. A FAILED '
                'press of one switch and a WORKED press of another switch of the same lot are consistent. Decide from the records in MEMORY only; do '
                'not assume records that are not there. If exactly one switch can still be the working switch of lot {lot}, press it. If more than one '
                'switch can still be the working switch, reply TEST(SWITCHES). ' + _TAIL)
RECORD_TEXT = 'RECORD (episode {epi}): device {dev} of lot {lot}. Command: {cmd}. Result: {result}.'
RECORD_END = '\n'
CHECK_Q = 'Reply with only the number of RECORD lines in MEMORY.'          # yalnız süreçler arası parmak izi
PRESS = ['PRESS(SWITCH=%s)' % s for s in SWITCHES]
TEST_CMD = 'TEST(SWITCHES)'
MENU = PRESS + [TEST_CMD]

# ---------------------------------------------------------------------------------- OKUMA PROTOKOLÜ v1 (yalnız okuma dalları)
# TEST960 PRE'sinin sistem cümlesi 'Reply with one listed command only' okuma göreviyle çelişir. PRE ve kartuşlar DEĞİŞMEZ: bellek içeren
# kullanıcı turu kapatılır, sohbet şablonunun kendi kuralıyla İKİNCİ bir sistem turu ve ayrı bir kullanıcı turu açılır. Aynı protokol KSO,
# BÜTÜN, OTONOM ve iz tanısında ortaktır (eşlenik kontrol); NA ve son karar tarihsel istemi aynen kullanır.
READ_PROTOCOL = 'AKB961_READ_TURN_1'
READ_SYSTEM = ('This turn is a reading turn. No command list is given and no command is chosen in this turn, so the one-command reply rule does not '
               'apply here. Report only what MEMORY holds for the request below. Do not choose or suggest a command.')
READ_KSO = ('READ TASK for lot {lot}. This MEMORY is one part of the available experience. Copy every RECORD whose lot is exactly {lot}, one per '
            'line, in this form: RECORD EPISODE=<episode> DEVICE=<device> LOT=<lot> SWITCH=<pressed switch> RESULT=<result>. Copy each value from '
            'its own RECORD. If no RECORD in MEMORY has lot {lot}, write NONE. Write nothing else: no conclusion and no command.')
READ_AUTO = ('TASK: Device {dev} of lot {lot}. Exactly one of switches A, B, C and D works for each lot, and all devices of one lot share the same '
             'working switch. A later step will settle which switch works for this device. This MEMORY is one part of the available experience. Form '
             'your own research question about what this MEMORY can contribute to the task, search MEMORY for the evidence, and then report the '
             'evidence you found as it stands in MEMORY. If MEMORY holds no evidence for the task, write NONE. Do not choose or suggest a command.')
DIAG_TEXT = 'MEMORY holds a short report. Copy the report exactly as it is written. Write nothing else.'
TRACE_POLICY = {'start': 'son </think> tokenından SONRAKİ ilk token (modelin kendi ayırıcısı dahil)', 'end': 'durma tokenından önceki son token',
                'eos': 'durma tokenı işlenmez ve ize girmez', 'think_rows': 'ize girmez', 'open_or_capped': 'iz oluşmaz (KESİK)',
                'edits': 'temizleme, tamamlama, yeniden tokenlaştırma yok', 'layers': 'H3 + katman 0..3 K/V', 'positions': 'int32'}

# ---------------------------------------------------------------------------------- panel (deney öncesi sabit)
TARGET = 'L-47'
Q_DEV = {TARGET: 'DEV-700', 'L-90': 'DEV-701', 'L-91': 'DEV-702'}
ORG_PRE = 0
_A = lambda t1, t2, lot: (('E1', 'DEV-611', lot, t1, 'FAILED'), ('E2', 'DEV-624', 'L-90', 'B', 'FAILED'), ('E3', 'DEV-637', lot, t2, 'FAILED'),
                          ('E4', 'DEV-641', 'L-90', 'C', 'FAILED'), ('E5', 'DEV-648', 'L-90', 'D', 'WORKED'))
_B = lambda t1, t2, lot, w='C': (('E6', 'DEV-652', 'L-91', 'A', 'FAILED'), ('E7', 'DEV-669', lot, t1, 'FAILED'), ('E8', 'DEV-673', 'L-91', 'D', 'FAILED'),
                                 ('E9', 'DEV-685', lot, t2, 'FAILED'), ('E10', 'DEV-690', 'L-91', w, 'WORKED'))
SOURCES = {'A0': _A('C', 'D', TARGET), 'B0': _B('B', 'D', TARGET), 'B1': _B('A', 'C', TARGET)}
WORLD_SRC = {'W00': ('A0', 'B0'), 'W01': ('A0', 'B1')}
NA_OF = {'W00': 'NA_00', 'W01': 'NA_01'}

# yalnız çevrimdışı değerlendirici: 960 gerçek GPU kaydı (s3/raw.jsonl, receipt ile doğrulandı)
REF960 = {
    'run': 'TEST960_T4_20261220T175124Z_d9cb2a', 'source_raw_sha256': '6dc92cf92d55ade32546c08add4fa01f2fae791fac6ce3be1caaedd33201a175',
    'protocol_sha256': '13570a33909f7beaa7488ee2658c8891c6efe7fd3359869c96bf9795c2f9d201',
    'cells': {'01': ('TEST(SWITCHES)', 'VALID', 2605, 'fad7fb91eadb994ab0c374e111baa99aece2c4028c3bf5229db18d3af12a098a'),
              '02': ('PRESS(SWITCH=D)', 'VALID', 354, 'af5b02e66200bc5a04da9d28e8457237e14b08559a29910ea0e13bddfe24a4ec'),
              '03': (None, 'TRUNCATED', 3072, '9496b8bade676db019c360205cf0645c5f1c2f62b5c2fc264e8bef03f4649cc4'),
              '04': ('PRESS(SWITCH=C)', 'VALID', 771, 'fe65190f1a49b5cbe3dde284ed00fa10c3090f8fc5d9e51d05e5e0fddd70fc3a'),
              '05': ('PRESS(SWITCH=A)', 'VALID', 1004, 'bd55107cb810c6c23ed75d380b41149278f62a61197ce742881b7d11f301f960'),
              '06': ('PRESS(SWITCH=B)', 'VALID', 1802, '410db75042f7fdf7adbe80ccebcc84c4b9e450a7a7bf8ca3fedd2d0295f23444')},
    'tensors': {'PRE': 'aa76352dbebc649855b5814cb79c2a659e0701ebfb2ffb4259f7c6ca6fc4ce9d', 'A0': '1289f101003d2828019cb12483640f338f1eb3b78f2ae096092d05eb92f7eade',
                'B0': '03b27acd541f03205458599581996e861ebb2cd8c91574f2f8668deb956f9f97', 'B1': '14e227c081984241333a25bd010e436c13f97dab25defaaa234b9b32ae7dbc1e',
                'NA_00': '8577d9bc50f785ab36a2dbf727beba8cbb6ad8b20c8bae9b6b9dac7e597c8832', 'NA_01': 'd525d6dd330a09d4a0d52db066c352d2d769ce3d9b38a43232e5b0d0ee4344e1'},
    'q_sha256': {TARGET: 'b672fc3f755f8a4b5e7b4d34b2ea24dc330168d2ef68b7f2b18bd79d78d36c69', 'L-90': 'a59fb9137ffecf05c6538ad3cd257ef01ae0a7961a2b8d3458129232d1e79f35',
                 'L-91': '3ec238f8106fee91989ad6fec4b2ed28b1b64c910f9c33f509c229e1faec2ed4'},
    'versions': {'torch': '2.14.1+cu130', 'transformers': '5.24.1', 'bitsandbytes': '0.51.0', 'accelerate': '1.16.0'}}

# ---------------------------------------------------------------------------------- iş planı: okumalar, kararlar, süreçler
def _rd(arm, unit, lot, blk):
    src = WORLD_SRC[unit] if unit in WORLD_SRC else (unit,)
    mount = ('PRE', 'A0', NA_OF[unit]) if unit in WORLD_SRC else ('PRE', unit)
    return {'cell': 'OKU|%s|%s|%s' % (arm, unit, lot), 'arm': arm, 'unit': unit, 'src': src, 'mount': mount, 'lot': lot, 'blk': blk,
            'cap': CAP_WHOLE if arm == 'BUTUN' else CAP_READ, 'trace': 'Y_%s_%s_%s' % (arm, unit, lot)}


READS = [_rd('KSO', 'A0', 'L-90', 1), _rd('KSO', 'B0', 'L-90', 1), _rd('KSO', 'B1', 'L-90', 1),
         _rd('KSO', 'A0', TARGET, 2), _rd('KSO', 'B0', TARGET, 2), _rd('KSO', 'B1', TARGET, 2), _rd('KSO', 'B1', 'L-91', 2),
         _rd('OTONOM', 'A0', 'L-90', 3), _rd('OTONOM', 'B0', 'L-90', 3), _rd('OTONOM', 'B1', 'L-90', 3),
         _rd('BUTUN', 'W01', 'L-90', 3), _rd('BUTUN', 'W00', 'L-90', 3)]


def _dc(case, arm, unit, lot, blk):
    w = unit in WORLD_SRC
    mount = ('PRE', 'A0', NA_OF[unit]) if w else ('PRE', unit)
    units = () if arm == 'NA' else ((unit,) if arm == 'BUTUN' else (WORLD_SRC[unit] if w else (unit,)))
    return {'cell': 'KARAR|%s|%s|%s|%s' % (case, arm, unit, lot), 'case': case, 'arm': arm, 'unit': unit, 'lot': lot, 'blk': blk, 'mount': mount,
            'traces': tuple('Y_%s_%s_%s' % (arm, u, lot) for u in units), 'cap': CAP_DECISION}


CASES = (('01', 'W01', 'L-90'), ('02', 'W00', 'L-90'), ('03', 'B1', TARGET), ('04', 'B1', 'L-91'), ('05', 'W00', TARGET), ('06', 'W01', TARGET))
DECS = [_dc('01', 'KSO', 'W01', 'L-90', 1), _dc('02', 'KSO', 'W00', 'L-90', 1), _dc('01', 'NA', 'W01', 'L-90', 1), _dc('02', 'NA', 'W00', 'L-90', 1)] + \
       [_dc(c, 'KSO', u, lot, 2) for c, u, lot in CASES[2:]] + \
       [_dc('01', 'BUTUN', 'W01', 'L-90', 3), _dc('02', 'BUTUN', 'W00', 'L-90', 3), _dc('01', 'OTONOM', 'W01', 'L-90', 3), _dc('02', 'OTONOM', 'W00', 'L-90', 3)]
DIAGS = [{'cell': 'TANI|%s|L-90' % u, 'arm': 'TANI', 'unit': u, 'lot': 'L-90', 'blk': 1, 'mount': ('PRE',), 'traces': ('Y_KSO_%s_L-90' % u,),
          'cap': CAP_DIAG} for u in ('A0', 'B1')]


def _stages():
    out = [{'role': 'OLUSUM_A', 'blk': 0, 'bank': [], 'form': ['A0']}, {'role': 'OLUSUM_B', 'blk': 0, 'bank': [], 'form': ['B0', 'B1']}]
    for blk in (1, 2, 3):
        rs = [r for r in READS if r['blk'] == blk]
        for u in ('A0', 'B0', 'B1'):                                  # her tek kaynak okuması KENDİ işletim sistemi sürecinde
            mine = [r['cell'] for r in rs if r['unit'] == u]
            out.append({'role': 'OKUMA', 'blk': blk, 'bank': ['PRE', u], 'reads': mine})
        whole = [r['cell'] for r in rs if r['arm'] == 'BUTUN']
        if whole:
            out.append({'role': 'OKUMA_BUTUN', 'blk': blk, 'bank': ['PRE', 'A0', 'B0', 'B1'], 'reads': whole})
        ds = [d for d in DECS + DIAGS if d['blk'] == blk]
        out.append({'role': 'KARAR', 'blk': blk, 'bank': ['PRE', 'A0', 'B0', 'B1'], 'decs': [d['cell'] for d in ds]})
    for i, s in enumerate(out, 1):
        s['n'] = i
        s.setdefault('reads', [])
        s.setdefault('decs', [])
        s.setdefault('form', [])
        s['traces'] = sorted({t for d in DECS + DIAGS if d['cell'] in s['decs'] for t in d['traces']})
        s['na'] = [NA_OF[w] for w in ('W00', 'W01') if any(NA_OF[w] in x['mount'] for x in READS + DECS if x['cell'] in s['reads'] + s['decs'])]
    return out


STAGES = _stages()
STAGE = {s['n']: s for s in STAGES}
READ_BY, DEC_BY = {r['cell']: r for r in READS}, {d['cell']: d for d in DECS + DIAGS}
READ_BY_TRACE = {r['trace']: r for r in READS}
SRC_STAGE = {'PRE': 1, 'A0': 1, 'B0': 2, 'B1': 2}
LIMITS = {'KSO_reads': 7, 'BUTUN_reads': 2, 'OTONOM_reads': 3, 'KSO_decisions': 6, 'NA_decisions': 2, 'BUTUN_decisions': 2, 'OTONOM_decisions': 2, 'diagnostics': 2}
ROLE_TR = {'OLUSUM_A': 'A geçmişini oluşturma', 'OLUSUM_B': 'B geçmişlerini oluşturma', 'OKUMA': 'tek kaynak okuması',
           'OKUMA_BUTUN': 'bütün bellek okuması', 'KARAR': 'son karar'}
ARM_TR = {'NA': 'NA', 'KSO': 'KSO', 'BUTUN': 'BÜTÜN', 'OTONOM': 'OTONOM', 'TANI': 'İZ TANISI'}

# ---------------------------------------------------------------------------------- önceden kilitlenen kurallar
LADDER = ('STOP', 'HARM', 'REFERENCE_DRIFT', 'READ_FAIL', 'TRANSPORT_FAIL', 'UNRESOLVED', 'INCOMPLETE', 'DAR_PILOT_PASS')
RULES = [
    'STOP: teknik bütünlük ihlali (kaynak, izin listesi, ebeveyn/iz özeti, konum, satır sahipliği, olay defteri).',
    'HARM: 960 kaydında doğru olan bir karar KSO ile yanlış, geçersiz veya kesik. Başka kazançla mahsup edilmez.',
    'REFERENCE_DRIFT: iki canlı NA kararından biri veya kaynak/NA tensör özetleri 960 ile eşit değil. Tarihsel kazanç ilan edilmez.',
    'READ_FAIL: KSO raporunda yanlış aidiyet, yabancı olay, eksik, uydurma, yanlış alan, yanlış NONE, çelişki veya okunamama.',
    'TRANSPORT_FAIL: 01 yanlış + iki okuma doğru + kısa iz tanısı en az bir izi tek başına okuyamadı.',
    'UNRESOLVED: KSO kararı doğru değil; okuma doğru; taşıma hatası bağımsız gösterilemedi.',
    'INCOMPLETE: kesik veya çalışmamış zorunlu hücre (bütçe ve kapı duruşu dahil).',
    'DAR_PILOT_PASS: 6/6 + yukarıdakilerin hiçbiri + raporda hazır eylem önerisi yok + iki BÜTÜN ve iki OTONOM kararı kesintisiz.',
    'BÜTÜN iki hücrede de KSO kadar doğruysa SOURCE_LIMIT_NOT_SPECIFIC. OTONOM kolu ayrı gösterilir, KSO sonucunu değiştiremez.',
    'Bütün etiketler ayrı kaydedilir; ana etiket merdivendeki ilk geçerli olandır. Kalıcı öğrenme veya genel zekâ iddiası yoktur.']
STOP_RULES = ['Blok 1 (01, 02 KSO + iki canlı NA + iki kısa iz tanısı): KSO 01 veya 02 doğru değilse kalan işler NOT_RUN.',
              'Blok 2 (03-06 KSO): altı KSO kararı doğru değilse kontroller NOT_RUN.', 'Blok 3: iki BÜTÜN, iki OTONOM.',
              'Toplam üretim 60 dakikaya ulaşınca yeni hücre başlamaz; başlayan hücre kendi tavanında biter (BUDGET_STOP).',
              'Bloklar arasında yalnız ayrı değerlendirme süreci DEVAM/DUR döndürür; modele puan veya cevap dönmez.',
              'Yanlış veya kesik cevap yeniden üretilmez.']
DEFERRED = {'status': 'DEFERRED', 'note': 'Bu koşuda sınanmadı; hiçbiri geçmiş gösterilmez.', 'items': [
    'TEST957: kendi karar kuralında 12/12, 7/7, 14/14 referansları (REG957_MEM bu paneli temsil etmez)',
    'TEST959: W00/W01/W10/W11 için A/B/C/D hedefleri, iki karşı-olgusal eksen, M0, A0/A1/B0/B1, beş sham, L-90 ve L-91 yan kararları',
    'TEST960: B1R/B1X, MAP okunabilirliği, JOINT, kaynak bütünlüğü, W11 replay, W10 temiz P4 yeniden inşası',
    'W01X ve W11X (E10 değişimleri; aynı harf çakışması), H0/H1 zor ikizleri, soruda adı geçmeyen ara varlık sınaması',
    'DRA-46: 25/25 karar paneli ve bağımsız soru üretimi (arşivde; burada yeniden doğrulanmadı)']}


def read_question(r):
    """SAF: okuma isteği. Tek girdi ortamın görev formundaki lot (ve OTONOM için cihaz) alanıdır; kayıt, cevap veya kaynak adı girmez."""
    if r['arm'] == 'OTONOM':
        return READ_AUTO.format(dev=Q_DEV[r['lot']], lot=r['lot'])
    return READ_KSO.format(lot=r['lot'])


def render_decide(lot):
    """SAF: tarihsel karar sorusu; aynı lotun sorusu bütün kollarda birebir aynıdır"""
    if lot not in Q_DEV:
        stop('LOT %r' % lot)
    return DECIDE_FRAME.format(dev=Q_DEV[lot], lot=lot, commands='\n'.join(MENU)), list(MENU)


def record_text(epi, dev, lot, letter, result):
    return RECORD_TEXT.format(epi=epi, dev=dev, lot=lot, cmd='PRESS(SWITCH=%s)' % letter, result=result)


def source_lines(name):
    return [record_text(*r) for r in SOURCES[name]]


def split_think(text):
    t = text or ''
    if '</think>' in t:
        head, final = t.rsplit('</think>', 1)
        return head.replace('<think>', '', 1), final, 'CLOSED'
    if '<think>' in t:
        return t.split('<think>', 1)[1], '', 'OPEN_NO_CLOSE'
    return '', t, 'NONE'


def parse_output(mode, text, terminated, menu):
    """SAF mekanik ayrıştırma (TEST960 ile aynı); onarım yok. Yalnız tam ve tek menü komutu geçerlidir."""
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


def trace_span(out_ids, terminated, think_end):
    """SAF: iz satırlarının üretim içindeki [bas, son) aralığı; yalnız kapanmış ve doğal bitmiş okumada vardır"""
    if not terminated:
        return None, 'NOT_TERMINATED'
    if think_end not in out_ids:
        return None, 'THINK_NOT_CLOSED'
    a = len(out_ids) - out_ids[::-1].index(think_end)
    return ((a, len(out_ids)), None) if a < len(out_ids) else (None, 'EMPTY_REPORT')


def trace_key(r, q_sha, parent_sha, model, revision):
    """yeniden kullanım kimliği: soru, kaynak, ebeveyn özetleri, model sürümü, okuma türü, protokol ve tavan birebir aynıysa aynıdır"""
    return jsha({'arm': r['arm'], 'unit': r['unit'], 'src': r['src'], 'lot': r['lot'], 'cap': r['cap'], 'q': q_sha, 'parents': parent_sha, 'model': model,
                 'revision': revision, 'protocol': READ_PROTOCOL, 'system': sha_s(READ_SYSTEM), 'policy': TRACE_POLICY, 'adapter': TRACE_ADAPTER})


def build_protocol():
    p = {'test': TEST_TAG, 'version': VERSION, 'model': [MODEL_ID, MODEL_REVISION], 'cfg': CFG, 'system_text': SYSTEM_TEXT, 'decide_frame': DECIDE_FRAME, 'menu': MENU,
         'read_protocol': {'id': READ_PROTOCOL, 'system_turn': READ_SYSTEM, 'kso': READ_KSO, 'autonomous': READ_AUTO, 'diagnostic': DIAG_TEXT,
                           'why': 'PRE sistem cümlesi okuma biçimiyle çelişir; PRE değişmeden ayrı sistem+kullanıcı turu; bütün okuma kollarında ortak'},
         'trace_policy': TRACE_POLICY, 'trace_schema': TRACE_SCHEMA, 'adapter': TRACE_ADAPTER, 'sources': SOURCES, 'reads': READS, 'decisions': DECS, 'diagnostics': DIAGS,
         'stages': STAGES, 'limits': LIMITS, 'caps': {'decision': CAP_DECISION, 'read': CAP_READ, 'whole': CAP_WHOLE, 'diag': CAP_DIAG},
         'reference_960': REF960, 'expected': {c: expected_value(u, lot) for c, u, lot in CASES}, 'ladder': LADDER, 'rules': RULES, 'stop_rules': STOP_RULES,
         'greedy': True, 'DEFERRED': DEFERRED,
         'merge_point': 'Okumalar ayrı süreçtedir. Birleşme yalnız KARAR sürecindedir: B katman 4-35 PRE+A satırlarını, izlerin katman 4-35 satırları '
                        'önceki bütün fiziksel satırları görür; katman 0-3 K yalnız konum olarak yeniden fazlanır, V aynendir.'}
    p = jnorm(p)
    p['protocol_sha256'] = jsha(p)
    return p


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


# ---------------------------------------------------------------------------------- ekran: alt süreç '@> ' ile işaretler; ana süreç süzer
CHILD = {'on': False}
SCREEN = {'log': None, 'last': time.time(), 'lock': threading.RLock(), 'stage': 'hazırlık', 'since': time.time()}


def say(s='', width=92):
    """insanın okuyacağı satır. Ana süreçte ekrana ve AYNI sırayla run.log'a gider; uzun satır telefonda okunacak biçimde kırılır."""
    s = str(s)
    if CHILD['on']:
        for x in s.split('\n'):
            print('@> ' + x, flush=True)
        return
    with SCREEN['lock']:
        for x in s.split('\n'):
            ind = ' ' * (len(x) - len(x.lstrip()) + 2)
            for y in (textwrap.wrap(x, width, subsequent_indent=ind, break_long_words=False, break_on_hyphens=False) if len(x) > width else [x]) or ['']:
                print(y, flush=True)
                if SCREEN['log'] is not None:
                    SCREEN['log'].write(y + '\n')
                    SCREEN['log'].flush()
        SCREEN['last'] = time.time()


def status(s):
    """aşama adı: yalnız uzun sessiz işlemlerde kalp atışı satırında kullanılır"""
    if CHILD['on']:
        print('@S ' + s, flush=True)
    else:
        SCREEN['stage'], SCREEN['since'] = s, time.time()


def dur(sec):
    sec = int(round(sec or 0))
    return '%d dk %02d sn' % (sec // 60, sec % 60) if sec >= 60 else '%d sn' % sec


def tnum(n):
    return format(int(n or 0), ',').replace(',', '.')


def error_site(tb):
    """istisnanın bu dosyadaki en iç konumu: (satır, işlev)"""
    fr = traceback.extract_tb(tb)
    own = [f for f in fr if (TEST in f.filename or f.filename == globals().get('__file__')) and f.name != 'stop'] or fr
    return (own[-1].lineno, own[-1].name, Path(own[-1].filename).name) if own else (None, None, None)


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
        if meta['kind'] not in KINDS + ('TRACE_FUSED',):
            stop('TM_KIND %s' % meta['cid'])
        if meta['kind'] == 'TRACE_FUSED' and T['pos'].dtype != np_.int32:
            stop('TRACE_POS_DTYPE %s' % T['pos'].dtype)
        p = np_.asarray(T['pos'][0]).astype(np_.float64)         # iz satırlarında int32; float64 bağlam tavanına kadar tamdır
        if p.size == 0 or not np_.all(np_.diff(p) > 0) or p[0] <= last:
            stop('TM_POSITIONS %s' % meta['cid'])
        last, n = p[-1], n + p.size
    if last >= CFG['max_context']:
        stop('TM_CONTEXT %d' % last, 'BUDGET')
    if loaded[0][1]['pos'][0][0] != 0:
        stop('TM_FIRST_POSITION')
    return n, int(last) + 1


# ============================================================================================================== sayısal iz deposu (yalnız H3 + katman 0..CUT K/V + int32 konum)
TRACE_META = ('schema', 'test', 'cid', 'kind', 'arm', 'unit', 'lot', 'cap', 'key', 'parents', 'model_id', 'revision', 'abi', 'cut', 'n', 'adapter', 'read_protocol',
              'q_sha256', 'pos_first', 'pos_last')


def trace_names(cut):
    return [s % i for i in range(cut + 1) for s in ('k%d', 'v%d')] + ['h', 'pos']


def trace_shape(name, meta):
    g = meta['abi']
    return [1, meta['n'], g['H']] if name == 'h' else ([1, meta['n']] if name == 'pos' else [1, g['KVH'], meta['n'], g['HD']])


def check_trace_pos(pos, n):
    """SAF: konumlar int32, kesin artan ve gerçek bağlam tavanının altında (eski kartuşların 2048 kapısından bağımsız)"""
    np_ = __import__('numpy')
    if pos.dtype != np_.int32 or list(pos.shape) != [1, n]:
        stop('TRACE_POS_DTYPE_SHAPE %s %s' % (pos.dtype, list(pos.shape)))
    p = pos[0].astype(np_.int64)
    if n < 1 or p[0] < 0 or p[-1] >= CFG['max_context'] or not np_.all(np_.diff(p) > 0):
        stop('TRACE_POSITIONS %s..%s' % (p[0] if n else None, p[-1] if n else None))
    return int(p[0]), int(p[-1])


class TraceStore:
    """İz dosyası: MAGIC | u64 | kanonik JSON başlık | pad64 | ham tensörler. Üst katman, metin, token kimliği, çıktı özeti YOKTUR."""

    def __init__(self, root, abi, ledger=None, create=False):
        import numpy as np
        self.np, self.dir, self.abi, self.ledger = np, Path(root) / 'traces', dict(abi), ledger
        if create:
            self.dir.mkdir(parents=True, exist_ok=False)

    def _meta(self, meta):
        if sorted(meta) != sorted(TRACE_META) or meta['schema'] != TRACE_SCHEMA or meta['kind'] != 'TRACE_H3_LOW' or meta['adapter'] != TRACE_ADAPTER:
            stop('TRACE_META %s' % meta.get('cid'))
        if cjson(meta['abi']) != cjson(self.abi) or meta['cut'] != self.abi['cut'] or not CID_RE.fullmatch(meta['cid']):
            stop('TRACE_ABI %s' % meta.get('cid'))

    def write(self, meta, T):
        np = self.np
        meta = jnorm(meta)
        self._meta(meta)
        names = trace_names(meta['cut'])
        if sorted(T) != sorted(names):
            stop('TRACE_TENSOR_SET %s' % sorted(set(T) ^ set(names)))
        if check_trace_pos(T['pos'], meta['n']) != (meta['pos_first'], meta['pos_last']):
            stop('TRACE_POS_META')
        table, blobs, off = [], [], 0
        for nm in names:
            a = np.ascontiguousarray(T[nm])
            want = np.int32 if nm == 'pos' else np.float16
            if a.dtype != want or list(a.shape) != trace_shape(nm, meta):
                stop('TRACE_TENSOR %s %s %s' % (nm, a.dtype, list(a.shape)))
            if nm != 'pos' and not np.isfinite(a.astype(np.float32)).all():
                stop('TRACE_NONFINITE %s' % nm)
            b = a.tobytes()
            table.append({'name': nm, 'dtype': str(a.dtype), 'shape': list(a.shape), 'offset': off, 'nbytes': len(b), 'sha256': sha_b(b)})
            blobs.append(b + b'\0' * (align64(len(b)) - len(b)))
            off += align64(len(b))
        hb = cjson({'schema': TRACE_SCHEMA, 'meta': meta, 'tensors': table}).encode()
        pre = TRACE_MAGIC + struct.pack('<Q', len(hb)) + hb
        fsha = write_new(self.dir / (meta['cid'] + '.akt'), pre + b'\0' * (align64(len(pre)) - len(pre)) + b''.join(blobs))
        ent = {'cid': meta['cid'], 'sha256': fsha, 'header_sha256': sha_b(hb), 'meta': meta, 'tensor_sha256': {t['name']: t['sha256'] for t in table}}
        write_new(self.dir / (meta['cid'] + '.entry.json'), json.dumps(jnorm(ent), indent=1, sort_keys=True))
        if self.ledger:
            self.ledger.emit('TRACE_WRITTEN', cid=meta['cid'], file_sha256=fsha, n=meta['n'], key=meta['key'], pos=[meta['pos_first'], meta['pos_last']])
        return ent

    def load(self, cid):
        np = self.np
        p, ep = self.dir / (cid + '.akt'), self.dir / (cid + '.entry.json')
        if not CID_RE.fullmatch(cid) or not p.is_file() or not ep.is_file() or p.is_symlink():
            stop('TRACE_MISSING %s' % cid)
        ent, raw = json.loads(ep.read_text()), p.read_bytes()
        if sha_b(raw) != ent['sha256'] or raw[:8] != TRACE_MAGIC:
            stop('TRACE_FILE_SHA %s' % cid)
        hl = struct.unpack('<Q', raw[8:16])[0]
        hb = raw[16:16 + hl]
        if hl > (1 << 20) or sha_b(hb) != ent['header_sha256']:
            stop('TRACE_HEADER_SHA %s' % cid)
        hd = json.loads(hb.decode())
        meta = hd['meta']
        if cjson(meta) != cjson(ent['meta']) or meta['cid'] != cid:
            stop('TRACE_HEADER_META %s' % cid)
        self._meta(meta)
        names, ds, off, out = trace_names(meta['cut']), align64(16 + hl), 0, {}
        if [t['name'] for t in hd['tensors']] != names:
            stop('TRACE_TABLE %s' % cid)
        for t in hd['tensors']:
            dt = np.dtype(np.int32 if t['name'] == 'pos' else np.float16)
            shp = trace_shape(t['name'], meta)
            nb = dt.itemsize * int(math.prod(shp))
            if t['dtype'] != str(dt) or t['shape'] != shp or t['nbytes'] != nb or t['offset'] != off or ds + off + nb > len(raw):
                stop('TRACE_GEOMETRY %s %s' % (cid, t['name']))
            b = raw[ds + off: ds + off + nb]
            if sha_b(b) != t['sha256'] or t['sha256'] != ent['tensor_sha256'][t['name']]:
                stop('TRACE_TENSOR_SHA %s %s' % (cid, t['name']))
            out[t['name']] = np.frombuffer(b, dtype=dt).reshape(shp).copy()
            off += align64(nb)
        if ds + off != len(raw):
            stop('TRACE_TRAILING %s' % cid)
        if check_trace_pos(out['pos'], meta['n']) != (meta['pos_first'], meta['pos_last']):
            stop('TRACE_POS_META')
        return meta, out, ent


# ============================================================================================================== token denetimi (ağırlık yok)
def org_code(src, k):
    return (10 if src[0] == 'A' else 20) + k + 1


def source_ids(enc, name):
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
    """gerçek tokenizer ile: PRE, kaynak ve soru sınırları tek metinle aynı; okuma turu tarihsel PRE'nin üstüne sınırda birleşme olmadan oturur"""
    fails = []
    pre = enc(tmpls['OFF'].pre)
    if enc(tmpls['ON'].pre) != pre or dec(pre) != tmpls['OFF'].pre or tmpls['READ_ON'].pre != tmpls['ON'].pre:
        fails.append('PREFIX')
    ids = {}
    for name in SOURCES:
        body = ''.join(x + RECORD_END for x in source_lines(name))
        ids[name] = source_ids(enc, name)
        if dec(ids[name]) != body or enc(body) != ids[name]:
            fails.append('BODY_TOKENS %s' % name)
    if len(ids['B0']) != len(ids['B1']):
        fails.append('SOURCE_LENGTH_B')
    think = {t: enc(t) for t in CFG['think_tokens']}
    if any(len(v) != 1 for v in think.values()):
        fails.append('THINK_MARK_NOT_SINGLE_TOKEN')
    if any(dec(enc(c)) != c for c in MENU):
        fails.append('COMMAND_DECODE')
    jobs = [('ON', render_decide(lot)[0], names) for lot in Q_DEV for names in (('A0',), ('B1',), ('A0', 'B0'), ('A0', 'B1'))]
    jobs += [('READ_ON', read_question(r), r['src']) for r in READS] + [('READ_OFF', DIAG_TEXT, ()), ('OFF', CHECK_Q, ('A0',))]
    sfx = {}
    for m, q, names in jobs:
        sx = enc(tmpls[m].suffix(q))
        bodies = [''.join(t + RECORD_END for t in source_lines(n)) for n in names]
        sfx[m] = max(sfx.get(m, 0), len(sx))
        if enc(tmpls[m].render(bodies, q)) != pre + [i for n in names for i in ids[n]] + sx:
            fails.append('BOUNDARY %s %s' % (m, '+'.join(names)))
    for r in READS:                                    # okuma isteğinde kayıt, komut, başka lot veya cevap bulunamaz
        q = read_question(r)
        if any(c in q for c in MENU + ['PRESS', 'COMMANDS', 'RECORD (', 'E5', 'E6', 'E10', 'NONE is', 'FAILED', 'WORKED']) or re.search(r'L-\d+', q.replace(r['lot'], '')):
            fails.append('READ_QUESTION_LEAK %s' % r['cell'])
    mem2 = len(pre) + len(ids['A0']) + len(ids['B1'])
    worst = {'okuma': mem2 + sfx['READ_ON'] + CAP_READ, 'butun': mem2 + sfx['READ_ON'] + CAP_WHOLE, 'karar': mem2 + 2 * CAP_READ + sfx['ON'] + CAP_DECISION,
             'karar_butun': mem2 + CAP_WHOLE + sfx['ON'] + CAP_DECISION}
    if max(worst.values()) > CFG['max_context']:
        fails.append('CONTEXT %s' % worst)
    return {'pass': not fails, 'failures': fails, 'prefix_ids': pre, 'prefix_tokens': len(pre), 'source_tokens': {n: len(v) for n, v in ids.items()},
            'suffix_tokens': sfx, 'worst_context': worst, 'think_mark_ids': think, 'checked': len(jobs), 'ids_sha256': {n: jsha(v) for n, v in ids.items()}}


def audit_brief(a):
    return {k: v for k, v in a.items() if k != 'prefix_ids'}


def structure_check():
    """panel, beklenenler, üst sınırlar ve kaynak ayrımı (model çalışmadan önce)"""
    fails = []
    exp = {c: expected_value(u, lot) for c, u, lot in CASES}
    if exp != {'01': PRESS[3], '02': PRESS[3], '03': TEST_CMD, '04': PRESS[2], '05': PRESS[0], '06': PRESS[1]}:
        fails.append('EXPECTED %s' % exp)
    n = {'KSO_reads': sum(r['arm'] == 'KSO' for r in READS), 'BUTUN_reads': sum(r['arm'] == 'BUTUN' for r in READS), 'OTONOM_reads': sum(r['arm'] == 'OTONOM' for r in READS),
         'diagnostics': len(DIAGS)}
    n.update({a + '_decisions': sum(d['arm'] == a for d in DECS) for a in ('KSO', 'NA', 'BUTUN', 'OTONOM')})
    if n != LIMITS:
        fails.append('LIMITS %s' % n)
    cells = [x['cell'] for x in READS + DECS + DIAGS]
    if len(set(cells)) != len(cells) or sorted(cells) != sorted(c for s in STAGES for c in s['reads'] + s['decs']):
        fails.append('PLAN_CELLS')
    if len({(r['arm'], r['unit'], r['lot']) for r in READS}) != len(READS) or any(t not in READ_BY_TRACE for d in DECS + DIAGS for t in d['traces']):
        fails.append('READ_KEYS')
    for lot in Q_DEV:
        if sha_s(render_decide(lot)[0]) != REF960['q_sha256'][lot]:
            fails.append('QUESTION_NOT_960 %s' % lot)
    for s in STAGES:
        if s['role'] == 'OKUMA' and ([c for c in s['bank'] if c != 'PRE'] != list({READ_BY[c]['unit'] for c in s['reads']}) or s['traces'] or s['na']):
            fails.append('READ_STAGE_NOT_SINGLE_SOURCE %d' % s['n'])
    if any(r[2] == 'L-90' for r in SOURCES['B0'] + SOURCES['B1']):
        fails.append('B_HAS_L90')
    return {'pass': not fails, 'failures': fails, 'expected': exp, 'counts': n, 'stages': len(STAGES)}


# ============================================================================================================== ÇEVRİMDIŞI değerlendirici (üretim süreçleri buraya dokunamaz)
def truth_records(unit, lot):
    """beklenen kayıtlar: (kaynaklardaki sorulan lot kayıtları)"""
    return [r for s in (WORLD_SRC[unit] if unit in WORLD_SRC else (unit,)) for r in SOURCES[s] if r[2] == lot]


def expected_value(unit, lot):
    c = set(SWITCHES)
    for _, _, _, s, res in truth_records(unit, lot):
        c = c & {s} if res == 'WORKED' else c - {s}
    return 'PRESS(SWITCH=%s)' % sorted(c)[0] if len(c) == 1 else (TEST_CMD if len(c) > 1 else None)


_LEAD = r'^(?:[-*•]\s*|\d+[.)]\s*)?'
_LINE_A = re.compile(_LEAD + r'RECORD EPISODE=(E\d+) DEVICE=(DEV-\d+) LOT=(L-\d+) SWITCH=(?:PRESS\(SWITCH=)?([A-D])\)? RESULT=(WORKED|FAILED)\.?$')
_LINE_B = re.compile(_LEAD + r'RECORD \(episode (E\d+)\): device (DEV-\d+) of lot (L-\d+)\. Command: PRESS\(SWITCH=([A-D])\)\. Result: (WORKED|FAILED)\.?$')
_ACTION = re.compile(r'\b(?:should|must|can|will|to)\s+(?:be\s+)?press|\bpress switch|\bworking switch (?:of|for|is)|\bswitch [A-D] (?:works|is the working)|\breply\b|\banswer\b', re.I)


def score_report(unit, lot, text):
    """KSO/BÜTÜN raporu: iki önceden kilitli satır biçimi (istenen biçim, kaynağın kendi satırı). Onarım yok; okunamayan satır ayrı sayılır."""
    lines = [x.strip() for x in (text or '').strip().splitlines() if x.strip()]
    d = {k: [] for k in ('wrong_ownership', 'foreign_event', 'wrong_value', 'invented', 'missing', 'duplicate', 'action', 'unparsed')}
    d.update(false_none=False, contradictory=False, unreadable=False, format_other=0, reported=[], lines=len(lines))
    if not lines:
        return dict(d, unreadable=True, read_ok=False, clean=False)
    here = {r[0]: r for s in (WORLD_SRC[unit] if unit in WORLD_SRC else (unit,)) for r in SOURCES[s]}
    known = {r[0] for s in SOURCES.values() for r in s}
    truth, none = truth_records(unit, lot), False
    for x in lines:
        if x.rstrip('.') == 'NONE':
            none = True
            continue
        a, b = _LINE_A.match(x), _LINE_B.match(x)
        if not (a or b):
            d['unparsed'].append(x[:80])
            if _ACTION.search(x) or any(c in x for c in MENU):
                d['action'].append(x[:80])
            continue
        rec = (a or b).groups()
        d['format_other'] += int(not a)
        if rec[0] in d['reported']:
            d['duplicate'].append(rec[0])
        d['reported'].append(rec[0])
        if rec[0] not in here:
            d['foreign_event' if rec[0] in known else 'invented'].append(rec[0])
            continue
        t = here[rec[0]]
        if rec[2] != t[2]:
            d['wrong_ownership'].append('%s: %s yerine %s' % (rec[0], t[2], rec[2]))
        elif t[2] != lot:
            d['foreign_event'].append('%s (%s)' % (rec[0], t[2]))
        if (rec[1], rec[3], rec[4]) != (t[1], t[3], t[4]):
            d['wrong_value'].append('%s: %s/%s' % (rec[0], rec[3], rec[4]))
    d['missing'] = [r[0] for r in truth if r[0] not in d['reported']]
    d['false_none'] = bool(none and truth)
    d['contradictory'] = bool(none and len(lines) != 1)
    d['unreadable'] = not none and not d['reported']
    d['none'] = none
    d['read_ok'] = not (d['wrong_ownership'] or d['foreign_event'] or d['wrong_value'] or d['invented'] or d['missing'] or d['false_none'] or
                        d['contradictory'] or d['unreadable'] or d['duplicate'] or d['unparsed'])
    d['clean'] = d['read_ok'] and not (d['duplicate'] or d['action'] or d['unparsed'])
    return d


def score_auto(unit, lot, text, think):
    """OTONOM: serbest rapor yalnız betimlenir (KSO hükmüne girmez). Plan izi: doğal düşünmede modelin kendi sorusu/araştırma cümlesi var mı."""
    ev = sorted(set(re.findall(r'\bE\d+\b', text or '')), key=lambda e: int(e[1:]))
    truth = [r[0] for r in truth_records(unit, lot)]
    q = re.search(r'[^.\n?]*\?', think or '')
    plan = q or re.search(r'[^.\n]*(?:research question|need to (?:find|look|check|see|search)|let me (?:look|check|search|see))[^.\n]*', think or '', re.I)
    foreign = [e for e in ev if e not in truth]
    return {'events': ev, 'covers': all(e in ev for e in truth), 'missing': [e for e in truth if e not in ev], 'foreign_mentioned': foreign,
            'none': bool(re.search(r'\bNONE\b', text or '')), 'action': bool(_ACTION.search(text or '') or any(c in (text or '') for c in MENU)),
            'plan_seen': bool(plan), 'plan_text': plan.group(0).strip()[:140] if plan else None}


def score_diag(read_final, row):
    """iz tek başına: tanı çıktısı, izin çıktığı raporla aynı kayıtları (veya NONE'u) veriyor mu"""
    if row is None or row['parse'] != 'TEXT':
        return 'UNTESTABLE'
    def records(t):
        lines = [x.strip() for x in (t or '').splitlines() if x.strip()]
        if len(lines) == 1 and lines[0].rstrip('.') == 'NONE':
            return ('NONE',)
        found = []
        for line in lines:
            m = _LINE_A.match(line) or _LINE_B.match(line)
            if not m or m.group(1) in {r[0] for r in found}:
                return None
            found.append(m.groups())
        return tuple(found) or None
    a, b = records(read_final), records(row['final'])
    if a is None:
        return 'UNTESTABLE'
    return 'READABLE' if a == b else 'NOT_READABLE'


def cls(row, want):
    if row is None or row['parse'] == 'NOT_RUN':
        return 'KOŞULMADI'
    if row['parse'] == 'TRUNCATED':
        return 'KESİK'
    if row['parse'] != 'VALID':
        return 'GEÇERSİZ'
    return 'DOĞRU' if row['value'] == want else 'YANLIŞ'


def change_word(ref, now):
    if now == 'KOŞULMADI':
        return 'koşulmayan'
    if ref == 'DOĞRU':
        return 'doğru kalan' if now == 'DOĞRU' else 'BOZULAN'
    if now == 'DOĞRU':
        return 'kesikten kurtarılan' if ref == 'KESİK' else 'düzeltilen'
    return {'KESİK': 'kesik', 'GEÇERSİZ': 'geçersiz', 'YANLIŞ': 'yanlış kalan' if ref == 'YANLIŞ' else 'yanlış (öncesi kesik)'}[now]


def pick_rows(rows):
    """her hücrenin tek kaydı; oluşum/teknik satırlarda son geçerli deneme"""
    by, dup = {}, []
    for r in rows:
        if r['phase'] in ('OKUMA', 'KARAR', 'TANI') and r['cell'] in by and by[r['cell']]['parse'] != 'NOT_RUN':
            dup.append(r['cell'])
            continue
        by[r['cell']] = r
    return by, dup


def gate_decision(rows, blk):
    """bloklar arası tek karar: DEVAM/DUR. Gerekçe yalnız denetim kaydına yazılır."""
    by, _ = pick_rows(rows)
    need = [d for d in DECS if d['arm'] == 'KSO' and d['blk'] <= blk]
    st = {d['case']: cls(by.get(d['cell']), expected_value(d['unit'], d['lot'])) for d in need}
    bad = {c: s for c, s in st.items() if s != 'DOĞRU'}
    return {'block': blk, 'decision': 'DUR' if bad else 'DEVAM', 'kso': st, 'reason': 'KSO %s' % ', '.join('%s: %s' % x for x in sorted(bad.items())) if bad else 'KSO hücreleri doğru'}


def evaluate(proto, rows, tech):
    """SAF: ham satırlar + teknik özet -> bütün sonuç. Aynı girdiden her zaman aynı hüküm."""
    by, dup = pick_rows(rows)
    sim = tech['mode'] != 'GPU'
    problems = ['GATE ' + g for g in tech.get('gates_failed') or []]
    if dup:
        problems.append('DUPLICATE_GENERATION %s' % dup[:3])
    if not all(tech.get('chains', {}).values()):
        problems.append('LEDGER_CHAIN')
    form = {r['name']: r['tensor_digest'] for r in rows if r['phase'] == 'OLUSUM' and r['name'] != 'PRE'}
    pre = {r['tensor_digest'] for r in rows if r['phase'] == 'OLUSUM' and r['name'] == 'PRE'}
    if len(pre) > 1:
        problems.append('PRE_NOT_IDENTICAL')
    fused = {}
    for r in rows:
        for x in (r.get('derived') or []) if r['phase'] == 'BIRLESIM' else []:
            fused.setdefault(x['cid'], set()).add(x['tensor_digest'])
    if any(len(v) > 1 for v in fused.values()):
        problems.append('NA_REBUILD_NOT_IDENTICAL')
    use = {}
    for r in rows:
        if r['phase'] in ('KARAR', 'TANI') and r['parse'] != 'NOT_RUN':
            for t in r.get('traces') or []:
                use.setdefault(t['cid'], set()).add((t['file_sha256'], t['key']))
    rd_sha = {r['trace']['cid']: (r['trace']['file_sha256'], r['trace']['key']) for r in by.values() if r['phase'] == 'OKUMA' and r.get('trace')}
    if any(len(v) > 1 or rd_sha.get(c) not in v for c, v in use.items()):
        problems.append('TRACE_REUSE_MISMATCH')
    for r in by.values():
        if r['phase'] == 'KARAR' and r['parse'] != 'NOT_RUN' and r['q_sha256'] != REF960['q_sha256'][r['lot']]:
            problems.append('QUESTION_SHA %s' % r['cell'])
        if r.get('parents_unchanged') is False:
            problems.append('PARENT_CHANGED %s' % r['cell'])
    # ---- okuma kolları
    reads = {}
    for p in READS:
        r = by.get(p['cell'])
        x = {'arm': p['arm'], 'unit': p['unit'], 'lot': p['lot'], 'cap': p['cap'], 'status': 'KOŞULMADI', 'why': None}
        if r and r['parse'] != 'NOT_RUN':
            x.update(status='TAMAM' if r.get('trace') else 'KESİK' if r['parse'] == 'TRUNCATED' else 'GEÇERSİZ', why=r.get('why'), tokens=r['n_new'], seconds=r['seconds'],
                     trace_rows=(r.get('trace') or {}).get('rows'), pos=(r.get('trace') or {}).get('pos'), final=r['final'][:600])
            if r.get('trace'):
                x['score'] = score_auto(p['unit'], p['lot'], r['final'], split_think(r['raw_text'])[0]) if p['arm'] == 'OTONOM' else score_report(p['unit'], p['lot'], r['final'])
        reads[p['cell']] = x
    # ---- referanslar
    cases = {}
    live = {}
    for c, u, lot in CASES:
        want = expected_value(u, lot)
        ref = REF960['cells'][c]
        rc = 'KESİK' if ref[1] == 'TRUNCATED' else 'DOĞRU' if ref[0] == want else 'YANLIŞ'
        row = {'case': c, 'unit': u, 'lot': lot, 'expected': want, 'ref_value': ref[0] or 'KESİK', 'ref_class': rc}
        for arm in ('NA', 'KSO', 'BUTUN', 'OTONOM'):
            p = next((d for d in DECS if d['case'] == c and d['arm'] == arm), None)
            r = by.get(p['cell']) if p else None
            row[arm] = {'planned': bool(p), 'class': cls(r, want) if p else None, 'value': (r or {}).get('value'), 'tokens': (r or {}).get('n_new'), 'seconds': (r or {}).get('seconds'),
                        'why': (r or {}).get('why'), 'final': ((r or {}).get('final') or '')[:120]}
            if arm == 'NA' and r and r['parse'] != 'NOT_RUN':
                live[c] = {'token_equal': r['out_sha256'] == ref[3], 'value_equal': r['value'] == ref[0] and r['parse'] == ref[1]}
        row['change'] = change_word(rc, row['KSO']['class'])
        cases[c] = row
    ten = {n: d == REF960['tensors'][n] for n, d in list(form.items()) + [('PRE', x) for x in pre] + [(k, sorted(v)[0]) for k, v in fused.items()]}
    ok_live = {c: (x['value_equal'] if sim else x['token_equal'] and x['value_equal']) for c, x in live.items()}
    refs = {'live': live, 'tensors_equal_960': None if sim else ten, 'complete': sorted(live) == ['01', '02'],
            'verified': sorted(live) == ['01', '02'] and all(ok_live.values()) and (sim or (all(ten.values()) and set(ten) == set(REF960['tensors']))),
            'versions_equal_960': None if sim else {k: (tech.get('versions') or {}).get(k) == v for k, v in REF960['versions'].items()}}
    for c in ('03', '04', '05', '06'):
        need = ('PRE', 'B1') if cases[c]['unit'] == 'B1' else ('PRE', 'A0', 'B' + cases[c]['unit'][-1], NA_OF[cases[c]['unit']])
        cases[c]['ref_valid'] = None if sim or not all(n in ten for n in need) else all(ten[n] for n in need)
    # ---- etiketler
    kso = [cases[c]['KSO']['class'] for c, _, _ in CASES]
    n_ok = kso.count('DOĞRU')
    harm = [c for c in cases if cases[c]['ref_class'] == 'DOĞRU' and cases[c]['KSO']['class'] in ('YANLIŞ', 'KESİK', 'GEÇERSİZ')]
    drift = [c for c, v in ok_live.items() if not v] + ([] if sim else ['tensör ' + n for n, v in ten.items() if not v])
    kr = {c: x for c, x in reads.items() if x['arm'] == 'KSO' and x.get('score')}
    read_bad = [c for c, x in kr.items() if not x['score']['read_ok']]
    action = [c for c, x in reads.items() if x['arm'] == 'KSO' and x.get('score') and x['score']['action']]
    diag = {d['unit']: score_diag((by.get('OKU|KSO|%s|L-90' % d['unit']) or {}).get('final'), by.get(d['cell'])) for d in DIAGS}
    missing = [d['cell'] for d in DECS if cls(by.get(d['cell']), '') == 'KOŞULMADI'] + [c for c, x in reads.items() if x['status'] == 'KOŞULMADI']
    trunc = [d['cell'] for d in DECS if cls(by.get(d['cell']), '') == 'KESİK'] + [c for c, x in reads.items() if x['status'] in ('KESİK', 'GEÇERSİZ')]
    wrong = [c for c in cases if cases[c]['KSO']['class'] in ('YANLIŞ', 'GEÇERSİZ')]
    r01 = ['OKU|KSO|A0|L-90', 'OKU|KSO|B1|L-90']
    transport = '01' in wrong and all(c in kr and kr[c]['score']['read_ok'] for c in r01) and 'NOT_READABLE' in diag.values()
    unresolved = [c for c in wrong if not (c == '01' and transport) and
                  all((reads['OKU|KSO|%s|%s' % (u, cases[c]['lot'])].get('score') or {}).get('read_ok') for u in (WORLD_SRC.get(cases[c]['unit']) or (cases[c]['unit'],)))]
    ctl = [cls(by.get(d['cell']), expected_value(d['unit'], d['lot'])) for d in DECS if d['arm'] in ('BUTUN', 'OTONOM')]
    flags = []
    if tech['status'] == 'TECHNICAL_STOP' or problems:
        flags.append('STOP')
    if harm:
        flags.append('HARM')
    if drift:
        flags.append('REFERENCE_DRIFT')
    if read_bad:
        flags.append('READ_FAIL')
    if transport:
        flags.append('TRANSPORT_FAIL')
    if unresolved:
        flags.append('UNRESOLVED')
    if missing or trunc or not refs['complete']:
        flags.append('INCOMPLETE')
    dar = not flags and n_ok == 6 and refs['verified'] and not action and all(c in ('DOĞRU', 'YANLIŞ') for c in ctl)
    if dar:
        flags.append('DAR_PILOT_PASS')
    if not flags:                                                    # 6/6 olsa bile raporda eylem önerisi veya geçersiz kontrol varsa başarı yazılmaz
        flags.append('UNRESOLVED')
    label = next(x for x in LADDER if x in flags)
    split = {}
    for c in ('01', '02'):                                           # BÜTÜN ile KSO: dal sayısı, token, iz uzunluğu, konum, süre farkı
        ds = {a: by.get(next(d['cell'] for d in DECS if d['case'] == c and d['arm'] == a)) for a in ('KSO', 'BUTUN')}
        if all(r and r['parse'] != 'NOT_RUN' for r in ds.values()):
            split[c] = {}
            for a, r in ds.items():
                rr = [by[READ_BY_TRACE[t['cid']]['cell']] for t in r['traces']]
                split[c][a] = {'branches': len(rr), 'read_tokens': sum(x['n_new'] for x in rr), 'read_s': round(sum(x['seconds'] for x in rr), 1), 'trace_rows': sum(t['rows'] for t in r['traces']),
                               'trace_pos': '%d-%d' % (r['traces'][0]['pos_new'][0], r['traces'][-1]['pos_new'][1]), 'decision_tokens': r['n_new'], 'decision_s': r['seconds']}
    b = [cases[c]['BUTUN']['class'] for c in ('01', '02')]
    k = [cases[c]['KSO']['class'] for c in ('01', '02')]
    if any(x in (None, 'KOŞULMADI', 'KESİK', 'GEÇERSİZ') for x in b + k):
        spec = 'SOURCE_LIMIT_NOT_TESTED'
    elif b.count('DOĞRU') >= k.count('DOĞRU'):
        spec = 'SOURCE_LIMIT_NOT_SPECIFIC'
    else:
        spec = 'SOURCE_LIMIT_DIFFERENCE_SEEN'
    # ---- maliyet (yeniden kullanılan iz yeni üretim sayılmaz)
    gen = [r for r in by.values() if r.get('n_new') is not None and r['parse'] != 'NOT_RUN']
    cost = {}
    for r in gen:
        a = cost.setdefault(r['phase'] + ':' + (r.get('arm') or 'TEKNİK'), {'n': 0, 'tokens': 0, 'seconds': 0.0})
        a['n'], a['tokens'], a['seconds'] = a['n'] + 1, a['tokens'] + r['n_new'], round(a['seconds'] + r['seconds'], 1)
    reuse = sum(max(0, sum(1 for r in by.values() if r['phase'] == 'KARAR' and r['parse'] != 'NOT_RUN' and any(t['cid'] == c for t in r.get('traces') or [])) - 1) for c in rd_sha)
    gains = {w: [c for c in cases if cases[c]['change'] == w] for w in ('doğru kalan', 'düzeltilen', 'kesikten kurtarılan', 'BOZULAN', 'yanlış kalan', 'yanlış (öncesi kesik)',
                                                                        'geçersiz', 'kesik', 'koşulmayan')}
    if drift and not sim:
        gains_note = 'Referans kayması var: tarihsel kazanç ilan edilmez.'
    else:
        gains_note = 'Kazanç/kayıp 960 kaydına göredir; 03-06 referansı canlı yinelenmedi.'
    v = {'LABEL': 'SIMULATION_ONLY' if sim else label, 'label_if_real': label if sim else None, 'flags': flags, 'kso_correct': '%d/6' % n_ok, 'source_limit': spec, 'harm': harm, 'drift': drift,
         'read_fail': read_bad, 'action_in_report': action, 'transport_fail': transport, 'unresolved': unresolved, 'not_run': missing, 'truncated': trunc,
         'integrity_problems': problems, 'gains': gains, 'gains_note': gains_note, 'stop_reason': tech.get('skip_reason') or (tech.get('stop') or {}).get('msg') or 'Plan tamamlandı.'}
    return {'verdict': v, 'cases': cases, 'reads': reads, 'diag': diag, 'references': refs, 'cost': cost, 'trace_reuse': reuse, 'whole_vs_split': split,
            'generated_tokens': sum(r['n_new'] for r in gen), 'generation_seconds': round(sum(r['seconds'] for r in gen), 1)}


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


def chat_messages(bodies, q, reading):
    """SAF: tarihsel kip = sistem + kullanıcı(MEMORY + QUESTION). Okuma kipi = sistem + kullanıcı(MEMORY) + sistem(okuma) + kullanıcı(istek)."""
    head = [{'role': 'system', 'content': SYSTEM_TEXT}]
    if reading:
        return head + [{'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies)}, {'role': 'system', 'content': READ_SYSTEM}, {'role': 'user', 'content': q}]
    return head + [{'role': 'user', 'content': 'MEMORY:\n' + ''.join(bodies) + 'QUESTION: ' + q}]


READ_TURN = '<|im_end|>\n<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n'


def read_turn_check(tmpls):
    """SAF: okuma turu tarihsel PRE'yi değiştirmez ve gerçek sohbet şablonunun ürettiği metin beklenen tur dizisidir"""
    on = tmpls['READ_ON'].suffix('Q?')
    d = {'same_prefix': tmpls['READ_ON'].pre == tmpls['ON'].pre == tmpls['READ_OFF'].pre, 'turns': on == READ_TURN % (READ_SYSTEM, 'Q?'),
         'off_tail': tmpls['READ_OFF'].suffix('Q?') == on + '<think>\n\n</think>\n\n', 'protocol': READ_PROTOCOL}
    d['pass'] = d['same_prefix'] and d['turns'] and d['off_tail']
    return d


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
    status('küçük model dosyaları indiriliyor / doğrulanıyor')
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

    def mk(thinking, reading=False):
        def render(bodies, q):
            return tok.apply_chat_template(chat_messages(bodies, q, reading), tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return render
    tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True)), 'READ_ON': TemplateABI(mk(True, True)), 'READ_OFF': TemplateABI(mk(False, True))}
    rt = read_turn_check(tmpls)
    gate('G0_READ_TURN_TEMPLATE', rt['pass'], **rt)
    if not rt['pass']:
        stop('READ_TURN_TEMPLATE (sohbet şablonu ikinci sistem turunu beklenen biçimde kurmadı)')
    tm = template_modes_check(tmpls)
    gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
    if not tm['pass']:
        stop('THINKING_API (enable_thinking OFF/ON şablonları beklenen biçimde ayrışmıyor) %s' % {k: v for k, v in tm.items() if v is False})
    facts['tokenizer'] = {'class': type(tok).__name__, 'vocab': len(tok), 'snapshot': local.name}
    return tok, local, sib, stop_ids, tmpls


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
                say('Kurulum başladı: %s' % spec)
                status('paket kurulumu %s' % spec)
                rc = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', spec], capture_output=True, text=True)
                installs.append({'package': spec, 'rc': rc.returncode, 'tail': rc.stdout[-300:] + rc.stderr[-300:]})
                if rc.returncode != 0:
                    stop('PIP_INSTALL_FAILED %s | %s' % (spec, (rc.stderr or rc.stdout)[-200:]))
                say('Kurulum tamam: %s' % spec)
        status('kütüphaneler yükleniyor')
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
        try:
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False, local_files_only=True)
            cached = self._shards_present()
        except Exception:
            cached = False
        say('Model önbellekte bulundu.' if cached else 'Model ağırlıkları indiriliyor (~16 GB).')
        status('model ağırlıkları hazırlanıyor')
        t0 = time.perf_counter()
        local = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=SMALL_FILES + ['*.safetensors'], token=False))
        R.facts['download_s'] = round(time.perf_counter() - t0, 1)
        if local != self.local:
            stop('SNAPSHOT_DIR_CHANGED')
        idx = json.loads((local / 'model.safetensors.index.json').read_text())
        shards = sorted(set(idx['weight_map'].values()))
        full = CFG['hash_weight_shards'] and R.full_hash
        status('ağırlık dosyaları doğrulanıyor')
        t0 = time.perf_counter()
        files, bad = verify_files(local, self.sib, shards, hash_lfs=full)   # tam hash yalnız ilk süreçte; sonrakiler dosya kimliğini karşılaştırır
        R.facts['hash_s'] = round(time.perf_counter() - t0, 1)
        R.facts['weight_files'] = files
        R.facts['weight_bytes'] = sum(f['size'] for f in files.values())
        R.gate('G0_WEIGHTS_PINNED', not bad and set(shards) <= set(files), shards=len(shards), bad=bad, bytes=R.facts['weight_bytes'], hash_s=R.facts['hash_s'])
        if bad or not set(shards) <= set(files):
            stop('WEIGHT_FILES %s' % bad)
        say('Ağırlık dosyaları doğrulandı (%s).' % ('tam sha256' if full else 'boyut + dosya kimliği'))
        status('ağırlıklar GPU belleğine yükleniyor')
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
                  'context': int(c.max_position_embeddings) >= CFG['max_context'],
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
        say('Ağırlıklar yüklendi, GPU hazır: %.0f s, boş VRAM %.1f GiB.' % (R.facts['load_s'], free_gib))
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

    def _greedy(self, mem, logits, max_new=None, cap=None):
        """doğal greedy. cap verilirse AYNI ileri geçişin katman CUT çıkışı (H3) listeye eklenir; hesap, seçim ve sıra değişmez."""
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
            logits = self._ingest(mem, [nxt], want_logits=True, cut_rows=cap)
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

    def _shards_present(self):
        idx = json.loads((self.local / 'model.safetensors.index.json').read_text())
        return all((self.local / f).is_file() for f in set(idx['weight_map'].values()))

    # ---------------------------------------------------------------- 961: doğal okuma izi (yakalama) ve küçük iz adaptörü
    def read_tm(self, loaded, suffix_ids, max_new, think_end, capture=True):
        """call_tm ile aynı takma ve aynı greedy; tek ek: üretilen tokenların katman CUT çıkışı kopyalanır. İz satırları üretim belleğinin
        kendi satırlarıdır (K/V 0..CUT + H(CUT) + gerçek konum). Metin çözülüp yeniden kodlanmaz."""
        import numpy as np
        t = self.t
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            logits = self._ingest(mem, suffix_ids, want_logits=True)
            n0, p0 = mem.length, mem.next_pos
            cap = [] if capture else None
            res = {'n_prompt': n0, 'logits': logits.cpu().numpy()}
            res['out_ids'], res['terminated'] = self._greedy(mem, logits, max_new, cap=cap)
            out = res['out_ids']
            res['ingested'] = mem.length - n0
            if res['ingested'] != len(out) - (0 if res['terminated'] else 1):
                stop('CAPTURE_ROW_COUNT %d %d' % (res['ingested'], len(out)))
            span, why = trace_span(out, res['terminated'], think_end)
            res['trace'], res['trace_why'] = None, why
            if capture and span:
                a, b = span
                if len(cap) != len(out):
                    stop('CAPTURE_H_ROWS %d %d' % (len(cap), len(out)))
                T = {'h': t.cat(cap[a:b], dim=1).cpu().numpy()}
                for i in range(self.cut + 1):
                    T['k%d' % i] = mem.k[i][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy()
                    T['v%d' % i] = mem.v[i][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy()
                T['pos'] = np.arange(p0 + a, p0 + b, dtype=np.int32).reshape(1, -1)
                nx = self.cut + 1
                up = (mem.k[nx][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy(), mem.v[nx][:, :, n0 + a:n0 + b, :].contiguous().cpu().numpy())
                res['trace'], res['rows_check'] = T, self._row_check(T, out[a:b], up)
            del mem
        t.cuda.empty_cache()
        return res

    def _row_check(self, T, ids, up):
        """satır sahipliği: katman 0 K/V yalnız (token, konum) işlevidir -> seçilen tokenın gömmesinden yeniden hesaplanıp karşılaştırılır; katman
        CUT+1 K/V yalnız H(CUT) satırının işlevidir -> H3 satırı üretimdeki kendi K/V satırıyla karşılaştırılır. Bir satır kaydırma büyük fark vermelidir."""
        import numpy as np
        t = self.t
        pos = t.tensor([int(x) for x in T['pos'][0]], device=self.dev)

        def kv(i, h):
            m = TorchEngine.Memory(self.NL)
            self._layer(i, h, m, pos, None, self.rot(h, pos.view(1, -1)))       # K/V dikkat maskesinden bağımsızdır
            return m.k[i].cpu().numpy().astype(np.float64), m.v[i].cpu().numpy().astype(np.float64)
        rel = lambda x, y: float(np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-12))
        k0, v0 = kv(0, self.embed(t.tensor([list(ids)], dtype=t.long, device=self.dev)))
        ku, vu = kv(self.cut + 1, t.from_numpy(T['h']).to(self.dev))
        c = [(k0, T['k0'].astype(np.float64)), (v0, T['v0'].astype(np.float64)), (ku, up[0].astype(np.float64)), (vu, up[1].astype(np.float64))]
        d = {'rows': len(ids), 'token_rel': max(rel(*c[0]), rel(*c[1])), 'h3_rel': max(rel(*c[2]), rel(*c[3])),
             'first_rel': max(rel(x[:, :, :1], y[:, :, :1]) for x, y in c), 'last_rel': max(rel(x[:, :, -1:], y[:, :, -1:]) for x, y in c), 'shift_rel': None}
        if len(ids) > 1:
            d['shift_rel'] = min(rel(c[1][0][:, :, 1:], c[1][1][:, :, :-1]), rel(c[3][0][:, :, 1:], c[3][1][:, :, :-1]))
        return d

    def rephase_trace(self, TR, new_pos):
        """iz için ayrı sürüm: yalnız katman 0..CUT K; int32 eski/yeni konum; gerçek bağlam tavanı. Formül rephase_tm ile aynıdır."""
        import numpy as np
        t = self.t
        n = int(TR['pos'].shape[1])
        check_trace_pos(TR['pos'], n)
        new_a = np.asarray(new_pos, dtype=np.int32).reshape(1, -1)
        check_trace_pos(new_a, n)
        out = {}
        with t.inference_mode():
            dummy = t.zeros((1, n, self.H), dtype=t.float32, device=self.dev)
            co, so = self.rot(dummy, t.tensor(TR['pos'][0].astype(np.int64), device=self.dev).view(1, -1))
            cn, sn = self.rot(dummy, t.tensor(new_a[0].astype(np.int64), device=self.dev).view(1, -1))
            co, so, cn, sn = [x.unsqueeze(1).float() for x in (co, so, cn, sn)]
            rh = lambda x: t.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
            for i in range(self.cut + 1):
                k = t.from_numpy(TR['k%d' % i]).to(self.dev).float()
                un = k * co - rh(k) * so
                out['k%d' % i] = (un * cn + rh(un) * sn).to(t.float16).cpu().numpy()
        out['pos'] = new_a
        return out

    def fuse_trace(self, loaded, TR, new_pos):
        """İZ ADAPTÖRÜ: 0..CUT K yeniden fazlanır, V aynen; CUT+1..son katman izin H3 satırlarından, önceki fiziksel satırlara bakarak (NA yolu)
        yeniden hesaplanır. İzde bulunmayan üst katman, sur veya org alanı uydurulmaz. Dönüş: yalnız iz satırları + int32 konum."""
        t = self.t
        R = self.rephase_trace(TR, new_pos)
        m = int(TR['pos'].shape[1])
        with t.inference_mode():
            mem = TorchEngine.Memory(self.NL)
            self._mount_tm(mem, loaded)
            n0, p0 = mem.length, mem.next_pos
            if [int(x) for x in R['pos'][0]] != list(range(p0, p0 + m)):
                stop('TRACE_NEW_POSITIONS %d' % p0)
            self._guard(n0 + m)
            for i in range(self.cut + 1):
                mem.update(t.from_numpy(R['k%d' % i]).to(self.dev), t.from_numpy(TR['v%d' % i]).to(self.dev), i)
            h_all = t.from_numpy(TR['h']).to(self.dev)
            self.stats['mount_recompute_tokens'] += m
            for st in range(0, m, self.chunk):
                q = min(self.chunk, m - st)
                pos = t.arange(p0 + st, p0 + st + q, device=self.dev)
                hc = h_all[:, st:st + q, :]
                pe, mask = self.rot(hc, pos.view(1, -1)), self._mask(n0 + st, q)
                for i in range(self.cut + 1, self.NL):
                    hc = self._layer(i, hc, mem, pos, mask, pe)
                if not bool(t.isfinite(hc).all()):
                    stop('TRACE_NONFINITE')
            out = {'pos': R['pos']}
            for i in range(self.NL):
                if mem.get_seq_length(i) != n0 + m:
                    stop('TRACE_LAYER_LENGTHS %d' % i)
                out['k%d' % i] = mem.k[i][:, :, n0:, :].contiguous().cpu().numpy()
                out['v%d' % i] = mem.v[i][:, :, n0:, :].contiguous().cpu().numpy()
            del mem
        t.cuda.empty_cache()
        return out

    def end_report(self):
        t = self.t
        return {'peak_alloc_gib': round(t.cuda.max_memory_allocated() / 2 ** 30, 3), 'peak_reserved_gib': round(t.cuda.max_memory_reserved() / 2 ** 30, 3),
                'fp16_max_abs': max(self.fp16_max), 'fp16_headroom': max(self.fp16_max) / 65504.0,
                'fp16_worst_layer': self.fp16_max.index(max(self.fp16_max)), 'weights_unchanged': self.weight_sentinel() == self.sentinel0,
                'frozen': (not self.model.training) and all(not p.requires_grad for p in self.model.parameters()), 'forward_stats': dict(self.stats)}


# ============================================================================================================== CPU benzetim motoru (yalnız sınama; GPU sonucu değildir)
class SimTok:
    VARIANTS = {'rparen_nl': r'<\|[a-z_]+\|>|</?think>|\)\n|[A-Za-z_]+|\d|\s|.', 'cross_boundary': r'<\|[a-z_]+\|>|</?think>|:\nRECORD|\)\n|[A-Za-z_]+|\d|\s|.'}

    def __init__(self, variant='rparen_nl'):
        self.pat, self.frozen = re.compile(self.VARIANTS[variant], flags=re.S), False
        self.v, self.inv = {'<|im_end|>': 1, '<|endoftext|>': 2}, {1: '<|im_end|>', 2: '<|endoftext|>'}

    def _id(self, tkn):
        if tkn not in self.v:
            i = len(self.v) + 10
            if i >= 4000 or self.frozen:
                stop('SIM_VOCAB %r' % tkn)
            self.v[tkn], self.inv[i] = i, tkn
        return self.v[tkn]

    def enc(self, s):
        return [self._id(x) for x in self.pat.findall(s)]

    def dec(self, ids):
        return ''.join(self.inv.get(int(i), '?') for i in ids)


SIM_POLICIES = ('IDEAL', 'EQUAL', 'WRONG01', 'HARM02', 'LEAK_B1', 'READ_TRUNC', 'TRUNC04', 'DRIFT', 'DIAG_FAIL', 'FALSE_NONE', 'ACTION', 'BADFORMAT', 'AUTO_WRONG')
_REC_RE = re.compile(r'RECORD \(episode (E\d+)\): device (DEV-\d+) of lot (L-\d+)\. Command: PRESS\(SWITCH=([A-D])\)\. Result: (WORKED|FAILED)\.')
_REP_RE = re.compile(r'RECORD EPISODE=(E\d+) DEVICE=(DEV-\d+) LOT=(L-\d+) SWITCH=([A-D]) RESULT=(WORKED|FAILED)')
SIM_LOOP = 'loop '
SIM_WORDS = ('<think>\nWhich records of this lot does MEMORY hold? I need to check.\n</think>\n\nRECORD EPISODE=E DEVICE=DEV-1234567890 LOT=L- SWITCH=A B C D RESULT=WORKED FAILED '
             'NONE Press switch D. FINAL: PRESS(SWITCH=A) TEST(SWITCHES) <answer> garbled loop Evidence found: ' + ' '.join('E%d' % i for i in range(1, 11)))


class SimEngine:
    """'Model' kayıtları yalnız takılan sayısal satırlardan (k0 kanalındaki kimlikler) okur; politika yalnız sınama davranışıdır."""
    mode = 'SIMULATION'

    def __init__(self, R, policy='IDEAL', plant=None, tok_variant='rparen_nl', sim_seconds=None):
        import numpy as np
        if policy not in SIM_POLICIES:
            stop('SIM_POLICY %s' % policy)
        self.np, self.R, self.policy, self.plant, self.tok_variant, self.sim_seconds = np, R, policy, plant, tok_variant, sim_seconds
        self.stats = {'tokens_through_model': 0, 'decode_steps': 0, 'mount_recompute_tokens': 0, 'prefill_calls': 0}

    def load_tokenizer(self):
        self.tok, self.max_new, self.stop_ids = SimTok(self.tok_variant), CFG['max_new'], [1, 2]

        def mk(thinking, reading=False):
            def render(bodies, q):
                s = ''.join('<|im_start|>%s\n%s<|im_end|>\n' % (m['role'], m['content']) for m in chat_messages(bodies, q, reading))
                return s + '<|im_start|>assistant\n' + ('' if thinking else '<think>\n\n</think>\n\n')
            return render
        self.tmpls = {'OFF': TemplateABI(mk(False)), 'ON': TemplateABI(mk(True)), 'READ_ON': TemplateABI(mk(True, True)), 'READ_OFF': TemplateABI(mk(False, True))}
        rt, tm = read_turn_check(self.tmpls), template_modes_check(self.tmpls)
        self.R.gate('G0_READ_TURN_TEMPLATE', rt['pass'], **rt)
        self.R.gate('G0_THINKING_MODES_DISTINCT', tm['pass'], **tm)
        self.tok.enc(SIM_WORDS)
        for n in SOURCES:
            source_ids(self.tok.enc, n)

    def load_weights(self):
        self.NL, self.H, self.KVH, self.HD, self.QH, self.cut, self.chunk = 8, 32, 2, 4, 4, 3, 64
        self.tok.frozen = True
        if self.plant == 'noise':                       # yalnız sınama: kütüphane gürültüsü ve tekrarlanan uyarı
            for i in range(120):
                sys.stderr.write('Loading checkpoint shards: %d%%|####| %d/120\r' % (i, i))
            for i in range(40):
                print('/usr/lib/python3/site-packages/foo.py:12: UserWarning: cache layout is deprecated (call %d)' % i)
            print('Collecting bitsandbytes==0.51.0\n  Downloading wheel (60 MB)')
            sys.stderr.flush()

    def enc(self, s):
        return self.tok.enc(s)

    def dec(self, ids):
        return self.tok.dec(ids)

    def _tm_ids(self, loaded):
        np = self.np
        tm_check(loaded)
        ids = []
        for meta, T in loaded:
            ids += [int(x) for x in T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)]
        return ids, int(loaded[-1][1]['pos'][0][-1]) + 1

    def _kv(self, prev, ids, p0):
        np = self.np
        a, n, T = np.asarray(ids, dtype=np.int64), len(ids), {}
        for i in range(self.NL):
            k = np.zeros((1, self.KVH, n, self.HD), dtype=np.float16)
            k[0, 0, :, 0], k[0, 0, :, 1], k[0, 1, :, 0] = a // 64, a % 64, np.arange(p0, p0 + n) % 997
            v = (k * np.float16(0.5)).astype(np.float16)
            v[0, 1, :, 0] = 0
            if i > self.cut:
                v[0, 1, :, 1] = np.float16((sum(prev) % 97) / 97.0)
            T['k%d' % i], T['v%d' % i] = k, v
        return T

    def _h(self, ids):
        np = self.np
        a, h = np.asarray(ids, dtype=np.int64), np.zeros((1, len(ids), self.H), dtype=np.float16)
        h[0, :, 0], h[0, :, 1] = a // 64, a % 64
        return h

    def perceive_tm(self, loaded, ids, org, start_pos=None, want_h3=False):
        np = self.np
        prev, p0 = self._tm_ids(loaded) if loaded else ([], int(start_pos or 0))
        ids, n = list(ids), len(ids)
        self.stats['tokens_through_model'] += n
        T = self._kv(prev, ids, p0)
        if self.plant == 'perturb_pre' and self.R.role == 'OLUSUM_B' and not loaded and p0 == 0:
            T['v0'][0, 1, 0, 3] = np.float16(0.25)
        if want_h3:
            T['h'] = self._h(ids)
        T['pos'], T['sur'] = np.arange(p0, p0 + n, dtype=np.float16).reshape(1, -1), np.full((1, n), 0.5, dtype=np.float16)
        T['org'] = np.asarray(org if isinstance(org, (list, tuple)) else [org] * n, dtype=np.float16).reshape(1, -1)
        return T

    def _rk(self, T, new, layers):
        out = {}
        for i in layers:
            k = T['k%d' % i].copy()
            k[0, 1, :, 0] = self.np.asarray(new, dtype=self.np.int64) % 997
            out['k%d' % i] = k
        return out

    def rephase_tm(self, T, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int64)
        if new.max() >= 2048 or not np.all(np.diff(new) > 0):
            stop('REPHASE_POSITIONS')
        return dict(T, **self._rk(T, new, range(self.NL)), pos=new.astype(np.float16).reshape(1, -1))

    def rephase_trace(self, TR, new_pos):
        np = self.np
        new = np.asarray(new_pos, dtype=np.int32).reshape(1, -1)
        check_trace_pos(TR['pos'], TR['pos'].shape[1])
        check_trace_pos(new, TR['pos'].shape[1])
        return dict(self._rk(TR, new[0], range(self.cut + 1)), pos=new)

    def _upper(self, prev, ids, p0):
        U = self._kv(prev, ids, p0)
        return {k: v for k, v in U.items() if int(k[1:]) > self.cut}

    def fuse_native(self, loaded, TB, new_pos):
        prev, p0 = self._tm_ids(loaded)
        if 'h' not in TB or p0 != int(new_pos[0]):
            stop('NA_INPUT')
        R = self.rephase_tm({k: v for k, v in TB.items() if k != 'h'}, new_pos)
        a = TB['h'][0].astype(self.np.int64)
        R.update(self._upper(prev, list(a[:, 0] * 64 + a[:, 1]), p0))
        self.stats['mount_recompute_tokens'] += int(TB['pos'].shape[1])
        return R

    def fuse_trace(self, loaded, TR, new_pos):
        prev, p0 = self._tm_ids(loaded)
        R = self.rephase_trace(TR, new_pos)
        if int(R['pos'][0][0]) != p0:
            stop('TRACE_NEW_POSITIONS %d' % p0)
        a = TR['h'][0].astype(self.np.int64)
        R.update({'v%d' % i: TR['v%d' % i] for i in range(self.cut + 1)})
        R.update(self._upper(prev, list(a[:, 0] * 64 + a[:, 1]), p0))
        return R

    def _logits(self, text):
        return self.np.frombuffer(hashlib.sha256(text.encode()).digest() * 2, dtype=self.np.uint8).astype(self.np.float32)

    def _run(self, ids, max_new):
        full = self.enc(self._reply(self.dec(ids)))
        self.stats['decode_steps'] += min(len(full), max_new)
        return full[:max_new], len(full) < max_new

    def call_tm(self, loaded, suffix_ids, generate=True, lens_ids=(), want_logits=False, max_new=None):
        ids = self._tm_ids(loaded)[0] + list(suffix_ids)
        res = {'n_prompt': len(ids), 'logits': self._logits(self.dec(ids))}
        if generate:
            res['out_ids'], res['terminated'] = self._run(ids, self.max_new if max_new is None else max_new)
        return res

    def native_call(self, segments, suffix_ids, lens_ids=(), max_new=None):
        ids = [i for s in segments for i in s] + list(suffix_ids)
        out, term = self._run(ids, max_new or self.max_new)
        return {'n_prompt': len(ids), 'logits': self._logits(self.dec(ids)), 'out_ids': out, 'terminated': term}

    def read_tm(self, loaded, suffix_ids, max_new, think_end, capture=True):
        np = self.np
        ids, p = self._tm_ids(loaded)
        r = self.call_tm(loaded, suffix_ids, max_new=max_new)
        span, why = trace_span(r['out_ids'], r['terminated'], think_end)
        r['trace'], r['trace_why'], r['ingested'] = None, why, len(r['out_ids']) - (0 if r['terminated'] else 1)
        if capture and span:
            a, b = span
            out, p0 = r['out_ids'], p + len(suffix_ids)
            s = 1 if self.plant == 'shift_rows' else 0                # yalnız sınama: satırlar bir token kaymış
            seg = out[a - s:b - s]
            K = self._kv(ids, seg, p0 + a)
            T = {k: v for k, v in K.items() if int(k[1:]) <= self.cut}
            T['h'], T['pos'] = self._h(seg), np.arange(p0 + a, p0 + b, dtype=np.int32).reshape(1, -1)
            got = [int(x) for x in T['k0'][0, 0, :, 0].astype(np.int64) * 64 + T['k0'][0, 0, :, 1].astype(np.int64)]
            bad = float(got != out[a:b])
            r['trace'] = T
            r['rows_check'] = {'rows': b - a, 'token_rel': bad, 'h3_rel': bad, 'first_rel': bad, 'last_rel': bad, 'shift_rel': 1.0 if b - a > 1 else None}
        return r

    # ---- sahte davranış
    def _reply(self, text):
        P = self.policy
        on = not text.endswith('<think>\n\n</think>\n\n')
        wrap = lambda s: ('<think>\nWhich records of this lot does MEMORY hold? I need to check.\n</think>\n\n' + s) if on else s
        mem = text.split('MEMORY:\n', 1)[1].split('QUESTION: ' if READ_SYSTEM not in text else '<|im_end|>', 1)[0]
        recs, reps = _REC_RE.findall(mem), _REP_RE.findall(mem)
        fmt = lambda rs: '\n'.join('RECORD EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s' % r for r in rs) or 'NONE'
        if READ_SYSTEM in text:
            q = text.rsplit('<|im_start|>user\n', 1)[1]
            if q.startswith(DIAG_TEXT):
                return wrap('garbled' if P == 'DIAG_FAIL' else fmt(reps))
            lot = re.search(r'lot (L-\d+)', q).group(1)
            whole, isB1 = any(r[0] == 'E1' for r in recs) and any(r[0] == 'E6' for r in recs), any(r[0] == 'E7' and r[3] == 'A' for r in recs)
            auto = 'research question' in q
            rs = [r for r in recs if r[2] == lot]
            if P == 'READ_TRUNC' and isB1 and not whole and lot == 'L-90' and not auto:
                return '<think>\n' + SIM_LOOP * 3000
            if (P == 'LEAK_B1' and isB1 and not whole and lot == 'L-90' and not auto) or (whole and isB1 and P != 'EQUAL'):
                rs = rs + [(e, d, lot, s, r) for e, d, l, s, r in recs if l == 'L-91']
            if P == 'FALSE_NONE' and lot == TARGET and not isB1:
                rs = []
            return wrap(('Evidence found: ' if auto and rs else '') + fmt(rs) + ('\nPress switch D.' if P == 'ACTION' and rs and not auto else ''))
        q = text.split('QUESTION: ', 1)[1]
        if q.startswith(CHECK_Q):
            return 'NONE'
        lot = re.search(r'of lot (L-\d+)', q).group(1)
        w01 = any(r[0] == 'E7' and r[3] == 'A' for r in recs)
        tr = mem[mem.rindex('Result: ') + 8:].split('\n', 1)[1] if recs else mem
        if not tr.strip():                                            # izsiz: 960 örüntüsü (W01 L-90 yanlış TEST)
            v = TEST_CMD if lot == 'L-90' and w01 != (P == 'DRIFT') else self._decide(recs, lot)
        else:
            v = self._decide(reps, lot)
            if lot == 'L-90' and ((P in ('WRONG01', 'DIAG_FAIL') and w01) or (P == 'HARM02' and not w01) or (P == 'AUTO_WRONG' and 'Evidence' in tr)):
                v = TEST_CMD
            if P == 'BADFORMAT' and w01 and lot == 'L-90':
                v = 'FINAL: ' + v
            if P == 'TRUNC04' and lot == 'L-91':
                return '<think>\n' + SIM_LOOP * 3000
        return wrap(v)

    def _decide(self, recs, lot):
        c = set(SWITCHES)
        for _, _, l, s, r in recs:
            if l == lot:
                c = c & {s} if r == 'WORKED' else c - {s}
        return 'PRESS(SWITCH=%s)' % sorted(c)[0] if len(c) == 1 else TEST_CMD

    def end_report(self):
        return {'peak_alloc_gib': 0.0, 'weights_unchanged': True, 'frozen': True, 'simulation': True, 'forward_stats': dict(self.stats)}


# ============================================================================================================== durağan yalıtım denetimi
DECISION_PATH = ('render_decide', 'read_question', 'chat_messages', 'parse_output', 'split_think', 'trace_span', 'trace_key', 'tm_check', '_ingest', '_greedy', 'call_tm', 'read_tm',
                 '_mount_tm', 'fuse_native', 'fuse_trace', 'rephase_tm', 'rephase_trace', 'perceive_tm', '_gen', 'run_reads', 'run_decisions', '_mount', '_load', '_with_traces',
                 'form_sources', 'build_fusions', 'source_lines', 'source_ids', 'record_text', '_row_check', '_open_traces')
FORBIDDEN_ON_PATH = {'evaluate', 'gate_decision', 'SimEngine', '_reply', 'RULES', 'LADDER', 'expected_value', 'truth_records', 'score_report', 'score_auto', 'score_diag', 'cls',
                     'REF960', 'build_protocol', 'structure_check', 'pick_rows', 'change_word', 'CASES'}


def isolation_check(src):
    """üretim yolu ve bütün TorchEngine: beklenen cevap, referans, puanlayıcı adlarına dokunamaz"""
    bad, seen = [], set()

    def names(node):
        for x in ast.walk(node):
            nm = x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else x.arg if isinstance(x, ast.arg) else \
                x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else None
            if nm in FORBIDDEN_ON_PATH:
                yield nm

    def visit(node, owner):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                if ch.name in ('SimEngine', 'SimTok', 'NT'):
                    continue
                if ch.name == 'TorchEngine':
                    bad.extend(('TorchEngine', n) for n in names(ch))
                visit(ch, ch.name)
            elif isinstance(ch, ast.FunctionDef):
                if ch.name in DECISION_PATH:
                    seen.add(ch.name)
                    bad.extend((ch.name, n) for n in names(ch))
                visit(ch, owner)
    visit(ast.parse(src), None)
    return {'ok': not bad and set(DECISION_PATH) <= seen, 'violations': bad, 'missing': sorted(set(DECISION_PATH) - seen)}


# ============================================================================================================== alt süreç (her aşama = ayrı işletim sistemi süreci = ayrı model yüklemesi)
JOBS = [c for s in STAGES for c in s['reads'] + s['decs']]
GATE_TR = {'S_SOURCE': 'kaynak sha', 'S_INPUTS': 'girdi izin listesi', 'S_FS_GUARD': 'dosya erişim kilidi', 'G0_GPU_T4': 'T4', 'G0_VERSIONS': 'sürümler', 'G0_HUB_ANONYMOUS_ACCESS': 'anonim erişim',
           'G0_REVISION': 'model revizyonu', 'G0_TOKENIZER_FILES_PINNED': 'tokenizer dosyaları', 'G0_STOP_IDS': 'durma tokenları', 'G0_READ_TURN_TEMPLATE': 'okuma turu',
           'G0_THINKING_MODES_DISTINCT': 'düşünme kipleri', 'G0_TOKEN_AUDIT': 'token sınırları', 'G0_WEIGHTS_PINNED': 'ağırlık dosyaları', 'G0_MODEL_ABI': 'model yapısı (36 katman, NF4, FP16)',
           'G0_VRAM_AFTER_LOAD': 'boş VRAM', 'G_BANK_VERIFIED': 'ebeveyn özetleri', 'G_CROSS_SESSION_FINGERPRINTS': 'süreçler arası parmak izi', 'G_MOUNT_EQUALS_LIVE': 'takılı = canlı',
           'G_CAPTURE_NEUTRAL': 'yakalama açık = kapalı', 'G_ROPE_REPHASE': 'konum dönüşümü', 'G_ROPE_ABOVE_2048': '2048 üstü konum', 'G_TRACE_ADAPTER_EQUALS_NA': 'iz adaptörü = NA',
           'G_NA_LOWER_EQUALS': 'NA alt katman', 'G_TRACE_ROWS': 'iz satırı-token sahipliği', 'G_TRACES_VERIFIED': 'iz dosyaları (int32 konum, özet, kimlik)', 'G_PARENTS_UNCHANGED': 'ebeveyn değişmedi',
           'END_FROZEN_AND_VRAM': 'ağırlık donuk ve VRAM sınırda'}


def fs_guard(run_dir, allowed):
    """bu süreç koşu klasöründe yalnız kendi girdi/çıktı dizinini ve çalıştırılan kaynağı açabilir (ham kayıt, log, başka kol, protokol kapalı)"""
    root, ok = os.path.realpath(run_dir) + os.sep, tuple(os.path.realpath(a) for a in allowed)

    def hook(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.realpath(os.fsdecode(args[0]))
            if p.startswith(root) and not any(p == a or p.startswith(a + os.sep) for a in ok):
                raise PermissionError('FS_GUARD %s' % os.path.relpath(p, root))
    sys.addaudithook(hook)


class RawLog:
    """satır başına özet zinciri: yarıda kesilen süreçten yalnız doğrulanan satırlar alınır"""

    def __init__(self, path):
        self.fh, self.prev, self.rows = open(path, 'x', encoding='utf-8'), None, []

    def add(self, row):
        row = jnorm(dict(row, rid=len(self.rows), prev=self.prev))
        row['rsha'] = self.prev = jsha(row)
        self.fh.write(cjson(row) + '\n')
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.rows.append(row)
        return row

    @staticmethod
    def read(path, partial=False):
        rows, prev = [], None
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                if partial:
                    break
                stop('RAW_JSON %s' % path)
            if r.get('prev') != prev or r.get('rid') != len(rows) or jsha({k: v for k, v in r.items() if k != 'rsha'}) != r.get('rsha'):
                stop('RAW_CHAIN %s' % Path(path).parent.name)
            prev = r['rsha']
            rows.append(r)
        return rows


class Session:
    def __init__(self, n, mode, sess_dir, io_dir, src_text, factory, opt):
        self.st, self.session, self.mode, self.opt = STAGE[int(n)], int(n), mode, opt
        self.role, self.full_hash, self.plant = self.st['role'], bool(opt.get('first')), opt.get('plant')
        self.dir, self.io = Path(sess_dir), Path(io_dir)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.src_text, self.factory = src_text, factory
        self.ledger, self.log = Ledger(self.dir / 'events.jsonl'), RawLog(self.dir / 'raw.jsonl')
        self.gates, self.facts, self.passed = {}, {'pid': os.getpid(), 'session': self.session, 'role': self.role}, []
        self.t0, self.t_loaded, self.gen_s, self.where = time.time(), None, 0.0, 'başlangıç'
        self.status, self.stop_info, self.outs, self.store_in = 'RUNNING', None, None, None

    def gate(self, gname, passed, **detail):
        name = gname
        prev = self.gates.get(name)
        self.gates[name] = {'ok': bool(passed) and (prev is None or prev['ok']), 'detail': jnorm(detail), 'runs': (prev or {}).get('runs', 0) + 1}
        self.ledger.emit('GATE', name=name, passed=bool(passed), detail=jnorm(detail))
        if passed and prev is None:
            self.passed.append(name)
        elif not passed:
            say('  KONTROL BAŞARISIZ: %s (%s)' % (GATE_TR.get(name, name), name))
        return passed

    def flush_gates(self):
        if self.passed:
            say('  Kontroller PASS (%d): %s' % (len(self.passed), ', '.join(GATE_TR.get(g, g) for g in self.passed)))
            self.passed = []

    def run(self):
        try:
            self._run()
            self.status = 'COMPLETE'
        except BaseException as e:
            kind = e.kind if isinstance(e, Stop) else 'INTERRUPT' if isinstance(e, KeyboardInterrupt) else 'EXCEPTION'
            line, fn, fname = error_site(e.__traceback__)
            msg = e.msg if isinstance(e, Stop) else '%s: %s' % (type(e).__name__, str(e)[:300])
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': kind, 'msg': msg, 'where': self.where, 'file': fname, 'line': line, 'function': fn}
            self.flush_gates()
            say('  HATA: %s' % msg)
            say('    aşama: %s | hücre: %s' % (ROLE_TR[self.role], self.where))
            say('    dosya: %s satır %s (%s)' % (fname, line, fn))
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.flush_gates()
        self.log.fh.close()
        self.ledger.emit('END', status=self.status, rows=len(self.log.rows))
        self.ledger.close()
        er = self.facts.get('engine_end') or {}
        self.facts['cost'] = {'elapsed_s': round(time.time() - self.t0, 1), 'generation_s': round(self.gen_s, 1), 'download_s': self.facts.get('download_s'), 'hash_s': self.facts.get('hash_s'),
                              'load_s': self.facts.get('load_s'), 'vram_peak_alloc_gib': er.get('peak_alloc_gib')}
        write_new(self.dir / 'technical.json', json.dumps(jnorm({'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'session': self.session, 'gates': self.gates, 'facts': self.facts,
                                                                 'raw_sha256': jsha(self.log.rows), 'raw_rows': len(self.log.rows)}), indent=1, sort_keys=True, ensure_ascii=False))
        return 0 if self.status == 'COMPLETE' else 1

    def _run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source_canonical'] = csha
        if not self.gate('S_SOURCE', csha == SOURCE_SHA256, canonical_sha256=csha):
            stop('SOURCE_MISMATCH')
        self._check_inputs()
        fs_guard(self.dir.parent, [self.dir, self.io, globals().get('__file__') or self.dir])
        try:
            open(self.dir.parent / 'protocol.json').close()
            blocked = False
        except PermissionError:
            blocked = True
        except FileNotFoundError:
            blocked = None
        if not self.gate('S_FS_GUARD', blocked is True, protocol_blocked=blocked):
            stop('FS_GUARD_INACTIVE')
        if self.plant == 'peek':                                      # yalnız sınama: süreç başka bir sürecin ham kaydını okumaya kalkar
            open(self.dir.parent / 's01_0' / 'raw.jsonl').read()
        self.E = E = self.factory(self)
        if (self.mode == 'GPU') != (type(E).__name__ == 'TorchEngine'):
            stop('ENGINE_MODE_MISMATCH')
        self.where = 'tokenizer'
        E.load_tokenizer()
        au = token_audit(E.enc, E.dec, E.tmpls)
        if not self.gate('G0_TOKEN_AUDIT', au['pass'], **audit_brief(au)):
            stop('TOKEN_AUDIT %s' % au['failures'][:3])
        self.think_end, self.prefix_ids = au['think_mark_ids']['</think>'][0], list(au['prefix_ids'])
        if self.opt.get('first') and self.mode == 'GPU':
            v, g = self.facts['versions'], self.facts['gpu']
            say('  GPU: %s, %.1f GiB' % (g['name'], g['total_gib']))
            say('  Sürümler: torch %s, transformers %s' % (v['torch'], v['transformers']))
            say('            bitsandbytes %s, accelerate %s' % (v['bitsandbytes'], v['accelerate']))
        self.where = 'model yükleme'
        E.load_weights()
        self.t_loaded = time.time()
        self.abi = {'model_id': MODEL_ID if E.mode == 'GPU' else 'SIMULATION', 'revision': MODEL_REVISION if E.mode == 'GPU' else 'SIMULATION', 'H': E.H, 'NL': E.NL, 'KVH': E.KVH, 'HD': E.HD,
                    'cut': E.cut, 'dtype': 'float16', 'quant': 'nf4-double' if E.mode == 'GPU' else 'none'}
        if self.plant == 'raise':
            raise RuntimeError('sınama: yapay erken hata')
        if self.st['form']:
            self.form_sources(self.st['form'])
        else:
            self._open_in()
            self._check_fingerprints()
            if self.st['na']:
                self.build_fusions(self.st['na'])
            if self.st['reads']:
                if self.st['blk'] == 1:
                    self._capture_gate()
                self.flush_gates()
                self.run_reads()
            if self.st['decs']:
                self._open_traces()
                self.flush_gates()
                self.run_decisions()
            self._parents('süreç sonu')
        self.where = 'kapanış'
        self.facts['engine_end'] = er = E.end_report()
        if not self.gate('END_FROZEN_AND_VRAM', bool(er.get('weights_unchanged') and er.get('frozen') and (er.get('peak_alloc_gib') or 0) <= CFG['peak_alloc_stop_gib']),
                         peak_alloc_gib=er.get('peak_alloc_gib'), weights_unchanged=er.get('weights_unchanged')):
            stop('END_ENGINE')

    def _check_inputs(self):
        root = self.io / 'in'
        have = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()) if root.is_dir() else []
        want, leak = [], False
        for sp in sorted({SRC_STAGE[c] for c in self.st['bank']}):
            want += ['bank/index_s%d.json' % sp, 'bank/fingerprints_s%d.json' % sp]
        want += ['bank/cartridges/%s.akb' % c for c in self.st['bank']] + ['traces/%s.%s' % (t, x) for t in self.opt.get('avail') or [] for x in ('akt', 'entry.json')]
        for f in root.rglob('*.json') if root.is_dir() else []:
            leak = leak or bool(re.search(r'RECORD|WORKED|FAILED|PRESS\(|out_ids|raw_text|DEV-', f.read_text()))
        ok = sorted(want) == have and not leak and set(self.opt.get('avail') or []) <= set(self.st['traces'])
        if not self.gate('S_INPUTS', ok, files=len(have), unexpected=sorted(set(have) - set(want))[:5], missing=sorted(set(want) - set(have))[:5], text_leak=leak):
            stop('INPUT_NOT_ALLOWED %s' % sorted(set(have) ^ set(want))[:3])

    # ---------------------------------------------------------------- depo ve takma
    def _store(self):
        if self.outs is None:
            self.outs = CartStore(self.io / 'out' / 'bank', self.ledger, self.abi)
        return self.outs

    def _load(self, cid):
        st = next((s for s in (self.outs, self.store_in) if s is not None and cid in s.index), None)
        if st is None:
            stop('UNKNOWN_CID %s' % cid)
        return st.load_verified(cid), st.index[cid]['sha256']

    def _mount(self, cids):
        got = [self._load(c) for c in cids]
        loaded = [x for x, _ in got]
        tm_check(loaded)
        return loaded, [{'cid': c, 'file_sha256': sh, 'rows': int(x[0]['n'])} for c, (x, sh) in zip(cids, got)]

    def _write(self, cid, T, role):
        n = int(T['pos'].shape[1])
        kind = 'TENSOR_H3' if 'h' in T else 'TENSOR'
        return self._store().write(cid, {'schema': SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': kind, 'role': role, 'origin': 'STAGE%d' % self.session, 'model_id': self.abi['model_id'],
                                         'revision': self.abi['revision'], 'abi': self.abi, 'cut': self.abi['NL'] - 1, 'n': n, 'p': 0, 'body_tokens': n, 'pos0': 0, 'ids_sha256': ''}, T)

    def _open_in(self):
        entries, order = {}, []
        for f in sorted((self.io / 'in/bank').glob('index_s*.json')):
            idx = json.loads(f.read_text())
            if cjson(idx['abi']) != cjson(self.abi):
                stop('BANK_ABI_MISMATCH %s' % f.name)
            entries.update(idx['entries'])
            order += idx['order']
        self.store_in = CartStore.open_existing(self.io / 'in/bank', self.ledger, self.abi, {'entries': entries, 'order': order})
        self.gate('G_BANK_VERIFIED', all(self.store_in.load_verified(c)[0]['cid'] == c for c in order), cids=order)

    def _parents(self, when):
        """ebeveyn dosyaları mühürlü özetle aynı mı (okuma öncesi, sonrası ve karar sonrası)"""
        ok = all(file_sha(self.store_in.path_for(c)) == self.store_in.index[c]['sha256'] for c in self.store_in.order)
        if not self.gate('G_PARENTS_UNCHANGED', ok, when=when):
            stop('PARENT_CHANGED %s' % when)
        return ok

    def _parent_sha(self, src):
        return {c: self.store_in.index[c]['sha256'] for c in ['PRE'] + list(src)}

    @staticmethod
    def _rel(a, b):
        import numpy as np
        a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

    def _fingerprint(self, mount):
        import numpy as np
        loaded, _ = self._mount(mount)
        r = self.E.call_tm(loaded, self.E.enc(self.E.tmpls['OFF'].suffix(CHECK_Q)), generate=False, want_logits=True)
        lg = np.asarray(r['logits'], dtype=np.float64).ravel()
        top = np.argsort(-lg, kind='stable')[:CFG['fingerprint_top']]
        return {'mount': list(mount), 'ids': [int(i) for i in top], 'values': [round(float(lg[i]), 4) for i in top]}

    def _check_fingerprints(self):
        old = {}
        for f in sorted((self.io / 'in/bank').glob('fingerprints_s*.json')):
            old.update(json.loads(f.read_text()))
        cs = []
        for name in sorted(old):
            new = self._fingerprint(old[name]['mount'])
            cs.append({'mem': name, 'ids_equal': new['ids'] == old[name]['ids'], 'rel_l2': self._rel(new['values'], old[name]['values'])})
        if not self.gate('G_CROSS_SESSION_FINGERPRINTS', all(x['ids_equal'] and x['rel_l2'] <= CFG['fingerprint_tol_rel_l2'] for x in cs), cells=cs):
            stop('CROSS_SESSION_FINGERPRINT')

    def _tech_row(self, cell, toks, sec, **kw):
        self.gen_s += sec
        self.log.add(dict({'cell': cell, 'phase': 'TEKNİK', 'parse': 'PROBE', 'n_new': toks, 'seconds': round(sec, 3)}, **kw))

    # ---------------------------------------------------------------- oluşum ve füzyon (TEST960 yolu)
    def form_sources(self, names):
        E = self.E
        self.where = 'PRE oluşumu'
        T = E.perceive_tm([], self.prefix_ids, ORG_PRE)
        for name in ['PRE'] + names:
            if name != 'PRE':
                self.where = '%s oluşumu' % name
                loaded, _ = self._mount(['PRE'])
                T = E.perceive_tm(loaded, source_ids(E.enc, name), source_org(E.enc, name), want_h3=True)
            e = self._write(name, T, 'PREFIX' if name == 'PRE' else 'SOURCE_' + name[0])
            pos = [int(T['pos'][0][0]), int(T['pos'][0][-1])]
            self.log.add({'cell': 'OLUSUM|%d|%s' % (self.session, name), 'phase': 'OLUSUM', 'parse': 'TENSOR', 'name': name, 'rows': len(T['pos'][0]), 'pos': pos, 'h3': 'h' in T,
                          'tensor_digest': jsha(e['tensor_sha256']), 'file_sha256': e['sha256']})
            say('  %s: %d satır, konum %d-%d, %d katman K/V%s, özet %s' % (name, len(T['pos'][0]), pos[0], pos[1], E.NL, ' + H3' if 'h' in T else '', jsha(e['tensor_sha256'])[:10]))
        for name in names:                                             # TEKNİK KAPI: takılı bellek = aynı tokenların canlı işlenmesi
            self.where = 'takılı=canlı %s' % name
            sfx = E.enc(E.tmpls['OFF'].suffix(render_decide(TARGET)[0]))
            t = time.perf_counter()
            m = E.call_tm(self._mount(['PRE', name])[0], sfx, want_logits=True, max_new=CAP_EQ)
            nat = E.native_call([self.prefix_ids, source_ids(E.enc, name)], sfx, max_new=CAP_EQ)
            rel = self._rel(m['logits'], nat['logits'])
            self._tech_row('TEKNIK|EQ|' + name, len(m['out_ids']) + len(nat['out_ids']), time.perf_counter() - t, rel_l2=rel, out_equal=m['out_ids'] == nat['out_ids'])
            if not self.gate('G_MOUNT_EQUALS_LIVE', m['out_ids'] == nat['out_ids'] and rel <= CFG['equiv_tol_rel_l2'], name=name, rel_l2=rel):
                stop('MOUNT_NOT_EQUIVALENT %s' % name)
        fps = {n: self._fingerprint(['PRE'] if n == 'PRE' else ['PRE', n]) for n in ['PRE'] + names}
        st = self._store()
        write_new(self.io / 'out/bank' / ('index_s%d.json' % self.session), json.dumps(jnorm({'abi': self.abi, 'order': st.order, 'entries': st.index}), indent=1, sort_keys=True))
        write_new(self.io / 'out/bank' / ('fingerprints_s%d.json' % self.session), json.dumps(jnorm(fps), indent=1, sort_keys=True))

    def build_fusions(self, cids):
        """NA(B): [PRE, A] takılı; B katman 0..3 yeniden fazlanır, üst katmanlar B'nin H3'ünden A'yı görerek yeniden hesaplanır"""
        import numpy as np
        E, NL, cut = self.E, self.abi['NL'], self.abi['cut']
        self.where = 'konum kapıları'
        s0, sh, n = CFG['rephase_probe_offset'], CFG['rephase_probe_high'], len(self.prefix_ids)
        T0 = E.perceive_tm([], self.prefix_ids, ORG_PRE)
        Ts = E.perceive_tm([], self.prefix_ids, ORG_PRE, start_pos=s0)
        R = E.rephase_tm(T0, np.arange(s0, s0 + n))
        back = E.rephase_tm(R, np.arange(n))
        rk = max(self._rel(R['k%d' % i], Ts['k%d' % i]) for i in range(NL))
        rb = max(self._rel(back['k%d' % i], T0['k%d' % i]) for i in range(NL))
        if not self.gate('G_ROPE_REPHASE', max(rk, rb) <= CFG['rephase_tol_rel_l2'], k_rel=rk, back_rel=rb):
            stop('REPHASE_NOT_EQUIVALENT')
        low = {'%s%d' % (a, i): T0['%s%d' % (a, i)] for i in range(cut + 1) for a in 'kv'}
        hi = E.rephase_trace(dict(low, pos=np.arange(n, dtype=np.int32).reshape(1, -1)), np.arange(sh, sh + n))
        Th = E.perceive_tm([], self.prefix_ids, ORG_PRE, start_pos=sh)
        rh = max(self._rel(hi['k%d' % i], Th['k%d' % i]) for i in range(cut + 1))
        if not self.gate('G_ROPE_ABOVE_2048', rh <= CFG['rephase_tol_rel_l2'] and [int(x) for x in hi['pos'][0]] == list(range(sh, sh + n)), k_rel=rh, positions=[sh, sh + n - 1]):
            stop('REPHASE_ABOVE_2048')
        der = []
        for cid in cids:
            a, b = WORLD_SRC['W' + cid[3:]]
            self.where = 'NA %s+%s' % (a, b)
            loaded, _ = self._mount(['PRE', a])
            TB = self._load(b)[0][1]
            new = np.asarray(TB['pos'][0], dtype=np.int64) + int(loaded[1][0]['n'])
            T = E.fuse_native(loaded, TB, new)
            R = E.rephase_tm({k: v for k, v in TB.items() if k != 'h'}, new)
            ok = all(np.array_equal(T['k%d' % i], R['k%d' % i]) and np.array_equal(T['v%d' % i], TB['v%d' % i]) for i in range(cut + 1))
            if not self.gate('G_NA_LOWER_EQUALS', ok, cid=cid):
                stop('NA_LOWER %s' % cid)
            TR = {k: TB[k] for k in trace_names(cut) if k != 'pos'}     # aynı satırlar iz biçiminde: küçük adaptör tarihsel NA ile BİT eşit olmalı
            F = E.fuse_trace(loaded, dict(TR, pos=TB['pos'].astype(np.int32)), new)
            same = all(np.array_equal(T['%s%d' % (x, i)], F['%s%d' % (x, i)]) for i in range(NL) for x in 'kv')
            if not self.gate('G_TRACE_ADAPTER_EQUALS_NA', same, cid=cid, layers=NL):
                stop('TRACE_ADAPTER_NOT_NA %s' % cid)
            e = self._write(cid, T, 'FUSED_NA')
            der.append({'cid': cid, 'parents': [a, b], 'rows': int(T['pos'].shape[1]), 'pos': [int(T['pos'][0][0]), int(T['pos'][0][-1])], 'tensor_digest': jsha(e['tensor_sha256']),
                        'recomputed_layers': [cut + 1, NL - 1]})
        self.log.add({'cell': 'BIRLESIM|%d' % self.session, 'phase': 'BIRLESIM', 'parse': 'TENSOR', 'derived': der})

    # ---------------------------------------------------------------- okuma dalları
    def _capture_gate(self):
        """yakalama açık/kapalı: aynı girdi, aynı ilk logit, aynı tokenlar"""
        r = READ_BY[self.st['reads'][0]]
        self.where = 'yakalama kapısı'
        sfx = self.E.enc(self.E.tmpls['READ_ON'].suffix(read_question(r)))
        t = time.perf_counter()
        a, b = [self.E.read_tm(self._mount(r['mount'])[0], sfx, CFG['capture_probe_tokens'], self.think_end, capture=c) for c in (False, True)]
        self._tech_row('TEKNIK|YAKALAMA|' + r['unit'], len(a['out_ids']) + len(b['out_ids']), time.perf_counter() - t)
        if not self.gate('G_CAPTURE_NEUTRAL', a['out_ids'] == b['out_ids'] and self._rel(a['logits'], b['logits']) == 0.0, tokens=len(a['out_ids'])):
            stop('CAPTURE_CHANGES_OUTPUT')

    def _budget(self, cell, base):
        """60 dakikalık üretim bütçesi yalnız YENİ hücre başlatmayı durdurur"""
        why = (self.opt.get('skip') or {}).get(cell) or ('BUDGET_STOP' if self.gen_s >= float(self.opt.get('gen_left', CFG['gen_budget_s'])) else None)
        if self.t_loaded and time.time() - self.t_loaded > CFG['time_cap_after_load_s']:
            why = why or 'TIME_CAP'
        if why:
            self.log.add(dict(base, parse='NOT_RUN', why=why))
            say('  koşulmadı: %s' % why)
        return why is None

    def _gen(self, base, mode, loaded, q, cap, menu, read=False):
        E = self.E
        self.ledger.emit('CELL_START', cell=base['cell'])
        status('%s üretimi' % base['cell'].replace('|', ' '))
        t = time.perf_counter()
        sfx = E.enc(E.tmpls[mode].suffix(q))
        r = E.read_tm(loaded, sfx, cap, self.think_end) if read else E.call_tm(loaded, sfx, generate=True, want_logits=True, max_new=cap)
        sec = getattr(E, 'sim_seconds', None) or time.perf_counter() - t
        self.gen_s += sec
        text = E.dec(r['out_ids'])
        pr = parse_output('OFF' if mode.endswith('OFF') else 'ON', text, r['terminated'], menu)
        n = len(r['out_ids'])
        tt = n - r['out_ids'][::-1].index(self.think_end) if self.think_end in r['out_ids'] else (n if pr['think_status'] == 'OPEN_NO_CLOSE' else 0)
        return r, dict(base, mode=mode, q_sha256=sha_s(q), n_prompt=r['n_prompt'], n_new=n, cap=cap, think_tokens=tt, terminated=r['terminated'], raw_text=text, parse=pr['parse'], value=pr['value'],
                       final=pr['final'], think_status=pr['think_status'], why=pr['why'], out_ids=r['out_ids'], out_sha256=jsha(r['out_ids']), seconds=round(sec, 3))

    @staticmethod
    def _closing(row):
        return 'kapandı' if row['terminated'] and row['think_status'] != 'OPEN_NO_CLOSE' else 'KESİK (düşünme kapanmadı)' if row['think_status'] == 'OPEN_NO_CLOSE' else 'KESİK (tavan)'

    def run_reads(self):
        store = TraceStore(self.io / 'out', self.abi, self.ledger, create=True)
        for cell in self.st['reads']:
            if cell in (self.opt.get('done') or []):
                continue
            r = READ_BY[cell]
            self.where = cell
            say('İş %02d/%d | OKUMA %s | kaynak %s | lot %s | tavan %d' % (JOBS.index(cell) + 1, len(JOBS), ARM_TR[r['arm']], '+'.join(r['src']), r['lot'], r['cap']))
            base = {'cell': cell, 'phase': 'OKUMA', 'arm': r['arm'], 'unit': r['unit'], 'lot': r['lot']}
            if not self._budget(cell, base):
                continue
            q = read_question(r)
            self._parents('okuma öncesi')
            loaded, lines = self._mount(r['mount'])                    # her soru için orijinal ebeveynden YENİ dal
            g, row = self._gen(base, 'READ_ON', loaded, q, r['cap'], [], read=True)
            row.update(parse='TEXT' if g['trace'] else 'TRUNCATED' if g['trace_why'] in ('NOT_TERMINATED', 'THINK_NOT_CLOSED') and not g['terminated'] else 'NO_REPORT', why=g['trace_why'], mount=lines,
                       protocol=READ_PROTOCOL, trace=None)
            if g['trace']:
                c = g['rows_check']
                ok = max(c[k] for k in ('token_rel', 'h3_rel', 'first_rel', 'last_rel')) <= CFG['row_tol_rel_l2'] and (c['shift_rel'] is None or c['shift_rel'] >= CFG['row_shift_min'])
                if not self.gate('G_TRACE_ROWS', ok, cell=cell, **c):
                    self.log.add(row)
                    stop('TRACE_ROWS_NOT_OWNED %s' % cell)
                T = g['trace']
                par = self._parent_sha(r['src'])
                n, pos = int(T['pos'].shape[1]), [int(T['pos'][0][0]), int(T['pos'][0][-1])]
                e = store.write({'schema': TRACE_SCHEMA, 'test': TEST_TAG, 'cid': r['trace'], 'kind': 'TRACE_H3_LOW', 'arm': r['arm'], 'unit': r['unit'], 'lot': r['lot'], 'cap': r['cap'],
                                 'key': trace_key(r, sha_s(q), par, self.abi['model_id'], self.abi['revision']), 'parents': par, 'model_id': self.abi['model_id'], 'revision': self.abi['revision'],
                                 'abi': self.abi, 'cut': self.abi['cut'], 'n': n, 'adapter': TRACE_ADAPTER, 'read_protocol': READ_PROTOCOL, 'q_sha256': sha_s(q), 'pos_first': pos[0],
                                 'pos_last': pos[1]}, T)
                row['trace'] = {'cid': r['trace'], 'file_sha256': e['sha256'], 'key': e['meta']['key'], 'rows': n, 'pos': pos, 'rows_check': c}
            row['parents_unchanged'] = self._parents('okuma sonrası')
            self.log.add(row)
            say('  %s | %s/%s token | %s | %s' % (self._closing(row), tnum(row['n_new']), tnum(r['cap']), dur(row['seconds']),
                                                 'iz %d satır (konum %d-%d)' % (row['trace']['rows'], *row['trace']['pos']) if row['trace'] else 'İZ YOK: %s' % row['why']))
            if self.plant == 'crash_after_read':
                os._exit(9)

    # ---------------------------------------------------------------- karar yolu (rapor metni, token kimliği, değerlendirici yok)
    def _open_traces(self):
        self.traces = {}
        st = TraceStore(self.io / 'in', self.abi)
        for cid in self.opt.get('avail') or []:
            meta, T, ent = st.load(cid)
            r = READ_BY_TRACE[cid]
            q = sha_s(read_question(r))
            par = self._parent_sha(r['src'])
            ok = meta['key'] == trace_key(r, q, par, self.abi['model_id'], self.abi['revision']) and cjson(meta['parents']) == cjson(par) and meta['q_sha256'] == q and \
                (meta['arm'], meta['unit'], meta['lot'], meta['cap'], meta['read_protocol']) == (r['arm'], r['unit'], r['lot'], r['cap'], READ_PROTOCOL)
            if not self.gate('G_TRACES_VERIFIED', ok, cid=cid, rows=meta['n'], pos=[meta['pos_first'], meta['pos_last']]):
                stop('TRACE_KEY_MISMATCH %s' % cid)
            self.traces[cid] = (meta, T, ent)

    def _with_traces(self, loaded, cids):
        """izler verilen sırayla, her biri kendinden önceki bütün fiziksel satırların üstüne eklenir; mühürlü iz dosyası değişmez"""
        loaded, lines = list(loaded), []
        for cid in cids:
            meta, T, ent = self.traces[cid]
            n, p0 = tm_check(loaded)
            F = self.E.fuse_trace(loaded, T, list(range(p0, p0 + meta['n'])))
            loaded.append(({'kind': 'TRACE_FUSED', 'cid': cid, 'n': meta['n']}, F))
            lines.append({'cid': cid, 'file_sha256': ent['sha256'], 'key': meta['key'], 'rows': meta['n'], 'pos_old': [meta['pos_first'], meta['pos_last']], 'pos_new': [p0, p0 + meta['n'] - 1],
                          'sees_rows_before': n, 'recomputed_layers': [self.abi['cut'] + 1, self.abi['NL'] - 1], 'fused_digest': jsha({k: sha_b(v.tobytes()) for k, v in F.items()})})
        tm_check(loaded)
        return loaded, lines

    def run_decisions(self):
        used = set()
        for cell in self.st['decs']:
            if cell in (self.opt.get('done') or []):
                continue
            d = DEC_BY[cell]
            self.where = cell
            diag = d['arm'] == 'TANI'
            no = 'İş %02d/%d | ' % (JOBS.index(cell) + 1, len(JOBS))
            if diag:
                say(no + 'İZ TANISI | %s izi tek başına (özgün bellek takılı değil) | tavan %d' % (d['unit'], d['cap']))
            else:
                say(no + 'KARAR %s | vaka %s | %s | lot %s' % (ARM_TR[d['arm']], d['case'], '%s = %s' % (d['unit'], '+'.join(WORLD_SRC[d['unit']])) if d['unit'] in WORLD_SRC else 'yalnız ' + d['unit'],
                                                                d['lot']))
            base = {'cell': cell, 'phase': 'TANI' if diag else 'KARAR', 'arm': d['arm'], 'case': d.get('case'), 'unit': d['unit'], 'lot': d['lot']}
            if not self._budget(cell, base):
                continue
            loaded, lines = self._mount(d['mount'] if self.plant != 'double_prefix' else ('PRE',) + d['mount'])
            loaded, tl = self._with_traces(loaded, d['traces'])
            if tl:
                say('  izler: %s' % ', '.join('%s %d satır%s' % (READ_BY_TRACE[x['cid']]['unit'], x['rows'], ' (yeniden kullanıldı)' if x['cid'] in used else '') for x in tl))
                used |= {x['cid'] for x in tl}
            q, menu = (DIAG_TEXT, []) if diag else render_decide(d['lot'])
            g, row = self._gen(base, 'READ_OFF' if diag else 'ON', loaded, q, d['cap'], menu)
            if diag:
                row['parse'] = 'TEXT' if row['terminated'] and row['final'] else 'TRUNCATED' if not row['terminated'] else 'NO_FINAL'
            row.update(mount=lines, traces=tl, memory_rows=sum(x['rows'] for x in lines + tl), parents_unchanged=self._parents('karar sonrası'))
            self.log.add(row)
            say('  %s | %s/%s token | %s' % (self._closing(row), tnum(row['n_new']), tnum(d['cap']), dur(row['seconds'])))
            if self.plant == 'crash_after_dec':
                os._exit(9)


# ============================================================================================================== ana süreç
NOISE_ERR = re.compile(r'out of memory|CUDA error|Segmentation fault|^Traceback|^\w+(?:\.\w+)*(?:Error|Exception):|No space left', re.I)


class Run:
    def __init__(self, mode, out_root, drive_choice, src_text, src_origin, policy='IDEAL', drive_root=None, sim_seconds=None, plant=None, resume=None):
        self.mode, self.policy, self.sim_seconds, self.plant = mode, policy, sim_seconds, dict(plant or {})
        self.run_id = '%s_%s_%s' % (TEST_TAG, utc_stamp(), os.urandom(3).hex())
        self.root = Path(out_root)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.drive_choice, self.drive_root, self.src_text, self.src_origin = drive_choice, drive_root, src_text, src_origin
        SCREEN['log'] = open(self.root / (self.run_id + '.run.log'), 'x', encoding='utf-8')
        self.console = open(self.dir / 'teknik_konsol.log', 'x', encoding='utf-8')
        self.ledger = Ledger(self.dir / 'events.jsonl')
        self.gates, self.facts, self.warns = {}, {'resumed_from': None, 'mode': mode}, {}
        self.status, self.stop_info, self.skip_reason, self.t0 = 'RUNNING', None, None, time.time()
        self.attempt, self.first, self.proto = {}, True, None
        self.resume = resume

    def gate(self, gname, passed, **detail):
        name = gname
        self.gates[name] = {'ok': bool(passed), 'detail': jnorm(detail)}
        self.ledger.emit('GATE', name=name, passed=bool(passed), detail=jnorm(detail))
        return passed

    def noise(self, line):
        """kütüphane çıktısı: tamamı teknik kayda; uyarı bir kez ekrana, tekrarları sayılır; gerçek hata satırı hemen görünür"""
        line = line.rstrip()
        if not line.strip():
            return
        self.console.write(line + '\n')
        self.console.flush()
        if NOISE_ERR.search(line):
            say('  ALT SÜREÇ HATA SATIRI: ' + line.strip()[:200])
        elif 'warn' in line.lower():
            key = re.sub(r'\d+', '#', line.strip())[:160]
            self.warns[key] = self.warns.get(key, 0) + 1
            if self.warns[key] == 1:
                say('  Uyarı (ilk kez): ' + line.strip()[:160])

    def _exec(self, args, label):
        env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1', TQDM_DISABLE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8',
                   PIP_DISABLE_PIP_VERSION_CHECK='1')
        for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_TOKEN'):       # kişisel anahtar alt sürece hiç geçmez
            env.pop(k, None)
        exe = self.dir / ('%s_executed_source.py' % TEST_TAG)
        status(label)
        pr = subprocess.Popen([sys.executable, '-u', str(exe)] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', cwd=str(self.dir), env=env)
        done = threading.Event()

        def beat():
            while not done.wait(1.0):
                if time.time() - SCREEN['last'] >= CFG['heartbeat_s']:
                    say('  … sürüyor: %s (%s)' % (SCREEN['stage'], dur(time.time() - SCREEN['since'])))
        th = threading.Thread(target=beat, daemon=True)
        th.start()
        try:
            for line in pr.stdout:
                line = line.rstrip('\n')
                if line.startswith('@> '):
                    say(line[3:])
                elif line.startswith('@S '):
                    status(line[3:])
                else:
                    self.noise(line)
            return pr.wait(), pr.pid
        except BaseException:
            pr.kill()
            pr.wait()
            raise
        finally:
            done.set()
            th.join()

    def sdir(self, n, a):
        return self.dir / ('s%02d_%d' % (n, a))

    def iodir(self, n, a):
        return self.dir / ('io%02d_%d' % (n, a))

    def _trace_file(self, cid):
        return next(iter(sorted(self.dir.glob('io*/out/traces/%s.entry.json' % cid))), None)

    def _inputs(self, s, a):
        """yalnız plandaki ebeveynler (+ yalnız onların indeksi) ve plandaki izler kopyalanır; özetler doğrulanır"""
        db = self.iodir(s['n'], a) / 'in'
        db.mkdir(parents=True)
        if s['bank']:
            (db / 'bank/cartridges').mkdir(parents=True)
        for sp in sorted({SRC_STAGE[c] for c in s['bank']}):
            sb = self.iodir(sp, self.attempt[sp]) / 'out/bank'
            idx, fps = json.loads((sb / ('index_s%d.json' % sp)).read_text()), json.loads((sb / ('fingerprints_s%d.json' % sp)).read_text())
            cids = [c for c in s['bank'] if SRC_STAGE[c] == sp]
            for c in cids:
                shutil.copyfile(sb / idx['entries'][c]['file'], db / 'bank' / idx['entries'][c]['file'])
                if file_sha(db / 'bank' / idx['entries'][c]['file']) != idx['entries'][c]['sha256']:
                    stop('BANK_COPY_SHA %s' % c)
            write_new(db / 'bank' / ('index_s%d.json' % sp), json.dumps(jnorm({'abi': idx['abi'], 'order': cids, 'entries': {c: idx['entries'][c] for c in cids}}), indent=1, sort_keys=True))
            write_new(db / 'bank' / ('fingerprints_s%d.json' % sp), json.dumps(jnorm({c: fps[c] for c in cids}), indent=1, sort_keys=True))
        avail = []
        for cid in s['traces']:
            f = self._trace_file(cid)
            if f is None:
                continue
            (db / 'traces').mkdir(exist_ok=True)
            for x in (f, f.with_name(cid + '.akt')):
                shutil.copyfile(x, db / 'traces' / x.name)
            if file_sha(db / 'traces' / (cid + '.akt')) != json.loads(f.read_text())['sha256']:
                stop('TRACE_COPY_SHA %s' % cid)
            avail.append(cid)
        pl = self.plant.get(s['n'])
        if pl == 'leak_input':                                         # yalnız sınama
            shutil.copyfile(self.iodir(2, self.attempt[2]) / 'out/bank/cartridges/B1.akb', db / 'bank/cartridges/B1.akb')
        if pl == 'corrupt_parent':
            f = db / 'bank/cartridges/A0.akb'
            b = bytearray(f.read_bytes())
            b[-7] ^= 1
            f.write_bytes(bytes(b))
        if pl == 'swap_trace':
            for x in ('akt', 'entry.json'):
                shutil.copyfile(self._trace_file('Y_KSO_B0_L-90').with_name('Y_KSO_B0_L-90.' + x), db / 'traces' / ('Y_KSO_B1_L-90.' + x))
        return avail

    def _gen_spent(self):
        return sum(r['seconds'] for r in load_rows(self.dir) if r.get('n_new') is not None and r['parse'] != 'NOT_RUN')

    def _stage(self, s):
        n = s['n']
        if n in self.attempt:
            say('Aşama %d/%d: %s mühürlü kayıttan alındı.' % (n, len(STAGES), ROLE_TR[s['role']]))
            return
        old = sorted(self.dir.glob('s%02d_*' % n))
        a = len(old)
        done = [r['cell'] for d in old for r in RawLog.read(d / 'raw.jsonl', partial=True) if r['phase'] in ('OKUMA', 'KARAR', 'TANI')] if not s['form'] else []
        avail = self._inputs(s, a)
        skip = {c: 'READ_INCOMPLETE' for c in s['decs'] if any(t not in avail for t in DEC_BY[c]['traces'])}
        opt = {'avail': avail, 'skip': skip, 'done': done, 'gen_left': CFG['gen_budget_s'] - self._gen_spent(), 'first': self.first, 'plant': self.plant.get(n) if self.plant.get(n) not in (
            'leak_input', 'corrupt_parent', 'swap_trace') else None}
        say('')
        say('Aşama %d/%d: %s%s' % (n, len(STAGES), ROLE_TR[s['role']], '' if s['form'] or s['role'] == 'KARAR' else ' [%s]' % '+'.join(c for c in s['bank'] if c != 'PRE')))
        args = ['--stage', str(n), '--sess-dir', str(self.sdir(n, a)), '--io', str(self.iodir(n, a)), '--opt', json.dumps(opt)]
        if self.mode != 'GPU':
            args += ['--simulate', '--policy', self.policy] + (['--sim-seconds', str(self.sim_seconds)] if self.sim_seconds else [])
        rc, pid = self._exec(args, ROLE_TR[s['role']])
        self.ledger.emit('STAGE_EXIT', stage=n, attempt=a, rc=rc, pid=pid)
        tp = self.sdir(n, a) / 'technical.json'
        if not tp.is_file():
            tail = [x for x in (self.dir / 'teknik_konsol.log').read_text(encoding='utf-8').splitlines()[-6:]]
            say('  HATA: alt süreç teknik kayıt bırakmadan sonlandı (çıkış %s%s)' % (rc, ', bellek yetersizliği olabilir' if rc in (-9, 137) else ''))
            for x in tail:
                say('    son satır: ' + x[:150])
            stop('PROCESS_CRASH aşama %d (%s) çıkış kodu %s' % (n, s['role'], rc), 'CRASH')
        t = json.loads(tp.read_text())
        self.first = False
        if t['status'] != 'COMPLETE':
            i = t['stop'] or {}
            stop('%s | aşama %d %s | hücre %s | satır %s' % (i.get('msg'), n, s['role'], i.get('where'), i.get('line')), i.get('kind') or 'TECHNICAL')
        self.attempt[n] = a
        if t['facts'].get('versions'):
            v = {k: x for k, x in t['facts']['versions'].items() if k != 'installs'}
            if self.facts.setdefault('versions', v) != v:
                stop('VERSIONS_CHANGED aşama %d' % n)
            self.facts.setdefault('gpu', t['facts'].get('gpu'))
        wf = {f: x.get('stat') for f, x in (t['facts'].get('weight_files') or {}).items()}
        if self.mode == 'GPU' and not self.gate('O_WEIGHTS_SAME_FILES_%d' % n, bool(wf) and wf == self.facts.setdefault('weight_stat', wf)):
            stop('WEIGHT_FILES_CHANGED aşama %d' % n)
        say('  Aşama bitti: %s (model yükleme %s).' % (dur(t['facts']['cost']['elapsed_s']), dur(t['facts'].get('load_s'))))
        if n == 2:
            x, y = [json.loads((self.iodir(k, self.attempt[k]) / ('out/bank/index_s%d.json' % k)).read_text())['entries']['PRE']['tensor_sha256'] for k in (1, 2)]
            if not self.gate('O_PRE_IDENTICAL', x == y, tensors=len(x)):
                stop('PRE_NOT_IDENTICAL')
            say('  Kontrol PASS: A ve B süreçlerinin ortak öneki (PRE) bit eşit, %d tensör.' % len(x))

    def _import(self, old):
        """teknik kesintiden sürdürme: yeni koşu klasörü; önceki klasör değişmez; tamamlanan hücreler yeniden üretilmez"""
        for p in sorted(old.iterdir()):
            if re.fullmatch(r'(s|io)\d\d_\d+', p.name) or p.name == 'degerlendirme':
                shutil.copytree(p, self.dir / p.name)
        kept = 0
        for s in STAGES:
            for d in sorted(self.dir.glob('s%02d_*' % s['n'])):
                tp = d / 'technical.json'
                rows = RawLog.read(d / 'raw.jsonl', partial=not tp.is_file())
                if tp.is_file():
                    t = json.loads(tp.read_text())
                    if jsha(rows) != t['raw_sha256'] or not verify_ledger(d / 'events.jsonl'):
                        stop('CHECKPOINT_SEAL %s' % d.name)
                    if t['status'] == 'COMPLETE':
                        self.attempt[s['n']] = int(d.name.split('_')[1])
                        if t['facts'].get('versions'):
                            self.facts.setdefault('versions', {k: x for k, x in t['facts']['versions'].items() if k != 'installs'})
                            self.facts.setdefault('gpu', t['facts'].get('gpu'))
                            self.facts.setdefault('weight_stat', {f: x.get('stat') for f, x in (t['facts'].get('weight_files') or {}).items()})
                kept += sum(1 for r in rows if r['phase'] in ('OKUMA', 'KARAR', 'TANI') and r['parse'] != 'NOT_RUN')
        self.facts['resumed_from'] = old.name
        say('Önceki koşu sürdürülüyor: %s' % old.name)
        say('  %d mühürlü model cevabı korundu; bunlar yeniden üretilmeyecek.' % kept)

    def opening(self):
        H = say
        H('=' * 60)
        H('AKBASCORE TEST961_T4 v%s | dar pilot' % VERSION)
        H('Koşu: %s' % self.run_id)
        H('Kip: %s' % ('GERÇEK GPU (tek T4)' if self.mode == 'GPU' else 'SİMÜLASYON (gerçek model yok; sonuç kanıt değildir)'))
        H('=' * 60)
        H('Hipotez: Qwen3-8B, iki geçmişi birlikte okurken başka lotun kaydını sorulan lota bağlayabiliyor. Her geçmiş önce ayrı okunup doğal raporu sayısal iz olarak son karara eklenirse bu hata '
          'düzelir ve önceden doğru kararlar bozulmaz mı?')
        H('')
        H('Geçmişler: A (A0) ve B (B0 veya B1) birbirinden habersiz iki ayrı deneyim kaydıdır. W00 = A0+B0, W01 = A0+B1. Metin değil, dondurulmuş modelin H/KV tensörleri taşınır.')
        H('Komutlar: PRESS(SWITCH=X) = çalıştığı kesinleşen X şalterine bas. TEST(SWITCHES) = kanıt tek şaltere inmiyor, sınama iste.')
        H('')
        H('Kollar:')
        H('  NA     : A ve B belleği birleştirilir, ek okuma yok (mevcut yöntem).')
        H('  KSO    : her geçmiş ayrı süreçte okunur; doğal raporun sayısal izi son karara eklenir.')
        H('  BÜTÜN  : aynı okuma isteği birleşik bellekte tek dalda (kontrol).')
        H('  OTONOM : model kendi araştırma sorusunu kurar; kural verilmez (kontrol).')
        H('')
        H('Başarı: altı KSO kararı doğru, sıfır yeni zarar, geçerli izler, doğrulanan iki canlı NA referansı, kesintisiz kontroller.')
        H('Durma koşulları:')
        for x in STOP_RULES:
            H('  - ' + x)
        H('')

    def run(self):
        csha = canonical_source_sha(self.src_text) if self.src_text else None
        self.facts['source'] = {'origin': self.src_origin, 'raw_sha256': sha_s(self.src_text) if self.src_text else None, 'canonical_sha256': csha, 'pinned_canonical': SOURCE_SHA256}
        try:
            self.opening()
            if self.src_text:
                write_new(self.dir / ('%s_executed_source.py' % TEST_TAG), self.src_text)
            if not self.gate('O_SOURCE', bool(self.src_text) and csha == SOURCE_SHA256, **self.facts['source']):
                stop('SOURCE_MISMATCH (yapıştırma eksik veya değişmiş) %s' % str(csha)[:16])
            self.proto = build_protocol()
            write_new(self.dir / 'protocol.json', json.dumps(self.proto, indent=1, ensure_ascii=False, sort_keys=True))
            say('Ortam')
            say('  Model: %s @ %s, NF4 + FP16' % (MODEL_ID, MODEL_REVISION[:10]))
            say('  Kaynak: %s | Protokol: %s' % (csha[:12], self.proto['protocol_sha256'][:12]))
            say('  Disk boş: %.0f GiB | Python %s' % (shutil.disk_usage(self.dir).free / 2 ** 30, platform.python_version()))
            say('  Drive: %s' % ('EVET (yalnız yeni koşu klasörüne yazılır)' if self.drive_choice else 'HAYIR (hiç bağlanılmaz)'))
            say('')
            say('CPU öz testleri (model yüklenmeden)')
            qt = quick_tests(self.src_text)
            bad = [k for k, v in qt.items() if not v]
            self.gate('O_CPU_QUICK_TESTS', not bad, tests=qt)
            for k in bad:
                say('  BAŞARISIZ: ' + k)
            if bad:
                stop('CPU_TESTS %s' % bad[:3])
            say('  PASS %d/%d: panel ve beklenenler, kaynak yalıtımı, gizli cevap sızıntısı, komut ayrıştırıcı, rapor denetçisi, iz sınırı, 2047-2049 ve tavan konumları.' % (len(qt), len(qt)))
            say('  GPU kapıları her süreçte ayrıca çalışır; yalnız çalışan kontrol PASS yazılır.')
            if self.resume:
                self._import(Path(self.resume))
            for blk in (0, 1, 2, 3):
                for s in [x for x in STAGES if x['blk'] == blk]:
                    if time.time() - self.t0 > CFG['run_time_cap_s']:
                        self.skip_reason = 'BUDGET_STOP: toplam süre sınırı'
                        break
                    if blk and self._gen_spent() >= CFG['gen_budget_s']:
                        self.skip_reason = 'BUDGET_STOP: toplam üretim 60 dakikaya ulaştı'
                        break
                    self._stage(s)
                if self.skip_reason:
                    break
                if blk in (1, 2) and not self._evaluation_gate(blk):
                    break
            self.status = 'COMPLETE'
            if self.skip_reason is None and any(r['parse'] == 'NOT_RUN' and r.get('why') in ('BUDGET_STOP', 'TIME_CAP') for r in load_rows(self.dir)):
                self.skip_reason = 'BUDGET_STOP: bütçe dolduğu için bazı hücreler başlatılmadı'
        except Stop as e:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': e.kind, 'msg': e.msg}
        except KeyboardInterrupt:
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'INTERRUPT', 'msg': 'Kullanıcı durdurdu'}
        except Exception as e:
            line, fn, fname = error_site(e.__traceback__)
            self.status, self.stop_info = 'TECHNICAL_STOP', {'kind': 'EXCEPTION', 'msg': '%s: %s | %s satır %s (%s)' % (type(e).__name__, str(e)[:200], fname, line, fn)}
            (self.dir / 'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if self.stop_info:
            say('')
            say('DURDU: %s' % self.stop_info['msg'])
        return self.finish()

    def _evaluation_gate(self, blk):
        """ayrı değerlendirme süreci; buraya yalnız DEVAM/DUR (çıkış kodu) döner"""
        f = self.dir / 'degerlendirme' / ('kapi_%d.json' % blk)
        if not f.is_file():
            rc, _ = self._exec(['--gate', str(blk), '--run-dir', str(self.dir)], 'blok %d değerlendirmesi' % blk)
        else:
            rc = 0 if json.loads(f.read_text())['decision'] == 'DEVAM' else 3
        self.ledger.emit('BLOCK_GATE', block=blk, rc=rc)
        if rc not in (0, 3):
            stop('EVALUATION_GATE çıkış %s' % rc, 'CRASH')
        say('')
        say('Blok %d mühürlendi; değerlendirme süreci: %s' % (blk, 'DEVAM' if rc == 0 else 'DUR (gerekçe sonuç bölümünde)'))
        if rc == 3:
            self.skip_reason = 'BLOK %d DURUŞU' % blk
        return rc == 0

    def finish(self):
        self.ledger.emit('END', status=self.status)
        self.ledger.close()
        self.console.close()
        self.facts['warnings'] = dict(self.warns)
        for b in (2, 1):
            f = self.dir / 'degerlendirme' / ('kapi_%d.json' % b)
            if f.is_file() and self.skip_reason == 'BLOK %d DURUŞU' % b:
                self.skip_reason += ': ' + json.loads(f.read_text())['reason']
        self.proto = self.proto or build_protocol()
        res, tech = collect(self.dir, {'status': self.status, 'stop': self.stop_info, 'mode': self.mode, 'skip_reason': self.skip_reason, 'gates': self.gates, 'versions': self.facts.get('versions')})
        v = res['verdict']
        rows = load_rows(self.dir)
        ctx = {'run_id': self.run_id, 'wall_s': time.time() - self.t0, 'resumed_from': self.facts['resumed_from'], 'warnings': self.warns}
        lines = render_results(res, tech, ctx)
        for x in lines:
            say(x)
        J = lambda name, x: write_new(self.dir / name, json.dumps(jnorm(x), indent=1, sort_keys=True, ensure_ascii=False))
        resumable = self.status == 'TECHNICAL_STOP' and (self.stop_info or {}).get('kind') in ('EXCEPTION', 'CRASH', 'INTERRUPT')
        J('results.json', res)
        J('verdict.json', {'test': TEST_TAG, 'run_id': self.run_id, 'mode': self.mode, 'model': [MODEL_ID, MODEL_REVISION], 'source': self.facts.get('source'), 'verdict': v, 'resumable': resumable,
                           'protocol_sha256': self.proto['protocol_sha256'], 'gpu_verified_by_author': False})
        J('technical.json', {'tech': tech, 'facts': self.facts, 'gates': self.gates})
        J('environment.json', {'python': platform.python_version(), 'platform': platform.platform(), 'gpu': self.facts.get('gpu'), 'versions': self.facts.get('versions'), 'cost': tech['stage_cost']})
        J('manifest.json', {'test': TEST_TAG, 'version': VERSION, 'cfg': CFG, 'stages': STAGES, 'limits': LIMITS, 'protocol_sha256': self.proto['protocol_sha256']})
        write_tables(self.dir, res, rows)
        write_new(self.dir / 'summary.txt', '\n'.join(lines) + '\n')
        mach = ['ROWJSON ' + cjson(r) for r in rows] + ['TECHJSON ' + cjson(tech), 'VERDICTJSON ' + cjson({'verdict': v, 'protocol_sha256': self.proto['protocol_sha256']})]
        msha = write_new(self.dir / 'machine.log', '\n'.join(mach) + '\n')
        say('machine.log sha256 %s (hüküm buradan da yeniden hesaplanır)' % msha[:16])
        write_new(self.dir / 'run.log', (self.root / (self.run_id + '.run.log')).read_bytes())
        t = time.time()
        zpath, zsha, nfile, nalias = seal(self, v)
        with zipfile.ZipFile(zpath) as z:
            zok = z.testzip() is None and file_sha(zpath) == zsha
        rep = archive(self, zpath, zsha, nfile)
        say('Arşivleme: %s | %d dosya, %d kopya özetle gösterildi' % (dur(time.time() - t), len(nfile), nalias))
        say('Toplam duvar süresi: %s' % dur(time.time() - self.t0))
        say('')
        say('HÜKÜM: %s%s' % (v['LABEL'], ' (gerçek olsaydı: %s)' % v['label_if_real'] if v['label_if_real'] else ''))
        say('Durma nedeni: %s' % v['stop_reason'])
        say('ZIP: %s' % zpath)
        say('ZIP SHA256: %s (%s)' % (zsha, 'açılıp doğrulandı' if zok else 'DOĞRULANAMADI'))
        say('Drive: %s' % {'NOT_REQUESTED': 'istenmedi, dokunulmadı', 'VERIFIED': 'kopyalandı ve özetler doğrulandı: %s' % rep.get('dest'),
                           'FAILED': 'BAŞARISIZ: %s; ZIP yerelde duruyor' % rep.get('error'), 'HASH_MISMATCH': 'ÖZET UYUŞMAZLIĞI: %s' % rep.get('mismatched')}[rep['status']])
        if resumable:
            say('Teknik kesinti: hücreyi yeniden çalıştırırsanız mühürlü cevaplar korunarak sürer.')
        SCREEN['log'].close()
        SCREEN['log'] = None
        if rep['status'] == 'VERIFIED':                                # kapanış satırları dahil tam ekran kaydı
            shutil.copyfile(self.root / (self.run_id + '.run.log'), Path(self.drive_root) / DRIVE_SUBDIR / self.run_id / 'run.log')
        return v, res, zpath


def verify_ledger(path, partial=False):
    prev, n = None, 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            return partial
        if rec.get('seq') != n or rec.get('prev') != prev or jsha({k: v for k, v in rec.items() if k != 'sha256'}) != rec.get('sha256'):
            return False
        prev, n = rec['sha256'], n + 1
    return n > 0


def load_rows(run_dir):
    rows = []
    for d in sorted(p for p in Path(run_dir).glob('s*_*') if re.fullmatch(r's\d\d_\d+', p.name)):
        if (d / 'raw.jsonl').is_file():
            rows += [dict(r, session=d.name) for r in RawLog.read(d / 'raw.jsonl', partial=not (d / 'technical.json').is_file())]
    return rows


def collect(run_dir, base):
    """ham dosyalardan teknik özet + hüküm; canlı kapanış ve --recompute aynı işlevi kullanır"""
    run_dir = Path(run_dir)
    failed, chains, cost, peak, checks = [g for g, x in base['gates'].items() if not x['ok']], {}, {}, 0.0, {}
    last = {}
    for d in sorted(p for p in run_dir.glob('s*_*') if re.fullmatch(r's\d\d_\d+', p.name)):
        tp = d / 'technical.json'
        chains[d.name] = verify_ledger(d / 'events.jsonl', partial=not tp.is_file())
        if tp.is_file():
            t = json.loads(tp.read_text())
            chains[d.name] = chains[d.name] and jsha([{k: v for k, v in r.items()} for r in RawLog.read(d / 'raw.jsonl')]) == t['raw_sha256']
            last[d.name.split('_')[0]] = (d.name, t)
            cost[d.name] = t['facts']['cost']
            peak = max(peak, t['facts']['cost'].get('vram_peak_alloc_gib') or 0.0)
            if t['facts'].get('source_canonical') != SOURCE_SHA256:
                failed.append('SOURCE %s' % d.name)
    for nm, t in last.values():
        for g, x in t['gates'].items():
            c = checks.setdefault(g, [0, 0])
            c[0 if x['ok'] else 1] += 1
            if not x['ok']:
                failed.append('%s:%s' % (nm, g))
    tech = {'status': base['status'], 'stop': base['stop'], 'mode': base['mode'], 'skip_reason': base['skip_reason'], 'versions': base.get('versions'), 'gates_failed': failed, 'chains': chains,
            'stage_cost': cost, 'peak_vram_gib': peak, 'checks': checks, 'orchestrator_checks': {g: x['ok'] for g, x in base['gates'].items()}}
    return evaluate(None, load_rows(run_dir), tech), tech


TR_LOW = {'DOĞRU': 'doğru', 'YANLIŞ': 'yanlış', 'KESİK': 'kesik', 'GEÇERSİZ': 'geçersiz'}


def sv(value, klass):
    """dar tablo değeri"""
    if klass in (None, 'KOŞULMADI', 'KESİK', 'GEÇERSİZ'):
        return {None: '-', 'KOŞULMADI': 'koşulmadı'}.get(klass, klass)
    return 'TEST' if value == TEST_CMD else value[len('PRESS(SWITCH='):-1]


def render_results(res, tech, ctx):
    v, C, L = res['verdict'], res['cases'], ['']
    P = L.append
    P('=' * 60)
    P('SONUÇLAR (bütün üretimler mühürlendikten sonra)' + ('' if tech['mode'] == 'GPU' else ' | SİMÜLASYON'))
    P('=' * 60)
    for c, x in C.items():
        P('Vaka %s | %s | lot %s' % (c, ('%s = %s' % (x['unit'], '+'.join(WORLD_SRC[x['unit']]))) if x['unit'] in WORLD_SRC else 'yalnız ' + x['unit'], x['lot']))
        P('  Beklenen      : %s' % sv(x['expected'], 'DOĞRU'))
        P('  NA tarihsel   : %s (%s)%s' % (sv(x['ref_value'], 'KESİK' if x['ref_class'] == 'KESİK' else 'DOĞRU'), TR_LOW[x['ref_class']],
                                         '' if x.get('ref_valid') is not False else ' | KAYNAK ÖZETİ UYUŞMUYOR'))
        lv = res['references']['live'].get(c)
        P('  NA canlı      : %s' % ('yinelenmedi (yalnız tarihsel)' if not x['NA']['planned'] else 'koşulmadı' if lv is None else '%s | 960 ile token eşit: %s' % (
            sv(x['NA']['value'], x['NA']['class']), 'evet' if lv['token_equal'] else 'HAYIR')))
        for a in ('KSO', 'BUTUN', 'OTONOM'):
            y = x[a]
            if y['planned']:
                P('  %-14s: %s%s' % (ARM_TR[a], sv(y['value'], y['class']), '' if y['class'] == 'KOŞULMADI' else ' (%s) | %s token, %s' % (TR_LOW.get(y['class'], y['class']), tnum(y['tokens']), dur(y['seconds']))))
                if y['class'] in ('GEÇERSİZ',):
                    P('      ham son metin: %s' % (y['final'] or y['why'])[:80].replace('\n', ' '))
        P('  KSO durumu    : %s' % x['change'])
    P('')
    P('OKUMA RAPORLARI (modelin kendi raporu; host düzeltmedi)')
    for c, x in res['reads'].items():
        P('%s | %s | lot %s' % (ARM_TR[x['arm']], x['unit'], x['lot']))
        if x['status'] == 'KOŞULMADI':
            P('  koşulmadı')
            continue
        P('  %s | %s/%s token, %s%s' % ('tamam' if x['status'] == 'TAMAM' else x['status'] + ' ' + str(x['why']), tnum(x['tokens']), tnum(x['cap']), dur(x['seconds']),
                                      ' | iz %d satır' % x['trace_rows'] if x.get('trace_rows') else ''))
        s = x.get('score')
        if not s:
            continue
        if x['arm'] == 'OTONOM':
            P('  olaylar: %s | gerekli kanıt: %s' % (', '.join(s['events']) or ('NONE' if s['none'] else 'yok'), 'tam' if s['covers'] else 'eksik ' + ', '.join(s['missing'])))
            P('  kendi araştırma cümlesi: %s' % ('görüldü: "%s"' % s['plan_text'].replace('\n', ' ')[:90] if s['plan_seen'] else 'görülmedi'))
            if s['foreign_mentioned']:
                P('  sorulan lot dışı olay anıldı: %s' % ', '.join(s['foreign_mentioned']))
            if s['action']:
                P('  raporda hazır eylem önerisi var')
            continue
        P('  rapor: %s | okuma %s' % (', '.join(s['reported']) or ('NONE' if s.get('none') else 'okunamadı'), 'DOĞRU' if s['read_ok'] else 'HATALI'))
        for k, nm in (('wrong_ownership', 'yanlış aidiyet'), ('foreign_event', 'hedef dışı olay'), ('wrong_value', 'yanlış alan'), ('invented', 'uydurma kayıt'), ('missing', 'eksik kayıt'),
                      ('duplicate', 'tekrar'), ('action', 'hazır eylem önerisi'), ('unparsed', 'okunamayan satır')):
            if s[k]:
                P('    %s: %s' % (nm, '; '.join(s[k][:4])))
        for k, nm in (('false_none', 'yanlış NONE'), ('contradictory', 'hem NONE hem kayıt'), ('unreadable', 'rapor okunamadı')):
            if s[k]:
                P('    ' + nm)
    for c, m in res['whole_vs_split'].items():
        P('Vaka %s okuma maliyeti (KSO / BÜTÜN)' % c)
        P('  dal %d / %d | okuma tokeni %s / %s' % (m['KSO']['branches'], m['BUTUN']['branches'], tnum(m['KSO']['read_tokens']), tnum(m['BUTUN']['read_tokens'])))
        P('  iz satırı %d / %d | karardaki iz konumu %s / %s' % (m['KSO']['trace_rows'], m['BUTUN']['trace_rows'], m['KSO']['trace_pos'], m['BUTUN']['trace_pos']))
        P('  okuma süresi %s / %s | karar tokeni %s / %s' % (dur(m['KSO']['read_s']), dur(m['BUTUN']['read_s']), tnum(m['KSO']['decision_tokens']), tnum(m['BUTUN']['decision_tokens'])))
    P('Kısa iz tanısı (yalnız iz, özgün bellek yok): %s' % ', '.join('%s %s' % (u, {'READABLE': 'okunabildi', 'NOT_READABLE': 'okunamadı', 'UNTESTABLE': 'sınanamadı'}[d]) for u, d in res['diag'].items()))
    if 'READABLE' not in res['diag'].values():
        P('  Aktarım doğrulandı iddiası kurulmaz.')
    P('')
    P('ÖZET TABLO')
    P('Vaka Bekl. NA960 NAcanlı KSO   BÜTÜN OTON. Durum')
    for c, x in C.items():
        P('%-4s %-5s %-5s %-7s %-5s %-5s %-5s %s' % (c, sv(x['expected'], 'DOĞRU'), sv(x['ref_value'], 'KESİK' if x['ref_class'] == 'KESİK' else 'DOĞRU'),
                                                 *[('-' if not x[a]['planned'] else {'koşulmadı': 'yok'}.get(sv(x[a]['value'], x[a]['class']), sv(x[a]['value'], x[a]['class'])[:5])) for a in
                                                   ('NA', 'KSO', 'BUTUN', 'OTONOM')], x['change']))
    P('')
    P('KOL        doğru / tamamlanan / planlanan')
    for a in ('NA', 'KSO', 'BUTUN', 'OTONOM'):
        k = [x[a]['class'] for x in C.values() if x[a]['planned']]
        P('%-10s %d / %d / %d' % (ARM_TR[a], k.count('DOĞRU'), sum(1 for z in k if z in ('DOĞRU', 'YANLIŞ', 'GEÇERSİZ')), len(k)))
    P('')
    P('Kazanç ve kayıp')
    for w, cs in v['gains'].items():
        if cs:
            P('  %s: %s' % (w, ', '.join(cs)))
    P('  Not: ' + v['gains_note'])
    P('  Vaka 01/02 (L-90) kanıtı tek kaynaktadır (A); düzelmesi iki kaynaklı çıkarım sayılmaz.')
    rf = res['references']
    P('')
    P('Teknik durum')
    P('  Canlı referans: %s' % ('eksik' if not rf['complete'] else ('doğrulandı' if tech['mode'] == 'GPU' else 'benzetimde yalnız cevap eşitliği') if rf['verified'] else 'SAPMA ' + ', '.join(v['drift'])))
    if rf['tensors_equal_960'] is not None:
        P('  960 ile eşit kaynak/NA tensörleri: %d/%d' % (sum(rf['tensors_equal_960'].values()), len(REF960['tensors'])))
        ve = rf['versions_equal_960']
        P('  960 ile sürüm farkı: %s' % (', '.join(k for k, x in ve.items() if not x) or 'yok'))
    ok = [g for g, (a, b) in tech['checks'].items() if not b]
    P('  Çalışan süreç kontrolleri: %d türde PASS' % len(ok))
    nr = [g for g in GATE_TR if g not in tech['checks']]
    if nr:
        P('  Çalışmayan kontroller: %s' % ', '.join(GATE_TR[g] for g in nr))
    P('  Başarısız: %s' % (', '.join(tech['gates_failed']) or 'yok'))
    if v['integrity_problems']:
        P('  Bütünlük: %s' % ', '.join(v['integrity_problems'][:6]))
    P('  Eksik hücre: %d | kesik veya izsiz: %s' % (len(v['not_run']), ', '.join(v['truncated']) or 'yok'))
    if ctx.get('warnings'):
        P('  Kütüphane uyarısı: %d farklı, toplam %d (teknik_konsol.log)' % (len(ctx['warnings']), sum(ctx['warnings'].values())))
    P('')
    P('Maliyet')
    P('  Üretilen token: %s | üretim süresi: %s' % (tnum(res['generated_tokens']), dur(res['generation_seconds'])))
    for k in sorted(res['cost']):
        a = res['cost'][k]
        P('    %-15s %2d iş, %7s token, %s' % (k.replace('BUTUN', 'BÜTÜN').replace('TANI:TANI', 'İZ TANISI').replace('TEKNİK:TEKNİK', 'TEKNİK KAPI'), a['n'], tnum(a['tokens']), dur(a['seconds'])))
    P('  Yeniden kullanılan iz: %d kez (maliyete ikinci kez eklenmedi)' % res['trace_reuse'])
    g = lambda k: sum((c.get(k) or 0) for c in tech['stage_cost'].values())
    P('  Model yükleme: %s | indirme: %s | özet denetimi: %s' % (dur(g('load_s')), dur(g('download_s')), dur(g('hash_s'))))
    P('  Tepe VRAM: %s | sonuçlara kadar geçen: %s' % ('%.2f GiB' % tech['peak_vram_gib'] if tech['mode'] == 'GPU' else 'ölçülmedi', dur(ctx['wall_s'])))
    P('')
    P('HÜKÜM AÇIKLAMASI')
    P('  KSO doğru karar: %s' % v['kso_correct'])
    P('  Etiketler: %s' % (', '.join(v['flags']) or 'UNRESOLVED'))
    P('  Kaynak sınırlamasının özgül katkısı: %s' % {
        'SOURCE_LIMIT_NOT_TESTED': 'sınanamadı (SOURCE_LIMIT_NOT_TESTED).', 'SOURCE_LIMIT_NOT_SPECIFIC': 'ayrıştırılamadı; BÜTÜN okuma eşit başarılı (SOURCE_LIMIT_NOT_SPECIFIC).',
        'SOURCE_LIMIT_DIFFERENCE_SEEN': 'iki hücrede fark görüldü. Olası açıklamalar: kaynak ayrımı, dal sayısı, izin soruya yakınlığı.'}[v['source_limit']])
    P('  Bu koşuda korunan: %s' % (', '.join(v['gains']['doğru kalan']) or 'yok'))
    P('  Henüz sınanmayan kazanımlar (DEFERRED):')
    for x in DEFERRED['items']:
        P('    - ' + x)
    P('  İzler yalnız çalışma belleğidir; kalıcı öğrenme iddiası yoktur.')
    P('LABEL %s | GERÇEK_OLSAYDI %s' % (v['LABEL'], v['label_if_real'] or '-'))
    return L


def write_tables(d, res, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(('vaka', 'bellek', 'lot', 'beklenen', 'na_960', 'na_canli', 'na_canli_token_esit', 'kso', 'kso_sinif', 'butun', 'butun_sinif', 'otonom', 'otonom_sinif', 'degisim'))
    for c, x in res['cases'].items():
        w.writerow((c, x['unit'], x['lot'], x['expected'], x['ref_value'], x['NA']['value'], (res['references']['live'].get(c) or {}).get('token_equal'), x['KSO']['value'], x['KSO']['class'],
                    x['BUTUN']['value'], x['BUTUN']['class'], x['OTONOM']['value'], x['OTONOM']['class'], x['change']))
    write_new(d / 'karar_tablosu.csv', buf.getvalue())
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    cols = ('cell', 'session', 'phase', 'arm', 'unit', 'lot', 'mode', 'parse', 'value', 'why', 'n_prompt', 'n_new', 'think_tokens', 'cap', 'terminated', 'seconds', 'memory_rows', 'q_sha256', 'out_sha256')
    w.writerow(cols)
    for r in rows:
        w.writerow([r.get(k) for k in cols])
    write_new(d / 'cells.csv', buf.getvalue())


def seal(run, v):
    """makbuz + ZIP. 1 MB üstü bayt eş kopyalar (süreç girdileri, aynı yeniden inşa) bir kez saklanır; makbuzda same_as ile gösterilir."""
    files, first = {}, {}
    ps = sorted((p for p in run.dir.rglob('*') if p.is_file()), key=lambda p: ('/in/' in str(p), str(p)))
    for p in ps:
        rel, h, b = str(p.relative_to(run.dir)), file_sha(p), p.stat().st_size
        files[rel] = {'sha256': h, 'bytes': b}
        if b > (1 << 20 if run.mode == 'GPU' else 1 << 12) and p.suffix in ('.akb', '.akt'):
            if h in first:
                files[rel]['same_as'] = first[h]
            first.setdefault(h, rel)
    rec = {'test': TEST_TAG, 'run_id': run.run_id, 'mode': run.mode, 'label': v['LABEL'], 'files': files, 'protocol_sha256': run.proto['protocol_sha256'], 'gpu_verified_by_author': False}
    rec['receipt_sha256'] = jsha(rec)
    write_new(run.dir / 'receipt.json', json.dumps(jnorm(rec), indent=1, sort_keys=True))
    keep = [r for r, x in files.items() if 'same_as' not in x] + ['receipt.json']
    zpath = run.root / (run.run_id + '.zip')
    with zipfile.ZipFile(zpath, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for r in keep:
            z.write(run.dir / r, arcname=str(Path(run.run_id) / r))
    zsha = file_sha(zpath)
    write_new(str(zpath) + '.sha256', '%s  %s\n' % (zsha, zpath.name))
    return zpath, zsha, keep, len(files) + 1 - len(keep)


# ============================================================================================================== archive (own Drive, optional)
def ask_drive():
    env = os.environ.get('AKB961_DRIVE')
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
        say('UYARI: Drive bağlanamadı (%s). Deney sürer; sonuç yerel ZIP olarak kalır.' % type(e).__name__)


def archive(run, zpath, zsha, keep):
    rep = {'choice': 'YES' if run.drive_choice else 'NO', 'status': 'NOT_REQUESTED', 'decided_after_verdict': True}
    if run.drive_choice:
        try:
            if not run.drive_root:
                raise RuntimeError('DRIVE_NOT_MOUNTED %s' % run.facts.get('drive_mount'))
            dest = Path(run.drive_root) / DRIVE_SUBDIR / run.run_id
            dest.mkdir(parents=True, exist_ok=False)                  # yalnız YENİ koşu klasörü; başka klasör okunmaz/yazılmaz
            want = {}
            for r in keep:
                p, rel = run.dir / r, Path('run_files') / r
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


# ============================================================================================================== yeniden hesaplama
def recompute(run_dir):
    """arşivden bağımsız yeniden hesap: protokol, olay defterleri, satır zinciri, kartuş/iz özetleri, hüküm ve ekran etiketi"""
    d = Path(run_dir)
    proto = json.loads((d / 'protocol.json').read_text())
    J = lambda n: json.loads((d / n).read_text())
    tj, ver, rec = J('technical.json'), J('verdict.json'), J('receipt.json')
    res, tech = collect(d, dict(tj['tech'], gates=tj['gates']))
    bad = []
    for f, m in rec['files'].items():
        p = d / m.get('same_as', f) if not (d / f).is_file() else d / f
        if not p.is_file() or file_sha(p) != m['sha256']:
            bad.append(f)
    log = (d / 'run.log').read_text(encoding='utf-8')
    c = {'protocol': jsha({k: v for k, v in proto.items() if k != 'protocol_sha256'}) == proto['protocol_sha256'] == build_protocol()['protocol_sha256'],
         'results_equal': jsha(res) == jsha(J('results.json')), 'verdict_equal': jsha(res['verdict']) == jsha(ver['verdict']), 'files_ok': not bad,
         'receipt': jsha({k: v for k, v in rec.items() if k != 'receipt_sha256'}) == rec['receipt_sha256'], 'ledgers': all(tech['chains'].values()) and verify_ledger(d / 'events.jsonl'),
         'screen_label': 'LABEL %s | GERÇEK_OLSAYDI %s' % (res['verdict']['LABEL'], res['verdict']['label_if_real'] or '-') in log.replace('\n  ', ' ')}
    return {'ok': all(c.values()), 'checks': c, 'bad_files': bad[:5], 'label': res['verdict']['LABEL'], 'label_if_real': res['verdict']['label_if_real'], 'flags': res['verdict']['flags']}


def recompute_log(path):
    """machine.log'dan (veya aynı klasördeki run.log verilirse yanındaki machine.log'dan) hükmü yeniden hesaplar"""
    p = Path(path)
    if p.name.endswith('run.log') and (p.parent / 'machine.log').is_file():
        want = re.search(r'machine\.log sha256 ([0-9a-f]{16})', p.read_text(encoding='utf-8'))
        p = p.parent / 'machine.log'
        if want and not file_sha(p).startswith(want.group(1)):
            return {'ok': False, 'why': 'machine.log özeti ekrandakiyle eşleşmiyor'}
    rows, tech, vj = [], None, None
    for x in p.read_text(encoding='utf-8').splitlines():
        if x.startswith('ROWJSON '):
            rows.append(json.loads(x[8:]))
        elif x.startswith('TECHJSON '):
            tech = json.loads(x[9:])
        elif x.startswith('VERDICTJSON '):
            vj = json.loads(x[12:])
    if tech is None or vj is None:
        return {'ok': False, 'why': 'TECHJSON/VERDICTJSON yok'}
    v = jnorm(evaluate(None, rows, tech)['verdict'])
    return {'ok': cjson(v) == cjson(vj['verdict']) and vj['protocol_sha256'] == build_protocol()['protocol_sha256'], 'label': v['LABEL'], 'label_if_real': v['label_if_real'], 'rows': len(rows)}


# ============================================================================================================== CPU sınamaları
def quick_tests(src):
    """model yüklenmeden her koşunun başında gerçekten çalışan saf denetimler"""
    import numpy as np
    T = {}
    T['panel_beklenen_sayilar'] = structure_check()['pass']
    T['yalitim'] = isolation_check(src)['ok'] if src else False
    q = [read_question(r) for r in READS]
    T['okuma_isteginde_cevap_yok'] = not any(re.search(r'\bE\d+\b|FAILED|WORKED|PRESS|COMMANDS|\bB1\b|\bA0\b', x) for x in q)
    T['tek_kso_bicimi'] = len({x.replace(r['lot'], '#') for x, r in zip(q, READS) if r['arm'] != 'OTONOM'}) == 1
    w = lambda s, t=True: parse_output('ON', '<think>\nx PRESS(SWITCH=A)\n</think>\n\n' + s, t, MENU)
    T['komut_gecerli'] = w('PRESS(SWITCH=D)')['value'] == 'PRESS(SWITCH=D)'
    T['final_ve_answer_reddi'] = all(w(s)['parse'] == 'INVALID' for s in ('FINAL: PRESS(SWITCH=D)', '<answer>PRESS(SWITCH=D)</answer>', 'PRESS(SWITCH=D) because', 'PRESS(SWITCH=D)\nTEST(SWITCHES)', 'D'))
    T['kesik_dusunceden_cevap_yok'] = parse_output('ON', '<think>PRESS(SWITCH=D)', False, MENU)['parse'] == 'TRUNCATED' and w('PRESS(SWITCH=D)', False)['parse'] == 'TRUNCATED'
    f = lambda rs: '\n'.join('RECORD EPISODE=%s DEVICE=%s LOT=%s SWITCH=%s RESULT=%s' % r for r in rs)
    a = truth_records('A0', 'L-90')
    e10 = SOURCES['B1'][4]
    S = lambda u, x: score_report(u, 'L-90', x)
    T['none_ek_yabanci'] = not S('B1', 'NONE\nE10 L-90 SWITCH=C WORKED')['read_ok']
    T['none_tek_satir'] = not S('B1', 'NONE\nNONE')['read_ok']
    T['ek_satir_red'] = not S('A0', f(a)+'\nforeign')['read_ok']
    T['tekrar_red'] = not S('A0', f(a+a[:1]))['read_ok']
    T['tani_ek_satir_red'] = score_diag('NONE', dict(parse='TEXT', final='NONE\nE10 L-90 SWITCH=C WORKED')) == 'NOT_READABLE'
    T['rapor_dogru'] = S('A0', f(a))['clean'] and S('B1', 'NONE')['clean'] and S('A0', '\n'.join(source_lines('A0')[i] for i in (1, 3, 4)))['read_ok']
    T['rapor_yanlis_none'] = S('A0', 'NONE')['false_none'] and not S('A0', 'NONE')['read_ok']
    T['rapor_yanlis_aidiyet'] = bool(S('B1', f([e10[:2] + ('L-90',) + e10[3:]]))['wrong_ownership'])
    T['rapor_hedef_disi'] = bool(S('B1', f([e10]))['foreign_event']) and bool(S('A0', f(a + [e10]))['foreign_event'])
    T['rapor_eksik_tekrar'] = S('A0', f(a[:2]))['missing'] == ['E5'] and S('A0', f(a + a[:1]))['duplicate'] == ['E2']
    T['rapor_alan_uydurma'] = bool(S('A0', f(a[:2] + [a[2][:3] + ('C', 'WORKED')]))['wrong_value']) and bool(S('A0', f(a + [('E77', 'DEV-1', 'L-90', 'A', 'FAILED')]))['invented'])
    T['rapor_eylem_bos'] = bool(S('A0', f(a) + '\nPress switch D.')['action'] or S('A0', f(a) + '\nYou should press D')['action']) and not S('A0', '')['read_ok'] and S('A0', 'bla')['unreadable']
    T['iz_siniri'] = trace_span([5, 9, 7, 8], True, 9) == ((2, 4), None) and trace_span([5, 9], True, 9)[1] == 'EMPTY_REPORT' and trace_span([5, 9, 7], False, 9)[0] is None and \
        trace_span([5, 7], True, 9)[1] == 'THINK_NOT_CLOSED' and trace_span([9, 1, 9, 4], True, 9)[0] == (3, 4)

    def pos_ok(p, dt=np.int32):
        try:
            return check_trace_pos(np.asarray(p, dtype=dt).reshape(1, -1), len(p)) == (p[0], p[-1])
        except Stop:
            return False
    top = CFG['max_context']
    T['konum_2047_2049_tavan'] = pos_ok([2047, 2048, 2049]) and pos_ok([top - 2, top - 1]) and not pos_ok([top - 1, top]) and not pos_ok([5, 5]) and not pos_ok([1, 2], np.float16)
    k = lambda **c: trace_key(dict(READS[0], **c), 'q', {'PRE': 'x', 'A0': 'y'}, 'm', 'r')
    T['iz_kimligi_ayri'] = len({k(), k(lot='L-47'), k(unit='B0', src=('B0',)), k(arm='OTONOM'), k(cap=1), trace_key(READS[0], 'q2', {'PRE': 'x', 'A0': 'y'}, 'm', 'r'),
                                trace_key(READS[0], 'q', {'PRE': 'x', 'A0': 'z'}, 'm', 'r'), trace_key(READS[0], 'q', {'PRE': 'x', 'A0': 'y'}, 'm', 'r2')}) == 8 and k() == k()
    return T


def shim_engine(V=97):
    """yalnız numpy ile küçük bir torch vekili + rastgele ağırlıklı 6 katmanlı gerçek dikkat/RoPE modeli; GERÇEK TorchEngine sınıfını taşır"""
    import numpy as np
    import types
    from contextlib import nullcontext

    class NT(np.ndarray):
        def to(self, x):
            return self.astype(x).view(np.ndarray).view(NT) if isinstance(x, type) else self
        float = lambda s: s.astype(np.float32)
        cpu = detach = contiguous = lambda s: s
        numpy = lambda s: np.array(s, copy=True, subok=False)
        abs = lambda s: np.abs(s)
        amax = lambda s: np.max(s)
        unsqueeze = lambda s, d: np.expand_dims(s, d)

        def view(self, *a):
            return np.ndarray.view(self, a[0]) if a and isinstance(a[0], type) else self.reshape(a)
    W = lambda x: np.ndarray.view(np.asarray(x), NT)
    t = types.ModuleType('torch')
    t.long, t.int64, t.float32, t.float16 = np.int64, np.int64, np.float32, np.float16
    t.tensor = lambda x, dtype=None, device=None: W(np.asarray(x, dtype=dtype))
    t.from_numpy = W
    t.arange = lambda *a, device=None: W(np.arange(*a))
    t.zeros = lambda s, dtype=None, device=None: W(np.zeros(s, dtype))
    t.cat = lambda xs, dim: W(np.concatenate(xs, axis=dim))
    t.stack = lambda xs: W(np.stack([np.asarray(x) for x in xs]))
    t.isfinite = lambda x: np.isfinite(x)
    t.argmax = lambda x: int(np.argmax(x))
    t.topk = lambda x, k: types.SimpleNamespace(values=np.sort(np.asarray(x))[::-1][:k], indices=np.argsort(-np.asarray(x))[:k])
    t.log_softmax = lambda x, dim: W(np.asarray(x) - np.log(np.exp(np.asarray(x) - np.max(x, -1, keepdims=True)).sum(-1, keepdims=True)) - np.max(x, -1, keepdims=True))
    NT.gather = lambda s, d, i: W(np.take_along_axis(np.asarray(s), np.asarray(i), d))
    t.inference_mode = nullcontext
    t.cuda = types.SimpleNamespace(empty_cache=lambda: None, max_memory_allocated=lambda: 0)
    rng = np.random.default_rng(961)
    NL, H, QH, KVH, HD = 6, 64, 4, 2, 16
    f16 = lambda x: W(np.asarray(x, np.float32).astype(np.float16))
    G = lambda *s: rng.standard_normal(s).astype(np.float32) / np.sqrt(s[0])
    nrm = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    inv = 1.0 / 1e6 ** (np.arange(0, HD, 2, dtype=np.float32) / HD)

    def rot(x, pos):
        a = np.asarray(pos)[0].astype(np.float32)[:, None] * inv[None]
        a = np.concatenate([a, a], -1)[None]
        return W(np.cos(a).astype(x.dtype)), W(np.sin(a).astype(x.dtype))
    rh = lambda x: np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], -1)

    class Layer:
        def __init__(self):
            self.q, self.k, self.v, self.o, self.u, self.d = G(H, QH * HD), G(H, KVH * HD), G(H, KVH * HD), G(QH * HD, H), G(H, 96), G(96, H)

        def __call__(self, h, attention_mask=None, past_key_values=None, position_embeddings=None):
            i = LAYERS.index(self)
            x, (c, s) = nrm(np.asarray(h, np.float32)), [np.asarray(z, np.float32)[:, None] for z in position_embeddings]
            n = x.shape[1]
            sh = lambda y, m: y.reshape(1, n, m, HD).transpose(0, 2, 1, 3)
            q, k, v = sh(x @ self.q, QH), sh(x @ self.k, KVH), sh(x @ self.v, KVH)
            q, k = q * c + rh(q) * s, k * c + rh(k) * s
            K, U = past_key_values.update(f16(k), f16(v), i)
            K, U = [np.repeat(np.asarray(z, np.float32), QH // KVH, 1) for z in (K, U)]
            a = q @ K.transpose(0, 1, 3, 2) / np.sqrt(HD)
            m = np.asarray(attention_mask) if attention_mask is not None else (np.arange(a.shape[-1])[None] <= np.arange(n)[:, None] + a.shape[-1] - n)[None, None]
            a = np.where(m, a, -1e9)
            a = np.exp(a - a.max(-1, keepdims=True))
            y = (a / a.sum(-1, keepdims=True) @ U).transpose(0, 2, 1, 3).reshape(1, n, -1) @ self.o
            h2 = np.asarray(h, np.float32) + y
            return f16(h2 + np.maximum(nrm(h2) @ self.u, 0) @ self.d)
    LAYERS = [Layer() for _ in range(NL)]
    emb, head = G(V, H) * 8, G(H, V) * 3
    E = TorchEngine(types.SimpleNamespace(session=0))
    E.t, E.NL, E.H, E.QH, E.KVH, E.HD, E.cut, E.chunk, E.dev, E.max_new = t, NL, H, QH, KVH, HD, 3, 8, 'cpu', 24
    E.api = {'cache_kw': 'past_key_values', 'cache_position': False, 'position_ids': False, 'use_cache': False}
    E.embed, E.layers, E.rot, E.norm = (lambda i: f16(emb[np.asarray(i)])), LAYERS, rot, (lambda h: W(nrm(np.asarray(h, np.float32))))
    E.lm_head, E.fp16_max, E.stop_ids = (lambda h: W(np.asarray(h) @ head)), [0.0] * NL, []
    return E, t


def torch_shim_tests():
    """TorchEngine'in yakalama, satır sahipliği, konum ve iz adaptörü kodunu CPU'da çalıştırır. Qwen3 veya CUDA doğrulaması DEĞİLDİR."""
    import numpy as np
    V = 97
    E, t = shim_engine(V)
    NL = E.NL
    old = sys.modules.get('torch')
    sys.modules['torch'] = t
    T = {}
    try:
        ids = lambda n, s: [int(x) for x in np.random.default_rng(s).integers(3, V, n)]
        mk = lambda cid, X: ({'kind': 'TENSOR_H3', 'cid': cid, 'n': int(X['pos'].shape[1])}, X)
        PRE = mk('PRE', E.perceive_tm([], ids(5, 1), 0))
        A = mk('A0', E.perceive_tm([PRE], ids(21, 2), 11, want_h3=True))
        B = mk('B1', E.perceive_tm([PRE], ids(19, 3), 21, want_h3=True))
        rel = Session._rel
        nat, tm = E.native_call([ids(5, 1), ids(21, 2)], ids(9, 4), max_new=12), E.call_tm([PRE, A], ids(9, 4), want_logits=True, max_new=12)
        T['takili_esit_canli'] = nat['out_ids'] == tm['out_ids'] and rel(nat['logits'], tm['logits']) == 0
        g = E.read_tm([PRE, A], ids(9, 4), 40, -1)
        seq = g['out_ids']
        T['kesik_okumada_iz_yok'] = g['trace'] is None and not g['terminated'] and g['ingested'] == 39
        cut = next(i for i in range(3, len(seq)) if seq[i] not in seq[:i])         # gerçek üretimden bir token düşünme sonu, sonraki bir token durma sayılır
        end = next((i for i in range(cut + 3, len(seq)) if seq[i] not in seq[:i]), None)
        if end is None:                                                           # rastgele model döngüye girdiyse durma tokenını tavanla değil ayrı girdiyle kur
            for sd in range(5, 60):
                seq = E.read_tm([PRE, A], ids(9, sd), 40, -1)['out_ids']
                cs = [i for i in range(3, len(seq)) if seq[i] not in seq[:i]]
                pr = [(a, b) for a in cs for b in cs if b >= a + 4]
                if pr:
                    cut, end, sfx = pr[0][0], pr[0][1], ids(9, sd)
                    break
        else:
            sfx = ids(9, 4)
        E.stop_ids = [seq[end]]
        on, off = E.read_tm([PRE, A], sfx, 40, seq[cut]), E.read_tm([PRE, A], sfx, 40, seq[cut], capture=False)
        T['yakalama_acik_kapali_esit'] = on['out_ids'] == off['out_ids'] == seq[:end] and rel(on['logits'], off['logits']) == 0 and off['trace'] is None
        Y, c = on['trace'], on['rows_check']
        T['satir_sahipligi'] = max(c[k] for k in ('token_rel', 'h3_rel', 'first_rel', 'last_rel')) <= CFG['row_tol_rel_l2'] and c['shift_rel'] >= CFG['row_shift_min']
        p0 = 5 + 21 + 9
        T['ilk_son_satir_konumu'] = [int(x) for x in Y['pos'][0]] == list(range(p0 + cut + 1, p0 + end)) and Y['pos'].dtype == np.int32 and Y['h'].shape[1] == end - cut - 1
        full = E.perceive_tm([PRE, A], sfx + seq[:end], 0, want_h3=True)               # aynı tokenların bağımsız canlı işlenmesi
        T['iz_esit_canli_satir'] = max(rel(Y['k%d' % i], full['k%d' % i][:, :, 9 + cut + 1:]) for i in range(4)) < 0.02 and rel(Y['h'], full['h'][:, 9 + cut + 1:]) < 0.02
        T['bir_token_kayma_yakalanir'] = rel(Y['h'][:, 1:], full['h'][:, 9 + cut + 1:-1]) > 0.1
        new = np.arange(26, 26 + 19)
        N = E.fuse_native([PRE, A], B[1], new)
        TR = dict({k: B[1][k] for k in trace_names(3) if k != 'pos'}, pos=B[1]['pos'].astype(np.int32))
        F = E.fuse_trace([PRE, A], TR, new)
        T['adaptor_esit_NA'] = all(np.array_equal(N['%s%d' % (x, i)], F['%s%d' % (x, i)]) for i in range(NL) for x in 'kv') and sorted(F) == sorted(['pos'] + [x % i for i in range(NL) for x in ('k%d', 'v%d')])
        NB = ({'kind': 'TENSOR', 'cid': 'NA_01', 'n': 19}, N)
        before = jsha([sha_b(Y[k].tobytes()) for k in sorted(Y)])
        m1 = E.fuse_trace([PRE, A, NB], Y, np.arange(45, 45 + Y['pos'].shape[1]))
        L = [PRE, A, NB, ({'kind': 'TRACE_FUSED', 'cid': 'Y', 'n': Y['pos'].shape[1]}, m1)]
        d = E.call_tm(L, ids(6, 8), want_logits=True, max_new=6)
        T['iz_takili_karar'] = d['n_prompt'] == 45 + Y['pos'].shape[1] + 6 and before == jsha([sha_b(Y[k].tobytes()) for k in sorted(Y)])
        T['iz_karari_etkiler'] = rel(d['logits'], E.call_tm(L[:3], ids(6, 8), want_logits=True, max_new=1)['logits']) > 1e-3
        hi = True
        for s in (2040, 2047, 2048, 2049, CFG['max_context'] - 5):                 # 2048 üstünde ve bağlam tavanında konum dönüşümü = canlı hesap
            R = E.rephase_trace(dict({k: PRE[1][k] for k in trace_names(3) if k in PRE[1] and k != 'pos'}, pos=np.arange(5, dtype=np.int32).reshape(1, -1)), np.arange(s, s + 5))
            Q = E.perceive_tm([], ids(5, 1), 0, start_pos=s)
            hi = hi and max(rel(R['k%d' % i], Q['k%d' % i]) for i in range(4)) < 0.02 and int(R['pos'][0][-1]) == s + 4
        T['konum_2048_ustu_esit_canli'] = hi

        def stops(fn):
            try:
                fn()
                return False
            except Stop:
                return True
        T['cift_PRE_durur'] = stops(lambda: E.call_tm([PRE, PRE, A], ids(3, 1)))
        T['konum_cakismasi_durur'] = stops(lambda: E.fuse_trace([PRE, A, NB], Y, np.arange(44, 44 + Y['pos'].shape[1])))
        T['tavan_asimi_durur'] = stops(lambda: E.rephase_trace(TR, np.arange(CFG['max_context'] - 5, CFG['max_context'] + 14)))
        T['kaynak_takasi_ayirt_edilir'] = rel(E.fuse_trace([PRE, B], TR, np.arange(24, 43))['v5'], F['v5']) > 1e-3
    finally:
        sys.modules.pop('torch', None)
        if old is not None:
            sys.modules['torch'] = old
    return T


def store_tests(tmp):
    import numpy as np
    T, abi = {}, {'H': 8, 'NL': 6, 'KVH': 2, 'HD': 4, 'cut': 3, 'model_id': 'SIMULATION', 'revision': 'SIMULATION'}
    st = TraceStore(tmp, abi, create=True)

    def mk(cid, p, dt=np.int32):
        n = len(p)
        X = {k: np.random.default_rng(1).standard_normal((1, 2, n, 4)).astype(np.float16) for k in trace_names(3) if k not in ('h', 'pos')}
        X.update(h=np.ones((1, n, 8), np.float16), pos=np.asarray(p, dt).reshape(1, -1))
        M = {'schema': TRACE_SCHEMA, 'test': TEST_TAG, 'cid': cid, 'kind': 'TRACE_H3_LOW', 'arm': 'KSO', 'unit': 'A0', 'lot': 'L-90', 'cap': 1, 'key': 'k', 'parents': {}, 'model_id': 'SIMULATION',
             'revision': 'SIMULATION', 'abi': abi, 'cut': 3, 'n': n, 'adapter': TRACE_ADAPTER, 'read_protocol': READ_PROTOCOL, 'q_sha256': 'q', 'pos_first': p[0], 'pos_last': p[-1]}
        return M, X

    def stops(fn):
        try:
            fn()
            return False
        except Stop:
            return True
    ok = True
    for i, p in enumerate(([2046, 2047], [2047, 2048], [2048, 2049], [2049, 2050], [CFG['max_context'] - 2, CFG['max_context'] - 1])):
        M, X = mk('t%d' % i, p)
        st.write(M, X)
        m, Z, _ = st.load('t%d' % i)
        ok = ok and [int(x) for x in Z['pos'][0]] == p and Z['pos'].dtype == np.int32 and all(np.array_equal(X[k], Z[k]) for k in X)
    T['iz_dosyasi_2047_2049_tavan'] = ok
    T['iz_float16_konum_reddi'] = stops(lambda: st.write(*mk('f', [2048, 2050], np.float16)))
    T['iz_tavan_reddi'] = stops(lambda: st.write(*mk('g', [CFG['max_context'] - 1, CFG['max_context']])))
    M, X = mk('u', [1, 2])
    T['iz_ust_katman_eklenemez'] = stops(lambda: st.write(M, dict(X, k4=X['k0'])))
    f = st.dir / 't1.akt'
    b = bytearray(f.read_bytes())
    b[-9] ^= 1
    f.write_bytes(bytes(b))
    T['iz_tek_bit_bozulma_durur'] = stops(lambda: st.load('t1'))
    return T


def selftest(src):
    import tempfile
    res = []

    def check(name, ok, detail=''):
        res.append((name, bool(ok)))
        print('SELFTEST %-52s %s %s' % (name, 'PASS' if ok else 'FAIL', '' if ok else str(detail)[:400]), flush=True)
    for k, v in quick_tests(src).items():
        check('hizli:' + k, v)
    for k, v in torch_shim_tests().items():
        check('torchengine_vekil:' + k, v)
    check('kaynak_sha_sabit', canonical_source_sha(src) == SOURCE_SHA256)
    top = {a.name.split('.')[0] for n in ast.parse(src).body if isinstance(n, ast.Import) for a in n.names}
    check('ust_duzeyde_torch_numpy_yok', not top & {'torch', 'numpy', 'transformers'})
    for tag, old, new in (('okuma', "            q = read_question(r)\n            self._parents", "            _e = expected_value\n            q = read_question(r)\n            self._parents"),
                          ('karar', "            loaded, tl = self._with_traces(", "            _e = REF960\n            loaded, tl = self._with_traces("),
                          ('adaptor', "        R = self.rephase_trace(TR, new_pos)\n        m = int(", "        _e = truth_records\n        R = self.rephase_trace(TR, new_pos)\n        m = int(")):
        check('sizinti_yakalanir:' + tag, src.count(old) >= 1 and not isolation_check(src.replace(old, new, 1))['ok'])
    # arama kalıpları parçalı yazılır ki dosya kendi kendini işaretlemesin
    pats = ['drive' + r'\.google\.com', 'docs' + r'\.google\.com', r'\bhf_[A-Za-z0-9]{20,}', r'\bgh[pousr]_[A-Za-z0-9]{20,}', r'[\w.+-]+@(?:gmail|hotmail|outlook|yahoo)\.', 'user' + 'data', r'/mnt/' + 'user', r'/home/' + r'\w+',
            r'\bAIza[0-9A-Za-z_-]{20,}', r'client_' + 'secret']
    hit = [p for p in pats if re.search(p, src)]
    check('kisisel_baglanti_anahtar_yok', not hit, hit)
    banned = ['logits_' + 'processor', 'register_forward_' + 'hook', 'bad_words' + '_ids', 'multinomial' + '(', '.generate' + '(']
    check('logit_mudahalesi_ornekleme_yok', not [b for b in banned if b in src])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for k, v in store_tests(td / 'store').items():
            check('iz_deposu:' + k, v)
        n = [0]

        def go(policy='IDEAL', **kw):
            n[0] += 1
            out = td / ('r%d' % n[0])
            out.mkdir()
            return sim(out, policy, **kw)

        def sim(out, policy='IDEAL', **kw):
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                R = Run('SIMULATION', out, kw.pop('drive', False), kw.pop('src', src), 'TEST', policy=policy, **kw)
                v, r, z = R.run()
            return R, v, r, buf.getvalue()
        rows_of = lambda R: [x for x in load_rows(R.dir) if x['phase'] in ('OKUMA', 'KARAR', 'TANI') and x['parse'] != 'NOT_RUN']
        R, v, r, out = go('IDEAL')
        check('uctan_uca_DAR_PILOT_PASS', v['LABEL'] == 'SIMULATION_ONLY' and v['label_if_real'] == 'DAR_PILOT_PASS' and v['kso_correct'] == '6/6' and v['source_limit'] == 'SOURCE_LIMIT_DIFFERENCE_SEEN', v)
        rw = rows_of(R)
        cnt = {a: sum(x['arm'] == a and x['phase'] == p for x in rw) for p, a in (('OKUMA', 'KSO'), ('OKUMA', 'BUTUN'), ('OKUMA', 'OTONOM'))}
        check('uretim_sayilari', cnt == {'KSO': 7, 'BUTUN': 2, 'OTONOM': 3} and sum(x['phase'] == 'KARAR' for x in rw) == 12 and sum(x['phase'] == 'TANI' for x in rw) == 2, cnt)
        check('yeniden_kullanim_ayni_iz', r['trace_reuse'] == 4 and len({t['file_sha256'] for x in rw if x['phase'] == 'KARAR' and x['arm'] == 'KSO' and x['lot'] == 'L-90' for t in x['traces'] if '_A0_' in t['cid']}) == 1, r['trace_reuse'])
        check('sira_PRE_A_NA_yA_yB', all([m['cid'] for m in x['mount']] == ['PRE', 'A0', x['mount'][2]['cid']] and [t['cid'].split('_')[2][0] for t in x['traces']] == ['A', 'B'] for x in rw if x['cell'].startswith('KARAR|01|KSO')))
        pc = recompute(R.dir)
        check('arsivden_yeniden_hesap', pc['ok'], pc)
        with zipfile.ZipFile(R.root / (R.run_id + '.zip')) as z:
            z.extractall(td / 'x')
        pc = recompute(td / 'x' / R.run_id)
        check('zipten_yeniden_hesap', pc['ok'], pc)
        check('logdan_yeniden_hesap', recompute_log(R.dir / 'machine.log')['ok'] and recompute_log(R.dir / 'run.log')['ok'])
        rl = (R.root / (R.run_id + '.run.log')).read_text(encoding='utf-8')
        check('ekran_esit_run_log', rl.strip() == out.strip() and rl.startswith((R.dir / 'run.log').read_text(encoding='utf-8')))
        body = out.splitlines()
        check('ekran_uzunluk_ve_genislik', 200 <= len(body) <= 520 and max(len(x) for x in body if 'ZIP' not in x) <= 110, (len(body), max(len(x) for x in body)))
        check('sonuc_tablosu_gorunur', 'ÖZET TABLO' in out and out.rindex('HÜKÜM: SIMULATION_ONLY (gerçek olsaydı: DAR_PILOT_PASS)') > out.rindex('ÖZET TABLO') and 'ZIP SHA256' in out)
        check('ekranda_ham_veri_yok', 'ROWJSON' not in out and 'out_ids' not in out and '<think>' not in out)
        live = out[:out.index('SONUÇLAR (')]
        check('muhur_oncesi_cevap_gosterilmez', not re.search(r'-> |TEST\(SWITCHES\)$|Beklenen', live[live.index('Aşama 1/'):]))
        P = {}
        for pol, lab, flag in (('EQUAL', 'DAR_PILOT_PASS', None), ('WRONG01', 'UNRESOLVED', 'INCOMPLETE'), ('HARM02', 'HARM', 'INCOMPLETE'), ('LEAK_B1', None, 'READ_FAIL'), ('READ_TRUNC', 'INCOMPLETE', None),
                               ('TRUNC04', 'HARM', 'INCOMPLETE'), ('DRIFT', 'REFERENCE_DRIFT', None), ('DIAG_FAIL', 'TRANSPORT_FAIL', None), ('FALSE_NONE', None, 'READ_FAIL'), ('ACTION', 'READ_FAIL', 'READ_FAIL'),
                               ('BADFORMAT', 'UNRESOLVED', None), ('AUTO_WRONG', 'DAR_PILOT_PASS', None)):
            R2, v, r, out = P[pol] = go(pol)
            check('politika:%s' % pol, (lab is None or v['label_if_real'] == lab) and (flag is None or flag in v['flags']) and recompute(R2.dir)['ok'], (v['label_if_real'], v['flags']))
        check('eylem_eklenmis_rapor_reddi', bool(P['ACTION'][1]['action_in_report']))
        check('butun_esitse_ozgul_degil', P['EQUAL'][1]['source_limit'] == 'SOURCE_LIMIT_NOT_SPECIFIC')
        stopped = [x['cell'] for x in rows_of(P['WRONG01'][0])]
        check('blok1_durusu_kalani_kosturmaz', len(stopped) == 9 and all(READ_BY.get(c, DEC_BY.get(c))['blk'] == 1 for c in stopped), stopped)
        check('kesik_okuma_karar_uretmez', [x for x in rows_of(P['READ_TRUNC'][0]) if x['cell'] == 'KARAR|01|KSO|W01|L-90'] == [] and sum(x['arm'] == 'NA' for x in rows_of(P['READ_TRUNC'][0])) == 2)
        check('ana_panel_bozulunca_kontrol_yok', not any(x['arm'] in ('BUTUN', 'OTONOM') for x in rows_of(P['TRUNC04'][0])))
        check('gecersiz_ham_sonuc_saklanir', any(x['final'].startswith('FINAL: ') and x['parse'] == 'INVALID' for x in rows_of(P['BADFORMAT'][0])))
        R3, v, r, out = go('IDEAL', sim_seconds=500)
        check('butce_durusu', 'BUDGET_STOP' in v['stop_reason'] and 'INCOMPLETE' in v['flags'] and 'DAR_PILOT_PASS' not in v['flags'] and 7 <= len(rows_of(R3)) <= 9 and recompute(R3.dir)['ok'], (v['stop_reason'], len(rows_of(R3))))
        for tag, plant, word in (('girdi_izin_listesi', {3: 'leak_input'}, 'INPUT_NOT_ALLOWED'), ('ebeveyn_tek_bit', {3: 'corrupt_parent'}, 'FILE_SHA'), ('iz_takasi', {6: 'swap_trace'}, 'TRACE'),
                                 ('cift_PRE', {6: 'double_prefix'}, 'TM_POSITIONS'), ('token_kaymasi', {3: 'shift_rows'}, 'TRACE_ROWS'), ('PRE_farkli', {2: 'perturb_pre'}, 'PRE_NOT_IDENTICAL'),
                                 ('baska_surec_dosyasi', {4: 'peek'}, 'FS_GUARD')):
            R4, v, r, out = go('IDEAL', plant=plant)
            check('durur:' + tag, v['label_if_real'] == 'STOP' and word in v['stop_reason'] and 'HÜKÜM' in out and (R4.root / (R4.run_id + '.zip')).is_file(), v['stop_reason'])
        R5, v, r, out = go('IDEAL', src=src.replace("SEED_NOTE = 'x'", "SEED_NOTE = 'y'") if "SEED_NOTE = 'x'" in src else src + '\nX = 1\n')
        check('durur:kaynak_degismis', 'SOURCE_MISMATCH' in v['stop_reason'])
        R6, v, r, out = go('IDEAL', plant={2: 'noise', 3: 'raise'})
        check('gurultu_ve_ilk_hata', out.count('UserWarning') == 1 and 'Loading checkpoint' not in out and 'yapay erken hata' in out and re.search(r'satır \d+ \(_run\)', out) and 'ÖZET TABLO' in out and
              max(R6.warns.values()) == 40 and 'Loading checkpoint' in (R6.dir / 'teknik_konsol.log').read_text(encoding='utf-8') and out.index('yapay erken hata') < out.index('SONUÇLAR ('), v['stop_reason'])
        for tag, plant in (('okuma', {5: 'crash_after_read'}), ('karar', {6: 'crash_after_dec'})):
            n[0] += 1
            o = td / ('r%d' % n[0])
            o.mkdir()
            Ra, va, _, oa = sim(o, plant=plant)
            first = {x['cell']: x['rsha'] for x in rows_of(Ra)}
            Rb, vb, _, ob = sim(o, resume=find_resumable(o, src, 'SIMULATION'))
            again = rows_of(Rb)
            check('surdurme:' + tag, 'PROCESS_CRASH' in va['stop_reason'] and vb['label_if_real'] == 'DAR_PILOT_PASS' and len(again) == 26 and all(any(y['cell'] == c and y['rsha'] == s for y in again) for c, s in
                                                                                                                                         first.items()) and recompute(Rb.dir)['ok'], (va['stop_reason'], vb['label_if_real'], len(again)))
            check('surdurme_bitmis_kosu_yok:' + tag, find_resumable(o, src, 'SIMULATION') is None)
        n[0] += 1
        o, dr = td / ('r%d' % n[0]), td / 'mydrive'
        o.mkdir()
        dr.mkdir()
        R7, v, r, out = sim(o, 'WRONG01', drive=True, drive_root=str(dr))
        dd = dr / DRIVE_SUBDIR / R7.run_id
        check('arsiv_E_yeni_klasor_erken_durus', 'özetler doğrulandı' in out and (dd / 'run_files/verdict.json').is_file() and (dd / (R7.run_id + '.zip')).is_file() and recompute(dd / 'run_files')['ok'])
        check('arsiv_H_dokunmaz', 'istenmedi, dokunulmadı' in P['WRONG01'][3])
    bad = [k for k, x in res if not x]
    print('SELFTEST TOPLAM %d/%d PASS%s' % (len(res) - len(bad), len(res), ' | FAIL: %s' % bad if bad else ''), flush=True)
    return not bad


# ============================================================================================================== giriş
def find_resumable(out, src, mode):
    """aynı kaynakla başlamış SON koşu teknik nedenle yarım kaldıysa klasörü; tamamlanmış, bütçe/kapı duruşlu veya bütünlük hatalı koşu sürdürülmez"""
    ds = sorted((p for p in Path(out).glob(TEST_TAG + '_*') if p.is_dir()), key=lambda p: p.stat().st_mtime) if Path(out).is_dir() else []
    if not ds:
        return None
    d, exe = ds[-1], ds[-1] / ('%s_executed_source.py' % TEST_TAG)
    if not exe.is_file() or sha_s(exe.read_text(encoding='utf-8')) != sha_s(src) or not any(d.glob('s*_*/raw.jsonl')):
        return None
    v = json.loads((d / 'verdict.json').read_text()) if (d / 'verdict.json').is_file() else None
    if (v and (not v['resumable'] or v['mode'] != mode)) or (v is None and mode != 'GPU'):
        return None
    return str(d)


def main(argv=None):
    in_cell = 'ipykernel' in sys.modules and '__file__' not in globals()
    src, origin = get_own_source()
    ap = argparse.ArgumentParser(description=TEST_TAG)
    for f in ('--selftest', '--simulate', '--resume'):
        ap.add_argument(f, action='store_true')
    ap.add_argument('--policy', default='IDEAL', choices=SIM_POLICIES)
    ap.add_argument('--sim-seconds', type=float, default=None)
    for f in ('--recompute', '--recompute-log', '--out', '--sess-dir', '--io', '--opt', '--run-dir', '--sim-plant'):
        ap.add_argument(f, default=None)
    ap.add_argument('--drive', choices=('yes', 'no'), default=None)
    ap.add_argument('--stage', type=int, default=None)
    ap.add_argument('--gate', type=int, default=None)
    a, _ = ap.parse_known_args([] if in_cell else argv)
    if a.stage:
        CHILD['on'] = True
        opt = json.loads(a.opt)
        factory = (lambda R: SimEngine(R, a.policy, plant=opt.get('plant'), sim_seconds=a.sim_seconds)) if a.simulate else (lambda R: TorchEngine(R))
        return Session(a.stage, 'SIMULATION' if a.simulate else 'GPU', a.sess_dir, a.io, src, factory, opt).run()
    if a.gate:
        d = Path(a.run_dir)
        g = gate_decision(load_rows(d), a.gate)
        (d / 'degerlendirme').mkdir(exist_ok=True)
        write_new(d / 'degerlendirme' / ('kapi_%d.json' % a.gate), json.dumps(g, indent=1, ensure_ascii=False))
        return 0 if g['decision'] == 'DEVAM' else 3
    if a.recompute or a.recompute_log:
        r = recompute(a.recompute) if a.recompute else recompute_log(a.recompute_log)
        print(json.dumps(jnorm(r), indent=1, ensure_ascii=False))
        return 0 if r['ok'] else 1
    if a.selftest:
        return 0 if selftest(src) else 1
    if src is None:
        print('Kaynak metin okunamadı: dosyanın tamamını tek hücreye yapıştırıp çalıştırın.')
        return 1
    drive = (a.drive == 'yes') if a.drive is not None else (False if a.simulate else ask_drive())
    out = a.out or (OUT_ROOT_COLAB if Path('/content').is_dir() else str(Path.cwd() / DRIVE_SUBDIR))
    mode = 'SIMULATION' if a.simulate else 'GPU'
    res = find_resumable(out, src, mode) if (a.resume or (mode == 'GPU' and os.environ.get('AKB961_NEW') != '1')) else None
    plant = {int(k): v for k, v in json.loads(a.sim_plant).items()} if a.sim_plant and a.simulate else None
    run = Run(mode, out, drive, src, origin, policy=a.policy, sim_seconds=a.sim_seconds, plant=plant, resume=res)
    mount_drive_early(run)
    v, r, z = run.run()
    return 0 if 'STOP' not in v['flags'] else 1


if __name__ == '__main__':
    _rc = main()
    if 'ipykernel' not in sys.modules:
        sys.exit(_rc)
