AKBASCORE — Silicon Hippocampus V4
Persistent physical memory and model-routed cognitive services in frozen language models
� � � �
Researcher: Mustafa Akbaş · AkbasCore AI Teknoloji · Mersin, Türkiye
Latest milestone: TEST937 — 14 December 2026
Research status: Experimental research software; bounded, controlled environment.
Overview
AKBASCORE investigates whether a frozen language model can accumulate native internal states as persistent memory, retrieve and reuse them across independent operating-system processes, and select cognitive services through its own generated decisions.
V4 continues the V3 research programme, beginning with TEST914 (native physical calibration). TEST937 implements the current ROUTE ABI on a single Tesla T4 using Qwen3-8B. The model weights remain frozen; the memory payload is stored in native tensor form rather than retrieved natural-language passages. Textual catalog metadata is used for addressing.
The current system is not a general autonomous cognitive architecture. Its goal is to progressively transfer cognitive service selection from the external execution harness to the model while preserving physical-state integrity and auditable experimental boundaries.
TEST937 — two successful GPU runs
TEST937 extends the model-routed service architecture introduced in TEST936. A neutral representation of the current mechanical state eliminates the observed closed-bank routing error in the tested conditions, without changing the model, legal command menu, parser, or physical memory motor.
Metric
Original GPU run
Gradio live GPU run
Verdict
NDC937_GO
NDC937_GO
Acceptance contract
10/10 PASS
10/10 PASS
Greedy sequences (including technical smoke calls)
95
95
Generated tokens
648
648
Environment calls
3
3
Persistent records
7
7
Peak allocated GPU memory
8.58 GiB
8.58 GiB
Engine resource report — total time
667.4 s
673.2 s
Historical failure reproduced (D0)
Yes
Yes
New renderer succeeds (D1)
Yes
Yes
Both runs started from the same six-record TEST936 bank and produced the same sealed seven-record bank identity. They are two separate executions of the same frozen protocol, not independent laboratory replications or a 6→8 cumulative growth sequence.
Evidence and source code
Resource
Link
Original TEST937 GPU log
937.log
Single-cell Colab launcher (embedded engine)
launcher_937_T4_cell.py
Gradio research demonstration
TEST937_GRADIO_full.py
Gradio live execution and verification log
Test937_Gradio.log
Original run — 20261214T151017Z_b314f7
Drive records
Gradio run — 20261214T161816Z_09239e
Drive records
Previous archived milestone — TEST935
Zenodo DOI: 10.5281/zenodo.25186863
Drive access depends on the sharing permissions of the research archive. The links identify the recorded runs; they do not imply unrestricted public access.
Architecture — the ROUTE ABI
flowchart TD
    A[Task + current catalog and channel state] --> B[ROUTE: native greedy service selection]
    B --> C[Strict parse + hash-chained receipt]
    C --> D{Selected service}
    D -->|SCAN| E[Native BANK PRESENT or ABSENT]
    E --> A
    D -->|CHECK| F[Native SAME or DIFF]
    F -->|DIFF| A
    F -->|SAME| G[Mount verified CUT3 THOUGHT]
    D -->|ACQUIRE| H[Seal INTENT before ENV reading]
    H --> I[Fixed appraisal callback: COMPARE / EVIDENCE / FINAL]
    I --> G
    D -->|STOP or unsupported FINISH| J[Native terminal]
    G --> K[TROUTE: RESOLVE / ACQUIRE / STOP]
    K -->|ACQUIRE| H
    K -->|RESOLVE or STOP| J
    J --> L{Post-terminal memory policy enabled and THOUGHT exists?}
    L -->|Yes| M[PROUTE: MEMORY or CLOSE]
    M -->|MEMORY| N[Native STORE or SKIP]
    N -->|STORE| O[Persistent cartridge + SHA-256 + lineage]
    M -->|CLOSE| P[End]
    N -->|SKIP| P
    O --> P
    L -->|No| P
The model generates one literal command using greedy decoding. Python supplies mechanical state, validates and dispatches the command, performs physical I/O, enforces resource and process boundaries, and invokes the remaining fixed appraisal callbacks. There is no command repair, retry, logit masking, reranking, or forced STOP/STORE in the tested routing mechanism.
The appraisal sequence after an environment event remains externally scheduled. Its individual responses are model-generated, but its invocation order is not claimed to be model-owned. MEMORY is offered only after a terminal and only where enabled by the experimental policy.
Persistent physical memory
The bank stores sealed .akb THOUGHT cartridges comprising H3 activations and K/V tensors for layers 0–3. Each record contains nine FP16 tensors, 58 rows (39 prefix + 19 body), and occupies 1,427,584 bytes in this experiment. The model resumes from the CUT3 boundary when the state is mounted.
Generation
Persistent bank size
New record(s) carried forward
TEST932
2
DEV-42/E1, DEV-17/E1
TEST933
3
DEV-58/E1
TEST934
4
DEV-17/E2
TEST935
5
DEV-84/E1
TEST936
6
DEV-63/E2
TEST937
7
DEV-95/E1
The lineage describes retained records, not an assertion that every historical experiment achieved a GO verdict. All seven TEST937 records were correctly reused in a fresh worker process without a new environment reading. Old file identities were preserved. Handles are local to a sealed bank and can change; file SHA-256 and lineage are the durable identifiers.
The Gradio physical analysis identifies four tensor-content classes across the seven logical records. Different device records with identical THOUGHT token content can have bit-identical tensors. Device and epoch identity are represented in the catalog, not independently established by the tensor payload. This is an observation relevant to future storage research, not a demonstrated compression mechanism.
Controlled renderer intervention: TEST936 → TEST937
TEST936 produced an unlisted SCAN() command after its own BANK(ABSENT) result, when both environment channels were unavailable. The parser correctly rejected it. The old question still repeated obsolete service names.
TEST937 describes only the service types in the legal menu and renders the current state using neutral fields such as BANK_STATUS and LAST_RESULT.
Matched diagnostic
Native decision chain
Outcome
D0 — old renderer
SCAN() → BANK(ABSENT) → SCAN()
ROUTE_INVALID
D1 — new renderer
SCAN() → BANK(ABSENT) → STOP(REASON=NO_EVIDENCE)
Native STOP
This difference was observed in both TEST937 GPU runs. The old failure was reproduced at token level with a first-token margin of 2.78125. The new renderer also succeeded in C31R and a previously unused closed-channel fixture, C52N. D0 and D1 are diagnostic arms, not GO conditions. The intervention is a bundled renderer change; the individual contribution of each text change was not isolated.
Selective write and cross-process reuse
I31: insufficient evidence → native STOP → MEMORY → SKIP.
N95: sufficient evidence → native FINISH → MEMORY → STORE.
R95: the newly stored DEV-95/E1 cartridge is selected and mounted in a fresh, read-only worker process; the answer is correct with zero ENV calls.
E95: the same task with an empty bank requires a new ENV reading. The Gradio host reports bit-identical THOUGHT tensors between this newly generated state and N95's stored state.
The bank-versus-empty comparison shows a trade-off, not unconditional compute savings:
E1 — Gradio live run
Bank (R95)
Empty (E95)
Correct answer
Yes
Yes
Environment readings
0
1
Model calls
6
6
Generated tokens
33
74
Input tokens / mounted rows
1,598
1,190
Total accounted tokens
1,631
1,264
Matched task time
6.83 s
9.66 s
The bank reduced generated tokens by 55.4% and matched task time by 29.3% in this live pair, while total accounted tokens increased by 29.0%. Cartridge I/O and whole-system costs are not fully included in this comparison. E1 PASS denotes a complete measurement, not a required speed advantage.
Scientific figures and interactive demonstration
The Gradio application preserves the TEST878 research demonstration infrastructure: a single Colab cell, live console, execution stages, scientific figures, and direct file downloads. The TEST937 motor is embedded and executed byte-for-byte after verification.
Figure
Scientific content
1
ROUTE ABI and the A/B process boundary
2
Controlled D0/D1 renderer intervention
3
Complete native decision trajectory heat map
4
First-token logit margins by decision surface
5
STORE vs SKIP: physical THOUGHT tensor differences
6
Seven sealed cartridges, lineage and physical content classes
7
Cross-process reuse, bit-identical states and E1 comparison
8
Acceptance contract, research trajectory and claim boundaries
The live Gradio run completed all five stages: PRECHECK → TEST937 → VERIFY → FIGURES → RECORDS. Its host verification reported 113/113 receipt files matching (including one subsequently appended log verified by its original prefix), offline evaluation and verdict equality, seven bank files and every stored tensor hash matching, and eight 3999 × 2250 JPEGs at 300 dpi passing layout and JPEG checks.
The figures are generated from the records of the selected run. Use the original JPEGs exported by Gradio for publication. No static figure links are assumed here until those files are uploaded to the repository or archival release.
Run in Google Colab
Select a fresh Tesla T4 GPU runtime for live inference.
Open TEST937_GRADIO_full.py and paste the complete file (PART 1/2/3) into one cell.
Run the cell and authorize Google Drive access. Press RUN in the Gradio interface for a live test.
Alternatively, press VISUALISE RECORDED RUN to verify and render an existing run on CPU without loading model weights.
Live execution requires the original TEST935 and TEST936 source records at the paths pinned in the program. A recorded run requires its receipt, verdict and associated artifacts. The bundled Gradio code defaults to the original TEST937 run; AKB937_RECORDED can point to a local extracted run folder for recorded-mode rendering. A fresh Colab account does not automatically contain these datasets. See the source and logs for the exact environment and source prerequisites.
For direct execution without the UI, use launcher_937_T4_cell.py. The CPU simulation mode tests mechanics only and is not a GPU experimental result.
Acceptance contract and scientific limits
Gate
TEST937 (both GPU runs)
G0 — technical integrity
PASS
R1 — old-memory regression
PASS
M0 / M1 — native routing and required service invocation
PASS
M2 — verified physical THOUGHT in routing context
PASS
N1 — acquisition and appraisal
PASS
N2 — closed-channel / insufficient-evidence management
PASS
P1 — new persistent record and fresh-process reuse
PASS
S1 — avoid individual checks before new acquisition
PASS
E1 — bank/empty measurement complete
PASS
R2 — natural wrong-record recovery
NOT EXERCISED
Not claimed: full autonomy, general intelligence, generalization beyond the bounded toy environment, large-scale addressing, causal influence of a mounted record on a decision, physical identity verification independent of catalog labels, independent model ownership of the appraisal DAG or memory timing, or universal compute savings. CLOSE and GUESS were available alternatives but were not exercised in the required service coverage. First-token margins are not correctness probabilities or full-sequence likelihood margins.
Reproducibility and file identity
Model: Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218.
ABI: NF4 double quantization, FP16 activation/KV, FP32 RoPE, CUT3; frozen evaluation; one Tesla T4; context cap 2048.
Worker A exits and releases the GPU before worker B loads the model separately. B receives the sealed bank, not A's live decision history.
Artifact
SHA-256
Executed 937_T4.py (raw)
18ebc8aa486a7ed9d2ffc47ce7750ccdb659b640e630b22c92e0f546d78d8940
Engine canonical source
82c56c11ab93b47fe8789e16bc4f6afb695b48f3b06dba37706c31e52074723f
Colab launcher
de7c337237546556418744ce698621a8623b6e0a4181e405bf9fe7ecf1d1336b
Gradio source
65a04f373e581bee53b39ee73da0268e84dbf2a9743ad58c4f0f4521414c3131
Sealed bank (both runs)
bb25e296fc4ee8ea7a677d4079cd44944f4a1f823130bb5a829c8511aa87a4f7
New DEV-95/E1 cartridge
11883bb89db287bc25b2d2a7f8ebd885c2c0ccf84e5fc182e8ced2249bfea8ed
Original run ZIP (recorded checksum)
1da60d2e4c1425caba92ce418d60f642ee97afc65a91dbb24ebcff4da7822a5e
Gradio run ZIP (recorded checksum)
70df01fc2357d1157e8c48dcc529a744eb78409370c95f9b39d8901d54922c6e
The two runs have separate protocol and receipt identities; identical sealed-bank identities do not imply identical complete archives. Hashes identify artifacts and allow verification; they are not by themselves independent evidence of cognitive performance.
Research history, citation and license
V4 is a continuation of AKBASCORE Silicon Hippocampus V3. TEST935 is archived on Zenodo. The TEST937 archive DOI should be added here after the new release is deposited.
Suggested citation (repository milestone):
Akbaş, Mustafa (2026). AKBASCORE Silicon Hippocampus — TEST937: Model-Routed Cognitive Services and Persistent Physical Memory Across Independent Processes. AkbasCore AI Teknoloji. GitHub: https://github.com/ceceli33/titan-cognitive-core-v4
Copyright © 2026 Mustafa Akbaş. See the AKBASCORE Research Software License. Qwen3 and third-party components remain subject to their respective licenses.
AKBASCORE — Native physical memory · frozen inference · auditable cognitive service routing.
