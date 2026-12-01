# 최종 프로젝트 보고서 작성 준비 자료 (branch `fresh-opt`)

보고서(report.pdf) 작성에 필요한 수치, 근거, 재현 방법을 모아 둔 문서입니다.
수치는 모두 `./run.sh -v -n 1024` (2 노드 × RTX 3090 4장)에서 측정했습니다.

## 0. 요약

| 항목 | 값 |
|---|---|
| 최종 가중 E2E (6 seed 평균, `-v`, 커밋 7213fa4) | **77.5 ms** (seed 42/731/52219/9006/123457/4242: 78.8/78.6/78.7/77.8/74.5/76.7) |
| 이전 세션 종료 시점 (c3bf6c3) | 94.6 ms (6 seed) |
| 오답(mismatch) | 실행당 0–1개 (허용 5개) |
| 하드웨어 | 2 노드 × RTX 3090 4장 (P2P 없음, 노드 간 InfiniBand) |
| 실행 명령 | `./run.sh -v -n 1024` (run.sh 기본값이 최적 설정) |

## 1. 커밋별 성능 변화

<!-- PROGRESS_TABLE -->

| 커밋 | 내용 | 가중 E2E 평균 (ms) | seed 42 / 731 / 52219 | mismatch |
|---|---|---|---|---|
| `46df1f1` | Rewrite inference as a GPU engine with continuous batching | 217.3 | 220.9 / 215.5 / 215.5 | 0 / 0 / 0 |
| `6ff4534` | Run GEMMs on BF16 tensor cores with fused epilogues | 122.8 | 123.4 / 124.3 / 120.6 | 0 / 0 / 0 |
| `1c1fdbf` | Reuse prompt-prefix KV across requests and speed up routing | 116.7 | 116.9 / 118.9 / 114.3 | 0 / 0 / 0 |
| `a93b939` | Pick GEMM tiles from a measured table; parallelize norm+router | 106.0 | 105.8 / 107.8 / 104.4 | 0 / 1 / 0 |
| `8308c56` | Fuse QKV bias into the GEMM, chunk attention, copy logits off the critical path | 97.9 | 98.0 / 98.8 / 97.0 | 0 / 0 / 1 |
| `90221ac` | Dedicate one GPU to high-priority requests | 94.9 | 95.7 / 95.3 / 93.9 | 0 / 0 / 1 |
| `72d6601` | Skip MMAs on empty token tiles; retune with measured routing profile | 97.9 | 97.9 / 99.6 / 96.1 | 0 / 1 / 0 |
| `493ea96` | Run only each sequence's final token past attention in the last layer | 97.5 | 97.6 / 99.2 / 95.8 | 0 / 1 / 0 |
| `a7faa42` | Break dispatch ties by the earliest estimated iteration end | 96.3 | 96.3 / 98.1 / 94.6 | 0 / 1 / 1 |
| `d0609eb` | Replay CUDA graphs for decode-only iterations | 96.3 | 95.6 / 98.6 / 94.6 | 0 / 0 / 0 |
| `4af1398` | Score at most 32 keys in a single lane-per-key pass | 95.5 | 96.4 / 96.6 / 93.6 | 1 / 0 / 0 |
| `c3bf6c3` | Keep the original key-dot summation order in the single-pass path | 95.7 | 96.7 / 96.1 / 94.5 | 0 / 0 / 0 |
| `0d2f5d9` | Stream losslessly compressed weights in the memory-bound GEMMs | 87.0 | 87.3 / 88.2 / 85.6 | 0 / 0 / 0 |
| `a0c693c` | Add low-shared-memory GEMM tiles and retune the table | 85.5 | 85.1 / 87.4 / 84.1 | 1 / 1 / 1 |
| `1eaedf3` | Patch compressed-weight escapes warp-wide; keep escape-heavy matrices in BF16 | 84.8 | 85.9 / 86.0 / 82.5 | 1 / 1 / 1 |
| `28052f4` | Stream compressed weights through registers in few-token GEMMs; trim router latency | 84.3 | 85.0 / 85.1 / 82.7 | 1 / 0 / 0 |
| `0a1a5d1` | Shorten the attention kernel's latency chain without changing its arithmetic | 83.5 | 85.2 / 83.8 / 81.5 | 1 / 1 / 0 |
| `52d8ac2` | Cut the router kernel's tail: spread score quantization, scan tile offsets | 82.6 | 82.8 / 83.1 / 81.8 | 1 / 1 / 0 |
| `965c560` | Dispatch by weighted greedy cost instead of least load | 81.0 | 82.2 / 80.3 / 80.5 | 1 / 0 / 0 |
| `8ca7775` | Remove first-use stalls between iterations | 79.3 | 79.6 / 79.4 / 79.0 | 1 / 0 / 0 |
| `5e652a1` | Copy logits to the host with the copy engine instead of a kernel | 78.5 | 79.4 / 78.2 / 78.0 | 1 / 0 / 1 |
| `7213fa4` | Refresh the dispatcher's iteration cost model (fit after the copy-engine change) | 78.8 | 79.4 / 78.1 / 78.9 | 1 / 0 / 0 |

<!-- /PROGRESS_TABLE -->

스크린샷 재현 방법 (각 단계):

```bash
git worktree add /path/wt <commit>   # 또는 git checkout <commit>
cd /path/wt && make && ./run.sh -v -n 1024
```

`prof/report/progress/<commit>.log`에 각 커밋의 실제 출력(3 seed)이 저장되어 있습니다.

## 2. 핵심 최적화 (보고서 "주요 최적화 방법" 파트)

각 항목은 "문제 → 근거(측정) → 해결 → 효과" 순서입니다.

### 2.1 GPU 엔진과 continuous batching (46df1f1)
- 문제: 뼈대 코드는 CPU에서 요청을 하나씩 처리합니다 (요청 1개에 수백 초).
- 해결: 2 노드 × 4 GPU에서 데이터 병렬로 처리합니다. 각 노드에 MPI rank 1개, 그 아래 GPU 워커 스레드 4개를 둡니다. rank 0의 디스패처가 요청을 GPU에 배분합니다.
- 각 GPU는 iteration 단위 continuous batching을 합니다. 한 iteration에 새 요청의 prefill 토큰과 진행 중 요청의 decode 토큰을 섞어서 처리하고, KV cache는 요청별 slot으로 관리합니다.
- 결과 텐서는 pinned 메모리 풀에 GPU가 직접 써 넣습니다 (mapped).

### 2.2 무손실 BF16 가중치 + 텐서코어 (6ff4534)
- 근거: model.bin의 모든 FP32 가중치는 하위 16비트가 0입니다. 즉 BF16로 정확히 표현되므로, BF16 저장은 무손실입니다.
- 텐서코어 mma.sync m16n8k16 BF16을 쓰고, swap-AB 배치(가중치 행 = M, 토큰 = N)를 사용합니다.
- 정확도 처리:
  - 활성값을 hi + lo 두 개의 BF16 항으로 나눕니다 (2-term). 1-term으로는 GEMM 하나만 바꿔도 mismatch가 5–53개 났습니다.
  - 텐서코어의 FP32 누산은 정렬 과정에서 비트를 잘라냅니다. 그래서 64-K stage마다 새 레지스터 타일에 누산한 뒤 `__fadd_rn`으로 FP32 accumulator에 더합니다. 이 처리가 없으면 logit 오차가 약 15배 커지고 오답이 생깁니다.
  - 라우터 logit은 FP32 SIMT로 계산하고, 참조 구현의 양자화/동점 규칙을 그대로 재현합니다.

### 2.3 Prompt prefix KV 재사용 (1c1fdbf)
- 같은 GPU에서 앞부분이 같은 프롬프트는 KV를 다시 계산하지 않습니다. 빈 slot을 그대로 넘겨받거나 D2D로 복사합니다. 전체 위치의 약 11%가 재사용됩니다.
- PDF 35쪽의 "공통 토큰 중복 연산 제거"에 해당합니다. 재사용 정보는 시간 측정 구간 안에서 만들어지고, 매 실행마다 초기화됩니다.

### 2.4 측정 기반 GEMM 설정 표 (a93b939 이후 계속 갱신)
- (GEMM 종류 × 토큰 수 구간)마다 타일 크기와 split-K 값을 정합니다. 표는 tuner(`prof/bench/tune.cu`)가 실제 라우팅 분포로 측정해 만듭니다.

### 2.5 커널 융합과 비동기화 (8308c56, 493ea96, d0609eb)
- QKV GEMM 안에서 bias 덧셈과 split-K 합산을 처리합니다 (fixup은 ticket 방식, 합산 순서 고정).
- W13 GEMM 에필로그에서 `silu(gate)·up`을 계산합니다.
- O GEMM 에필로그에서 bias와 residual을 더합니다.
- attention은 query 4개 단위의 work item으로 나눕니다.
- logits를 host로 복사하는 작업은 별도 스트림에서 다음 iteration과 겹치게 실행합니다.
- 마지막 레이어는 각 시퀀스의 마지막 토큰만 attention 뒤 연산을 수행합니다 (출력에 쓰이지 않는 행 제거).
- decode 전용 iteration은 CUDA graph로 실행합니다. 커널 구성만 캡처하며, 연산 결과는 캐싱하지 않습니다.

### 2.6 스케줄링 (90221ac, 965c560)
- 고우선순위 요청(prio ≥ 5)의 가중치가 전체의 약 30%를 차지합니다.
  - GPU 1장을 고우선 전용으로 예약해 약 −3 ms를 얻었습니다.
- 가중 greedy 디스패치(이번 세션) 비용 = prio × (새 요청의 예상 완료 시간) + Σ(기존 요청의 prio × 새 요청이 일으키는 지연). iteration 비용 모델로 계산합니다.
  - 시뮬레이터: 20 seed 모두에서 개선 (평균 −2 ms)
  - 실측: 9 seed 평균 −0.9 ms
- iteration 비용 모델: `dur ≈ C0 + CE·E(T) + CT·T + CR·R`, E(T)=16(1−(14/16)^T).
  - 최신 fit: C0=2.64, CE=0.240, CT=0.0845, CR=0.031 (ms)
  - Python 이벤트 시뮬레이터는 실측 E2E를 1–2 ms 이내로 예측합니다.

### 2.7 무손실 압축 가중치 12-bit (0d2f5d9, 1eaedf3) — 이번 세션 최대 개선
- 근거 (프로파일링):
  - 토큰 수가 적은 iteration에서 expert GEMM과 LM head는 DRAM 대역폭에 묶여 있습니다 (W13 at T=13: 72 MB / 80 µs ≈ 900 GB/s).
  - 시뮬레이터로 보면, 이 구간의 바이트를 25% 줄이면 E2E가 7–13 ms 줄어듭니다.
- 관찰: 64×64 타일의 최대 exponent를 기준으로 하면 exponent의 엔트로피는 2.7 bit뿐입니다.
- 형식:
  - 16×64 chunk(1552 B)를 MMA A-fragment 순서로 배치합니다.
  - 행마다 base exponent를 두고, 4-bit 코드는 `base − code`를 뜻합니다 (code 15 = escape).
  - 나머지는 sign+mantissa 1 byte입니다.
  - escape(약 0.013%)는 전역 예외 테이블에 담습니다.
  - BF16 대비 75.8% 크기이며, 커널이 레지스터에서 정확히 같은 BF16 값으로 복원합니다 (무손실).
- 효과 (GEMM 단독 측정):

  | GEMM | BF16 | 압축 | 변화 |
  |---|---|---|---|
  | LM head | 300 µs | 232 µs | −23% |
  | W13 (T=8) | 141 µs | 108 µs | −23% |
  | W2 (T=8) | 72 µs | 57 µs | −21% |

  - E2E: 95.4 → 87.1 ms (3 seed).
- escape가 많은 행렬(layer 0 W2는 chunk당 평균 약 5개, 다른 행렬의 50배)은 압축 경로에서 3배 느렸습니다. 원인을 찾은 뒤, 예외 목록을 warp가 shuffle로 나눠 읽게 바꾸고, escape가 많은 행렬 3개는 BF16 경로를 쓰게 했습니다.
- 규칙 측면: 값은 bit 단위로 동일하므로 "메모리 레이아웃 변경"에 해당합니다. 변환은 모델 로드 시점에 수행합니다.

### 2.8 GEMM 커널 효율 (a0c693c, 28052f4)
- ncu 근거 (T=34 QKV):
  - SM당 warp 8개 (shared memory 제한으로 CTA 2개), 2.34 wave
  - 명령어당 7.96 cycle 대기 → 지연 시간에 묶인 상태
- shared memory를 적게 쓰는 2-stage 및 BK=32 타일을 추가해 SM당 CTA 3개를 확보했습니다.
- 압축 chunk를 레지스터로 직접 스트리밍하는 커널을 추가했습니다 (warp당 chunk 2–4개를 미리 가져옴, CTA 전체 barrier 없음).
- 효과: 중간 크기 GEMM 5–13% 개선, 고정 iteration 비용 2.93 → 2.78 ms.

### 2.9 작은 커널의 지연 사슬 단축 (0a1a5d1, 52d8ac2)
- 근거 (clock64 계측):
  - decode attention: 로드 2.8–5K cycle, QK 2.0–2.4K, PV 2.6–4.3K
  - router 꼬리 구간: 8.3–9K cycle (그중 routing 5.3K, tile 생성 1.4–3K)
- attention (산술 순서는 그대로):
  - item에 sequence 정보를 함께 담아 연속된 의존 로드 2개를 1개로 줄였습니다.
  - K/V 로드를 한꺼번에 발행합니다.
  - K 행을 132 float로 패딩해 128-bit 로드를 bank 충돌 없이 쓰게 했습니다.
  - 확률 정규화(나눗셈)를 PV 루프 밖으로 뺐습니다 (몫의 값은 동일).
- router:
  - 점수 양자화(정확한 나눗셈이 16개)를 half-warp 16 lane에 나눴습니다.
  - tile offset을 warp scan으로 계산합니다.
  - 토큰이 16개 이하이면 블록당 expert 1개를 처리합니다. lane 축소는 같은 butterfly tree라 logit이 동일합니다.
- 효과: 고정 iteration 비용 2.76 → 2.64 ms, E2E 84.2 → 82.9 ms.

### 2.10 스텝 사이 GPU 유휴 제거 (8ca7775, 5e652a1, 7213fa4)
- 근거 (nsys, argmax 종료 → 다음 스텝 첫 커널 시작):
  - 평균 171 µs, p90 513 µs.
  - 원인 1: 미리 캡처한 CUDA graph가 첫 실행 때 GPU로 업로드되면서 약 200 µs가 걸렸습니다.
  - 원인 2: 커널을 처음 launch할 때 모듈을 늦게 로드(lazy loading)하면서 멈췄습니다.
  - 원인 3: prefix KV 복사(`cudaMemcpy2DAsync`)의 host 비용이 호출당 최대 약 100 µs였습니다.
  - 원인 4 (가장 큼): logits를 host로 복사하는 커널(mapped PCIe 쓰기)이 큰 스텝 뒤에 약 500 µs 돌면서, 다음 스텝 커널을 최대 450 µs 지연시켰습니다.
- 해결:
  - graph를 캡처할 때 바로 업로드합니다 (`cudaGraphUpload`).
  - run.sh에서 `CUDA_MODULE_LOADING=EAGER`를 설정합니다. 모듈 로드만 앞당기는 것이고 연산은 하지 않습니다.
  - KV 복사를 전용 커널 하나로 처리합니다.
  - logits 복사를 copy engine DMA(`cudaMemcpyAsync`, 행 단위)로 바꿔 SM을 쓰지 않게 했습니다.
- 효과:
  - 유휴 시간: 평균 171 → 70 µs, p90 513 → 135 µs.
  - E2E (seed 42/731/52219): 81.6 → 78.8 ms.

## 3. 시도했으나 효과가 없었던 방법 (보고서 필수, 2개 이상)

### 3.1 FP16 연산자로 MMA 수 줄이기
- 아이디어: 가중치를 2^14–2^16으로 스케일하면 FP16으로 정확히 표현됩니다 (오차가 생기는 가중치는 약 40억 개 중 173개). FP16 1-term(유효 11 bit)이면 MMA와 활성값 traffic이 절반이 됩니다.
- 결과:

  | 구성 | 결과 |
  |---|---|
  | 1-term, 전체 GEMM | 87.3 ms, 하지만 mismatch 15개 (FAILED) |
  | 1-term, GEMM 하나만 | QKV 10개, O 12개, W13 6개, W2 7개 (모두 FAILED) |
  | 2-term | mismatch 0, 속도 이득 없음 |

  2-term에서는 오차가 오히려 커졌습니다 (평균 3.7e-4, 최대 1.66).
- 원인 분석:
  - 11-bit mantissa로는 참조 결과의 near-tie(logit 차이 약 7e-5)를 지키지 못합니다.
  - 활성값 범위가 넓습니다 (최대 2350, 실행당 subnormal 영역 값 약 170만 개). 그래서 FP16 lo 항의 정밀도가 떨어집니다.
  - FP16 누산(2배 속도)은 곱의 범위가 65504를 넘어 사용할 수 없습니다.

### 3.2 다음 GEMM 가중치의 L2 prefetch
- 아이디어: attention과 router 커널은 지연에 묶여 DRAM이 쉬는 동안 실행됩니다. 이때 다음 GEMM의 첫 stage를 L2에 미리 올려 둡니다.
- 결과 (O GEMM 26.9 µs, QKV 35.5 µs 기준):

  | prefetch 양 | O GEMM | QKV GEMM |
  |---|---|---|
  | 0 MB | 26.9 µs | 35.5 µs |
  | 1.6–6.4 MB | 24.9–25.5 µs | 33.6–33.9 µs (2.4–9.5 MB) |

  이전 세션의 in-kernel prefetch는 오히려 느려졌습니다 (L2 thrashing).
- 원인 분석:
  - 이 크기의 GEMM은 DRAM 스트리밍이 아니라 커널 시작/꼬리 지연과 CTA 수 부족에 묶여 있습니다 (ncu: DRAM 63%, SM당 warp 12개, 0.62 wave).
  - 그래서 데이터를 미리 가져와도 2 µs 정도만 줄어듭니다.

### 3.3 큰 GEMM 타일 (128×128, 256×64)로 L2 traffic 줄이기
- 근거: T=128 QKV에서 ncu 측정 결과 L2 throughput 85%, tensor pipe 41%. 이론상 L2 traffic은 약 200 MB → 약 90 MB로 줄어듭니다.
- 결과 (QKV, M=128):

  | 타일 | 시간 |
  |---|---|
  | 64×64 2-stage (기존) | 109.7 µs |
  | 128×128 (G128s2) | 145.8 µs |
  | 256×64 (H64s2) | 141.5 µs |

  모든 M에서 64×64보다 느렸습니다.
- 원인 분석:
  - 큰 타일은 accumulator와 fold용 임시 타일로 레지스터를 186–204개 쓰고 shared memory도 많이 씁니다. 그래서 SM당 CTA가 1개로 줄어 지연을 숨기지 못합니다.
  - 64×64도 이미 2-term MMA 이론 성능의 약 80%에 도달해 있었습니다.

### 3.4 그 밖의 시도 (짧게)

| 시도 | 결과 |
|---|---|
| layer 0 W2가 3배 느린 원인을 logits 복사 커널의 간섭으로 추정 (복사 grid 축소, 스트림 우선순위 조정) | 변화 없음. 실제 원인은 escape가 많은 가중치 행렬이었습니다 (2.7 참조) |
| escape 처리를 per-thread 배열로 구현 | local memory stack 때문에 모든 압축 커널이 느려졌습니다 (E2E 85.1 → 88.7 ms). 되돌렸습니다 |
| logits 복사 스트림 우선순위를 동일/높게 조정 (복사가 굶는다는 가설) | 변화 없음 (79.6 vs 79.6 ms). 실제 원인은 복사 커널의 PCIe 쓰기가 다른 커널을 막는 것이었고, DMA로 바꿔 해결했습니다 (2.10) |
| 다음 스텝 미리 예약 (남은 유휴 중앙값 약 44 µs 제거) | 시뮬레이터 기준 약 0.5 ms 이득이지만 EOS 처리가 복잡해 보류했습니다 |
| prefill cap, priority 정렬, 고우선 전용 GPU 2장 | 시뮬레이터에서 모두 악화 또는 변화 없음 (cap 64: 84.7 vs 81.7, 전용 2장: 83.7) |
| expert parallelism | GPU 간 P2P가 없어 host 경유 통신 비용이 이득을 상쇄합니다 (이전 세션) |

## 4. 프로파일링 근거 요약

| 측정 | 수치 | 도구 |
|---|---|---|
| 3090 MMA 처리량 | BF16/FP16 FP32누산 72.9 TFLOPS, FP16 누산 144.8 TFLOPS | `prof/bench/mmarate.cu` |
| 소 T iteration 구성 (T≈13, 7.2 ms) | W13 2.48, W2 1.42, QKV 1.03, O 0.78, attention 0.35, router 0.38 ms | nsys |
| burst vs background 가중치 비중 | burst 65% (평균 E2E 약 105 ms), background 35% (약 45 ms) | req.csv + 워크로드 재현 |
| 고우선 burst 요청 | 가중치 24%, 평균 E2E 92 ms | 같음 |
| iteration 사이 GPU 유휴 | 중앙값 61 µs (event wake 2 µs, host 처리 약 32 µs, launch 지연 15 µs) | nsys API trace |

## 5. 규칙 준수 점검

| 항목 | 상태 |
|---|---|
| 수정 불가 파일 (main.cpp, online_env.*, config.h, Makefile) | 변경 없음 (`git diff a505094` 확인) |
| 수정한 파일 | 허용 목록만 (tensor, layer, model, model_loader의 .h/.cu, run.sh) |
| 외부 라이브러리 | 사용 안 함 (cuBLAS 등 없음, 텐서코어는 PTX mma 직접 사용) |
| 측정 구간 밖 추론, warmup 캐싱 | 없음. 모델 로드 때 하는 일은 가중치 형식 변환(무손실)과 CUDA graph 캡처(커널 구성만)뿐 |
| 모델 구조 / 알고리즘 | 동일 (0.5/0.5 MoE, greedy decode) |

## 6. AI 활용 범위 (보고서 필수 기재)

- 구현, 프로파일링, 튜닝 전 과정을 Claude Code(AI 코딩 에이전트)로 진행했습니다.
- 커밋 메시지마다 근거와 측정값이 남아 있고, 모든 커밋에 `Co-Authored-By: Claude` 표기가 있습니다.
- 기존 구현 디렉토리(project/, project-main/)는 편향을 피하려고 참조하지 않았고, 뼈대(a505094)에서 새로 작성했습니다.
- 표절 검사에 대비해 commit log와 chat log를 보관해 두는 것을 권장합니다 (PDF 30쪽).

## 7. 측정·분석 도구 위치 (git에서 제외된 `prof/`)

| 경로 | 용도 |
|---|---|
| `prof/bench/tune.cu`, `mktable.py` | GEMM 설정 표 생성 (bucket 범위 인자로 나눠 실행) |
| `prof/bench/cwbench.cu`, `bigbench.cu`, `pfbench.cu`, `mmarate.cu` | 압축/타일/prefetch/MMA 단독 측정 |
| `prof/bench/attnbench.cu`, `attnprobe.cu`, `lrprobe*.cu` | attention과 router의 단계별 cycle 계측 |
| `prof/report/progress/*.log` | 커밋별 공식 명령 실행 로그 (스크린샷 원본) |
| `prof/f16_experiment.patch` | FP16 실험 코드 (3.1) |
