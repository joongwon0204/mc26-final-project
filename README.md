# 2026 MC Final Project — Online MoE Inference

Phi-tiny-MoE-instruct의 온라인 추론을 CUDA와 MPI로 최적화하는 프로젝트.

## 현재 상태

- MPI rank 0이 대기 중인 요청을 최대 8개씩 받아 단일 GPU에서 FP32 배치 추론을 수행한다.
- `DeviceTensor`는 CUDA 메모리 소유권, CPU↔GPU/동일 GPU 내 복사, reshape, fill/zero를 지원한다.
- `tensor_ops`의 GPU 오버로드 7개와 GPU Embedding·Attention·MoE를 레이어 및 모델에 연결했다.
- 기본 배칭과 FP32 KV cache를 구현했다. Prefix cache, MPI 요청 분배, 부하·priority 기반 배치 정책은 아직 구현하지 않았다.
- FP32 가중치 약 14GiB, 입력 길이 6~32토큰, 최대 생성 길이 8토큰.

## 구현 목표

- [x] GPU 메모리용 `DeviceTensor` 구현
- [x] 기본 `tensor_ops`의 CUDA 구현 및 CPU 결과 비교
- [x] 한 GPU에서 FP32 추론을 구현하고 validation 통과
- [x] 최대 8개 요청을 함께 계산하는 기본 배칭 구현
- [x] 레이어별 KV cache 및 1토큰 incremental decode 구현
- [ ] 요청 간 prefix cache 구현
- [ ] 2노드 × 4 GPU에 모델을 복제하는 8-way data parallel inference 구현
- [ ] 중앙 대기열과 GPU별 배치 실행 및 결과 회수 구현
- [ ] 요청량·버스트·priority에 따른 배치 크기와 출발 조건 조정
- [ ] 여러 seed에서 정확도와 priority 가중 E2E latency 비교
- [ ] 성능 변화와 효과가 없었던 최적화 실험을 보고서에 정리

스케줄러는 요청량과 짧은/긴 EMA 등으로 부하를 파악하고, 목표 배치 크기·최대 대기시간·priority·입력 종료 여부에 따라 준비된 배치를 GPU에 배정한다. 구체적인 정책과 임계값은 측정 후 결정한다.

## 빌드 및 실행

과제 서버의 CUDA, MPI, Slurm 환경에서 실행한다.

```bash
make

# 단일 GPU FP32 추론 및 정답 검증
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 1 -v

# 최종 평가 명령
./run.sh -v -n 1024
```

`run.sh`의 현재 기본값은 1노드·GPU 1장·MPI rank 1개다. 8DP 구현 후 최종 실행 설정을 갱신한다.

모델·입력·정답 데이터는 `/mc/project-data/`에서 읽으며 Git에 포함하지 않는다. 빌드 결과와 Python 가상환경, 프로파일링 바이너리도 제외한다.

## 단일 GPU 추론 경로

`ModelLoader::load_device()`는 가중치를 CPU 임시 버퍼로 읽은 뒤 GPU로 한 번 복사한다. 전체 가중치는 모델 수명 동안 GPU에 상주한다. 모델 초기화 시 MPI local rank와 보이는 GPU 수로 device를 선택하지만, 요청 분배는 아직 rank 0만 담당한다. 현재 실행 기준은 GPU 1장·MPI rank 1개다.

토큰 ID를 GPU로 전달하고 Embedding → DecoderLayer 32개 → 최종 LayerNorm → LM Head를 GPU에서 계산한다. 레이어 입출력은 2차원 `DeviceTensor`이며 hidden state와 Q/K/V, expert 입력·출력은 GPU에 유지한다. 최종 logits는 CPU로 복사해 기존 greedy argmax·EOS 처리와 채점 출력 형식을 사용한다.

Attention은 causal mask·GQA·sliding window를 적용한 점수를 공유 메모리에 보관하고 softmax와 V 가중합을 계산한다. MoE는 GPU에서 점수를 반올림하고 기존 tie 규칙으로 expert 2개를 선택한다. GPU routing 결과에서 expert별 토큰 수 16개(64바이트)만 CPU로 가져와 실행 크기를 정하고, 입력 gather·expert MLP·0.5/0.5 combine은 GPU에서 실행한다. Expert는 번호 순서대로 실행해 누적 순서를 유지한다.

배치는 `online_dequeue_requests(..., 8)`로 큐에 도착한 요청을 최대 8개 가져온다. 큐가 비어 있으면 첫 요청까지 기다리며, 8개를 채우기 위한 추가 대기시간은 없다. 현재 순서는 FIFO이며 EMA·priority 정책은 적용하지 않는다.

길이가 다른 입력은 prefill에서 오른쪽에 token 0을 채워 `[batch * 최대 입력 길이, hidden]`으로 함께 계산한다. Attention은 요청 내부만 참조하고 RoPE 위치도 요청마다 0에서 시작한다. Causal attention이므로 뒤쪽 패딩은 유효 토큰에 영향을 주지 않는다. LM Head에는 각 요청의 마지막 유효 토큰만 전달한다.

Prefill에서 32개 레이어의 K/V를 GPU에 저장하고 첫 출력 토큰을 얻는다. 이후에는 이전에 생성한 토큰 하나씩만 Embedding부터 LM Head까지 계산하며, 요청별 절대 위치에 새 K/V를 추가하고 과거 K/V를 재사용한다. 입력 길이가 다른 요청은 각자 실제 입력 길이부터 decode를 이어가므로 짧은 입력의 패딩을 참조하지 않는다. 출력 8개에는 prefill 1회와 1토큰 decode 7회가 필요하다.

배치마다 각 레이어에 `KVCache {key, value}`를 할당하고 배치 종료 시 해제한다. 각 텐서는 `[batch * capacity, 512]` FP32이며 `capacity = 최대 입력 길이 + 출력 한도 - 1`이다. 제공 입력의 최대 길이 32와 출력 한도 8에서는 요청당 최대 39토큰, 모든 레이어의 K/V 합계 4.875MiB를 예약한다. 실행 중인 배치에 새 요청을 추가하지 않는다. EOS 요청은 출력 생성을 중단하되 캐시 슬롯을 고정하려고 해당 행의 계산은 배치가 끝날 때까지 유지한다. 요청 간 prefix 공유는 아직 없다.

GPU 연산은 각 함수당 구현 하나만 사용한다. MoE의 반올림 경계에서 expert 선택이 바뀌지 않도록 CPU 기준의 FP32 누적 순서를 유지한다. 실행 코드는 과제에서 수정 가능한 원본 파일에만 두고, 테스트만 `tests/`에 별도로 둔다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/layer_ops_test.cu obj/tensor.o obj/layer.o obj/model_loader.o -o obj/layer_ops_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 --time=00:05:00 \
  /usr/local/cuda/bin/compute-sanitizer --tool memcheck --leak-check full \
  --error-exitcode 1 ./obj/layer_ops_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 --time=00:05:00 \
  /usr/local/cuda/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 1 ./obj/layer_ops_test
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 64 -v -o obj/gpu-validation-64.bin
```

레이어 테스트는 CPU Attention과 비교해 GQA, causal mask, 2047-token window 경계, 최대 context 길이와 배치 내 요청 간 격리를 검사한다. KV cache는 prefill 후 가변 길이 요청에 3개 토큰을 이어 붙이고 마지막 슬롯까지 검증하며, 저장한 K/V와 decode Attention을 독립적인 CPU 전체 prefix 계산과 비교한다. MoE의 rounding/tie 경계와 expert별 token packing·결과 합산도 CPU 기준과 비교한다.

검증 결과: GPU 1장·MPI rank 1개·seed 42에서 64개 요청의 생성 토큰과 decode logits validation 통과(`0/64` 불일치). 최대 절대 logits 오차는 `1.75476e-4`, 평균 절대 오차는 `1.60384e-5`였다. GPU ops와 레이어 커널은 CUDA memcheck의 오류·누수 및 racecheck의 경쟁 상태가 모두 0건이었다. 이 결과는 단일 GPU 기준 경로에 대한 검증이며 최종 1024-request 성능 측정은 후속 최적화 단계에서 진행한다.

기본 배칭 적용 후에도 같은 64개 요청에서 `0/64` 불일치로 validation을 통과했으며, 생성 토큰과 logits 출력 파일은 요청별 실행 결과와 바이트 단위로 동일했다. 전체 처리 시간은 `101.688292초 → 29.550727초`(약 3.44배), throughput은 `0.629374 → 2.165767 requests/sec`, priority 가중 E2E는 `49.536222초 → 15.697758초`였다. 모델 로딩 시간은 측정에서 제외한다. 이는 GPU 1장·seed 42의 단일 실행 비교이며, 단일 요청의 추론 시간이 3.44배 줄었다는 뜻은 아니다. 배칭 변경 후 GPU ops·레이어 커널의 memcheck 오류·누수와 racecheck 경쟁 상태도 모두 0건이었다.

KV cache 적용 후 같은 조건(최대 배치 8, GPU 1장, seed 42, 64개 요청)에서 `0/64` 불일치로 validation을 통과했다. 생성 토큰과 logits 출력 파일은 KV 적용 전 및 요청별 실행 결과와 모두 바이트 단위로 동일했다. 전체 처리 시간은 `29.550727초 → 12.385267초`(약 2.39배), throughput은 `5.167430 requests/sec`, priority 가중 E2E는 `6.144800초`였다. 모델 로딩 시간은 제외하며, 입력 길이는 제공 데이터 그대로 사용한 단일 실행 결과다. 요청별 RoPE 위치와 KV cache 추가·Attention 테스트를 포함해 memcheck 오류·누수와 racecheck 경쟁 상태는 모두 0건이었다.

### 입력 32토큰·출력 8토큰의 고정 배치 E2E

`tests/batch_latency_test.cu`는 실제 `decode_batch()`를 호출한다. RTX 3090 1장·MPI rank 1개에서 모델을 한 번 로딩하고 배치 크기마다 워밍업 1회 후 3회 측정했다. 제공된 32토큰 입력 38개를 파일 순서대로 사용하며 배치가 38보다 크면 순환해서 재사용한다. 워밍업과 모든 측정에서 생성된 8토큰을 제공 정답과 비교했다.

아래 E2E는 배치 실행 시작부터 모든 요청의 8토큰과 logits가 CPU에 준비되고 KV cache가 해제될 때까지의 벽시계 시간이다. KV 할당·초기화, prefill 1회, 1토큰 decode 7회, CPU argmax와 logits 복사를 포함한다. 모델 로딩·워밍업·요청 수집 대기·정답 검증·파일 저장은 제외한다. 온라인 평가의 도착 시각 기준 E2E에는 큐 대기시간이 추가된다. 서버의 dequeue 상한은 계속 8이며 아래 측정은 준비된 고정 배치를 직접 실행한 결과다.

| 배치 | E2E 평균(초) | 3회 최소–최대(초) | 처리량(requests/sec) |
|---:|---:|---:|---:|
| 1 | 0.730456 | 0.726222–0.737928 | 1.369 |
| 2 | 0.827561 | 0.825817–0.828535 | 2.417 |
| 4 | 1.113475 | 1.112197–1.114275 | 3.592 |
| 8 | 1.527536 | 1.526020–1.530277 | 5.237 |
| 16 | 1.947006 | 1.946183–1.948411 | 8.218 |
| 32 | 2.668087 | 2.664076–2.673206 | 11.994 |
| 64 | 3.815975 | 3.813239–3.817600 | 16.772 |
| 128 | 6.119980 | 6.112548–6.123830 | 20.915 |

```bash
make
mpicxx -std=c++17 -O3 -Wall -Wextra -fopenmp -pthread \
  -Iinclude -I/usr/local/cuda/include -x c++ tests/batch_latency_test.cu -x none \
  obj/model.o obj/layer.o obj/tensor.o obj/model_loader.o obj/online_env.o \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o obj/batch_latency_test
OMP_NUM_THREADS=2 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n \
  srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=gpu:1 \
  --mem=4G --time=00:05:00 mpirun --bind-to none --np 1 \
  --mca pml ucx --mca osc ucx --mca btl self \
  ./obj/batch_latency_test obj/batch_latency_32_8.csv
```

## DeviceTensor

기존 `Tensor`는 CPU 데이터와 채점 결과용으로 유지한다. `DeviceTensor(shape)`는 현재 선택된 CUDA GPU에 FP32 메모리를 확보하고 0으로 초기화한다. `data()`는 GPU 포인터이므로 CPU에서 역참조하지 않는다.

`copy_from_host()`와 `copy_from_device()`는 shape가 같은 텐서 사이에서 복사하며, GPU 간 복사는 지원하지 않는다. `copy_to_host()`는 필요하면 CPU 목적지를 재할당한다. `to_host()`는 복사한 CPU `Tensor`를 반환한다. 복사 생성/대입은 금지하고 이동으로 소유권을 전달한다.

연산은 할당된 GPU의 기본 CUDA stream을 사용하고 호출자가 선택한 GPU를 복원한다. `fill/zero`와 GPU 내부 복사는 GPU 작업 완료 전에 반환할 수 있으므로, 다른 stream에서 사용할 때는 명시적으로 동기화한다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/device_tensor_test.cu obj/tensor.o -o obj/device_tensor_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:2 --time=00:03:00 \
  ./obj/device_tensor_test
```

테스트는 실제 GPU 포인터, 업로드/다운로드와 커널 접근, 독립적인 GPU 복사, 이동·해제, 잘못된 shape, GPU 선택 복원을 검사한다. GPU가 하나만 보이면 두 GPU 사이의 소유권 검사는 건너뛴다.

## GPU tensor_ops

`Tensor`와 `DeviceTensor`에 같은 `tensor_ops` 함수 이름을 사용한다. 인자 타입에 따라 CPU/GPU 구현이 선택된다. GPU 함수는 출력 텐서를 미리 할당해서 전달하며, 비어 있지 않은 모든 인자가 같은 GPU에 있어야 한다. 중간 CPU 복사 없이 기본 CUDA stream에 작업을 등록한다.

- `matmul_transposed`: FP32 공유 메모리 16×16 타일 행렬곱. 출력과 입력은 서로 달라야 한다.
- `add_inplace`, `add_bias_inplace`, `mul`, `silu`: 원소별 커널. `mul(a,b,a)`와 `silu(x,x)`를 지원한다. SiLU의 exp는 CPU 기준 구현과 같이 double로 계산한 뒤 float로 변환한다.
- `layer_norm`: GPU에서 행별 평균·분산을 CPU와 같은 순서로 구하고 affine 변환을 병렬 적용한다. `layer_norm(x,w,b,eps,x)`를 지원한다.
- `apply_rope`: Q/K의 head 절반씩을 짝지어 회전한다. 선택 인자 `position_offset`은 공통 시작 위치이고 기본 0이다. `sequence_length`마다 위치가 다시 시작하며, GPU의 `positions[batch]`를 전달하면 요청마다 다른 절대 위치에서 이어갈 수 있다. Q/K는 별도 텐서여야 한다.

FP32 reduction 순서와 FMA에 따른 CPU/GPU 수치 차이가 있을 수 있다. 기본 연산 검증은 전체 모델의 토큰·logits validation을 대체하지 않는다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/device_ops_test.cu obj/tensor.o -o obj/device_ops_test
OMP_NUM_THREADS=4 srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:2 --time=00:03:00 /usr/local/cuda/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 ./obj/device_ops_test
OMP_NUM_THREADS=4 srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:2 --time=00:03:00 /usr/local/cuda/bin/compute-sanitizer \
  --tool racecheck --error-exitcode 1 ./obj/device_ops_test --small-matmul
```

기본 테스트는 실제 모델 차원의 행렬곱, 타일 경계, 제자리 연산, 빈 텐서와 잘못된 입력, RoPE 시작 위치, MLP→residual→LayerNorm 연속 실행, 다른 GPU의 잘못된 인자와 GPU 선택 복원을 검사한다. Racecheck에서는 큰 행렬곱을 제외하고 같은 커널의 타일 경계와 공유 메모리 동기화를 검사한다.

## 과제 제약

- x86 intrinsics, Pthread, OpenMP, MPI, CUDA 사용 가능. cuBLAS·cuDNN 등 외부 연산 라이브러리는 사용 불가.
- `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h`, `Makefile`과 제공 데이터는 수정 불가.
- 과제 설명과 제출 조건은 [2026MC-Fall-Project.pdf](2026MC-Fall-Project.pdf)를 따른다.
