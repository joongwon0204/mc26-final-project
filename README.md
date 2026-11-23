# 2026 MC Final Project — Online MoE Inference

Phi-tiny-MoE-instruct의 온라인 추론을 CUDA와 MPI로 최적화하는 프로젝트.

## 현재 상태

- 2노드 × GPU 4장에 모델을 복제하는 8DP를 구현했다. GPU가 비면 중앙 큐에서 최대 32개 요청을 받아 바로 실행한다. GPU 8장 전체에서 최대 256개 요청을 동시에 처리한다.
- `DeviceTensor`는 CUDA 메모리 소유권, CPU↔GPU/동일 GPU 내 복사, reshape, fill/zero를 지원한다.
- GPU Embedding·Attention·MoE를 연결하고 행별 float4 FP32 GEMM·grouped MoE·연산 결합·CUDA 메모리 풀을 적용했다. 가중치·KV cache는 FP32로 유지한다.
- 기본 배칭·FP32 KV cache·요청 간 prefix cache와 MPI 요청 분배를 구현했다. 부하·priority 기반 배치 정책은 아직 구현하지 않았다.
- FP32 가중치 약 14GiB, 입력 길이 6~32토큰, 최대 생성 길이 8토큰.

## 구현 목표

- [x] GPU 메모리용 `DeviceTensor` 구현
- [x] 기본 `tensor_ops`의 CUDA 구현 및 CPU 결과 비교
- [x] 한 GPU에서 FP32 추론을 구현하고 validation 통과
- [x] 요청을 함께 계산하는 기본 배칭 구현
- [x] 레이어별 KV cache 및 1토큰 incremental decode 구현
- [x] 단일 GPU 행렬곱·MoE·메모리 관리·Attention 최적화
- [x] 요청 간 prefix cache 구현
- [x] 2노드 × 4 GPU에 모델을 복제하는 8-way data parallel inference 구현
- [x] 중앙 대기열과 GPU별 배치 실행 및 결과 회수 구현
- [ ] 요청량·버스트·priority에 따른 배치 크기와 출발 조건 조정
- [x] seed 42·43에서 정확도와 priority 가중 E2E latency 비교
- [ ] 성능 변화와 효과가 없었던 최적화 실험을 보고서에 정리

현재 스케줄러는 FIFO·GPU당 최대 배치 32를 사용한다. 10ms 순환 정책은 원복했다. EMA·priority 정책은 이후 측정으로 조정한다.

## 빌드 및 실행

과제 서버의 CUDA, MPI, Slurm 환경에서 실행한다.

### Slurm 테스트 운영 원칙

공유 클러스터 공지에 따라 대기 중인 잡을 포함해 본 프로젝트의 Slurm 잡은 한 번에 1개만 제출한다. 제출 전 `squeue --user=mc25`로 확인하고, 기존 배정이 있으면 재사용하거나 해당 잡이 끝난 뒤 다음 잡을 제출한다. 독립 테스트도 여러 Slurm 잡으로 동시에 제출하지 않고 한 배정 안에서 순차 실행한다.

실행 시간 제한은 서버 설정을 따른다. `run.sh`와 테스트 명령에서 `--time`을 지정하지 않는다. 필요한 GPU·CPU·메모리만 요청하고, 이미 통과한 동일 코드의 검증은 새 변경이나 미해결 문제가 있을 때만 반복한다.

```bash
make

# 단일 GPU FP32 추론 및 정답 검증
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 1 -v

# 최종 평가 명령
./run.sh -v -n 1024
```

`run.sh`의 기본값은 2노드·노드당 GPU 4장·노드당 MPI rank 4개다. GPU당 rank 하나를 사용하며 `RANKS_PER_NODE`의 기본값은 `GPUS_PER_NODE`를 따른다. `NODES=1 GPUS_PER_NODE=4 ./run.sh ...`는 4DP, `NODES=1 GPUS_PER_NODE=1 ./run.sh ...`는 단일 GPU로 실행한다.

모델·입력·정답 데이터는 `/mc/project-data/`에서 읽으며 Git에 포함하지 않는다. 빌드 결과와 Python 가상환경, 프로파일링 바이너리도 제외한다.

## 8DP 실행 경로

각 MPI rank가 모델 전체와 독립적인 KV·첫 토큰 cache를 자기 GPU에 보관한다. Rank 0도 GPU 하나에서 추론하므로 8개 rank 모두 계산에 참여한다. 레이어·expert·가중치를 GPU 사이에서 나누거나 중간 결과를 합산하지 않는다.

온라인 큐는 rank 0만 접근한다. Rank 0의 주 스레드는 자기 GPU를 담당하고 다른 rank마다 담당 CPU 스레드를 하나씩 만든다. 각 담당자는 큐 길이에 따라 최대 32~64개의 요청을 받아 해당 GPU에서 처리하고 결과를 제출한 뒤 다음 배치를 가져온다. GPU당 실행 중인 배치는 하나다.

배치 상한은 큐 길이 스냅샷 `Q`에서 `clamp(32*floor(Q/64),32,64)`로 계산한다. 큐가 비면 첫 요청까지 기다리고, 요청이 있으면 계산한 상한과 실제 요청 수 중 작은 수를 바로 실행한다. 배치를 채우기 위한 대기나 10ms 타이머는 없다. FIFO이며 GPU 배정 순서는 담당 스레드가 깨어나는 순서다. 모든 GPU가 바쁘면 남은 요청은 중앙 큐에서 기다린다. 배치 상한은 `src/model.cu`의 `max_batch_size` 한 곳에서 정의하고 dequeue와 MPI 메시지 검사에 함께 사용한다.

원격 rank에는 입력 길이와 토큰 ID만 MPI로 보낸다. 원격 GPU가 기존 `decode_batch()`를 실행한 뒤 생성 토큰과 FP32 logits 전체를 CPU 버퍼로 반환한다. Rank 0이 원래 요청 ID와 연결하고, MPI 수신이 끝난 뒤 `online_submit_output()`에 넘겨 완료 시각을 기록한다. 같은 노드는 shared memory, 노드 사이는 기존 UCX InfiniBand 설정을 사용한다.

입력 종료 후 담당자는 결과를 제출하고 해당 rank에 종료 메시지를 보낸다. 모든 담당 스레드를 join한 뒤 반환하므로 적은 요청과 반복 실행에서도 이전 메시지를 남기지 않는다. `main.cpp`가 제공하는 `MPI_THREAD_MULTIPLE`을 사용한다. 실행 코드는 기존 `src/model.cu`와 `run.sh`에만 추가했다.

`tests/data_parallel_test.cu`는 hostname·PCI bus ID로 GPU 중복 배정을 검사한다. 요청 1개와 97개를 같은 모델로 연속 실행해 빈 worker 종료, 요청 중복·누락, GPU별 작업 참여를 검사한다. 생성 토큰은 단일 GPU 결과와 정확히 비교하고, logits는 `main.cpp`의 정규화 MAE·Huber 기준으로 비교한다. 배치 크기에 따라 FP32 reduction 순서가 달라지므로 원소별 오차가 같은 값으로 고정되지는 않는다. 제공 정답에 대한 검증은 별도로 `./main -v`를 사용한다.

초기 8DP(커밋 `d52d59a`, GPU별 최대 배치 8)는 실제 b5·b6의 RTX 3090 8장에서 검사했다. 노드마다 서로 다른 PCI bus의 GPU 4장을 사용했고, 1GPU·8GPU 모두 요청 1개와 97개 검사를 통과했다. 8GPU의 97개 요청 처리 개수는 rank 순서대로 `20, 6, 11, 12, 11, 16, 8, 13`으로 모두 계산에 참여했다. 생성 토큰은 단일 GPU와 같았고, logits는 원소별 `1e-4 * (1 + |reference|)` 이내였다(최대 절대 차이 `0.000793457`).

초기 8DP의 전체 검증은 seed 42·43 두 개만 실행했다. 모델을 매번 새로 로딩하고 warm-up 없이 1024개 요청·GPU별 최대 배치 8로 측정했다. 불일치 허용치 5개 이내로 둘 다 통과했다. 단일 GPU 기준은 첫 토큰 cache를 적용한 커밋 `12f72d3`의 아래 기록이며, 각 seed에서 1회씩 비교했다. 전체 처리 시간은 모델 로딩·검증·저장을 제외하며, priority 가중 E2E와 패널티 적용 E2E에는 큐 대기가 포함된다.

| Seed | 8DP 불일치/1024 | 1GPU 처리(초) | 8DP 처리(초) | 1GPU 가중 E2E(초) | 8DP 가중 E2E(초) | 8DP 패널티 E2E(초) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3 | 45.824591 | 6.373165 | 22.601999 | 2.644273 | 2.723601 |
| 43 | 2 | 45.637454 | 6.140686 | 22.403048 | 2.470268 | 2.519674 |

전체 처리 시간은 약 7.19~7.43배 줄었고, 처리량은 160.67~166.76 requests/sec였다. 1GPU 검사·8GPU 검사·두 seed 검증은 한 Slurm 배정 안에서 순차 실행했다. 시간 옵션을 지정하지 않았고 당시 서버 기본값 10분이 적용됐다. 배정은 검사 종료 후 반환했다.

10ms 순환 배치 실험(커밋 `c7f64c8`, 현재 원복)에서는 b1·b7의 RTX 3090 8장에서 다시 검사했다. 1GPU의 97개 요청은 5배치·최대 58개로 처리했고, 생성 토큰은 단일 요청 실행과 같았다. 최대 정규화 MAE는 `2.40171e-5`, Huber 평균은 `2.95845e-10`이었다. 원소별 최대 절대 차이는 `0.0026474`로 이전 테스트의 원소별 기준을 넘었지만, 과제에서 사용하는 벡터 기준은 통과했다. GPU 계산 코드는 변경하지 않았다.

8GPU의 요청 1개는 GPU 0에서 실행했고, 이어진 97개는 41배치로 처리했다. Rank별 처리 개수는 `12, 10, 14, 11, 14, 11, 11, 14`였고 busy GPU를 41번 건너뛰었다. 생성 토큰과 벡터 기준 비교, 요청 중복·누락 및 반복 실행 검사는 모두 통과했다.

제공 정답을 사용한 전체 검증도 seed 42·43 두 개만 실행했다. 입력 1024개·출력 최대 8토큰·GPU 8장·수집 창 10ms이며, 배치 개수 상한을 두지 않았다. 각 seed에서 모델을 새로 로딩하고 warm-up 없이 1회 측정했다. GPU당 최대 8개였던 위 초기 8DP와 비교한다.

| Seed | 불일치/1024 | 배치 수 | 최대 배치 | Busy skip | 전체 처리(초) | 가중 E2E 전→후(초) | 패널티 E2E(초) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 4 | 28 | 199 | 63 | 4.634858 | 2.644273 → 2.408334 | 2.504668 |
| 43 | 4 | 28 | 305 | 64 | 6.226004 | 2.470268 → 3.421867 | 3.558741 |

두 seed 모두 허용치 5개 이내로 통과했다. Seed 42는 처리 시간과 가중 E2E가 줄었지만, seed 43은 가중 E2E가 늘었다. 한 차례가 쌓인 요청 전체를 가져가면서 최대 305개의 큰 배치가 생기는 특성이 확인됐다. 10ms 순환 정책이 항상 기존 정책보다 빠른 것은 아니며, 이 실험 후 순환 정책을 원복하고 GPU당 최대 배치 16의 즉시 분배로 변경했다. 최종 검사는 한 Slurm 배정에서 순차 실행하고 반환했으며 시간 옵션은 지정하지 않았다.

GPU당 최대 배치 16으로 원복한 후 b5·b6의 RTX 3090 8장에서 검사했다. 1GPU·8GPU 모두 요청 1개와 97개의 반복 실행, 생성 토큰·logits 벡터 비교, 요청 중복·누락 검사를 통과했다. 8GPU의 97개 요청 처리 개수는 rank 순서대로 `17, 20, 8, 13, 10, 14, 9, 6`이었다.

전체 검증은 seed 42·43 두 개만 실행했다. 각 실행은 새 모델·warm-up 없음·1024개 요청·출력 최대 8토큰이며, 두 seed 모두 허용치 5개 이내로 통과했다. 1GPU·8GPU 기능 검사와 두 seed 검증은 한 Slurm 배정 안에서 순차 실행했고 시간 옵션은 지정하지 않았다. 배정은 종료 후 반환했다.

| Seed | 불일치/1024 | 전체 처리(초) | 가중 E2E 배치8→16(초) | 패널티 E2E(초) |
|---:|---:|---:|---:|---:|
| 42 | 4 | 5.292539 | 2.644273 → 2.217665 | 2.306372 |
| 43 | 1 | 5.287643 | 2.470268 → 2.201743 | 2.223760 |

GPU당 배치 상한 32·64·128 비교는 8GPU·1024개 요청·출력 최대 8토큰·seed 42·43으로 설정당 1회씩 측정했다. 각 실행에서 모델을 새로 로딩하고 warm-up 없이 실행했다. 하나의 Slurm 배정에서 여섯 번을 순차 실행했으며 시간 옵션은 지정하지 않았다. 순서 영향을 줄이려고 seed 42는 32→64→128, seed 43은 128→64→32 순서로 측정했다.

| 배치 상한 | Seed | 불일치/1024 | 전체 처리(초) | 가중 E2E(초) | 채점 E2E(초) |
|---:|---:|---:|---:|---:|---:|
| 32 | 42 | 4 | 4.079352 | 1.680640 | 1.747865 |
| 32 | 43 | 2 | 3.855394 | 1.620338 | 1.652745 |
| 64 | 42 | 4 | 3.957407 | 1.928584 | 2.005727 |
| 64 | 43 | 3 | 4.220396 | 1.934480 | 1.992515 |
| 128 | 42 | 4 | 4.001619 | 2.246276 | 2.336127 |
| 128 | 43 | 3 | 3.873002 | 2.065810 | 2.127784 |

| 배치 상한 | 평균 전체 처리(초) | 평균 가중 E2E(초) | 평균 채점 E2E(초) |
|---:|---:|---:|---:|
| 32 | 3.967373 | 1.650489 | 1.700305 |
| 64 | 4.088902 | 1.931532 | 1.999121 |
| 128 | 3.937310 | 2.156043 | 2.231956 |

모든 실행이 허용치 5개 이내로 통과했다. 채점 E2E는 불일치 패널티를 포함한 priority 가중 E2E다. 이번 두 seed 비교에서는 배치 32가 각각 가장 낮은 채점 E2E를 보여 최종 상한으로 선택했다. 전체 처리 시간은 세 설정이 비슷했지만, 가중 E2E는 큰 배치에서 높아졌다. 이 표는 항상 해당 크기로 채운 고정 배치가 아니라, 큐에서 바로 가져오는 배치의 최대 크기를 비교한 결과다. 모델 로딩·검증·저장은 처리 시간에서 제외하며 온라인 E2E에는 큐 대기가 포함된다.

```bash
make
mpicxx -std=c++17 -O3 -Wall -Wextra -fopenmp -pthread \
  -Iinclude -I/usr/local/cuda/include -x c++ tests/data_parallel_test.cu -x none \
  obj/model.o obj/layer.o obj/tensor.o obj/model_loader.o obj/online_env.o \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o obj/data_parallel_test
OMP_NUM_THREADS=2 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n \
  salloc --partition=mc --nodes=2 --ntasks-per-node=4 --exclusive --gres=gpu:4 \
  mpirun --bind-to none --np 8 --map-by ppr:4:node \
  --mca pml ucx --mca osc ucx --mca btl self \
  -x OMP_NUM_THREADS -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
  ./obj/data_parallel_test
```

## 단일 GPU 추론 경로

`ModelLoader::load_device()`는 가중치를 CPU 임시 버퍼로 읽은 뒤 GPU로 한 번 복사한다. 전체 가중치는 모델 수명 동안 GPU에 상주한다. 모델 초기화 시 MPI local rank와 보이는 GPU 수로 device를 선택한다. 아래는 각 rank의 단일 GPU 내부 추론 경로다.

토큰 ID를 GPU로 전달하고 Embedding → DecoderLayer 32개 → 최종 LayerNorm → LM Head를 GPU에서 계산한다. 레이어 입출력은 2차원 `DeviceTensor`이며 hidden state와 Q/K/V, expert 입력·출력은 GPU에 유지한다. 최종 logits는 CPU로 복사해 기존 greedy argmax·EOS 처리와 채점 출력 형식을 사용한다.

Q/K/V projection은 가중치와 bias를 합쳐 한 번의 행렬곱으로 계산한다. RoPE와 KV cache 기록도 한 커널로 처리하며, 모델 초기화 시 위치별 sin/cos 테이블을 GPU에 한 번 계산해 재사용한다. Attention은 warp 단위로 Q·K 내적을 계산하고 causal mask·GQA·sliding window를 적용한다.

MoE는 router 점수만 CPU 기준 FP32 누적 순서로 계산하고 기존 반올림·tie 규칙으로 expert 2개를 선택한다. Expert별 개수·prefix offset·토큰 배치를 모두 GPU에서 계산하므로 제어 정보를 CPU로 가져오지 않는다. 16개 expert의 가중치를 묶어 W1·W3·W2를 각각 grouped 행렬곱으로 실행하고 SiLU와 곱셈도 결합했다. 최종 0.5/0.5 합산은 expert 번호 순서를 유지한다.

배치는 rank 0의 GPU별 담당자가 최대 32개까지 가져온 요청이다. `decode_batch()`에는 가져온 배치를 바로 전달한다. 현재 순서는 FIFO이며 EMA·priority 정책은 적용하지 않는다.

길이가 다른 입력은 prefill에서 오른쪽에 token 0을 채워 `[batch * 최대 입력 길이, hidden]`으로 함께 계산한다. Attention은 요청 내부만 참조하고 RoPE 위치도 요청마다 0에서 시작한다. Causal attention이므로 뒤쪽 패딩은 유효 토큰에 영향을 주지 않는다. LM Head에는 각 요청의 마지막 유효 토큰만 전달한다.

Prefill에서 32개 레이어의 K/V를 GPU에 저장하고 첫 출력 토큰을 얻는다. 이후에는 이전에 생성한 토큰 하나씩만 Embedding부터 LM Head까지 계산하며, 요청별 절대 위치에 새 K/V를 추가하고 과거 K/V를 재사용한다. 입력 길이가 다른 요청은 각자 실제 입력 길이부터 decode를 이어가므로 짧은 입력의 패딩을 참조하지 않는다. 출력 8개에는 prefill 1회와 1토큰 decode 7회가 필요하다.

배치마다 각 레이어에 K/V 텐서와 공용 RoPE 테이블 포인터를 담은 `KVCache`를 할당하고 배치 종료 시 해제한다. 각 텐서는 `[batch * capacity, 512]` FP32이며 `capacity = 최대 입력 길이 + 출력 한도 - 1`이다. 제공 입력의 최대 길이 32와 출력 한도 8에서는 요청당 최대 39토큰, 모든 레이어의 K/V 합계 4.875MiB를 예약한다. 실행 중인 배치에 새 요청을 추가하지 않는다. EOS 요청은 출력 생성을 중단하되 캐시 슬롯을 고정하려고 해당 행의 계산은 배치가 끝날 때까지 유지한다. 요청 사이에서는 아래 prefix cache를 통해 앞부분의 K/V를 재사용한다.

별도 Fast/Reference 실행 모드는 없다. GPU 행렬곱은 일반·grouped 모두 같은 `matmul_kernel`을 사용한다. 한 스레드가 `rows_per_thread`행의 연속된 출력 4개씩을 FP32 FMA로 계산한다. 기본값은 `rows_per_thread=4`, 블록 `(bx,by)=(8,32)`, `bk=32`다. 블록 행 수는 `bm=rows_per_thread*bx`이고 일반 GEMM의 grid는 `(ceil(M/bm),ceil(N/(4*by)))`이다. 스레드당 누적값은 `float4 sum[rows_per_thread]`로 보관한다. K축은 `bk`개씩 나눠 A·B를 공유 메모리에 올린 뒤 재사용한다. Projection·expert 가중치는 로딩 때 한 번 `[N,K]`에서 `[K,N]`으로 전치해 float4 연속 로드를 사용한다. Router는 기준 누적 순서를 유지하는 전용 커널과 원래 가중치 배치를 사용한다. 정확도는 제공된 전체 토큰·logits validation으로 판정한다. 실행 코드는 수정 가능한 원본 파일에만 둔다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/layer_ops_test.cu obj/tensor.o obj/layer.o obj/model_loader.o -o obj/layer_ops_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 \
  /usr/local/cuda/bin/compute-sanitizer --tool memcheck --leak-check full \
  --error-exitcode 1 ./obj/layer_ops_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 \
  /usr/local/cuda/bin/compute-sanitizer --tool racecheck \
  --error-exitcode 1 ./obj/layer_ops_test
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 64 -v -o obj/gpu-validation-64.bin
```

레이어 테스트는 CPU Attention과 비교해 GQA, causal mask, 2047-token window 경계, 최대 context 길이와 배치 내 요청 간 격리를 검사한다. KV cache는 prefill 후 가변 길이 요청에 3개 토큰을 이어 붙이고 마지막 슬롯까지 검증하며, 저장한 K/V와 decode Attention을 독립적인 CPU 전체 prefix 계산과 비교한다. MoE의 rounding/tie 경계와 expert별 token packing·결과 합산도 CPU 기준과 비교한다.

최적화 전 기준 구현 검증 결과: GPU 1장·MPI rank 1개·seed 42에서 64개 요청의 생성 토큰과 decode logits validation 통과(`0/64` 불일치). 최대 절대 logits 오차는 `1.75476e-4`, 평균 절대 오차는 `1.60384e-5`였다. GPU ops와 레이어 커널은 CUDA memcheck의 오류·누수 및 racecheck의 경쟁 상태가 모두 0건이었다. 이 문단은 최적화 전 기준 구현의 검증이며, 1024개 요청의 최적화 검증 결과는 아래에 기록했다.

기본 배칭 적용 후에도 같은 64개 요청에서 `0/64` 불일치로 validation을 통과했으며, 생성 토큰과 logits 출력 파일은 요청별 실행 결과와 바이트 단위로 동일했다. 전체 처리 시간은 `101.688292초 → 29.550727초`(약 3.44배), throughput은 `0.629374 → 2.165767 requests/sec`, priority 가중 E2E는 `49.536222초 → 15.697758초`였다. 모델 로딩 시간은 측정에서 제외한다. 이는 GPU 1장·seed 42의 단일 실행 비교이며, 단일 요청의 추론 시간이 3.44배 줄었다는 뜻은 아니다. 배칭 변경 후 GPU ops·레이어 커널의 memcheck 오류·누수와 racecheck 경쟁 상태도 모두 0건이었다.

KV cache 적용 후 같은 조건(최대 배치 8, GPU 1장, seed 42, 64개 요청)에서 `0/64` 불일치로 validation을 통과했다. 생성 토큰과 logits 출력 파일은 KV 적용 전 및 요청별 실행 결과와 모두 바이트 단위로 동일했다. 전체 처리 시간은 `29.550727초 → 12.385267초`(약 2.39배), throughput은 `5.167430 requests/sec`, priority 가중 E2E는 `6.144800초`였다. 모델 로딩 시간은 제외하며, 입력 길이는 제공 데이터 그대로 사용한 단일 실행 결과다. 요청별 RoPE 위치와 KV cache 추가·Attention 테스트를 포함해 memcheck 오류·누수와 racecheck 경쟁 상태는 모두 0건이었다.

### 입력 32토큰·출력 8토큰의 고정 배치 E2E

`tests/batch_latency_test.cu`는 실제 `decode_batch()`를 호출한다. RTX 3090 1장·MPI rank 1개에서 모델을 한 번 로딩하고 배치 크기마다 워밍업 1회 후 3회 측정했다. 제공된 32토큰 입력 38개를 파일 순서대로 사용하며 배치가 38보다 크면 순환해서 재사용한다. 워밍업과 모든 측정에서 생성된 8토큰을 제공 정답과 비교했다.

아래 E2E는 배치 실행 시작부터 모든 요청의 8토큰과 logits가 CPU에 준비되고 KV cache가 해제될 때까지의 벽시계 시간이다. KV 할당·초기화, prefill 1회, 1토큰 decode 7회, CPU argmax와 logits 복사를 포함한다. 모델 로딩·워밍업·요청 수집 대기·정답 검증·파일 저장은 제외한다. 온라인 평가의 도착 시각 기준 E2E에는 큐 대기시간이 추가된다. 서버의 dequeue 상한은 계속 8이며 아래 측정은 준비된 고정 배치를 직접 실행한 결과다.

최적화 전 기준 커밋 `10bd8c6`의 측정값이다.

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
  --mem=4G mpirun --bind-to none --np 1 \
  --mca pml ucx --mca osc ucx --mca btl self \
  ./obj/batch_latency_test obj/batch_latency_optimized.csv
```

### 단일 GPU 커널 최적화 결과 — 이전 Tensor Core 버전

같은 RTX 3090 1장·입력 32토큰·출력 8토큰·배치별 워밍업 1회 후 3회 평균으로 비교했다. 모든 측정에서 생성된 8토큰이 제공 정답과 같았다. 모델 로딩과 온라인 큐 대기는 제외하며 KV 할당·GPU 연산·CPU argmax·logits 복사·KV 해제를 포함한다.

| 배치 | 최적화 전(초) | 최적화 후(초) | 속도 향상 | 후 처리량(req/s) |
|---:|---:|---:|---:|---:|
| 1 | 0.730456 | 0.130244 | 5.61× | 7.678 |
| 2 | 0.827561 | 0.188923 | 4.38× | 10.586 |
| 4 | 1.113475 | 0.249133 | 4.47× | 16.056 |
| 8 | 1.527536 | 0.363726 | 4.20× | 21.995 |
| 16 | 1.947006 | 0.606698 | 3.21× | 26.372 |
| 32 | 2.668087 | 0.837384 | 3.19× | 38.214 |
| 64 | 3.815975 | 1.551935 | 2.46× | 41.239 |
| 128 | 6.119980 | 2.452230 | 2.50× | 52.197 |

최적화 전 프로파일의 GPU 커널 시간 중 행렬곱 비중은 배치 1에서 86.1%, 배치 32에서 91.2%였다. 큰 레지스터 타일을 모든 작은 행렬에 적용한 초기 실험은 오히려 느려져 제거했다. TF32 성분을 세 개로 늘린 보정은 불일치를 줄이지 못하고 지연이 늘어 채택하지 않았다. 대신 router 점수의 기준 누적 순서를 유지해 정확도 여유를 확보했다. 당시 경로는 작은 행렬의 warp 내적·큰 행렬의 보정 Tensor Core, GPU 내부 MoE 작업 분배, QKV·RoPE·KV 저장 결합, bias·SiLU 결합과 메모리 풀을 사용한다.

최적화 후 전체 모델 검증은 GPU 1장·최대 dequeue 배치 8·1024개 요청으로 seed 42~46을 각각 실행했다. 불일치 허용치는 실행당 5개이며 모두 통과했다. 병렬 연산 때문에 기준 구현과 비트 단위로 같지는 않다. 아래 온라인 E2E는 큐 대기를 포함하므로 위 고정 배치 실행시간과 구분한다.

| Seed | 불일치/1024 | 전체 처리 시간(초) | Priority 가중 E2E(초) | 패널티 적용 E2E(초) |
|---:|---:|---:|---:|---:|
| 42 | 2 | 46.092739 | 22.734759 | 23.189454 |
| 43 | 2 | 46.191656 | 22.660210 | 23.113414 |
| 44 | 3 | 46.384361 | 22.677192 | 23.357508 |
| 45 | 4 | 46.276731 | 22.715539 | 23.624161 |
| 46 | 4 | 46.483348 | 23.011239 | 23.931689 |

기존 seed 42·64개 검증도 `0/64` 불일치로 통과했다. 전체 처리 시간은 KV cache 기준 구현의 `12.385267초 → 3.286883초`, priority 가중 E2E는 `6.144800초 → 1.157228초`였다. DeviceTensor·GPU ops·layer ops는 memcheck 오류·누수 0건, GPU ops·layer ops는 racecheck 오류·경고 0건이었다. GPU 2장 환경의 선택 복원도 통과했고 실제 모델 1-request initcheck는 미초기화 읽기 0건이었다. 행렬곱은 CPU 근사 비교와 모든 출력 원소의 독립 double 누적으로 검증한다.

Nsight의 배치 1 추론 구간에서 커널 호출은 `10,587회 → 4,384회`로 줄었고, MoE 개수의 CPU 복사를 제거해 전체 CUDA memcpy 호출은 `288회 → 32회`로 줄었다. `cudaFree`의 동기 대기를 stream-ordered 메모리 풀로 바꿨다. API 대기 시간과 GPU 커널 시간은 겹치므로 합산하지 않는다.

### 요청 간 첫 토큰 cache

제공 입력 1024개의 첫 토큰은 모두 `32010`이다. 첫 배치의 첫 요청을 정상 prefill하면서 이 토큰의 32개 레이어 K/V를 GPU에 한 번 저장하고 모델 인스턴스 수명 동안 재사용한다. 저장 공간은 단일 항목, FP32 원소 기준 **128KiB**다. Prefix 맵이나 여러 길이·종류의 캐시는 두지 않는다.

이후 요청은 첫 토큰 ID가 저장된 ID와 같으면 K/V를 요청 캐시의 첫 위치에 복사하고 두 번째 토큰부터 prefill한다. 첫 토큰이 다른 요청은 전체 prefill하며 기존 항목을 교체하지 않는다. 캐시 생성을 위한 추가 모델 실행은 없다. 한 토큰짜리 입력은 logits를 얻으려고 해당 query를 그대로 계산한다. 혼합 hit/miss의 padding이 context 한도를 넘으면 해당 배치는 전체 prefill로 처리한다.

`prefix_cache_stats()`는 누적 항목 수(0 또는 1), 조회 요청 수, hit 수와 재사용 토큰 수를 제공한다. 한 번 hit할 때 토큰 하나를 재사용하므로 두 카운터는 같다. `tests/prefix_cache_test.cu`는 cold/warm logits, 두 번째 토큰부터 다른 요청 사이의 재사용, 첫 토큰 불일치 시 캐시 유지, 짧은 입력과 40개 혼합 배치를 검사한다. `--smoke`는 memcheck·initcheck용으로 짧은 4토큰·1회 출력 사례만 실행한다.

기능 검사는 `entries=1, requests=46, hits=40, reused_tokens=40`으로 통과했다. Smoke의 CUDA memcheck 오류·누수와 initcheck 미초기화 읽기는 모두 0건이었다. 당시 GPU 잡은 하나씩 제출했고, 각 잡 안의 검사도 순차 실행했으며 2분 제한을 적용했다. 이후 실행 시간은 위 운영 원칙대로 서버 설정을 따른다.

전체 모델 검증은 요청대로 seed **42·43 두 개만** 실행했다. 각 실행에서 모델을 새로 로딩하고 warm-up 없이 1024개 요청을 처리했으며, 최대 dequeue 배치는 8이다. 둘 다 불일치 허용치 5개 이내로 통과했다. 아래 온라인 E2E에는 큐 대기가 포함된다.

| Seed | 불일치/1024 | 전체 처리 시간(초) | Priority 가중 E2E(초) | 패널티 적용 E2E(초) |
|---:|---:|---:|---:|---:|
| 42 | 2 | 45.824591 | 22.601999 | 23.054039 |
| 43 | 2 | 45.637454 | 22.403048 | 22.851109 |

아래는 같은 RTX 3090에서 캐시 적용 전 바이너리(커밋 `9135f43`)와 적용 후를 순차 측정한 결과다. 입력 32토큰·출력 8토큰, 배치별 워밍업 1회 후 3회 평균이며 측정 범위는 위 고정 배치 E2E와 같다. 적용 후 측정은 첫 토큰 cache가 채워진 상태다. 모든 측정에서 생성 토큰이 정답과 같았다. 한 토큰만 생략하므로 개선은 작고, 배치 32의 차이는 실행 간 변동 범위에 있다.

| 배치 | 적용 전 E2E(초) | 첫 토큰 cache E2E(초) |
|---:|---:|---:|
| 1 | 0.130173 | 0.128322 |
| 2 | 0.188971 | 0.182321 |
| 4 | 0.248978 | 0.247457 |
| 8 | 0.362355 | 0.360558 |
| 16 | 0.600790 | 0.598439 |
| 32 | 0.830799 | 0.831859 |
| 64 | 1.553217 | 1.525968 |
| 128 | 2.453254 | 2.417266 |

테스트 바이너리는 다음처럼 기존 object와 링크한다. 실행은 위 Slurm 예시의 마지막 명령을 `./obj/prefix_cache_test`로 바꾸고, sanitizer에는 `--smoke`를 붙인다. 잡 완료를 확인한 뒤 다음 검사를 제출한다.

```bash
mpicxx -std=c++17 -O3 -Wall -Wextra -fopenmp -pthread \
  -Iinclude -I/usr/local/cuda/include -x c++ tests/prefix_cache_test.cu -x none \
  obj/model.o obj/layer.o obj/tensor.o obj/model_loader.o obj/online_env.o \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o obj/prefix_cache_test
```

## DeviceTensor

기존 `Tensor`는 CPU 데이터와 채점 결과용으로 유지한다. `DeviceTensor(shape)`는 현재 선택된 CUDA GPU에 FP32 메모리를 확보하고 0으로 초기화한다. `data()`는 GPU 포인터이므로 CPU에서 역참조하지 않는다.

`DeviceTensor(shape, false)`는 곧바로 덮어쓰는 출력과 가중치 업로드 버퍼의 초기화를 생략한다. 기본 CUDA 메모리 풀의 `cudaMallocAsync/cudaFreeAsync`로 할당·해제를 같은 stream 순서에 등록하고, 해제한 공간을 풀에 유지해 재사용한다.

`copy_from_host()`와 `copy_from_device()`는 shape가 같은 텐서 사이에서 복사하며, GPU 간 복사는 지원하지 않는다. `copy_to_host()`는 필요하면 CPU 목적지를 재할당한다. `to_host()`는 복사한 CPU `Tensor`를 반환한다. 복사 생성/대입은 금지하고 이동으로 소유권을 전달한다.

연산은 할당된 GPU의 기본 CUDA stream을 사용하고 호출자가 선택한 GPU를 복원한다. `fill/zero`와 GPU 내부 복사는 GPU 작업 완료 전에 반환할 수 있으므로, 다른 stream에서 사용할 때는 명시적으로 동기화한다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/device_tensor_test.cu obj/tensor.o -o obj/device_tensor_test
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:2 \
  ./obj/device_tensor_test
```

테스트는 실제 GPU 포인터, 업로드/다운로드와 커널 접근, 독립적인 GPU 복사, 이동·해제, 잘못된 shape, GPU 선택 복원을 검사한다. GPU가 하나만 보이면 두 GPU 사이의 소유권 검사는 건너뛴다.

## GPU tensor_ops

`Tensor`와 `DeviceTensor`의 기본 연산은 같은 `tensor_ops` 함수 이름을 사용한다. 인자 타입에 따라 CPU/GPU 구현이 선택된다. GPU 함수는 출력 텐서를 미리 할당해서 전달하며, 비어 있지 않은 모든 인자가 같은 GPU에 있어야 한다. 중간 CPU 복사 없이 기본 CUDA stream에 작업을 등록한다.

- GPU `matmul`: `[M,K] × [K,N] → [M,N]`을 행별 float4 커널로 계산한다. 선택 bias를 마지막 저장에 결합하고 입력·출력 alias는 허용하지 않는다. CPU 참조의 `matmul_transposed`는 기존 `[N,K]` 가중치 계약을 유지한다.
- GPU `transpose`: 2D 행렬 또는 3D expert 묶음의 마지막 두 차원을 전치한다. 가중치 로딩 때 한 번 사용한다.
- `grouped_matmul`: `[experts,K,N]` 가중치와 GPU offsets로 expert를 선택하고 같은 행별 float4 커널을 사용한다. Counts는 routing·packing에서만 사용한다.
- `silu_mul_inplace`: SiLU와 up projection의 원소별 곱을 한 커널로 처리한다.
- `add_inplace`, `add_bias_inplace`, `mul`, `silu`: 원소별 커널. `mul(a,b,a)`와 `silu(x,x)`를 지원한다. SiLU의 exp는 CPU 기준 구현과 같이 double로 계산한 뒤 float로 변환한다.
- `layer_norm`: 행을 공유 메모리에 읽고 평균·분산을 warp와 block 단위로 병렬 합산한다. `layer_norm(x,w,b,eps,x)`를 지원한다.
- `apply_rope`: Q/K의 head 절반씩을 짝지어 회전한다. 선택 인자 `position_offset`은 공통 시작 위치이고 기본 0이다. `sequence_length`마다 위치가 다시 시작하며, GPU의 `positions[batch]`를 전달하면 요청마다 다른 절대 위치에서 이어갈 수 있다. Q/K는 별도 텐서여야 한다. `build_rope_table`은 위치별 sin/cos를 사전 계산하며 `apply_rope`에서 이 GPU 테이블을 선택적으로 재사용할 수 있다. 모델은 QKV·RoPE·KV 저장을 결합한 커널에서 같은 테이블을 사용한다.

FP32 reduction 순서와 FMA에 따른 CPU/GPU 수치 차이가 있을 수 있다. 기본 연산 검증은 전체 모델의 토큰·logits validation을 대체하지 않는다.

```bash
make
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
  -Iinclude tests/device_ops_test.cu obj/tensor.o -o obj/device_ops_test
OMP_NUM_THREADS=4 srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:2 /usr/local/cuda/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 ./obj/device_ops_test
OMP_NUM_THREADS=4 srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=4 \
  --gres=gpu:2 /usr/local/cuda/bin/compute-sanitizer \
  --tool racecheck --error-exitcode 1 ./obj/device_ops_test --small-matmul
```

기본 테스트는 실제 모델 차원의 행렬곱을 모든 출력 원소의 독립 double 누적으로 검사하고, 홀수 행렬 크기·4열 경계와 grouped expert의 빈 그룹·불균일 크기, bias 결합·RoPE 테이블, 제자리 연산, 빈 텐서와 잘못된 입력, RoPE 시작 위치, MLP→residual→LayerNorm 연속 실행, 다른 GPU의 잘못된 인자와 GPU 선택 복원을 검사한다. Racecheck에서는 작은 행렬과 경계 크기의 출력 쓰기, LayerNorm 등 공유 메모리 연산의 경쟁 상태를 검사한다.

## FP32 GEMM 전환 — 이전 타일 버전

모든 행렬곱에서 Tensor Core·TF32 분해·4항 MMA 보정을 제거했다. 큰 행렬은 `matmul_fp32_kernel<32/64>`가 일반 FP32 `__fmaf_rn`으로 계산한다. 각 블록이 공유 메모리에 K축 32개씩 읽고, 스레드마다 4×4 결과를 레지스터에 누적한 뒤 출력한다. 공유 메모리의 한 칸 padding으로 bank conflict를 피한다. 별도 Tensor Core 모드나 fallback 버전은 남기지 않았다. 기존 작은 행렬·작은 expert의 FP32 warp 내적과 정확한 누적 순서를 유지하는 router는 그대로 사용한다.

```text
출력 타일마다:
    스레드별 sum[4][4] = 0
    K축을 32개씩 순회:
        A·B 타일을 공유 메모리에 읽기 → 동기화
        FP32 FMA로 sum 누적 → 동기화
    sum과 선택 bias를 출력에 저장
```

변경한 실행 코드는 기존 `src/tensor.cu`뿐이다. GPU당 최대 배치 32, KV·첫 토큰 cache, 8DP 분배 정책은 유지했다. 사용자 지침 "코드는 항상 간결하게. 필요이상의 코드 복잡도 증가를 하지 말것"은 프로젝트 `AGENTS.md`에 지속 지침으로 저장했다.

컴파일된 `tensor.o`의 SASS에서 Tensor Core 명령(HMMA·IMMA·DMMA·MMA)이 0개이고 FP32 FFMA가 존재함을 확인했다. 기존 device ops 테스트의 CPU·독립 double 참조 비교, bias·타일 경계·불균일/빈 expert 검사를 통과했다. 전체 memcheck 오류·누수 0건, racecheck의 작은 행렬 및 grouped 타일 경계 검사도 오류·경고 0건이었다. 일반 행렬곱의 최대 CPU/GPU 절대 오차는 `1.09673e-5`, grouped는 `1.90735e-6`이었다.

같은 b1의 RTX 3090에서 입력 32·출력 8·고정 배치 32를 워밍업 1회 후 3회씩 순차 비교했다. 프로파일러 없는 E2E로 모델 로딩·정답 검사·온라인 큐 대기를 제외하며, 캐시 할당·계산·CPU argmax·logits 복사·캐시 해제를 포함한다. 모든 생성 토큰이 제공 정답과 같았다.

| 구현 | 고정 배치 E2E 평균(초) | 3회 최소~최대(초) |
|---|---:|---:|
| 이전 4항 TF32 Tensor Core | 0.845322 | 0.839749~0.848164 |
| 일반 FP32 GEMM | 0.812788 | 0.805667~0.818671 |

이번 비교의 고정 배치 E2E는 약 3.8% 감소했다. GPU 이론 피크가 아닌 실제 배치 실행 시간이며, 현재 FP32 구현은 기본 공유 메모리·레지스터 타일 구조다.

8DP 전체 검증은 b1·b7의 GPU 8장·1024개 요청·최대 배치 32·출력 최대 8토큰으로 seed 42·43 두 개만 각각 1회 실행했다. 모델은 매번 새로 로딩했고 warm-up 없이 측정했다. 전체 처리 시간은 모델 로딩·검증·저장을 제외하고, 온라인 E2E에는 큐 대기가 포함된다.

| Seed | 불일치/1024 | 전체 처리(초) | 가중 E2E(초) | 채점 E2E(초) |
|---:|---:|---:|---:|---:|
| 42 | 0 | 3.878410 | 1.637773 | 1.637773 |
| 43 | 1 | 3.772878 | 1.581577 | 1.597393 |

두 seed 모두 허용치 5개 이내로 통과했다. 평균 가중 E2E는 1.609675초, 패널티 포함 평균 채점 E2E는 1.617583초였다. 위 연산 검사·sanitizer·변경 전후 고정 배치·두 seed 검증은 한 Slurm 배정 안에서 순차 실행했다. 시간 옵션은 지정하지 않았고 배정은 종료 후 반환했다. 원시 로그와 CSV는 `obj/fp32-*`, `obj/before-fp32-b32.*`에 저장했다. 아래 Tensor Core Nsight 표는 교체 전 버전의 기록이다.

## 배치 32 Nsight Systems 프로파일 — 이전 Tensor Core 버전

RTX 3090 1장·MPI rank 1개·고정 배치 32·입력 32토큰·출력 8토큰을 측정했다. 실제 제공 입력 중 길이 32인 38개에서 파일 순서대로 앞 32개를 사용했다. 워밍업 1회 후 3회 측정했으며 모두 생성 토큰 정답 검사를 통과했다. 모델 로딩·워밍업·온라인 큐 대기·검증 시간은 제외한다. 요청 간 첫 토큰 cache가 채워져 prefill에서 실제 계산하는 길이는 31토큰이고, 그 뒤 1토큰 decode를 7번 실행한다. 8DP 온라인 전체 실행의 MPI·큐·다중 GPU 경합을 측정한 결과는 아니다.

프로파일러 없는 E2E는 평균 **835.111ms**(830.616~840.088ms), NVTX·Nsight 추적 중 E2E는 **837.544ms**였다. 아래는 3회 추적 합계를 3으로 나눈 배치 1회 기준이다. GPU 커널 합계는 **808.407ms**, 호출 수는 **4,416회**였다. CUDA event completion tracing 기본값이 켜져 있었고, 이 추적의 오버헤드는 위 E2E 비교에 포함된다.

프로파일용 `tests/profile_batch.py`는 기존 소스의 복사본을 `obj/batch32-profile/`에 만들고 함수 본문에 NVTX 범위만 추가한다. 실제 `src/`·`include/` 및 기본 바이너리는 수정하지 않는다. NVTX 범위로 함수가 enqueue한 커널을 귀속시켰으며, GPU 시간을 재려고 함수마다 동기화하지 않았다.

| GPU 커널 | 호출/배치 | GPU 합계(ms/배치) | 평균(µs/호출) | 커널 시간 비중 |
|---|---:|---:|---:|---:|
| `matmul_tensor_kernel<64>` | 160 | 369.511 | 2309.444 | 45.71% |
| `grouped_small_kernel` | 672 | 232.574 | 346.093 | 28.77% |
| `matmul_tensor_kernel<32>` | 456 | 117.198 | 257.013 | 14.50% |
| `router_scores_kernel` | 256 | 44.428 | 173.547 | 5.50% |
| `attention_kernel` | 256 | 19.227 | 75.107 | 2.38% |
| `layer_norm_kernel` | 520 | 7.839 | 15.074 | 0.97% |
| `add_kernel` | 512 | 4.806 | 9.386 | 0.59% |
| `gather_grouped_kernel` | 256 | 3.374 | 13.181 | 0.42% |
| `silu_mul_kernel` | 256 | 3.020 | 11.795 | 0.37% |
| `combine_grouped_kernel` | 256 | 2.761 | 10.787 | 0.34% |
| `qkv_rope_cache_kernel` | 256 | 1.606 | 6.272 | 0.20% |
| `expert_offsets_kernel` | 256 | 1.108 | 4.329 | 0.14% |
| `route_kernel` | 256 | 0.815 | 3.184 | 0.10% |
| `restore_prefix_kernel` | 32 | 0.063 | 1.967 | 0.01% |
| `embedding_kernel` | 8 | 0.057 | 7.096 | 0.01% |
| `last_rows_kernel` | 8 | 0.020 | 2.489 | 0.00% |

행렬곱 세 종류의 합계가 GPU 커널 시간의 약 89.0%다. Prefill은 주로 64 타일 Tensor Core 커널을 사용하고, decode의 MoE는 `grouped_small_kernel`을 사용한다. 순수 Attention 커널의 비중은 2.38%다. `PhiAttention::forward` 전체에는 QKV·출력 projection도 포함되므로 아래 함수 시간과 순수 Attention 커널 시간을 구분한다.

| 함수·범위 | 호출/배치 | CPU wall 합계(ms/배치) | 포함 GPU 커널 합계(ms/배치) |
|---|---:|---:|---:|
| `model.decode_batch` | 1 | 837.529 | 808.407 |
| `DeviceTensor::copy_to_host` | 8 | 768.413 | 0.000 |
| `model.forward/prefill` | 1 | 430.368 | 429.171 |
| `model.forward/decode` | 7 | 387.481 | 379.174 |
| `PhiDecoderLayer::forward` | 256 | 47.338 | 795.812 |
| `PhiMoE::forward` | 256 | 25.710 | 440.736 |
| `PhiAttention::forward` | 256 | 11.074 | 342.552 |
| `DeviceTensor::release` | 5040 | 9.875 | 0.000 |
| `CPU greedy/output` | 8 | 9.784 | 0.000 |
| `ops::grouped_matmul` | 768 | 4.641 | 385.229 |
| `ops::layer_norm` | 520 | 3.318 | 7.839 |
| `ops::add_inplace` | 512 | 3.311 | 4.806 |
| `ops::matmul_transposed` | 520 | 3.179 | 334.054 |
| `ops::route_tokens` | 256 | 2.815 | 0.815 |
| `Linear::forward` | 264 | 2.527 | 132.898 |
| `ops::silu_mul_inplace` | 256 | 1.529 | 3.020 |
| `ops::grouped_query_attention` | 256 | 1.527 | 19.227 |
| `ops::router_scores` | 256 | 1.463 | 44.428 |

함수 시간은 자식 함수를 포함하므로 서로 더하면 중복된다. CPU wall은 호출 스레드의 경과 시간이며 CPU 사용 시간만 의미하지 않는다. 비동기 함수는 커널을 enqueue하고 먼저 반환할 수 있다. Prefill GPU 커널은 429.171ms, decode 7회 합계는 379.174ms(회당 약 54.168ms)였다. CPU greedy argmax·출력 저장 범위는 8회 합계 9.784ms였다.

`DeviceTensor::copy_to_host`의 CPU wall 합계는 768.413ms지만 GPU에서 실제 D2H 복사한 시간은 **2.858ms**이고, 호출 8회·총 31.3125MiB다. CUDA API `cudaMemcpy` CPU 시간 합계 약 766.503ms 대부분은 앞선 GPU 작업 완료 대기다. API 시간이 길다는 이유만으로 복사 대역폭이 병목이라고 해석하지 않는다. H2D GPU 복사는 0.011ms, GPU memset은 0.249ms였다.

현재 타이밍 자료가 가리키는 우선 조사 대상은 prefill Tensor Core 행렬곱과 decode MoE grouped 행렬곱이다. Nsight Compute로 대표 커널의 하드웨어 카운터도 시도했지만 공유 `/tmp/nsight-compute-lock` 파일 쓰기 권한 오류(`InterprocessLockFailed`)로 수집하지 못했다. 따라서 SM·메모리 처리율로 compute-bound/memory-bound 여부까지 판정한 결과는 아니다.

원시 결과: `obj/batch32-profile/batch32.nsys-rep`(Nsight Systems GUI), `batch32.sqlite`, 커널별 `kernels.csv`, 함수별 `functions.csv`, `batch32_cuda_api_sum.csv`, `batch32_cuda_gpu_mem_time_sum.csv`와 나머지 NVTX CSV를 같은 디렉터리에 저장했다. 빌드·프로파일 결과는 Git에 포함하지 않는다.

```bash
python3 tests/profile_batch.py
OMP_NUM_THREADS=2 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n \
  srun --partition=mc --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --mem=8G \
  mpirun --bind-to none --np 1 --mca pml ucx --mca osc ucx --mca btl self \
  /usr/local/cuda/bin/nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output=obj/batch32-profile/batch32 \
  ./obj/batch32-profile/batch_profile obj/batch32-profile/traced.csv 32 3 profile
/usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_pushpop_sum,nvtx_gpu_proj_sum,nvtx_kern_sum \
  --format csv --output . --force-overwrite true obj/batch32-profile/batch32.nsys-rep
```

### Prefill·decode 단계별 분리 집계

위와 동일한 3회 Nsight 원시 추적을 NVTX 범위와 CUDA launch correlation ID로 분리 재집계했다. 별도 GPU 실행으로 재측정한 값이 아니다. 대상은 GPU 1장·배치 32·입력 32토큰(첫 토큰 cache hit)·출력 8토큰이다. Prefill이 첫 출력 토큰을 만들고, 나머지 7토큰은 incremental decode 7회가 만든다.

첫 토큰의 CPU greedy/output 범위가 끝나는 지점을 단계 경계로 삼았다. Prefill 단계 경과 시간에는 초기 KV·출력 할당, prefix 복원, prefill forward, 첫 토큰 선택·저장이 포함된다. Decode 단계에는 나머지 7회 forward·선택·저장과 마지막 정리가 포함된다. 두 단계의 경과 시간 합은 `decode_batch` 전체 CPU wall과 일치한다. 온라인 큐 대기와 모델 로딩은 포함하지 않는다.

| 단계 | Forward 횟수 | 단계 경과(ms) | Forward 함수 경과(ms) | GPU 커널 합계(ms) |
|---|---:|---:|---:|---:|
| prefill | 1 | 440.879 | 430.368 | 429.234 |
| decode | 7 | 396.650 | 387.481 | 379.174 |

전체 단계 경과 시간은 837.529ms다. Decode 1회 평균은 단계 경과 56.664ms, forward 경과 55.354ms, GPU 커널 54.168ms였다. Prefill GPU 합계 429.234ms에는 forward 밖에서 실행한 prefix 복원 0.063ms도 포함한다. 위의 forward만 집계한 429.171ms와 이만큼 차이 난다.

아래 GPU 구간들은 서로 중복되지 않으며, 각 열의 합계가 해당 단계 GPU 커널 합계다. Attention에는 QKV·O projection·RoPE·순수 Attention이, MoE에는 router·expert 행렬곱·packing·activation·combine이 포함된다.

| GPU 구간 | Prefill 1회(ms) | Decode 7회 합계(ms) |
|---|---:|---:|
| Attention | 227.840 | 114.712 |
| MoE | 192.601 | 248.135 |
| LM Head | 1.555 | 10.779 |
| LayerNorm | 3.419 | 4.420 |
| Residual add | 3.715 | 1.091 |
| embedding_kernel | 0.038 | 0.019 |
| last_rows_kernel | 0.004 | 0.016 |
| restore_prefix_kernel | 0.063 | 0.000 |

위 Attention·MoE에 포함된 행렬곱을 더 나누면 다음과 같다. 이 표를 위 표와 더하면 중복된다.

| 행렬곱 | Prefill 1회(ms) | Decode 7회 합계(ms) |
|---|---:|---:|
| QKV | 131.665 | 69.491 |
| O projection | 85.191 | 35.373 |
| Router | 32.846 | 11.582 |
| MoE W1 | 53.775 | 74.833 |
| MoE W3 | 53.788 | 75.576 |
| MoE W2 | 45.092 | 82.165 |
| LM Head | 1.555 | 10.779 |

순수 Attention 커널은 prefill 10.053ms·decode 합계 9.175ms, QKV RoPE/cache 커널은 0.931ms·0.675ms였다. CPU greedy/output은 prefill 1.024ms·decode 합계 8.761ms다. Prefill은 Attention projection, decode는 MoE expert 행렬곱의 비중이 크다.

재현: `python3 tests/profile_phase_summary.py`. SQLite 원시 데이터는 읽기 전용으로 열고, 모든 커널이 정확히 한 단계에 배정됐는지와 함수별 호출 수, 단계·하위 구간 합계를 검증한다. 결과는 `obj/batch32-profile/phase_summary.csv`, `phase_categories.csv`, `phase_matmuls.csv`, `phase_kernels.csv`, `phase_functions.csv`에 저장한다.

### 타일 FP32 GEMM가 크게 빨라지지 않은 원인 분석 — 이전 버전

같은 배치 32·입력 32토큰·출력 8토큰·prefix hit 조건으로 새 FP32 NVTX/Nsight Systems 추적을 3회 수집하고 교체 전 추적과 비교했다. 실제 제출 코드의 변경은 없고, 프로파일용 빌드만 별도 `obj/fp32-profile/`에 저장했다. 새 추적의 E2E는 평균 810.102ms였으며 생성 토큰 검사를 모두 통과했다. 아래 단계 경과 시간은 초기화·CPU 출력 처리를 포함하는 기존 단계 정의와 같다.

| 단계 | 이전 4항 Tensor Core 경과(ms) | FP32 경과(ms) | 이전 GPU 커널(ms) | FP32 GPU 커널(ms) |
|---|---:|---:|---:|---:|
| prefill | 440.879 | 403.519 | 429.234 | 392.589 |
| decode | 396.650 | 406.571 | 379.174 | 391.268 |

Decode 열은 나머지 출력 7토큰의 합계다. Prefill 개선분 일부가 decode의 회귀로 상쇄됐다. 모든 행렬곱을 한 커널로 구현했다고 해서 모든 shape에 같은 타일이 효율적인 것은 아니다.

| 단계 | 연산 | 이전 GPU 합계(ms) | FP32 GPU 합계(ms) |
|---|---|---:|---:|
| prefill | QKV | 131.665 | 109.498 |
| prefill | O projection | 85.191 | 70.374 |
| prefill | MoE W1 | 53.775 | 58.705 |
| prefill | MoE W3 | 53.788 | 58.727 |
| prefill | MoE W2 | 45.092 | 36.427 |
| prefill | LM Head | 1.555 | 1.328 |
| decode | QKV | 69.491 | 80.393 |
| decode | O projection | 35.373 | 40.983 |
| decode | MoE W1 | 74.833 | 73.892 |
| decode | MoE W3 | 75.576 | 74.597 |
| decode | MoE W2 | 82.165 | 81.471 |
| decode | LM Head | 10.779 | 9.205 |

Decode expert용 `grouped_small_kernel`은 원래 FP32였으므로 교체하지 않았다. 교체 전 이 부분만 232.574ms였다. 네 번의 MMA를 제거한 것은 전체 모델 연산량이 1/4로 줄어든다는 뜻이 아니며, 한 MMA가 수행하던 행렬 연산을 여러 일반 FP32 명령으로 계산해야 한다.

Nsight Compute는 해당 노드에 다른 NCU 인스턴스가 없는 것을 확인하고 개인 `TMPDIR`을 사용해 이전 공유 lock 파일 권한 문제를 해결했다. 공식 [Nsight Compute 가이드](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)에 설명된 임시 디렉터리 설정을 사용했다. 대표 prefill QKV와 첫 decode QKV를 각각 1개씩 `SpeedOfLight`, `LaunchStats`, `Occupancy`로 수집했다. GPU 클록을 강제로 고정하지 않았고, counter replay 중의 9초대 프로그램 실행 시간은 실제 E2E로 사용하지 않는다.

| 대표 QKV 커널 | Prefill FP32 tile64 | Decode FP32 tile32 |
|---|---:|---:|
| 행렬 `(M,N,K)` | `(992,3072,4096)` | `(32,3072,4096)` |
| 블록 수 | 768 | 96 |
| 스레드/블록 | 256 | 64 |
| 레지스터/스레드 | 48 | 96 |
| 이론 점유율 | 83.33% | 41.67% |
| 실제 점유율 | 67.63% | 4.94% |
| DRAM 처리율 | 14.14% | 16.56% |
| L1/TEX 처리율 | 90.33% | 31.22% |

Decode QKV는 82개 SM에 96개 블록, 블록당 2warp만 제공하므로 하드웨어를 채울 만큼 병렬 작업이 없다. 높은 레지스터 사용량도 이론 점유율을 제한하지만, 관측한 4.94%의 낮은 점유율에는 작은 grid가 더 직접적인 원인이다. NCU 역시 grid가 너무 작고 SM당 약 1.2블록밖에 없어 동기화 대기를 숨기기 어렵다고 진단했다.

Prefill 대표 커널에서는 SM load/store 발행 경로 지표가 84.50%, FMA pipe active가 21.52%였다. NCU의 aggregate Compute(SM) Throughput 84.50%는 FMA 연산기가 피크에 가깝다는 의미가 아니다. DRAM 포화보다는 load/store 명령 처리와 온칩 데이터 접근의 비용을 우선 조사할 근거다. 어느 메모리 접근이 원인인지를 더 세분하려면 추가 memory/scheduler 분석이 필요하다.

따라서 다음 개선 대상은 decode의 작은 M에 맞는 블록 수·스레드·타일 배치다. Prefill에서는 타일 내부 데이터 재사용과 load/store 명령량을 살펴본다. 현재 FP32는 단순한 공유 메모리/레지스터 타일 GEMM으로, shape별로 튜닝이 끝난 구현은 아니다. 진단 중 production 커널은 변경하지 않았다.

재현용 빌드·집계는 `python3 tests/profile_batch.py obj/fp32-profile`, `python3 tests/profile_phase_summary.py obj/fp32-profile`로 출력 폴더를 지정할 수 있다. 원시 데이터와 각 단계 CSV, `matmul64.ncu-rep`·`matmul32.ncu-rep`, `ncu64-metrics.csv`·`ncu32-metrics.csv`, 상세 진단 txt는 해당 폴더에 저장했다.

## 초기 행별 float4 GEMM: 블록 `(1,32)`

사용자가 제시한 단순한 행별 커널로 변경했다. 한 스레드가 한 행의 연속된 출력 4개를 담당하고, K축을 순서대로 순회해 `float4 sum`의 네 성분에 FP32 FMA를 누적한다. 블록은 `(1,32)`, grid는 `(M,ceil(N/128))`이다. 공유 메모리·스레드당 4×4 타일·32/64 크기 분기·작은 행렬용 별도 커널은 제거했다. 일반 projection과 expert 모두 같은 `matmul_kernel`을 사용하며 expert 입력의 packed 행이 속하는 가중치는 offsets로 선택한다.

기존 파일의 가중치는 `[N,K]`이므로 로딩 시 마지막 두 차원을 한 번 전치한다. GPU projection 가중치는 `[K,N]`, expert 묶음은 `[16,K,N]`으로 보관한다. CPU 참조 `matmul_transposed`와 모델 데이터 파일은 바꾸지 않았다. 전치는 각 가중치 로딩 때 한 번만 하며, 추론마다 H2D 복사나 전치를 하지 않는다. 모델의 N은 모두 4의 배수라 연속 `float4` 로드·저장을 사용한다. 테스트의 홀수 N은 마지막 열 경계를 검사하는 scalar 접근으로 처리한다. Router는 기준 누적 순서의 전용 커널과 기존 `[16,4096]` 가중치를 유지한다.

빌드된 코드의 `LDG.E.128`·`STG.E.128`으로 실제 벡터 로드·저장이 생성됨을 확인했다. CPU·독립 double 참조, bias·홀수 차원·K=0·빈/불균일 expert·GPU 선택 복원 검사를 통과했다. Memcheck 오류·누수 0건, racecheck 오류·경고 0건이었다. 일반 행렬곱의 최대 CPU/GPU 절대 오차는 `2.6226e-6`, grouped는 `1.90735e-6`이었다.

같은 RTX 3090에서 입력 32·출력 8·고정 배치 32를 워밍업 1회 후 3회씩 순차 비교했다. 모든 생성 토큰이 정답과 같았고, 모델 로딩·검증·온라인 큐 대기는 측정에서 제외했다.

| 구현 | E2E 평균(초) | 3회 최소~최대(초) |
|---|---:|---:|
| 이전 FP32 공유 메모리·4×4 레지스터 타일 | 0.813326 | 0.806892~0.820492 |
| 행별 float4 | 1.803839 | 1.797024~1.807395 |

현재 단순 행별 구현은 고정 배치에서 약 2.22배 느렸다. 요청한 커널 구조를 구현한 상태이며 성능 개선으로 기록하지 않는다.

8DP·GPU당 최대 배치 32·1024개 요청·출력 최대 8토큰·새 모델·warm-up 없음 조건으로 seed 42·43 두 개만 검사했다. 전체 처리 시간은 로딩·검증·저장을 제외하고, 가중 E2E에는 온라인 큐 대기가 포함된다.

| Seed | 불일치/1024 | 전체 처리(초) | 가중·채점 E2E(초) |
|---:|---:|---:|---:|
| 42 | 0 | 7.892775 | 4.411711 |
| 43 | 0 | 8.010212 | 4.377851 |

두 seed 모두 정답 검증을 통과했고 평균 가중 E2E는 4.394781초였다. 기존 FP32 타일 구현 평균 1.609675초보다 높아졌다. 연산 검사·sanitizer·변경 전후 벤치마크·두 seed 검증·Nsight 추적을 한 Slurm 배정 안에서 순차 실행했다. 시간 옵션은 지정하지 않았고 종료 후 배정을 반환했다.

동일 입력의 새 Nsight 추적도 3회 수집하고 `tests/profile_phase_summary.py`로 분리했다. 단계 경과 시간은 prefill부터 첫 토큰 저장까지와 나머지 7회 decode 및 정리 구간이다.

| 단계 | 이전 FP32 타일 경과(ms) | 행별 float4 경과(ms) | 행별 float4 GPU 커널(ms) |
|---|---:|---:|---:|
| Prefill | 403.519 | 1148.138 | 1137.799 |
| Decode 7회 | 406.571 | 653.312 | 635.551 |

Prefill·decode 모두 느려졌다. 기존 타일의 입력·가중치 재사용을 제거한 영향 등을 추가 분석할 수 있는 자료이며, 이 프로파일만으로 단일 하드웨어 병목을 확정하지 않는다. Nsight 원본과 단계별 CSV는 `obj/row4-profile/`, 검사·검증 로그와 벤치마크 CSV는 `obj/row4-*`, `obj/before-row4-b32.*`에 저장했다.

## GEMM 블록 크기 조절: 공유 메모리 추가 전

`src/tensor.cu`의 `constexpr unsigned int bx = 4, by = 32;` 두 값만 바꾸고 `make -j4`로 빌드하면 일반·grouped GEMM 모두에 적용된다. `bx`는 블록의 행 수, `by`는 행당 스레드 수다. 한 스레드는 연속 4열을 계산하므로 블록은 `bx`행 × `4*by`열을 담당하며, grid는 `(ceil(M/bx),ceil(N/(4*by)))`로 자동 계산된다. 양수이고 `bx*by <= 1024`인 설정만 빌드할 수 있다.

기본값 `(4,32)`는 128개 스레드가 4행 × 128열을 처리한다. 각 스레드의 레지스터에는 한 행의 출력 4개만 누적한다. 스레드별 다중행 루프와 명시적인 공유 메모리는 사용하지 않는다. 블록 크기를 바꾸면 CUDA의 x축 우선 스레드 순서에 따라 warp 안의 행·열 배치도 달라진다.

같은 Slurm 배정·RTX 3090에서 입력 32토큰·출력 8토큰·배치 32, 워밍업 1회 후 3회씩 순차 측정했다. 생성 토큰은 모두 정답과 같았으며 모델 로딩과 온라인 큐 대기는 제외했다.

| 블록 | E2E 평균(초) | 최소~최대(초) |
|---|---:|---:|
| `(1,32)` | 1.800122 | 1.791906~1.813978 |
| `(4,32)` | 1.126640 | 1.118585~1.138184 |

이 조건에서 지연은 37.41% 줄었다. 기본값 `(4,32)`로 연산 테스트·memcheck를 통과했고 오류·누수는 0건이었다. 8DP·GPU당 배치 상한 32·1024개 요청·warm-up 없음으로 seed 42·43만 전체 검증했다.

| Seed | 불일치/1024 | 전체 처리(초) | 가중·채점 E2E(초) |
|---:|---:|---:|---:|
| 42 | 0 | 5.191510 | 2.706195 |
| 43 | 0 | 5.265227 | 2.706696 |

측정 파일은 `obj/block4x32-*`와 `obj/block1x32-paired-b32.*`에 저장했다. Slurm 작업은 하나만 제출해 모든 검사를 순차 수행했으며 시간 옵션은 지정하지 않았다.

## 스레드당 1행 GEMM의 공유 메모리 재사용

스레드 하나가 1행의 연속 출력 4개를 FP32 FMA로 계산하는 구조를 유지하고, K축을 `bk`개씩 나눠 공유 메모리에서 A·B를 재사용한다. 설정은 `src/tensor.cu`의 `constexpr unsigned int bx = 8, by = 32, bk = 32;`에서 바꾸고 `make -j4`로 빌드한다. `bx`, `by`는 블록 크기, `bk`는 한 번에 올리는 K 길이다. 기본값은 256스레드, 출력 8행 × 128열, 공유 메모리 17,440바이트다.

각 K 조각에서 스레드들이 A `[bx,bk]`와 B `[bk,4*by]`를 나눠 읽고 동기화한다. 이후 같은 A를 여러 열에서, 같은 B를 여러 행에서 사용한다. 계산 뒤 다시 동기화하고 다음 조각을 올린다. A에는 bank 충돌을 줄이는 한 칸 패딩을 두었다. 마지막 행·열·K 경계도 처리하며 경계 스레드도 동기화에 참여한다. 출력별 K 누적 순서와 FP32 가중치·KV cache는 유지한다. 스레드당 4×4 타일·32/64 분기·별도 실행 모드는 추가하지 않았다.

Grouped GEMM은 GPU offsets에서 expert별 블록 수를 계산해 한 블록이 같은 expert의 행만 처리하게 한다. 마지막 블록의 부족한 행은 패딩하고 출력하지 않는다. Grid의 x 크기는 `ceil(M/bx)+E-1`이라는 상한을 쓰며 남는 블록은 즉시 반환한다. 일반 GEMM의 grid는 기존 `(ceil(M/bx),ceil(N/(4*by)))`다. 두 경로는 같은 커널을 사용한다.

처음에는 expert 경계를 가로지르는 블록에서 expert마다 B를 다시 올렸고 `(4,32)` E2E가 1.363969초로 느려졌다. 최종 구현은 블록을 expert 경계에 맞춰 이 반복을 제거했다. 같은 Slurm 배정·RTX 3090에서 입력 32토큰·출력 8토큰·배치 32, 워밍업 1회 후 3회씩 순차 비교했다. 모델 로딩·온라인 큐 대기·정답 검증 시간은 제외하고 모든 생성 토큰은 정답과 같았다.

| 구현 | E2E 평균(초) | 최소~최대(초) |
|---|---:|---:|
| 공유 메모리 없음 `(4,32)` | 1.122044 | 1.116286~1.125904 |
| 공유 메모리 `(bx=4,by=32,bk=32)` | 0.952678 | 0.944010~0.957520 |
| 공유 메모리 `(bx=8,by=32,bk=32)` | 0.724317 | 0.716853~0.730755 |
| 공유 메모리 `(bx=16,by=32,bk=32)` | 0.733149 | 0.726540~0.737374 |

세 후보 중 가장 빨랐던 `(8,32,32)`를 기본값으로 선택했다. 공유 메모리 없는 기존 구현 대비 E2E가 35.45% 줄었다. 이전 4×4 레지스터 타일의 과거 측정값은 0.813326초이며 이번 배정에서 다시 측정하지 않았다.

후보 세 개 모두 연산 테스트를 통과했다. 최종 설정은 memcheck 오류·누수 0건, racecheck 오류·경고 0건, synccheck 오류 0건이었다. 8DP·GPU당 배치 상한 32·1024개 요청·warm-up 없음으로 seed 42·43만 전체 검증했다.

| Seed | 불일치/1024 | 전체 처리(초) | 가중·채점 E2E(초) |
|---:|---:|---:|---:|
| 42 | 0 | 3.590904 | 1.560587 |
| 43 | 0 | 3.533618 | 1.398706 |

최종 비교·검증 로그와 CSV는 `obj/shared-aligned*`, `obj/unshared4x32-final-paired-b32.*`에 보관했다. 초기 실험 로그는 `obj/shared4x32-*`에 있다. Slurm 작업은 한 번에 하나만 유지했고 배정 안의 검사는 모두 순차 실행했다. 시간 옵션은 지정하지 않았다.

## 스레드당 2행 GEMM 그리드 서치

스레드당 출력은 `2행 × 4열`로 고정했다. `float4 sum[2]`에 두 행의 누적값을 두고, 공유 메모리에서 읽은 B `float4` 하나를 두 행에 사용한다. 블록 행 수는 `bm=2*bx`, 열 수는 `4*by`다. A 공유 메모리와 일반·expert의 grid, 마지막 행 경계 처리도 `bm`에 맞췄다. 런타임 모드나 별도 커널은 추가하지 않았다.

`bk=32`를 유지하고 `bx={2,4,8}`, `by={16,32,64}`의 9개 조합을 같은 Slurm 배정·RTX 3090에서 순차 비교했다. 입력 32토큰·출력 8토큰·고정 배치 32, 워밍업 1회 후 3회 평균이며 모델 로딩·온라인 큐 대기·정답 검증은 제외했다. 아래 단위는 초다.

| bx \ by | 16 | 32 | 64 |
|---:|---:|---:|---:|
| 2 | 1.269090 | 1.612546 | 1.486294 |
| 4 | 0.762616 | 0.886023 | 0.841898 |
| 8 | 0.623117 | 0.687204 | 0.693836 |

같은 배정에서 기존 스레드당 1행·블록 `(8,32)`의 평균은 0.722968초였다. 같은 블록 출력 8행 × 128열을 유지한 2행 `(4,32)`는 0.886023초로 느려졌다. 2행 `(8,16)`은 블록당 128스레드, 출력 16행 × 64열로 0.623117초였다. 두 결과는 스레드당 행 수 증가와 블록의 행·열 배치를 함께 고려해야 함을 보여준다.

정적 자원 사용량은 기존 1행 `(8,32)`가 스레드당 48레지스터·공유 메모리 17,440바이트, 2행 `(8,16)`이 56레지스터·10,304바이트였다. 두 커널 모두 stack·local memory는 0바이트였다. 이것만으로 실행 중 점유율이나 병목을 확정하지 않는다. 후보 9개 모두 기존 연산 테스트와 고정 배치 생성 토큰 검증을 통과했다.

고정 배치 상위 두 후보 `(8,16)`, `(8,32)`와 기존 1행 구현을 같은 배정에서 8DP·GPU당 배치 상한 32·1024개 요청·warm-up 없음으로 비교했다. Seed는 42·43만 사용했다. 가중·채점 E2E 단위는 초다.

| 구현 | Seed 42 | Seed 43 | 평균 |
|---|---:|---:|---:|
| 기존 1행 `(8,32)` | 1.560445 | 1.442679 | 1.501562 |
| 2행 `(8,16)` | 1.306834 | 1.170209 | 1.238522 |
| 2행 `(8,32)` | 1.461202 | 1.330212 | 1.395707 |

평균 가중 E2E가 가장 낮은 2행 `(8,16)`을 기본값으로 선택했다. 설정은 `constexpr unsigned int bx = 8, by = 16, bk = 32;`이며 스레드당 8개 출력, 블록당 128스레드·16행 × 64열이다. 기존 대비 고정 배치 E2E는 13.81%, 평균 가중 E2E는 17.52% 줄었다. 모든 온라인 실행에서 불일치는 0/1024였다. 최종 설정은 memcheck 오류·누수 0건, racecheck 오류·경고 0건, synccheck 오류 0건을 통과했다.

검사·측정은 Slurm 작업 하나 안에서 순차 실행했다. 서버 시간 제한을 사용했으며 시간 옵션은 지정하지 않았다. 상세 결과는 `obj/row2-grid-summary.csv`, `obj/row2-grid-results.json`, `obj/row2-grid-selection.json`, 실행 로그는 `obj/row2-grid-*.log`에 보관했다.

## 2행·4행 GEMM 확장 그리드 서치

스레드당 행 수는 `rows_per_thread`라는 컴파일 상수 하나로 정한다. 같은 커널에서 2 또는 4로 바꾸며, 누적값·블록 행 수 `bm=rows_per_thread*bx`·공유 메모리·grid·마지막 행 처리가 함께 바뀐다. 런타임 분기나 별도 커널은 없다.

`bk=32`, `bx={2,4,8,16}`, `by={8,16,32,64}`를 사용했다. 사용자 요청대로 1024스레드인 `(16,64)`는 두 경우 모두 제외했다. 블록 상한도 512스레드로 두었고, launch bounds는 사용하지 않는다. 기존 2행의 9개 조합도 재측정해 2행 15개·4행 15개, 총 30개를 같은 배정·RTX 3090에서 순차 비교했다.

입력 32토큰·출력 8토큰·고정 배치 32, 워밍업 1회 후 3회 평균이다. 모델 로딩·온라인 큐 대기·정답 검증은 제외했다. 아래 단위는 초이며 `제외`는 GPU에서 실행하지 않은 조합이다.

스레드당 2행 × 4열:

| bx \ by | 8 | 16 | 32 | 64 |
|---:|---:|---:|---:|---:|
| 2 | 1.587112 | 1.280431 | 1.625750 | 1.493458 |
| 4 | 0.850296 | 0.766384 | 0.891495 | 0.847334 |
| 8 | 0.687723 | 0.625058 | 0.691890 | 0.697251 |
| 16 | 0.676167 | 0.654601 | 0.703796 | 제외 |

스레드당 4행 × 4열:

| bx \ by | 8 | 16 | 32 | 64 |
|---:|---:|---:|---:|---:|
| 2 | 1.239621 | 1.061832 | 0.946931 | 1.155646 |
| 4 | 0.825684 | 0.705781 | 0.654206 | 0.764904 |
| 8 | 0.707437 | 0.615787 | 0.597655 | 0.781610 |
| 16 | 0.711168 | 0.709562 | 0.790804 | 제외 |

후보 30개 모두 기존 연산 테스트와 고정 배치 생성 토큰 검증을 통과했다. 고정 배치 상위 두 후보씩을 온라인 평가 대상으로 선택했다.

고정 배치의 기준 구현은 시작 0.625628초·종료 0.625440초로 측정됐다. 이후 이 배정을 반환하고 별도 배정 하나에서 행 수별 상위 두 후보와 기존 2행 구현을 8DP·배치 상한 32·1024개 요청·warm-up 없음으로 순차 비교했다. 시드는 42·43만 사용했다. 가중·채점 E2E 단위는 초다.

| 구현 | Seed 42 | Seed 43 | 평균 |
|---|---:|---:|---:|
| 공통 커널 2행 `(8,16)` | 1.314419 | 1.171813 | 1.243116 |
| 공통 커널 2행 `(16,16)` | 1.422267 | 1.236890 | 1.329579 |
| 공통 커널 4행 `(8,32)` | 1.271035 | 1.081043 | 1.176039 |
| 공통 커널 4행 `(8,16)` | 1.334779 | 1.146882 | 1.240831 |
| 기존 2행 `(8,16)` | 1.305099 | 1.159177 | 1.232138 |

4행 `(8,32)`를 기본값으로 선택했다. 같은 배정의 기존 구현 대비 고정 배치 E2E가 4.47%, 평균 가중 E2E가 4.55% 줄었다. 동일한 2행 `(8,16)` 설정의 기존 실행 파일과 공통 상수로 재빌드한 파일도 대조했으며 위 표에 둘 다 기록했다. 전 후보의 온라인 실행에서 불일치는 0/1024였다.

최종 설정은 `rows_per_thread=4`, `bx=8`, `by=32`, `bk=32`다. 블록당 256스레드가 32행 × 128열을 처리한다. 커널은 스레드당 72레지스터와 공유 메모리 20,608바이트를 사용하며 stack·local memory는 0바이트다. 최종 설정의 memcheck 오류·누수, racecheck 오류·경고, synccheck 오류는 모두 0건이었다.

Slurm 작업은 동시에 하나만 유지했다. 단일 노드 고정 배치 탐색을 끝내고 반환한 뒤 2노드 온라인 검증을 실행했으며 시간 옵션은 지정하지 않았다. 실제 GPU에서 1024스레드 조합은 실행하지 않았다. 상세 결과는 `obj/extended-grid-summary.csv`, `obj/extended-grid-results.json`, `obj/extended-grid-selection.json`, 로그는 `obj/extended-grid-*`에 있다.

## GPU별 배치·잔여 큐 기록

계측 도구는 `tests/trace_dispatch.py`다. `python3 tests/trace_dispatch.py build`로 `src/model.cu`, `src/online_env.cpp`의 테스트용 복사본을 `obj/dispatch-trace/`에 생성해 빌드한다. 제출용 원본 파일과 `main`은 변경하지 않는다. 행렬곱은 4행 × 4열·`bx=8,by=32,bk=32`, GPU당 최대 배치 32를 유지한다.

배치 할당은 rank 0의 작업자 스레드에서 관측한다. 작업자 ID는 요청을 처리할 MPI rank, 즉 전역 GPU 번호 0~7이다. 각 rank의 실제 hostname·local GPU 번호도 모델 초기화 중 기록한다. `RequestQueue::dequeue`가 큐 mutex를 잡은 상태에서 요청을 꺼낸 직후 `(시각, GPU, 가져간 수, 남은 수)`를 메모리에 보관하고, 모든 작업자가 끝난 뒤 CSV로 저장한다. 따라서 다른 GPU의 dequeue나 새 요청 도착이 두 수 사이에 끼어들지 않는다.

`time_s`는 해당 시드의 온라인 요청 시간 원점부터 큐에서 배치를 가져간 시각이다. 원격 GPU는 이후 MPI 전송을 거치므로 CUDA 커널 시작 시각과는 다르다. `queue_after`는 이미 도착해서 CPU 대기 큐에 남은 요청만 세며, 아직 도착하지 않은 요청과 GPU에서 처리 중인 요청은 포함하지 않는다. `queue_before=배치 크기+queue_after`다.

한 Slurm 배정의 2노드 × 4GPU에서 seed 42~46을 순차 실행한다. 각 실행은 `-n 1024 --seed N -v -o /dev/null`이고 warm-up은 사용하지 않는다. MPI 환경변수 `MC_DISPATCH_TRACE`로 `obj/dispatch-trace/seedN.csv`를 지정해 계측용 `obj/dispatch-trace/main`을 실행한다. 실행 후 `python3 tests/trace_dispatch.py summarize`로 검증·집계한다.

보관 파일은 `tests/dispatch_trace_results/dispatches.csv`(5시드의 모든 배치 이벤트), `per_gpu_summary.csv`(시드·GPU별 집계), `summary.csv`(시드별 집계)다. 개별 시드 원본 CSV·실행 로그와 동일한 집계 파일은 `obj/dispatch-trace/`에도 있다. 모든 이벤트의 배치 상한·큐 크기·시각 순서, 시드별 요청 합계 1024와 GPU 8개의 실제 배치를 검사한다.

본 기록의 모델 코드는 `af44697`이며 실행 설정은 위와 같다. 실제 기록은 다음과 같다. 큐 최댓값은 가져간 직후의 `queue_after`이고 가중 E2E 단위는 초다.

| Seed | 배치 실행 수 | 평균 가져간 요청 | 배치 32 횟수 | 최대 잔여 큐 | 가중 E2E |
|---:|---:|---:|---:|---:|---:|
| 42 | 43 | 23.814 | 29 | 503 | 1.219178 |
| 43 | 40 | 25.600 | 31 | 472 | 1.093865 |
| 44 | 40 | 25.600 | 31 | 472 | 1.153633 |
| 45 | 42 | 24.381 | 30 | 503 | 1.220607 |
| 46 | 40 | 25.600 | 31 | 472 | 1.134490 |

총 205개 이벤트·5120개 요청을 기록했고, GPU별 요약은 5시드 × 8GPU = 40행이다. 각 시드에서 첫 8번의 배정은 서로 다른 GPU에 요청 1개씩 전달했다. 전체 요청 중 4864개(95%)가 배치 32에 포함됐다. 다섯 시드 모두 정답 불일치 0/1024였다. 모든 큐 스냅샷은 동일 mutex 안에서 기록됐고 요청 수·배치 상한·큐 변화·GPU 매핑 검사를 통과했다.

예를 들어 seed 42에서 GPU rank 5(b7의 GPU 1)는 0.338614115초에 32개를 가져가고 58개를 남겼다. 다음 이벤트에서 GPU rank 0(b1의 GPU 0)는 0.341248567초에 32개를 가져가고 26개를 남겼다. 이벤트별 원자료는 [dispatches.csv](tests/dispatch_trace_results/dispatches.csv), GPU별 요약은 [per_gpu_summary.csv](tests/dispatch_trace_results/per_gpu_summary.csv), 시드별 요약은 [summary.csv](tests/dispatch_trace_results/summary.csv)에 보관한다.

## 요청별 큐 대기·배치 처리 시간 프로파일

`tests/profile_request_latency.py`는 앞의 테스트용 계측 빌드를 재사용한다. `python3 tests/profile_request_latency.py build`로 `obj/request-latency/main`을 만들고, 배치 상한 32·기존 8DP 정책을 유지한 채 seed 42~46, 각 1024개 요청을 순차 실행한다. `MC_DISPATCH_TRACE`는 `obj/request-latency/seedN.csv`로 설정한다. 실행 뒤 `python3 tests/profile_request_latency.py summarize`로 요청·배치 기록을 연결한다. 제출용 원본은 수정하지 않는다.

요청 시각은 rank 0의 같은 steady clock으로 기록한다. `planned_s`는 예정 도착, `release_s`는 실제 큐 진입, `dequeue_s`는 배치로 가져간 시각, `completion_s`는 채점과 동일한 결과 제출 호출 시각이다. 모델의 실제 처리 시간은 각 GPU를 담당한 rank에서 측정한 경과 시간으로 연결하므로 노드 간 시계 offset을 비교하지 않는다.

- `queue_wait_ms`: 실제 큐 진입부터 dequeue까지.
- `model_ms`: `decode_batch` 전체 경과 시간. GPU 연산·H2D/D2H·CPU argmax·텐서 준비를 포함한다.
- `cuda_span_ms`: 기본 CUDA stream에서 배치 앞뒤 이벤트 사이의 경과 시간. 복사와 CPU 커널 발행 사이의 유휴 구간을 포함하며 순수 커널 실행 시간의 합이 아니다.
- `dispatch_transfer_submit_ms`: dequeue부터 결과 제출까지의 경과 시간에서 `model_ms`를 뺀 잔여 시간. MPI 입력·출력 전송, 배정·제출 등의 비용을 포함한다.
- `release_lag_ms`: 예정 도착부터 실제 큐 진입까지의 지연.

각 요청의 E2E는 `release_lag + queue_wait + model + dispatch_transfer_submit`으로 검산한다. 같은 배치의 모든 요청은 배치 처리 시간 전체를 겪으므로 `model_ms`를 배치 크기로 나누지 않는다. 요청 ID 누락·중복, GPU별 배치 번호·크기, 채점 가중 E2E와의 일치도 검사한다.

원자료는 `tests/request_latency_results/requests.csv`(요청별), `batches.csv`(배치별), `summary.csv`(시드별), `by_batch_size.csv`(배치 크기별)다. 시드별 원본 로그·GPU 타이머 파일은 `obj/request-latency/`에 보관한다.

실측은 요청 5120개·배치 206개다. 모든 값은 ms이며 아래 평균·p95는 요청 기준으로 계산했다. 같은 배치의 각 요청에 해당 배치 처리 시간을 연결했다.

| 구간 | 평균 | p95 |
|---|---:|---:|
| 큐 대기 | 568.463 | 1082.518 |
| 모델 배치 처리 | 583.801 | 606.374 |
| CUDA 이벤트 구간 | 583.770 | 606.358 |
| 배정·전송·제출 잔여 | 14.321 | 37.672 |
| 큐 진입 지연 | 0.064 | 0.097 |
| 요청 E2E | 1166.649 | 1670.325 |

CUDA 이벤트 구간은 모델 배치 처리 안에 포함되므로 두 값을 더하지 않는다. 모델 처리와 CUDA 이벤트 구간의 평균 차이는 약 0.031ms였지만, 이벤트 구간 자체가 CPU 발행 사이의 틈을 포함하므로 이를 GPU 순수 커널 실행 합으로 해석하지 않는다.

| Seed | 평균 큐 대기 | 큐 대기 p95 | 평균 모델 처리 | 평균 잔여 시간 | 가중 E2E |
|---:|---:|---:|---:|---:|---:|
| 42 | 641.354 | 1217.890 | 580.472 | 16.483 | 1244.091 |
| 43 | 499.166 | 955.315 | 587.408 | 18.476 | 1102.817 |
| 44 | 533.838 | 1059.888 | 586.545 | 11.785 | 1135.313 |
| 45 | 663.428 | 1224.768 | 577.757 | 13.142 | 1259.673 |
| 46 | 504.531 | 1078.862 | 586.823 | 11.718 | 1120.749 |

관측된 배치 32는 151회, 모델 처리 평균 590.771ms였다. 배치 1은 GPU별 첫 배치를 포함한 40회, 평균 332.137ms였다. 입력 길이와 prefix cache 상태도 다른 관측 집계이므로 배치 크기만 바꾼 대조 실험은 아니다. 32를 초과하는 배치의 처리 시간은 이번 실행에서 측정하지 않았다. 다섯 시드 모두 정답 불일치 0/1024였고 요청별 시간 분해와 로그의 채점 가중 E2E 일치 검사를 통과했다. Slurm 작업 하나에서 순차 실행했고 시간 옵션은 지정하지 않았다.

동적 배치 구상에서 `Q`를 가져오기 직전 큐 길이, `q`를 16 또는 32의 정렬 단위, `r`을 나눌 비율로 정의하면 실제 가져가는 수는 `min(Q, max(32, q*floor(Q/(r*q))))`다. 예를 들어 `Q=535,r=2,q=32`이면 256개가 된다. 큐 대기가 모델 처리만큼 크므로 대기 감소를 목표로 시험할 근거는 있으나, 이번 32 상한의 자료만으로 32 초과 배치의 지연이나 최적 비율을 결정할 수 없다. 이번 작업에서는 배치 정책을 변경하지 않았다.

요청별 원자료는 [requests.csv](tests/request_latency_results/requests.csv), GPU 배치별 원자료는 [batches.csv](tests/request_latency_results/batches.csv), 배치 크기별 집계는 [by_batch_size.csv](tests/request_latency_results/by_batch_size.csv)에 있다.

## 큐 길이 기반 동적 배치: 32~64

사용자가 지정한 `max(32,min(64,32*floor(Q/64)))`를 `src/model.cu`에 적용했다. `Q`는 `online_pending_requests()`를 호출할 때의 대기 요청 수다. 32단위로 내린 뒤 32~64로 제한하며, 실제 가져가는 수는 그 상한과 dequeue 시점의 요청 수 중 작은 수다. Q<128이면 상한 32, Q>=128이면 64다. Q<32이면 있는 요청만 바로 가져간다.

담당자들이 같은 큐 길이를 중복으로 보고 큰 상한을 계산하지 않도록 큐 조회와 dequeue만 공통 mutex로 직렬화했다. 생산자는 기존 큐 mutex로 새 요청을 계속 넣을 수 있으므로 계산에 사용한 스냅샷과 실제 dequeue 직전 큐 길이는 새 도착분만큼 다를 수 있다. 테스트에서는 `policy_pending`, `policy_limit`, 실제 `queue_before`, `queue_after`를 함께 기록해 계산식을 검증한다. GPU 계산·MPI 송수신은 이 mutex 밖에서 병렬로 실행하며 GPU당 미완료 배치 하나를 유지한다. 수정 불가 큐 코드·헤더·Makefile은 바꾸지 않았다.

계측 빌드는 `python3 tests/profile_request_latency.py build dynamic`, 집계는 `python3 tests/profile_request_latency.py summarize dynamic`이다. 64 상한의 계측 원자료는 `obj/dynamic-batching64/`에 생성되며 이전 128 탐색 파일과 구분한다.

같은 Slurm 배정에서 고정 32와 동적 64를 seed 42~46, 각 1024개 요청·8DP·warm-up 없음으로 교차 실행했다. 비교 실행 파일에는 계측을 넣지 않았다. 가중·채점 E2E 단위는 초다.

| Seed | 고정 32 | 동적 64 |
|---:|---:|---:|
| 42 | 1.249900 | 1.215375 |
| 43 | 1.084551 | 1.114786 |
| 44 | 1.146124 | 1.148414 |
| 45 | 1.265644 | 1.189610 |
| 46 | 1.124956 | 1.115219 |
| 평균 | 1.174235 | 1.156681 |

이번 다섯 시드 평균은 약 1.49% 감소했다. 시드별 개선·악화가 섞였고 각 조건을 한 번씩 실행한 비교다. 모든 실행은 불일치 0/1024였다. 요청대로 현재 실행 정책은 동적 64로 유지한다. 비교 원자료는 [comparison.csv](tests/dynamic_batch64_results/comparison.csv)에 있다.

같은 64 배정에서 다섯 시드의 요청별 프로파일도 수집했다. 총 5120개 요청·155개 배치를 연결했고, 실제 배치 64는 60회·32는 32회였다. 나머지는 큐에 요청이 적을 때 바로 가져간 작은 배치다. 모든 스냅샷에서 `policy_limit=max(32,min(64,32*floor(policy_pending/64)))`와 실제 가져간 수를 검증했고, 다른 소비자가 사이에 가져가지 않음을 `queue_before>=policy_pending`으로 확인했다.

요청 기준 프로파일 집계는 다음과 같다. 단위는 ms이고 같은 배치의 모든 요청에 배치 처리 시간 전체를 연결했다.

| 구간 | 평균 | p95 |
|---|---:|---:|
| 큐 대기 | 306.734 | 660.842 |
| 모델 배치 처리 | 799.905 | 891.940 |
| CUDA 이벤트 구간 | 799.859 | 891.896 |
| 배정·전송·제출 잔여 | 52.499 | 97.330 |
| 요청 E2E | 1159.200 | 1556.470 |

배치 크기별 모델 처리 평균은 32개 596.277ms, 64개 877.950ms였다. 위 CUDA 이벤트 시간은 CPU 커널 발행 틈과 복사를 포함하는 구간이며 순수 커널 합이 아니다. 프로파일도 시드별 불일치 0/1024였고 요청별 E2E 분해·채점 가중 E2E 일치 검사, 상한 64·정책 계산·GPU 배치 번호 검사를 통과했다.

동적 정책의 원자료는 [requests.csv](tests/dynamic_batch64_results/requests.csv), [batches.csv](tests/dynamic_batch64_results/batches.csv), [summary.csv](tests/dynamic_batch64_results/summary.csv), [by_batch_size.csv](tests/dynamic_batch64_results/by_batch_size.csv)에 보관한다. 원본 로그와 타이머 파일은 `obj/dynamic-batching64/`에 있다. 128 탐색은 사용자의 상한 변경 지시에 따라 중단했고 그 배정을 반환한 뒤 64 작업 하나를 제출했다. 작업을 동시에 제출하지 않았고 시간 옵션은 지정하지 않았다.

## 과제 제약

- x86 intrinsics, Pthread, OpenMP, MPI, CUDA 사용 가능. cuBLAS·cuDNN 등 외부 연산 라이브러리는 사용 불가.
- `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h`, `Makefile`과 제공 데이터는 수정 불가.
- 과제 설명과 제출 조건은 [2026MC-Fall-Project.pdf](2026MC-Fall-Project.pdf)를 따른다.
