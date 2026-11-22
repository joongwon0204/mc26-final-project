# 2026 MC Final Project — Online MoE Inference

Phi-tiny-MoE-instruct의 온라인 추론을 CUDA와 MPI로 최적화하는 프로젝트.

## 현재 상태

- 제공된 CPU 뼈대 코드. 추론은 MPI rank 0에서 수행하며 일부 연산에 OpenMP를 사용한다.
- `DeviceTensor`는 CUDA 메모리 소유권, CPU↔GPU/동일 GPU 내 복사, reshape, fill/zero를 지원한다.
- `tensor_ops`의 GPU 오버로드 7개를 구현했다. 레이어와 모델은 아직 CPU 연산을 호출한다.
- GPU 추론, KV cache, 실제 배치 연산, MPI 요청 분배는 아직 구현하지 않았다.
- FP32 가중치 약 14GiB, 입력 길이 6~32토큰, 최대 생성 길이 8토큰.

## 구현 목표

- [x] GPU 메모리용 `DeviceTensor` 구현
- [x] 기본 `tensor_ops`의 CUDA 구현 및 CPU 결과 비교
- [ ] 한 GPU에서 FP32 추론을 구현하고 validation 통과
- [ ] KV cache 및 실제 배치 연산 구현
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

# 단일 GPU 실행 구성. 현재 뼈대 코드는 CPU에서 추론한다.
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 1 -v

# 최종 평가 명령
./run.sh -v -n 1024
```

`run.sh`의 현재 기본값은 1노드·GPU 1장·MPI rank 1개다. 8DP 구현 후 최종 실행 설정을 갱신한다.

모델·입력·정답 데이터는 `/mc/project-data/`에서 읽으며 Git에 포함하지 않는다. 빌드 결과와 Python 가상환경, 프로파일링 바이너리도 제외한다.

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

- `matmul_transposed`: FP32 공유 메모리 16×16 타일 행렬곱. `M=1`은 출력 하나를 warp 하나가 계산하는 GEMV 경로를 사용한다. 출력과 입력은 서로 달라야 한다.
- `add_inplace`, `add_bias_inplace`, `mul`, `silu`: 원소별 커널. `mul(a,b,a)`와 `silu(x,x)`를 지원한다. SiLU의 exp는 CPU 기준 구현과 같이 double로 계산한 뒤 float로 변환한다.
- `layer_norm`: 행별 block reduction으로 평균·분산을 구하고 affine 변환을 적용한다. `layer_norm(x,w,b,eps,x)`를 지원한다.
- `apply_rope`: Q/K의 head 절반씩을 짝지어 회전한다. 선택 인자 `position_offset`은 기본 0이며, 이후 KV cache decode에서 절대 위치를 전달하는 데 사용할 수 있다. Q/K는 별도 텐서여야 한다.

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

기본 테스트는 실제 모델 차원의 GEMV/GEMM, 타일 경계, 제자리 연산, 빈 텐서와 잘못된 입력, RoPE 시작 위치, MLP→residual→LayerNorm 연속 실행, 다른 GPU의 잘못된 인자와 GPU 선택 복원을 검사한다. Racecheck에서는 큰 행렬곱을 제외하고 같은 커널의 타일 경계와 공유 메모리 동기화를 검사한다.

## 과제 제약

- x86 intrinsics, Pthread, OpenMP, MPI, CUDA 사용 가능. cuBLAS·cuDNN 등 외부 연산 라이브러리는 사용 불가.
- `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h`, `Makefile`과 제공 데이터는 수정 불가.
- 과제 설명과 제출 조건은 [2026MC-Fall-Project.pdf](2026MC-Fall-Project.pdf)를 따른다.
