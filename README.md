# 2026 MC Final Project — Online MoE Inference

Phi-tiny-MoE-instruct의 온라인 추론을 CUDA와 MPI로 최적화하는 프로젝트.

## 현재 상태

- 제공된 CPU 뼈대 코드. 추론은 MPI rank 0에서 수행하며 일부 연산에 OpenMP를 사용한다.
- GPU 추론, KV cache, 실제 배치 연산, MPI 요청 분배는 아직 구현하지 않았다.
- FP32 가중치 약 14GiB, 입력 길이 6~32토큰, 최대 생성 길이 8토큰.

## 구현 목표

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

## 과제 제약

- x86 intrinsics, Pthread, OpenMP, MPI, CUDA 사용 가능. cuBLAS·cuDNN 등 외부 연산 라이브러리는 사용 불가.
- `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h`, `Makefile`과 제공 데이터는 수정 불가.
- 과제 설명과 제출 조건은 [2026MC-Fall-Project.pdf](2026MC-Fall-Project.pdf)를 따른다.
