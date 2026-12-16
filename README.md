# MoMA installation-photograph research

[Read the final paper (PDF) · 최종 논문 보기](paper.pdf)

This repository documents a computational study of spatial relationships among regions detected in MoMA installation photographs. It contains the analysis code, synthetic test fixtures and derived numerical inputs needed to replay the principal statistical comparisons on a CPU.

## Findings

The study verified 1,089 distinct photograph renditions. In the prospective sample, the earlier CLIP result for long horizontal bands did not replicate (30 photographs from 11 exhibitions, adjusted contrast −0.0022, directional p = 0.7308). DINOv2 gave a positive contrast for reciprocal nearest-neighbour regions in image coordinates (158 photographs from 44 exhibitions, adjusted contrast +0.0572, Holm-adjusted p = 0.0002). The size of the DINOv2 contrast depended on detector choice and how overlapping boxes were handled. [Methods and results](docs/research-method.md)

사진 속 검출 영역의 가로 순서와 2차원 근접성을 따로 분석했다. 확인된 결과의 적용 범위는 확보한 MoMA 설치사진이며, 독립 벽면 판독과 참가자 평가를 요구하는 작품 단위 실험은 남아 있다. [연구 과정과 명세 수행 범위](docs/research-method.md)

## Run locally

The recorded CPU environment used Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock
make validate test
make replay
```

The full replay can take several minutes. To replay only the two-dimensional prospective comparison:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B scripts/replay_public.py reproduction --sample 2d_long
```

- [Replay data and expected results](reproduction/README.md)
- [Local source import and optional GPU encoding](docs/local-inputs.md)
- [Archived task plans](archive/README.md)

The replay datasets use repository-local numeric IDs. The paper credits the museum sources for its figures. The underlying museum content retains its own terms of use.
