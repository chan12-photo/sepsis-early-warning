# 패혈증 조기 경보: LSTM·GRU는 XGBoost보다 나은가

ICU 환자 40,336명의 시간별 공개 기록으로 패혈증을 최대 6시간 먼저 알리는 모델 네 개를 비교했습니다. 병원 A에서 학습하고, 학습에 쓰지 않은 병원 B에서도 시험했습니다.

**결과: XGBoost가 LSTM과 GRU보다 나았습니다.** 병원 A 시험 환자의 AUPRC는 XGBoost 0.130, GRU 0.090, LSTM 0.088입니다. 병원 B에서는 모든 모델의 점수가 떨어졌습니다.

![두 병원의 AUPRC 비교](results/auprc.png)

개인 프로젝트이며 2026년 12월에 시작했습니다. 연구·학습용이고 실제 진료에 쓸 수 없습니다.

## 결과

괄호는 환자를 다시 뽑아 구한 95% 구간입니다. XGBoost, LSTM, GRU는 시드 다섯 개의 평균입니다.

### 병원 A 시험 환자 3,051명 (패혈증 269명)

| 모델 | AUPRC | AUROC | 정규화 utility |
|---|---|---|---|
| ICU 체류 시간만 | 0.093 (0.084–0.111) | 0.640 (0.603–0.680) | 0.301 (0.252–0.353) |
| 로지스틱 회귀 | 0.097 (0.081–0.124) | 0.796 (0.769–0.820) | 0.392 (0.340–0.439) |
| **XGBoost** | **0.130 (0.107–0.168)** | **0.835 (0.813–0.855)** | **0.455 (0.407–0.498)** |
| LSTM | 0.088 (0.074–0.112) | 0.786 (0.759–0.808) | 0.368 (0.316–0.412) |
| GRU | 0.090 (0.076–0.114) | 0.798 (0.772–0.819) | 0.390 (0.339–0.432) |

### 병원 B 환자 20,000명 (패혈증 1,142명)

| 모델 | AUPRC | AUROC | 정규화 utility |
|---|---|---|---|
| ICU 체류 시간만 | 0.048 (0.043–0.054) | 0.628 (0.610–0.648) | 0.243 (0.218–0.267) |
| 로지스틱 회귀 | 0.064 (0.057–0.073) | 0.738 (0.724–0.752) | 0.214 (0.186–0.244) |
| **XGBoost** | **0.072 (0.065–0.082)** | **0.785 (0.772–0.797)** | **0.290 (0.265–0.315)** |
| LSTM | 0.064 (0.057–0.074) | 0.744 (0.731–0.756) | 0.205 (0.179–0.229) |
| GRU | 0.066 (0.059–0.075) | 0.765 (0.752–0.776) | 0.239 (0.214–0.263) |

- 무작위 모델의 AUPRC는 라벨이 1인 시간의 비율과 같습니다. 병원 A 시험 환자는 0.022, 병원 B는 0.014라서 두 병원의 AUPRC를 그대로 비교하면 안 됩니다. XGBoost는 각각 무작위의 5.9배와 5.1배입니다.
- utility는 대회의 공식 점수입니다. 경보를 하나도 내지 않으면 0, 가능한 최고가 1입니다.

### XGBoost와의 차이

| 비교 (AUPRC) | 병원 A | 병원 B |
|---|---|---|
| LSTM − XGBoost | −0.042 (−0.068 ~ −0.026) | −0.008 (−0.015 ~ −0.001) |
| GRU − XGBoost | −0.040 (−0.065 ~ −0.024) | −0.006 (−0.013 ~ +0.001) |

병원 B에서 GRU와 XGBoost의 AUPRC 차이는 구간이 0을 포함해 확인하지 못했습니다. 같은 비교를 AUROC와 utility로 하면 XGBoost가 높습니다. 이미 패혈증이 발생한 시간을 빼고 다시 계산해도 XGBoost가 두 병원 모두에서 LSTM·GRU보다 높았습니다. 전체 수치는 [metrics.json](results/metrics.json)에 있습니다.

## 왜 이런 결과가 나왔나

최종 점수를 본 뒤 검증 환자로만 한 탐색 분석입니다. 원인을 증명한 것은 아니며, 위 점수나 모델은 바꾸지 않았습니다.

| XGBoost에 넣은 입력 | 검증 AUPRC (시드 3개 평균) |
|---|---|
| 전체 요약 변수 | 0.114 |
| 6시간 요약과 측정 횟수를 뺌 | 0.107 |
| LSTM·GRU와 같은 시간별 입력 | 0.103 |
| LSTM·GRU와 같은 입력에서 체류 시간도 뺌 | 0.089 |

- **입력을 같게 하면 차이가 거의 사라집니다.** 같은 입력을 쓴 XGBoost는 0.103이고, 검증 환자에서 LSTM은 0.100, GRU는 0.104였습니다. XGBoost의 우위는 모델 종류보다 사람이 만든 요약 변수에서 온 것으로 보입니다.
- **LSTM·GRU는 과거 기록에서 추가로 얻은 것이 적었습니다.** 현재 시간의 입력만 본 XGBoost와 점수가 비슷했기 때문입니다. 학습에 쓴 패혈증 환자는 1,253명뿐입니다.
- **체류 시간의 영향이 큽니다.** 체류 시간 하나만 써도 병원 A에서 AUPRC 0.093이 나왔습니다. LSTM·GRU의 AUPRC는 이 기준보다 높지 않았습니다. 다만 AUROC와 utility는 더 높았습니다.

## 방법

1. **나누기**: 병원 A를 환자 단위로 학습 70%, 검증 15%, 시험 15%로 나눴습니다. 병원 B는 마지막 채점에만 썼습니다.
2. **입력**: 매시간 그 시각까지의 기록만 씁니다. 결측이 많아서 마지막 측정값, 측정 여부, 마지막 측정 후 경과 시간을 따로 넣었습니다.
3. **설정 선택**: 모델마다 후보 네 개를 검증 AUPRC로 비교했습니다. 경보 임계값도 검증 데이터로 정했습니다.
4. **평가**: [평가 계획](docs/evaluation_plan.md)을 학습 전에 커밋했고, 시험 점수는 모든 모델을 확정한 뒤 한 번에 계산했습니다.

테스트 15개는 미래 기록이 입력에 섞이지 않는지, 환자가 나뉘어 들어가지 않는지, 패딩이 예측을 바꾸지 않는지, 직접 만든 지표가 scikit-learn이나 공개된 채점 규칙과 같은지 확인합니다.

## 한계

- 후보 설정이 모델마다 네 개뿐입니다. 더 큰 모델이나 다른 구조, 사전 학습을 쓰면 LSTM·GRU가 나아질 수 있습니다.
- 신뢰구간은 환자 표본에 따른 변동만 담습니다. 시드에 따른 변동은 `metrics.json`에 따로 적었습니다.
- 병원 A와 B의 차이가 환자 구성, 검사 습관, 라벨 비율 중 무엇 때문인지는 나누어 보지 않았습니다.
- 대회의 숨겨진 시험 데이터로 평가한 것이 아니므로 대회 순위와 비교할 수 없습니다.
- 라벨은 기록에서 계산한 Sepsis-3 기준이며, 의사가 한 명씩 확정한 진단이 아닙니다.

## 실행

Python 3.12에서 확인했습니다. 데이터는 약 255MB이며 로그인 없이 받습니다.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python src/download.py
.venv/bin/python src/data.py
for m in icu_hours logistic xgboost lstm gru; do .venv/bin/python src/train.py $m; done
.venv/bin/python src/evaluate.py
.venv/bin/python src/explore.py
.venv/bin/python src/figure.py
```

macOS에서 XGBoost를 쓰려면 `brew install libomp`가 필요합니다. 같은 컴퓨터에서 XGBoost, LSTM, GRU를 시드 하나씩 다시 학습했을 때 점수가 완전히 같았습니다. 다른 컴퓨터에서는 조금 다를 수 있습니다.

코드의 핵심을 순서대로 설명한 [코드 이해 노트](docs/study_notes.md)도 있습니다.

## AI 도구 사용

주제와 데이터 범위는 제가 정했고, 평가 계획, 코드, 테스트, 문서는 AI 코딩 도구(Claude Code)로 작성했습니다.

## 데이터와 인용

[PhysioNet/CinC Challenge 2019 v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) 데이터이며 라이선스는 CC BY 4.0입니다. 이 저장소에는 원본 데이터를 넣지 않았습니다.

- Reyna et al. (2019). *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet. https://doi.org/10.13026/v64v-d857
- Reyna MA et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine* 48(2):210–217. https://doi.org/10.1097/CCM.0000000000004145
- Pollard et al. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z
