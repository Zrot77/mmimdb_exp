# 추가 실험 v6 — 선행 기법 비교(PAD-UFES-20 · ESBL) 사전 고정

- 작성: 2026-12-07, PAD MMIN·KD와 ESBL 비교 결과를 한 번도 보기 전. MM-IMDb v5 결과(ADDENDUM_v5)는 이미 열람함
- 이 문서와 train_pad.py(mmin·kd 추가), pad_v6_compare.py, esbl_v6_compare.py는 실행 전에 커밋한다. PAD 분석은 이 파일의 md5를 출력에 남긴다
- 목적: 심사 지적 "세 데이터셋의 결론이 정리되어 있지 않다"에 대응해, v5의 비교를 나머지 두 데이터셋에도 같은 틀로 적용

## 1. 공통
- 비교 용어: 개선 / 구분 불가 / 악화 (짝지은 95% CI, ddof=1). 격차·성분은 부호로만 표기(0보다 큼 / 작음 / 구분 불가)
- 결과를 보고 대상·지표·seed를 추가하거나 빼지 않는다. test 라벨로 무엇도 고르지 않는다
- 판정 문장은 미리 정하지 않는다(위치 기술이 목적). 단 아래 '확인할 질문'에 대한 답을 보고한다

## 2. PAD-UFES-20
- 학습 계열(새로 학습): train_pad.py에 추가한 mmin, kd. 다른 설정은 기존 PAD run과 같음(epoch 8, lr 1e-5/1e-3, batch 16, wd 1e-4)
  - mmin: CRA(train_v12와 같은 구조, 블록 3)로 결손 모달의 투영 표현을 남은 모달에서 재구성, 학습 때 결손 패턴(없음/영상/메타)을 고르게 뽑음, 손실 CE + 1.0·MSE
  - kd: 같은 seed로 zerofill 교사를 먼저 학습·고정, 학생 손실 CE(full) + 1.0·[KL(교사 full ‖ 학생 영상 결손) + KL(교사 full ‖ 학생 메타 결손)], 결손 = 투영 0
  - 기존 방법의 동작은 바뀌지 않음(가짜 데이터에서 zerofill·gamma·moddrop·only_meta 결과가 수정 전 코드와 비트 단위로 같음을 확인)
- 기존 로짓: zf·ModDrop(V2/dump), γ8(V2/dumpH, 보조 분류기 포함), 천장 R(only_meta / only_image, seed 0)
- seed: 0 → 1 → 2 순서로, 한 seed의 다섯 폴드를 모두 마친 뒤 다음 seed로 진행. MMIN·KD가 다섯 폴드 모두 있는 seed만 비교에 쓰고, 그 seed로 모든 방법을 맞춤(폴드마다 seed 평균). 비교 단위는 폴드 5개(t = 2.776)
- 셀: 영상 결손(메타 남음, 키 image_missing) / 메타 결손(영상 남음, 키 meta_missing_proj0 = 본문의 투영 0 정의). MMIN은 결손 모달을 재구성
- 지표: macro-F1(argmax), macro OvR AUROC. 분해는 하지 않음(본문 4.4절: PAD의 검증 재보정은 옮겨지지 않음). 대신 R 대비 격차 C(F1), G(AUROC)를 보고
- 출력 조정 계열(zf에 적용): OA1 클래스별 편향(val NLL), OA2 벡터 스케일링(val NLL), OA3 사전확률 맞춤(test 무라벨, 목표 = val 클래스 비율), OA4 EM 사전확률 적응(Saerens 2002, test 무라벨), OA5 val macro-F1 최대 편향(본문 4.4절 예비 재보정과 같은 좌표 상승)
- 비교: P1 OA − zf, P3 학습 계열(ModDrop·γ8·MAI·MMIN·KD) − zf, P4 MAI − (zf·ModDrop·γ8·MMIN·KD·OA5·R), P5 full 조건 m − zf
- MAI: v4와 같은 정의(α는 val macro AUROC, 동률은 작은 α, argmax)
- 점검: K1 새 run 로짓으로 다시 계산한 macro-F1 = json 값(≤1e-6), K3 라벨 동일, K5 새 run 설정 = 기본값

## 3. ESBL (esbl_ref 폴더에서 실행, 집계 수치만 출력)
- XGBoost(원 연구 설정, 학습 기간의 85%로 학습 — 재보정용 검증 데이터를 따로 둠, esbl_e9_rrecal과 같은 학습)
  - zf(결측 기본 분기), 평균 대치(학습 평균), MICE 대치(IterativeImputer, 학습 데이터로 적합, max_iter 10), 결손 증강 학습(과표집 뒤 표본마다 네 그룹을 각각 확률 0.3으로 결측 처리)
- 그룹별 MLP(esbl_e9_rrecal과 같은 구조·학습, 검증 AUROC 조기 종료)
  - zf, ModDrop(네 그룹 각각 확률 0.3, 융합 입력에만), MMIN 방식(그룹마다 나머지 그룹 표현에서 재구성하는 2층 MLP, 결손 패턴 학습, BCE + 1.0·MSE), KD(같은 seed zf 교사, BCE + 1.0·Σ_그룹 KL(교사 full ‖ 학생 그 그룹 결손))
  - ModDrop은 이 스크립트에서 다시 구현한 것이며 기존 E9 결과와 수치가 다를 수 있음(보고에 명시)
- 지표: AUROC(주), Youden J(0.5), 재보정 J(esbl_e9.fit_recal, 각 모델이 자기 검증 예측으로). 분해 C = K + T(J 기준, 본문 4.9절과 같음)
- 비교: m − zf(AUROC, J@0.5, 재보정 J), full 조건 m − zf. seed 5개 짝지은 95% CI
- 점검: 기존 e9_<part>_v2.json의 R·zf·zf 재보정 J와의 최대 |차|(같은 학습이므로 0에 가까워야 함; 0.010 넘으면 보고에 명시)

## 4. 확인할 질문
- Q1 (PAD) 출력 조정 계열이 R 대비 격차를 줄이는가, 그 몫은 학습 계열과 비교해 어느 정도인가
- Q2 (PAD) MMIN·KD는 zf·ModDrop·γ8·MAI와 비교해 어느 위치인가(macro-F1, AUROC)
- Q3 (ESBL) 순위 성분이 작은 데이터에서 선행 기법(대치·증강·MMIN·KD)의 AUROC 이득이 작은가, J 격차는 재보정으로 회복되는가
- Q4 (세 데이터셋) "선행 기법의 고정 기준값 성능 이득 중 순위 개선 몫"이 데이터셋의 순위 성분 크기와 같은 방향으로 달라지는가(기술만)

## 5. 중단 조건
- PAD에서 seed 하나(다섯 폴드 × MMIN·KD)가 12 GPU시간을 넘으면 그 seed까지만 쓰고 보고
- 없는 run은 대체하지 않음. 지표 비정상(NaN, 한 클래스 붕괴, 모든 폴드 동일) 시 멈추고 보고
