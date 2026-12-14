# 추가 분석 v8 사전 고정 (작업 B)

- 작성: 2026-12-14, `추가분석_v8_지시서.md`(2026-12-14)를 따름. 작업 B의 결과는 하나도 보지 않은 상태
- 새 학습 없음. 서버에 저장된 로짓만 쓴다(`v8_analysis.py`, CPU). 출력 첫 줄에 이 문서의 md5를 남긴다
- 공통 규칙: test 라벨로 아무것도 고르지 않는다. 짝지은 95% CI(ddof=1, t는 n에 맞춤, `v7_mmimdb_decomp.paired_ci`), 판정 개선 / 구분 불가 / 악화. 재보정·지표·혼합 비율 선택은 기존 함수(`mmimdb_v2_analysis.f1_recal_exact`·`fit_thr_exact`, `mmimdb_v2_mai.pick_alpha`, `pad_v6_compare.f1`·`auroc`, `pad_v4_mai.pick_alpha`)를 그대로 쓴다
- 용어: 참조 모델 R, 성분, 혼합 추론, 보조 분류기만(α = 1), 융합 분류기
- 판정어 "악화"가 이득의 몫(ΔT)에 붙으면 표 주석에 "성능이 낮아졌다는 뜻이 아니라 그 몫이 음수라는 뜻"이라고 적는다
- 입력: 본문 설정 = V2/E2(R)·E9(zf·ModDrop)·E9H(γ8·γ8+ModDrop, 보조 분류기 포함), MMIN·KD = V3/C1_mmimdb(CLIP)·V7/C1_merged_siglip(SigLIP). 두 인코더 고정 = V7/T7_frozen_{clip,siglip}. 학습 결손 = V7/T8_eta. PAD = V2/dump·dumpH·V3/C2_pad. MM-IMDb는 seed 1~5(n=5), PAD는 폴드 5개(폴드마다 seed 0~2 평균, R은 seed 0)

## B1 경로 비대칭
- 조건(백본 2 × 결손 2)과 seed마다 D = [보조 − 융합](본문 설정) − [보조 − 융합](두 인코더 고정 설정). 보조 = γ8 모델의 남은 모달 보조 분류기, 융합 = 같은 γ8 모델의 결손 입력 융합 분류기
- 지표: AUPRC, 재보정 F1(보조·융합 각각 자기 val로 재보정). seed로 짝지은 평균·CI·판정. 두 설정의 보조 − 융합 값도 함께 출력

## B2 참조 모델 R의 설정 간 차이
- R(영상만)의 본문 설정 − 고정 설정: F1@0.5, 재보정 F1, AUPRC를 seed로 짝지어 CI·판정. CLIP·SigLIP 각각(텍스트 결손 조건의 로짓)
- 고정 설정 R 기준 텍스트 결손 격차: 본문 zf 대 고정 R의 C = F(R고정, 0.5) − F(zf, 0.5), K = F(R고정, ρ) − F(zf, ρ), T = C − K, G = AUPRC 차. CLIP(지시서 요구)과 SigLIP(참고)

## B3 고정 설정 안의 기법 비교
- 4조건 × {ModDrop, γ8 융합, γ8+ModDrop, 혼합 추론} − zf의 재보정 F1·AUPRC 차이(CI·판정), 두 인코더 고정 설정과 본문 설정을 나란히. 혼합 추론은 각 설정의 γ8 모델로, α는 val AUPRC(기존 규칙)
- 점검: 본문 설정 값이 v7 작업 1(`v7_mmimdb_decomp_A_n5.json`)의 ΔK·ΔG와 같아야 함(|차| ≤ 1e-9)

## B4 혼합 추론의 구성 요소
- MM-IMDb 4조건: 혼합 추론 − 보조 분류기만, 보조 분류기만 − γ8 융합 분류기(재보정 F1·AUPRC, seed 짝). seed별 α 표
- PAD 2조건: 같은 두 비교(argmax F1·AUROC, 폴드 짝). 메타 결손의 주 정의는 투영 0(`meta_missing_proj0`, 본문·v6·v7과 같음). 최종본 대조를 위해 입력 0(`meta_missing_input0`, v4 분석의 정의)도 참고로 계산. seed × 폴드별 α 표
- 최종본 값(지시서 B4)과 비교해 |차| > 0.0005인 칸을 적는다

## B5 테스트 표본 부트스트랩의 확장
- 절차는 `mmimdb_v2_robust.py` R1과 같다: B = 1000, 난수 20261107, test 행 복원추출(모든 모델·seed에 같은 행), 재보정 기준값은 val에서 한 번 맞춘 값을 고정, 통계량 = seed 평균 차이, 2.5~97.5 백분위. 판정은 같은 규칙(하한 > 0 개선, 상한 < 0 악화)
- 비교: (a) 작업 1의 ModDrop·MMIN·KD × 4조건의 ΔC, ΔK (b) 같은 12칸의 F(zf, ρ) − F(m, 0.5) (c) 작업 8 zf-η − 본문 zf(CLIP, 두 조건)의 ΔC, ΔK, ΔT(추출마다 ΔC − ΔK)
- seed 기준 판정과 부트스트랩 판정이 다른 칸을 모두 나열한다

## 작업 C·E (해석 없는 재계산·내보내기, 같은 스크립트)
- C: 최종본 표 4.2~4.6과 4.4~4.10절 인용 수치를 로짓에서 다시 계산해 출력(`recon`). 논문 값과의 대조는 결과 보고에서 한다. 선형 참조 L은 상수(`mmimdb_v2_analysis.L_RAW`)이므로 재계산하지 않고 표기만 한다
- E: seed(PAD는 폴드)별 지표의 긴 형식 CSV(`csv`). 열 dataset, backbone, setting, condition, method, seed, metric, value

## 하지 않는 것
- 새 학습, test로 무엇을 고르는 일, 논문 본문 수정
