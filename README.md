# 2nm GAA Nanosheet 로직 제품 인터랙티브 대시보드

외부 공개 **GT2N 오픈소스 2nm Nanosheet PDK** 및 **IEEE IRDS / IBM 2nm / Samsung 3GAE / Intel 18A / TSMC N2** 공개 레퍼런스를 기반으로, 7개의 멀티 에이전트(공정·소자·TCAD·SPICE·설계·검증·총괄 운영)가 교차 검증하여 구축한 2nm GAA 로직 인터랙티브 대시보드입니다.

---

## 동료들과 바로 보기 (2가지 방법)

### 방법 1. 웹 브라우저에서 바로 열기 (GitHub Pages)
설치나 서버 실행 없이 링크 클릭만으로 모든 7개 탭을 인터랙티브하게 탐색할 수 있습니다:
- **Live Dashboard**: https://soodaddy.github.io/logic_design/

### 방법 2. 단일 오프라인 HTML 파일로 공유하기 (서버 불필요)
[`gaa-logic-dashboard-standalone.html`](./gaa-logic-dashboard-standalone.html) 파일 1개에 모든 CSS, 9개 검증 JSON 데이터, 실시간 물리 엔진, 7개 인터랙티브 뷰가 모두 포함되어 있습니다.
- 파일을 다운로드하거나 메신저/이메일로 전달한 뒤 **더블클릭(`file://`)**하면 인터넷·로컬 서버 없이도 100% 동일하게 작동합니다.
- 소스 수정 후 단일 HTML 재생성:
  ```bash
  node scripts/build_standalone.mjs
  ```

---

## 주요 기능 (7개 인터랙티브 탭)
1. **3D GAA 작동원리 & 개요**: 마우스 드래그 3D 회전, 휠/버튼 확대·축소(`45% ~ 300%`), 레이어 분해(Explode), X-Z/Y-Z 단면 절단, 실시간 캐리어 흐름, FinFET vs GAA 비교
2. **로직 공정 (10-Step)**: Si/SiGe 초격자 → BDI → SiOCN Inner Spacer → 채널 릴리즈 → RMG → WAC/Ru BPR/BSPDN 10단계 공정 시뮬레이터 및 이중 단면 시각화
3. **소자 물리 & 양자구속**: GAA 연속 $W_{ns}$ vs FinFET 이산 Fin 비교, $T_{si}$ 양자구속 파동함수, $SS$/$DIBL$, Multi-$V_t$ eWF/Dipole 에너지 밴드
4. **TCAD 2D 필드 & SHE**: Y-Z/X-Z 실시간 2D 히트맵(호버 탐침), $E_c(x)$ DIBL 장벽 하강, $I_d$-$V_g$/$I_d$-$V_d$/$C_{gg}$-$V_g$, Self-Heating
5. **SPICE · BSIM-CMG 회로**: `INV_X1` VTC/과도응답, `NAND2_X1` Stack Effect, `RO15` 15단 링 오실레이터, BSPDN PEX 비교, BSIM-CMG 111.2.1 (`GEOMOD=5`) 파라미터 카드
6. **6T 스탠다드 셀 & DTCO**: GT2N 6T `INV_X1`/`NAND2_X1`/`NOR2_X1` 정밀 nm 레이아웃 뷰어(13레이어 토글·줌/팬·입력 자극 넷 하이라이트) 및 12코너 PPA 파레토
7. **멀티 에이전트 검증 관제**: 7-에이전트 아키텍처, Phase 1(`21/21 PASS`) 및 Phase 2(`11/11 PASS`) 검증 리포트 및 협업 로그 리플레이

---

## 로컬 개발 실행 및 자동 검증 테스트
외부 npm 패키지나 CDN 의존성이 전혀 없습니다.

```bash
# 로컬 대시보드 서버 실행 (기본 포트 4173)
node server.mjs
# 브라우저에서 http://127.0.0.1:4173 접속

# 자동 검증 테스트 실행 (단일 HTML 번들 검증 포함 7/7 PASS)
node --test tests/verify_dashboard.test.mjs
```
