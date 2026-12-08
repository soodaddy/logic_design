# 2nm GAA Nanosheet 로직 제품 인터랙티브 대시보드

외부 공개 **GT2N 오픈소스 2nm Nanosheet PDK** 및 **IEEE IRDS / IBM 2nm / Samsung 3GAE / Intel 18A / TSMC N2** 공개 레퍼런스를 기반으로, 7개의 멀티 에이전트(공정·소자·TCAD·SPICE·설계·검증·총괄 운영)가 교차 검증하여 구축한 2nm GAA 로직 인터랙티브 대시보드입니다.

## 주요 기능 (7개 인터랙티브 탭)
1. **3D GAA 작동원리 & 개요**: 마우스 드래그 3D 회전, 휠/버튼 확대·축소, 레이어 분해(Explode), X-Z/Y-Z 단면 절단, 실시간 캐리어 흐름, FinFET vs GAA 비교
2. **로직 공정 (10-Step)**: Si/SiGe 초격자 → BDI → SiOCN Inner Spacer → 채널 릴리즈 → RMG → WAC/Ru BPR/BSPDN 10단계 공정 시뮬레이터 및 이중 단면 시각화
3. **소자 물리 & 양자구속**: GAA 연속 $W_{ns}$ vs FinFET 이산 Fin 비교, $T_{si}$ 양자구속 파동함수, $SS$/$DIBL$, Multi-$V_t$ eWF/Dipole 에너지 밴드
4. **TCAD 2D 필드 & SHE**: Y-Z/X-Z 실시간 2D 히트맵(호버 탐침), $E_c(x)$ DIBL 장벽 하강, $I_d$-$V_g$/$I_d$-$V_d$/$C_{gg}$-$V_g$, Self-Heating
5. **SPICE · BSIM-CMG 회로**: `INV_X1` VTC/과도응답, `NAND2_X1` Stack Effect, `RO15` 15단 링 오실레이터, BSPDN PEX 비교, BSIM-CMG 111.2.1 (`GEOMOD=5`) 파라미터 카드
6. **6T 스탠다드 셀 & DTCO**: GT2N 6T `INV_X1`/`NAND2_X1`/`NOR2_X1` 정밀 nm 레이아웃 뷰어(13레이어 토글·줌/팬·입력 자극 넷 하이라이트) 및 12코너 PPA 파레토
7. **멀티 에이전트 검증 관제**: 7-에이전트 아키텍처, Phase 1(`21/21 PASS`) 및 Phase 2(`11/11 PASS`) 검증 리포트 및 협업 로그 리플레이

## 로컬 실행 및 테스트
외부 npm 패키지나 CDN 의존성이 전혀 없습니다.

```bash
# 로컬 대시보드 서버 실행 (기본 포트 4173)
node server.mjs
# 브라우저에서 http://127.0.0.1:4173 접속

# 자동 검증 테스트 실행
node --test tests/verify_dashboard.test.mjs
```
