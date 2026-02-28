# Action_Robust_Reinforcement_Learning_Implementation

# NR-MDP 기반 Action-Robust DDPG (PyTorch)

이 레포는 **Noisy-Action Robust MDP (NR-MDP)** 설정에서 **Action-Robust DDPG**를 구현합니다.  

## 핵심 아이디어 (NR-MDP)
환경에 실제로 입력되는 행동은 주인공(protagonist)과 적대자(adversary) 행동의 **혼합**입니다.

\[
\tilde{a}_t = (1-\alpha)a^P_t + \alpha a^A_t,\quad \alpha \in [0,1]
\]

- \(a^P\): protagonist(actor) 행동  
- \(a^A\): adversary 행동  
- \(\alpha\): 적대자 강도 (0이면 일반 DDPG)

## 파일 구성
- `train.py` : 학습 스크립트(기본 `Hopper-v4`), 혼합 행동 \(\tilde{a}_t\)로 step
- `AR_DDPG.py` : AR-DDPG 에이전트(Actor/Adversary/Critic, 타깃 네트워크, 리플레이 버퍼)
- `utils.py` : 네트워크 정의 및 간단 평가 함수
- `evaluation.py` : (선택) 파라미터 변화(mass/friction) 기반 robustness heatmap 평가(Ray 사용)

## 설치
학습(예시):
```bash
pip install torch numpy gymnasium "gymnasium[mujoco]"
```

Heatmap 평가(선택):
```bash
pip install ray pandas seaborn matplotlib
```

## 실행
### 1) 폴더 생성(필수)
체크포인트 저장 폴더를 미리 만들어야 합니다.
```bash
# 예: alpha=0.1
mkdir -p model_0.1/actor model_0.1/critic model_0.1/antagonist
mkdir -p result_pics/0.1
```

### 2) 학습
```bash
python train.py --dvc cuda --alpha 0.1 --seed 0
```

주요 옵션:
- `--alpha` : NR-MDP 혼합 계수
- `--noise` : 혼합 행동에 추가되는 탐색 노이즈
- `--random_steps` : 초기 랜덤 탐색 스텝
- `--update_freq` : 업데이트 주기(및 업데이트 횟수)

## 평가
- `utils.evaluate_policy(...)`는 현재 **protagonist 단독 행동**을 평가합니다.  
- Heatmap 평가는:
```bash
python evaluation.py --alpha 0.1
```