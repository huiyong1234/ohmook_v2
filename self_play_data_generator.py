import pickle
import random
import os
from omok_env import OmokEnv # omok_env.py 파일이 같은 디렉토리에 있어야 합니다.

# --- 상수 정의 ---
BOARD_SIZE = 15
WIN_COUNT = 5
TOTAL_GAMES = 30000  # 총 게임 수 10만 -> 3만으로 변경
BATCH_SIZE = 1000    # 1000판씩 묶어서 파일로 저장
SAVE_DIR = "data2"   # 데이터 저장 폴더
PROGRESS_REPORT_INTERVAL = 100 # 100판 단위로 진행 상황 출력

# --- 저장 폴더 생성 ---
os.makedirs(SAVE_DIR, exist_ok=True)

# --- 패턴 판정 헬퍼 함수 ---
# 이 함수는 특정 위치에 돌을 놓았을 때 만들어지는 연속된 돌의 개수와 열린 끝을 반환합니다.
# open_ends_required: 0 (양쪽 막힘), 1 (한쪽 열림), 2 (양쪽 열림)
# 이 함수는 board에 가상의 돌을 놓기 전의 상태를 기준으로 해당 위치에 두면 어떤 패턴이 될지 예측합니다.
def _check_pattern_potential(board, r, c, player, target_length, min_open_ends):
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)] # 가로, 세로, 우하향대각선, 우상향대각선

    # 임시 보드에 가상의 돌을 놓아본다
    temp_board = [row[:] for row in board]
    temp_board[r][c] = player

    for dr, dc in directions:
        actual_length = 1 # 현재 놓은 돌 포함
        open_ends = 0

        # 정방향으로 연속된 돌과 빈 공간 확인
        for i in range(1, WIN_COUNT): # 최대 5칸까지 확인
            nr, nc = r + dr * i, c + dc * i
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                if temp_board[nr][nc] == player:
                    actual_length += 1
                elif temp_board[nr][nc] == 0: # 빈 칸 (열린 끝)
                    open_ends += 1
                    break # 더 이상 연속되지 않음
                else: # 상대방 돌 (막힌 끝)
                    break
            else: # 보드 밖 (막힌 끝)
                break

        # 역방향으로 연속된 돌과 빈 공간 확인
        for i in range(1, WIN_COUNT):
            nr, nc = r - dr * i, c - dc * i
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                if temp_board[nr][nc] == player:
                    actual_length += 1
                elif temp_board[nr][nc] == 0: # 빈 칸 (열린 끝)
                    open_ends += 1
                    break # 더 이상 연속되지 않음
                else: # 상대방 돌 (막힌 끝)
                    break
            else: # 보드 밖 (막힌 끝)
                break
        
        # 패턴 조건을 만족하는지 확인
        if actual_length >= target_length:
            if target_length == WIN_COUNT: # 5목은 열린 끝 필요 없음 (승리)
                return True
            if open_ends >= min_open_ends:
                return True
    return False

# --- 강화된 규칙 기반 AI가 다음 수를 선택하는 함수 ---
def find_best_move_enhanced_rule_based(board, current_player, valid_moves):
    opponent = 3 - current_player
    
    # 1. 즉시 승리하는 수 찾기 (가장 높은 우선순위)
    for r, c in valid_moves:
        if _check_pattern_potential(board, r, c, current_player, WIN_COUNT, 0):
            return (c, r)

    # 2. 상대방의 즉시 승리를 막는 수 찾기
    for r, c in valid_moves:
        if _check_pattern_potential(board, r, c, opponent, WIN_COUNT, 0):
            return (c, r)

    # 각 패턴에 해당하는 수들을 저장할 리스트 (우선순위별로 사용)
    # [(점수, (r, c))]
    candidate_moves_with_score = []

    for r, c in valid_moves:
        current_move_score = 0
        
        # 내가 만들 수 있는 공격 패턴 우선순위 (높은 점수)
        # 3. 열린 4 (_XXXX_): 다음 수로 바로 이길 수 있는 강력한 4
        if _check_pattern_potential(board, r, c, current_player, 4, 2):
            current_move_score = max(current_move_score, 1000)
        # 4. 막힌 4 (OXXXX_ 또는 _XXXXO): 한쪽이 막혀있지만 강력
        elif _check_pattern_potential(board, r, c, current_player, 4, 1):
            current_move_score = max(current_move_score, 500)
        # 5. 열린 3 (_XXX_): 다음 수로 열린 4를 만들 수 있어 위험 (일부 룰에서는 금지)
        elif _check_pattern_potential(board, r, c, current_player, 3, 2):
            current_move_score = max(current_move_score, 200)
        # 6. 막힌 3 (OXXX_ 또는 _XXXO):
        elif _check_pattern_potential(board, r, c, current_player, 3, 1):
            current_move_score = max(current_move_score, 50)
    
        # 상대방의 위협적인 패턴에 대한 방어 (높은 점수)
        # 상대방의 열린 4 막기
        if _check_pattern_potential(board, r, c, opponent, 4, 2):
            current_move_score = max(current_move_score, 900) # 나의 열린 4보다 약간 낮게
        # 상대방의 막힌 4 막기
        elif _check_pattern_potential(board, r, c, opponent, 4, 1):
            current_move_score = max(current_move_score, 400)
        # 상대방의 열린 3 막기
        elif _check_pattern_potential(board, r, c, opponent, 3, 2):
            current_move_score = max(current_move_score, 180)


        # 7. 초반 연결성 강화: 내 돌 주변에 놓기 (점수 부여)
        has_friendly_neighbor = False
        for dr_nb in [-1, 0, 1]:
            for dc_nb in [-1, 0, 1]:
                if dr_nb == 0 and dc_nb == 0: continue
                nr_nb, nc_nb = r + dr_nb, c + dc_nb
                if 0 <= nr_nb < BOARD_SIZE and 0 <= nc_nb < BOARD_SIZE and board[nr_nb][nc_nb] == current_player:
                    has_friendly_neighbor = True
                    break
            if has_friendly_neighbor: break
        
        if has_friendly_neighbor:
            current_move_score = max(current_move_score, 10) # 10점 부여 (열린 2, 3보다는 낮게)
        
        # 모든 점수를 계산한 후 후보 리스트에 추가
        candidate_moves_with_score.append((current_move_score, (c, r))) # (점수, (x, y))

    # 후보 수 중에서 가장 높은 점수를 가진 수들을 필터링
    if not candidate_moves_with_score:
        return random.choice(valid_moves) # 비상시 무작위 선택

    # 최고 점수 찾기
    max_evaluated_score = -float('inf')
    for score, _ in candidate_moves_with_score:
        max_evaluated_score = max(max_evaluated_score, score)

    # 최고 점수를 가진 수들만 모으기
    best_strategy_moves = []
    if max_evaluated_score > 0: # 0점보다 높은 의미 있는 전략적 수가 있다면
        for score, move in candidate_moves_with_score:
            if score == max_evaluated_score:
                best_strategy_moves.append(move)
    
    if best_strategy_moves:
        return random.choice(best_strategy_moves)

    # 8. 모든 규칙에 해당되지 않거나 모든 점수가 0점 이하일 경우
    # 중앙 근처 빈 칸 우선 (일반적인 포석)
    center_x, center_y = BOARD_SIZE // 2, BOARD_SIZE // 2
    best_central_move = None
    min_dist_from_center = float('inf')
    
    for r, c in valid_moves:
        dist = abs(r - center_y) + abs(c - center_x) # 맨해튼 거리 사용
        if dist < min_dist_from_center:
            min_dist_from_center = dist
            best_central_move = (c, r) # (x, y) 형태로 반환

    if best_central_move:
        return best_central_move

    # 9. 최후의 보루: 무작위 선택 (이 단계까지 갈 일은 거의 없음)
    return random.choice(valid_moves)


# --- 자가 대국을 진행하고 데이터를 반환하는 함수 ---
def self_play():
    env = OmokEnv()
    state_list = []  # 각 수의 직전 보드 상태
    action_list = [] # 둔 수의 (x, y) 좌표
    winner_list = [] # 해당 수를 둔 플레이어의 최종 승패 (1: 승, -1: 패, 0: 무승부)

    env.reset() # 게임 환경 초기화

    while not env.done: # 게임이 끝날 때까지 반복
        # 현재 보드에서 유효한(빈 칸인) 모든 수를 찾습니다.
        valid_moves = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if env.board[r][c] == 0:
                    valid_moves.append((r, c)) # (row, col) 형식으로 저장

        if not valid_moves: # 더 이상 둘 곳이 없으면 무승부 처리
            env.done = True
            env.winner = 0
            break

        # 현재 보드 상태를 저장 (deep copy 필수)
        state_list.append([row[:] for row in env.board])
        
        # 💡 향상된 규칙 기반 AI로 다음 수를 선택합니다.
        move = find_best_move_enhanced_rule_based(env.board, env.current_player, valid_moves)
        x, y = move # (x, y) 형태로 받아서 env.step에 전달

        action_list.append((x, y)) # 둔 수를 저장

        # 선택한 수로 게임 환경을 업데이트합니다.
        _, _, done, _ = env.step(x, y)
        env.done = done # env.step이 반환하는 done 상태를 env에 반영

    # 게임이 끝나면 각 수를 둔 플레이어의 승패를 기록합니다.
    final_winner = env.winner
    for i in range(len(state_list)):
        # i가 짝수이면 Player 1 (흑)의 수, 홀수이면 Player 2 (백)의 수
        player_who_moved = 1 if i % 2 == 0 else 2
        
        if final_winner == 0: # 무승부
            winner_list.append(0)
        elif final_winner == player_who_moved: # 수를 둔 플레이어가 최종 승자
            winner_list.append(1)
        else: # 수를 둔 플레이어가 최종 패자
            winner_list.append(-1)

    return list(zip(state_list, action_list, winner_list))

# --- 데이터 생성 및 파일 저장 루프 ---
all_data = [] # 현재 배치에 저장될 데이터
for game_num in range(1, TOTAL_GAMES + 1):
    game_data = self_play() # 한 게임의 데이터 생성
    all_data.extend(game_data) # 현재 배치에 추가

    # BATCH_SIZE만큼 게임이 쌓이면 파일로 저장합니다.
    if game_num % BATCH_SIZE == 0:
        file_path = os.path.join(SAVE_DIR, f"self_play_data_{game_num}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(all_data, f)
        print(f"[{game_num}/{TOTAL_GAMES}] games saved → {file_path}")
        all_data = [] # 다음 배치를 위해 리스트 초기화

    # PROGRESS_REPORT_INTERVAL (100판) 단위로 진행 상황 출력
    if game_num % PROGRESS_REPORT_INTERVAL == 0:
        print(f"--- 현재 진행 상황: {game_num}/{TOTAL_GAMES} 게임 완료 ---")


# 남은 데이터가 있다면 마지막에 저장
if all_data:
    file_path = os.path.join(SAVE_DIR, f"self_play_data_final_{TOTAL_GAMES}.pkl")
    with open(file_path, "wb") as f:
        pickle.dump(all_data, f)
    print(f"Remaining {len(all_data)} data saved → {file_path}")

print("\n--- 데이터 생성 완료! ---")