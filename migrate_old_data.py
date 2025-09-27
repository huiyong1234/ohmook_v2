# migrate_old_data.py (최종 수정 버전: 'unsupported operand type(s) for %: 'tuple' and 'int'' 오류 수정)

import sqlite3
import pickle
import os
import json
import numpy as np
from tqdm import tqdm

DB_NAME = 'omok_data.db'
OLD_DATA_DIR = 'data2' # 기존 데이터 파일들이 있는 폴더

def migrate_data():
    conn = None
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        # 기존 games 및 moves 테이블 데이터 삭제
        cursor.execute("DELETE FROM moves")
        cursor.execute("DELETE FROM games")
        conn.commit()
        print("✅ 기존 'games' 및 'moves' 테이블 데이터 삭제 완료.")

        data_files = [f for f in os.listdir(OLD_DATA_DIR) if f.endswith('.pkl')]
        print(f"'{OLD_DATA_DIR}' 폴더에서 {len(data_files)}개의 데이터 파일을 찾았습니다.")

        total_migrated_games = 0

        # 각 pickle 파일을 순회하며 데이터베이스에 삽입
        for file_name in tqdm(data_files, desc="데이터 파일 처리 중"):
            file_path = os.path.join(OLD_DATA_DIR, file_name)
            with open(file_path, 'rb') as f:
                # `all_moves_in_batch`는 여러 게임의 모든 수를 평평하게 펼쳐놓은 리스트입니다.
                all_moves_in_batch = pickle.load(f)

            current_game_moves = [] # 현재 처리 중인 한 게임의 수를 저장할 리스트
            
            # 불러온 배치 내의 모든 개별 수(move_tuple)를 순회
            for move_idx, move_tuple in enumerate(all_moves_in_batch):
                board_state_list = move_tuple[0]
                
                # 보드 상태 리스트를 NumPy 배열로 변환
                board_np = np.array(board_state_list)
                
                # 새로운 게임의 시작을 판단: 현재 보드가 완전히 비어있고,
                # 이전에 수집된 게임 움직임이 있다면 (즉, 이전 게임이 방금 끝났다면)
                # `self_play_data_generator`의 로직상 `state_list[0]`은 항상 빈 보드이므로
                # 빈 보드를 만나면 그것이 다음 게임의 시작임을 의미합니다.
                if np.all(board_np == 0) and current_game_moves:
                    # 이전 게임이 방금 끝났음을 의미하므로, 이전 게임을 DB에 저장
                    save_single_game_to_db(cursor, current_game_moves)
                    total_migrated_games += 1
                    current_game_moves = [] # 새 게임을 위해 리셋
                
                current_game_moves.append(move_tuple) # 현재 수를 현재 게임 목록에 추가
            
            # 파일의 마지막에 도달했을 때, 아직 저장되지 않은 게임이 있다면 저장
            if current_game_moves:
                save_single_game_to_db(cursor, current_game_moves)
                total_migrated_games += 1
        
        conn.commit()
        print(f"\n✅ 데이터 마이그레이션 완료! 총 {total_migrated_games}개의 게임이 저장되었습니다.")

    except sqlite3.Error as e:
        print(f"데이터베이스 오류 발생: {e}")
        if conn:
            conn.rollback() # 오류 시 롤백
    except FileNotFoundError:
        print(f"오류: '{OLD_DATA_DIR}' 폴더를 찾을 수 없습니다. 경로를 확인해주세요.")
    except Exception as e:
        print(f"예상치 못한 오류 발생: {e}")
    finally:
        if conn:
            conn.close()

def save_single_game_to_db(cursor, game_moves):
    # 게임의 최종 승자를 마지막 수의 winner_for_turn과 총 수로 추론
    game_winner_in_db_format = -1 # 기본값: 미정/오류
    last_move_winner_code = game_moves[-1][2] # 마지막 턴을 둔 플레이어 기준의 승패 (1:승, -1:패, 0:무)
    total_moves_in_game = len(game_moves)

    if last_move_winner_code == 0: # 무승부
        game_winner_in_db_format = 0
    elif last_move_winner_code == 1: # 마지막 수를 둔 플레이어가 승리
        if total_moves_in_game % 2 == 1: # 총 수가 홀수면 흑(1)이 마지막 수를 둠 -> 흑 승리
            game_winner_in_db_format = 1 
        else: # 총 수가 짝수면 백(2)이 마지막 수를 둠 -> 백 승리
            game_winner_in_db_format = 2
    elif last_move_winner_code == -1: # 마지막 수를 둔 플레이어가 패배 (상대방 승리)
        if total_moves_in_game % 2 == 1: # 흑이 마지막 수를 둠 -> 백 승리
            game_winner_in_db_format = 2
        else: # 백이 마지막 수를 둠 -> 흑 승리
            game_winner_in_db_format = 1

    # games 테이블에 삽입
    cursor.execute("INSERT INTO games (winner, total_moves) VALUES (?, ?)", 
                   (game_winner_in_db_format, total_moves_in_game))
    game_id = cursor.lastrowid # 삽입된 game_id 가져오기

    # moves 테이블에 각 수 삽입
    for i, move_tuple in enumerate(game_moves):
        # action_coords는 (x, y) 튜플 형태입니다.
        board_state_list, action_coords, winner_for_turn = move_tuple 
        
        # 튜플에서 x, y 좌표를 직접 추출합니다.
        x_coord = action_coords[0] 
        y_coord = action_coords[1] 
        
        # 턴 번호 (1부터 시작)에 따라 플레이어 ID 결정 (흑:1, 백:2)
        player_id = 1 if (i + 1) % 2 == 1 else 2
        
        board_state_json = json.dumps(board_state_list) # 보드 상태를 JSON 문자열로 변환

        cursor.execute("INSERT INTO moves (game_id, turn_number, player_id, x_coord, y_coord, board_state) VALUES (?, ?, ?, ?, ?, ?)",
                       (game_id, i + 1, player_id, x_coord, y_coord, board_state_json))

if __name__ == "__main__":
    try:
        from tqdm import tqdm
    except ImportError:
        print("tqdm 라이브러리가 설치되어 있지 않습니다. 'pip install tqdm'을 실행해주세요.")
        exit()
        
    # OmokEnv가 필요하므로 임포트 (보드 사이즈 상수 등을 사용)
    # 이 파일이 omok_env.py와 같은 디렉토리에 있어야 합니다.
    from omok_env import OmokEnv 

    migrate_data()