# check_db.py

import sqlite3
import json
import numpy as np

DB_NAME = 'omok_data.db'

def check_database_contents():
    conn = None
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        print("--- 'games' 테이블 내용 ---")
        cursor.execute("SELECT * FROM games")
        games = cursor.fetchall()
        if not games:
            print("  'games' 테이블에 데이터가 없습니다.")
        else:
            # 컬럼 이름 출력 (선택 사항이지만 데이터 이해에 도움됨)
            col_names = [description[0] for description in cursor.description]
            print(f"  컬럼: {col_names}")
            for game in games:
                print(f"  게임 ID: {game[0]}, 시작 시간: {game[1]}, 승자: {game[2]}, 총 수: {game[3]}")

        print("\n--- 'moves' 테이블 내용 ---")
        cursor.execute("SELECT * FROM moves")
        moves = cursor.fetchall()
        if not moves:
            print("  'moves' 테이블에 데이터가 없습니다.")
        else:
            # 컬럼 이름 출력
            col_names = [description[0] for description in cursor.description]
            print(f"  컬럼: {col_names}")
            for move in moves:
                move_id, game_id, turn_number, player_id, x_coord, y_coord, board_state_json = move
                
                # board_state_json을 원래 numpy 배열로 변환하여 출력 (선택 사항)
                board_array = np.array(json.loads(board_state_json)) if board_state_json else None
                
                print(f"  무브 ID: {move_id}, 게임 ID: {game_id}, 턴: {turn_number}, 플레이어: {player_id}, "
                      f"좌표: ({x_coord}, {y_coord})")
                # 필요하다면 보드 상태도 출력
                # print("  보드 상태:\n", board_array)

    except sqlite3.Error as e:
        print(f"데이터베이스 연결 또는 조회 중 오류 발생: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    check_database_contents()# check_db.py

import sqlite3
import json
import numpy as np

DB_NAME = 'omok_data.db'

def check_database_contents():
    conn = None
    try:
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()

        print("--- 'games' 테이블 내용 ---")
        cursor.execute("SELECT * FROM games")
        games = cursor.fetchall()
        if not games:
            print("  'games' 테이블에 데이터가 없습니다.")
        else:
            # 컬럼 이름 출력 (선택 사항이지만 데이터 이해에 도움됨)
            col_names = [description[0] for description in cursor.description]
            print(f"  컬럼: {col_names}")
            for game in games:
                print(f"  게임 ID: {game[0]}, 시작 시간: {game[1]}, 승자: {game[2]}, 총 수: {game[3]}")

        print("\n--- 'moves' 테이블 내용 ---")
        cursor.execute("SELECT * FROM moves")
        moves = cursor.fetchall()
        if not moves:
            print("  'moves' 테이블에 데이터가 없습니다.")
        else:
            # 컬럼 이름 출력
            col_names = [description[0] for description in cursor.description]
            print(f"  컬럼: {col_names}")
            for move in moves:
                move_id, game_id, turn_number, player_id, x_coord, y_coord, board_state_json = move
                
                # board_state_json을 원래 numpy 배열로 변환하여 출력 (선택 사항)
                board_array = np.array(json.loads(board_state_json)) if board_state_json else None
                
                print(f"  무브 ID: {move_id}, 게임 ID: {game_id}, 턴: {turn_number}, 플레이어: {player_id}, "
                      f"좌표: ({x_coord}, {y_coord})")
                # 필요하다면 보드 상태도 출력
                # print("  보드 상태:\n", board_array)

    except sqlite3.Error as e:
        print(f"데이터베이스 연결 또는 조회 중 오류 발생: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    check_database_contents()