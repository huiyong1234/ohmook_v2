
# app.py

# 필요한 라이브러리들을 임포트합니다.
from flask import Flask, render_template, request, jsonify # 웹 서버를 위한 Flask, HTML 렌더링, 요청 처리, JSON 응답
import torch                     # PyTorch 모델 로드를 위해
import torch.nn as nn            # PyTorch 모델 구조 정의를 위해
import numpy as np               # 보드 상태를 넘파이 배열로 처리하기 위해
import os                        # 파일 경로 확인 등 시스템 관련 작업을 위해
import random                    # AI가 무작위 수를 둘 때 필요합니다.
import sqlite3                   # SQLite 데이터베이스 사용을 위해 추가
import json                      # 보드 상태를 JSON으로 저장하기 위해 추가
import subprocess                # 학습 스크립트를 실행하기 위해 추가
import sys                       # 파이썬 실행 파일 경로를 찾기 위해 추가
from datetime import datetime    # 타임스탬프를 위해 추가
import threading                 # 백그라운드 학습을 위해 추가

# omok_env.py 파일에서 OmokEnv 클래스를 임포트합니다.
from omok_env import OmokEnv

BOARD_SIZE = 15

# --- PyTorch 모델 정의 (여러 파일에 중복되므로 나중에 분리하는 것이 좋습니다) ---
class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        self.fc_block = nn.Sequential(
            nn.Linear(128 * BOARD_SIZE * BOARD_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, BOARD_SIZE * BOARD_SIZE)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = x.view(x.size(0), -1)
        x = self.fc_block(x)
        return x

# Flask 애플리케이션 인스턴스를 생성합니다.
app = Flask(__name__)

# --- 전역 변수 설정 및 초기화 ---
ai_model = None
global_device = None 
omok_env = None 
current_game_id = None

# --- 백그라운드 학습을 위한 전역 변수 ---
training_status = {"running": False, "message": "학습이 진행되지 않았습니다."}
training_lock = threading.Lock()

# --- 데이터베이스 관련 설정 및 함수 시작 ---
DB_NAME = 'omok_data.db'

# 데이터베이스 연결 및 테이블 생성 함수
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS games (
            game_id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TEXT DEFAULT CURRENT_TIMESTAMP,
            winner INTEGER, -- 1: 흑, 2: 백, 0: 무승부, -1: 진행 중
            total_moves INTEGER
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS moves (
            move_id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER,
            turn_number INTEGER,
            player_id INTEGER, -- 1: 흑, 2: 백
            x_coord INTEGER,
            y_coord INTEGER,
            board_state TEXT, -- JSON 형태의 보드 상태
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    ''')

    # 모델 학습 기록을 위한 테이블 추가
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_log (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            training_timestamp TEXT NOT NULL,
            last_game_id_trained INTEGER NOT NULL,
            new_games_count INTEGER NOT NULL,
            comment TEXT
        )
    ''')

    conn.commit()
    conn.close()
    print(f"Database '{DB_NAME}' initialized and tables created/checked.")

# 게임 시작 시 데이터베이스에 새 게임 레코드를 추가하는 함수
def record_game_start():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO games (winner, total_moves) VALUES (?, ?)", (-1, 0))
    game_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return game_id

# 각 수가 두어질 때마다 데이터를 기록하는 함수
def record_move(game_id, turn_num, player_id, x, y, board):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    board_json = json.dumps(board.tolist())
    cursor.execute("INSERT INTO moves (game_id, turn_number, player_id, x_coord, y_coord, board_state) VALUES (?, ?, ?, ?, ?, ?)",
                   (game_id, turn_num, player_id, x, y, board_json))
    conn.commit()
    conn.close()

# 게임 종료 시 게임 결과를 업데이트하는 함수
def update_game_end(game_id, winner, total_moves):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("UPDATE games SET winner = ?, total_moves = ? WHERE game_id = ?", (winner, total_moves, game_id))
    conn.commit()
    conn.close()
# --- 데이터베이스 관련 설정 및 함수 끝 ---


# 모델 로드 및 장치 설정 함수
def load_ai_model():
    global ai_model, global_device
    current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "policy_model_v2.pth"
    
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found. AI will play randomly.")
        ai_model = None
        global_device = current_device
        return

    print(f"Loading AI model on device: {str(current_device).upper()}")
    model = PolicyNetwork().to(current_device)
    try:
        # weights_only=True 추가하여 보안 강화
        model.load_state_dict(torch.load(model_path, map_location=current_device, weights_only=True))
        model.eval()
        ai_model = model
        global_device = current_device
        print(f"AI Model '{model_path}' loaded successfully.")
    except Exception as e:
        print(f"Error loading AI model: {e}. AI will play randomly.")
        ai_model = None
        global_device = current_device

# AI가 수를 선택하는 함수
def get_ai_move(current_board, model, device):
    if model is None:
        empties = [(x, y) for y in range(BOARD_SIZE) for x in range(BOARD_SIZE) if current_board[y][x] == 0]
        return random.choice(empties) if empties else (None, None)

    board_tensor = torch.tensor(current_board, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(board_tensor)
        probabilities = torch.softmax(output.squeeze(0), dim=0)

    valid_moves_prob = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if current_board[r][c] == 0:
                idx = r * BOARD_SIZE + c
                valid_moves_prob.append(((c, r), probabilities[idx].item()))

    if not valid_moves_prob: return None, None
    
    max_prob = -1
    best_moves = []
    for move_coords, prob in valid_moves_prob:
        if prob > max_prob:
            max_prob = prob
            best_moves = [move_coords]
        elif prob == max_prob:
            best_moves.append(move_coords)
    
    return random.choice(best_moves)

# --- 라우팅 (API 엔드포인트) 정의 ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_game', methods=['POST'])
def start_game():
    global omok_env, current_game_id
    data = request.get_json()
    player_color = data.get('player_color', 'black')

    omok_env = OmokEnv()
    omok_env.reset()
    current_game_id = record_game_start()
    print(f"New game started. Game ID: {current_game_id}")

    response_data = {'board': omok_env.board.tolist(), 'current_player': omok_env.current_player, 'done': False, 'winner': None, 'ai_first_move': None}

    if player_color == 'white':
        ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device)
        if ai_x is not None:
            record_move(current_game_id, omok_env.total_moves + 1, omok_env.current_player, ai_x, ai_y, omok_env.board)
            omok_env.step(ai_x, ai_y)
            response_data.update({'board': omok_env.board.tolist(), 'current_player': omok_env.current_player, 'done': omok_env.done, 'winner': omok_env.winner, 'ai_first_move': {'x': ai_x, 'y': ai_y}})
        else:
            response_data.update({'done': True, 'winner': 0})
            update_game_end(current_game_id, 0, omok_env.total_moves)

    return jsonify(response_data)

@app.route('/make_move', methods=['POST'])
def make_move():
    global omok_env, current_game_id
    if omok_env is None or current_game_id is None:
        return jsonify({'error': 'Game not started.'}), 400

    data = request.get_json()
    user_x, user_y = data.get('x'), data.get('y')

    if not omok_env.is_valid(user_x, user_y):
        return jsonify({'error': 'Invalid move.'}), 400

    # User's move
    user_player_id = omok_env.current_player
    board_before_move = omok_env.board.copy()
    omok_env.step(user_x, user_y)
    record_move(current_game_id, omok_env.total_moves, user_player_id, user_x, user_y, board_before_move)

    response_data = {'board': omok_env.board.tolist(), 'current_player': omok_env.current_player, 'done': omok_env.done, 'winner': omok_env.winner, 'ai_move': None}

    if omok_env.done:
        update_game_end(current_game_id, omok_env.winner, omok_env.total_moves)
        current_game_id = None
        return jsonify(response_data)

    # AI's move
    ai_player_id = omok_env.current_player
    board_before_ai_move = omok_env.board.copy()
    ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device)
    if ai_x is not None:
        omok_env.step(ai_x, ai_y)
        record_move(current_game_id, omok_env.total_moves, ai_player_id, ai_x, ai_y, board_before_ai_move)
        response_data.update({'board': omok_env.board.tolist(), 'current_player': omok_env.current_player, 'done': omok_env.done, 'winner': omok_env.winner, 'ai_move': {'x': ai_x, 'y': ai_y}})
    else:
        omok_env.done, omok_env.winner = True, 0
        response_data.update({'done': True, 'winner': 0})

    if omok_env.done:
        update_game_end(current_game_id, omok_env.winner, omok_env.total_moves)
        current_game_id = None

    return jsonify(response_data)

# --- 모델 관리 API ---

@app.route('/model_status', methods=['GET'])
def model_status():
    global training_status
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    try:
        # 전체 학습된 게임 수를 합산
        cursor.execute("SELECT SUM(new_games_count) FROM training_log")
        total_games = cursor.fetchone()[0] or 0

        # 마지막 학습 시간 및 Loss 조회
        cursor.execute("SELECT training_timestamp, comment FROM training_log ORDER BY log_id DESC LIMIT 1")
        last_training_log = cursor.fetchone()
        
        last_training_time = "아직 학습되지 않음"
        last_training_loss = "N/A"

        if last_training_log:
            last_training_time = datetime.fromisoformat(last_training_log[0]).strftime("%Y-%m-%d %H:%M")
            last_training_loss = last_training_log[1] # comment 필드

        return jsonify({
            'total_trained_games': total_games,
            'last_training_time': last_training_time,
            'last_training_loss': last_training_loss,
            'training_status': training_status
        })
    except Exception as e:
        print(f"Error fetching model status: {e}")
        return jsonify({'error': '모델 상태를 조회하는 중 오류가 발생했습니다.'}), 500
    finally:
        conn.close()

def run_training_task(last_game_id, new_games_count):
    """백그라운드에서 학습 스크립트를 실행하는 함수"""
    global training_status, ai_model

    try:
        python_executable = sys.executable
        command = [python_executable, "-u", "train_policy.py", f"--last-game-id={last_game_id}"]
        print(f"Executing training command: {' '.join(command)}")

        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        print("--- Training Script STDOUT ---")
        for line in iter(process.stdout.readline, b''):
            print(line.decode('cp949', errors='replace').strip())
        process.stdout.close()

        print("--- Training Script STDERR ---")
        for line in iter(process.stderr.readline, b''):
            print(line.decode('cp949', errors='replace').strip())
        process.stderr.close()

        process.wait()

        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, command)

        print("Reloading model after training...")
        load_ai_model()
        
        with training_lock:
            training_status['message'] = '새로운 데이터 배치를 사용한 학습이 완료되었습니다!'
            print(training_status['message'])

    except subprocess.CalledProcessError as e:
        # Popen does not capture stderr on the exception object itself
        error_message = f"학습 스크립트 실행 중 오류 발생. Return code: {e.returncode}"
        print(error_message)
        with training_lock:
            training_status['message'] = error_message
    except Exception as e:
        error_message = f"An unexpected error occurred: {e}"
        print(error_message)
        with training_lock:
            training_status['message'] = error_message
    finally:
        with training_lock:
            training_status['running'] = False

@app.route('/train_model', methods=['POST'])
def train_model():
    global training_status
    
    with training_lock:
        if training_status['running']:
            return jsonify({'message': '이미 학습이 진행 중입니다.'}), 409 # 409 Conflict

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT last_game_id_trained FROM training_log ORDER BY log_id DESC LIMIT 1")
    last_game_id = (cursor.fetchone() or [0])[0]
    
    cursor.execute("SELECT COUNT(game_id) FROM games WHERE game_id > ? AND winner IN (1, 2)", (last_game_id,))
    new_games_count = cursor.fetchone()[0]
    conn.close()

    if new_games_count == 0:
        return jsonify({'message': '새로운 학습 데이터가 없습니다. 게임을 더 진행해주세요.'}), 200

    with training_lock:
        training_status['running'] = True
        training_status['message'] = f'{new_games_count}개의 데이터로 학습을 시작합니다...'

    # 백그라운드 스레드에서 학습 실행
    thread = threading.Thread(target=run_training_task, args=(last_game_id, new_games_count))
    thread.start()

    return jsonify({'message': '모델 학습을 시작했습니다. 잠시 후 상태를 확인해주세요.'})


# 서버 시작 진입점
if __name__ == '__main__':
    init_db() # 앱 시작 시 데이터베이스 초기화
    load_ai_model() # 앱 시작 시 모델 로드
    app.run(debug=True, host='0.0.0.0')
