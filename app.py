# app.py

# 필요한 라이브러리들을 임포트합니다.
from flask import Flask, render_template, request, jsonify # 웹 서버를 위한 Flask, HTML 렌더링, 요청 처리, JSON 응답
import torch                     # PyTorch 모델 로드를 위해
import torch.nn as nn            # PyTorch 모델 구조 정의를 위해
import numpy as np               # 보드 상태를 넘파이 배열로 처리하기 위해
import os                        # 파일 경로 확인 등 시스템 관련 작업을 위해
import random                    # AI가 무작위 수를 둘 때 필요합니다.
import sqlite3                   # ✨ SQLite 데이터베이스 사용을 위해 추가
import json                      # ✨ 보드 상태를 JSON으로 저장하기 위해 추가

# omok_env.py 파일에서 OmokEnv 클래스를 임포트합니다.
from omok_env import OmokEnv

BOARD_SIZE = 15

# --- PyTorch 모델 정의 ---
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
current_game_id = None # ✨ 현재 진행 중인 게임의 ID를 저장할 변수 추가

# --- ✨ 데이터베이스 관련 설정 및 함수 시작 ---
DB_NAME = 'omok_data.db' # 데이터베이스 파일 이름

# 데이터베이스 연결 및 테이블 생성 함수
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # games 테이블: 게임의 전체적인 정보 (승자, 총 수 등)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS games (
            game_id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TEXT DEFAULT CURRENT_TIMESTAMP,
            winner INTEGER, -- 1: 흑, 2: 백, 0: 무승부, -1: 진행 중
            total_moves INTEGER
        )
    ''')
    
    # moves 테이블: 각 턴의 움직임과 보드 상태 정보
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS moves (
            move_id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id INTEGER,
            turn_number INTEGER,
            player_id INTEGER, -- 1: 흑, 2: 백
            x_coord INTEGER,
            y_coord INTEGER,
            board_state TEXT, -- JSON 형태의 보드 상태 (numpy 배열을 직렬화)
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    ''')
    conn.commit()
    conn.close()
    print(f"✨ Database '{DB_NAME}' initialized and tables created/checked.")

# ✨ (향후 사용될) 게임 시작 시 데이터베이스에 새 게임 레코드를 추가하는 함수
def record_game_start():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO games (winner, total_moves) VALUES (?, ?)", (-1, 0)) # -1은 게임 진행 중 상태를 의미
    game_id = cursor.lastrowid # 새로 삽입된 게임의 ID
    conn.commit()
    conn.close()
    return game_id

# ✨ (향후 사용될) 각 수가 두어질 때마다 데이터를 기록하는 함수
def record_move(game_id, turn_num, player_id, x, y, board):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    # NumPy 배열을 Python 리스트로 변환 후 JSON 문자열로 직렬화
    board_json = json.dumps(board.tolist()) 
    cursor.execute("INSERT INTO moves (game_id, turn_number, player_id, x_coord, y_coord, board_state) VALUES (?, ?, ?, ?, ?, ?)",
                   (game_id, turn_num, player_id, x, y, board_json))
    conn.commit()
    conn.close()

# ✨ (향후 사용될) 게임 종료 시 게임 결과를 업데이트하는 함수
def update_game_end(game_id, winner, total_moves):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("UPDATE games SET winner = ?, total_moves = ? WHERE game_id = ?", (winner, total_moves, game_id))
    conn.commit()
    conn.close()
# --- ✨ 데이터베이스 관련 설정 및 함수 끝 ---


# 모델 로드 및 장치 설정 함수
def load_ai_model():
    global ai_model    
    global global_device 
    
    current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading AI model on device: {str(current_device).upper()}")
    
    model = PolicyNetwork().to(current_device)
    model_path = "policy_model_v2.pth"

    try:
        # weights_only=True 추가하여 보안 강화 및 경고 제거
        model.load_state_dict(torch.load(model_path, map_location=current_device, weights_only=True))
        model.eval() 
        ai_model = model      
        global_device = current_device 
        print(f"✅ AI Model '{model_path}' loaded successfully. [Used Device: {str(global_device).upper()}]")
    except FileNotFoundError:
        print(f"🚨 Model file '{model_path}' not found. AI will play randomly.")
        ai_model = None 
        global_device = current_device 
    except Exception as e:
        print(f"🚨 Error loading AI model: {e}. AI will play randomly.")
        ai_model = None 
        global_device = current_device


# AI가 수를 선택하는 함수
def get_ai_move(current_board, model, device): 
    if model is None: 
        empties = [(x, y) for y in range(OmokEnv.BOARD_SIZE) for x in range(OmokEnv.BOARD_SIZE) if current_board[y][x] == 0]
        if empties:
            return random.choice(empties)
        return None, None

    board_tensor = torch.tensor(current_board, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device) 

    with torch.no_grad(): 
        output = model(board_tensor)
        probabilities = torch.softmax(output.squeeze(0), dim=0) 

    valid_moves_prob = []
    for r in range(OmokEnv.BOARD_SIZE):
        for c in range(OmokEnv.BOARD_SIZE):
            if current_board[r][c] == 0: 
                idx = r * OmokEnv.BOARD_SIZE + c
                valid_moves_prob.append(((c, r), probabilities[idx].item())) 

    if not valid_moves_prob:
        return None, None 
    
    max_prob = -1
    best_moves = []
    for move_coords, prob in valid_moves_prob:
        if prob > max_prob:
            max_prob = prob
            best_moves = [move_coords]
        elif prob == max_prob:
            best_moves.append(move_coords)
    
    selected_move = random.choice(best_moves) 
    return selected_move[0], selected_move[1]


# --- 라우팅 (API 엔드포인트) 정의 ---

# 1. 메인 페이지 (HTML 파일 제공)
@app.route('/')
def index():
    return render_template('index.html')

# 2. 새 게임 시작 API
@app.route('/start_game', methods=['POST'])
def start_game():
    global omok_env 
    global ai_model
    global global_device
    global current_game_id # ✨ 전역 변수 사용 선언

    data = request.get_json()
    player_color = data.get('player_color', 'black') 

    omok_env = OmokEnv()
    omok_env.reset() 

    # ✨ 새 게임 시작 시 DB에 기록하고 game_id 받기
    current_game_id = record_game_start() # 이 함수를 호출하여 DB에 새 게임을 기록합니다.
    print(f"새 게임 시작. Game ID: {current_game_id}")


    response_data = {
        'board': omok_env.board.tolist(), 
        'current_player': omok_env.current_player,
        'done': False,
        'winner': None,
        'ai_first_move': None 
    }

    if player_color == 'white':
        ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device)
        
        if ai_x is not None and ai_y is not None:
            # ✨ AI 첫 수 기록 (player_id=1, 흑돌)
            record_move(current_game_id, omok_env.total_moves + 1, omok_env.current_player, ai_x, ai_y, omok_env.board) # 수가 두어지기 전의 보드와 플레이어

            state, reward, done, info = omok_env.step(ai_x, ai_y)
            response_data['board'] = omok_env.board.tolist()
            response_data['current_player'] = omok_env.current_player 
            response_data['done'] = done
            response_data['winner'] = omok_env.winner
            response_data['ai_first_move'] = {'x': ai_x, 'y': ai_y}
        else:
            omok_env.done = True
            omok_env.winner = 0 
            response_data['done'] = True
            response_data['winner'] = 0
            print("경고: AI가 첫 수를 찾지 못했습니다. 무승부 처리.")
            # ✨ 게임 종료 기록 (무승부)
            update_game_end(current_game_id, omok_env.winner, omok_env.total_moves)

    return jsonify(response_data)


# 3. 사용자 수 두기 및 AI 수 계산 API
@app.route('/make_move', methods=['POST'])
def make_move():
    global omok_env 
    global ai_model 
    global global_device 
    global current_game_id # ✨ 전역 변수 사용 선언

    if omok_env is None:
        return jsonify({'error': 'Game not started. Please call /start_game first.'}), 400
    if current_game_id is None: # ✨ 게임 ID가 없는 경우 에러 처리
        return jsonify({'error': 'No active game ID. Please start a new game.'}), 400


    data = request.get_json()
    user_x = data.get('x')
    user_y = data.get('y')

    if user_x is None or user_y is None:
        return jsonify({'error': 'Invalid move data. "x" and "y" are required.'}), 400
    if not omok_env.is_valid(user_x, user_y):
        return jsonify({'error': 'Invalid move: Cell is already occupied or out of bounds.'}), 400

    user_player_id_before_move = omok_env.current_player # ✨ 사용자 수 두기 전 현재 플레이어 ID
    current_board_before_user_move = omok_env.board.copy() # ✨ 사용자 수 두기 전 보드 상태 복사

    # 1. 사용자 수 두기
    state, reward, done, info = omok_env.step(user_x, user_y)
    # ✨ 사용자 수 DB에 기록
    record_move(current_game_id, omok_env.total_moves, user_player_id_before_move, user_x, user_y, current_board_before_user_move)
    
    response_data = {
        'board': omok_env.board.tolist(),
        'current_player': omok_env.current_player, 
        'done': done,
        'winner': omok_env.winner,
        'ai_move': None 
    }

    if done: # 사용자 수로 게임이 끝났다면
        # ✨ 게임 종료 기록
        update_game_end(current_game_id, omok_env.winner, omok_env.total_moves)
        current_game_id = None # 게임 종료 후 ID 초기화
        return jsonify(response_data)

    # 2. AI 수 두기
    ai_player_id_before_ai_move = omok_env.current_player # ✨ AI 수 두기 전 현재 플레이어 ID
    current_board_before_ai_move = omok_env.board.copy() # ✨ AI 수 두기 전 보드 상태 복사

    ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device) 

    if ai_x is not None and ai_y is not None:
        state, reward, done, info = omok_env.step(ai_x, ai_y)
        # ✨ AI 수 DB에 기록
        record_move(current_game_id, omok_env.total_moves, ai_player_id_before_ai_move, ai_x, ai_y, current_board_before_ai_move)

        response_data['board'] = omok_env.board.tolist()
        response_data['current_player'] = omok_env.current_player 
        response_data['done'] = done
        response_data['winner'] = omok_env.winner
        response_data['ai_move'] = {'x': ai_x, 'y': ai_y} 
    else:
        omok_env.done = True
        omok_env.winner = 0 
        response_data['done'] = True
        response_data['winner'] = 0
        response_data['ai_move'] = None
        print("경고: AI가 유효한 수를 찾지 못했습니다. 무승부 처리.")
    
    if done: # AI 수로 게임이 끝났다면
        # ✨ 게임 종료 기록
        update_game_end(current_game_id, omok_env.winner, omok_env.total_moves)
        current_game_id = None # 게임 종료 후 ID 초기화

    return jsonify(response_data)


# 서버 시작 진입점
if __name__ == '__main__':
    init_db() # ✨ 앱 시작 시 데이터베이스 초기화 함수 호출
    load_ai_model() 
    app.run(debug=True)