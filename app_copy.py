# app.py (또는 server.py)

# 필요한 라이브러리들을 임포트합니다.
from flask import Flask, render_template, request, jsonify # 웹 서버를 위한 Flask, HTML 렌더링, 요청 처리, JSON 응답
import torch # PyTorch 모델 로드를 위해
import torch.nn as nn# PyTorch 모델 구조 정의를 위해
import numpy as np  # 보드 상태를 넘파이 배열로 처리하기 위해
import os # 파일 경로 확인 등 시스템 관련 작업을 위해
import random# AI가 무작위 수를 둘 때 필요합니다.

# omok_env.py 파일에서 OmokEnv 클래스를 임포트합니다.
# 이 클래스는 오목 게임의 규칙과 상태 관리를 담당합니다.
from omok_env import OmokEnv

BOARD_SIZE = 15

# --- PyTorch 모델 정의 (train_policy.py에서 복사/재사용) ---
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

# 모델 로드 및 장치 설정 함수
def load_ai_model():
    global ai_model    
    global global_device 
    
    current_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading AI model on device: {str(current_device).upper()}")
    
    model = PolicyNetwork().to(current_device)
    model_path = "policy_model_v2.pth"

    try:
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


# AI가 수를 선택하는 함수 (main.py에서 가져옴)
def get_ai_move(current_board, model, device): 
    if model is None: # 모델이 로드되지 않았으면 무작위 수 반환
        empties = [(x, y) for y in range(OmokEnv.BOARD_SIZE) for x in range(OmokEnv.BOARD_SIZE) if current_board[y][x] == 0]
        if empties:
            return random.choice(empties) # (x, y) 튜플 반환
        return None, None

    # AI 모델 입력: OmokEnv의 보드 상태 (0, 1, 2)를 직접 사용합니다.
    board_tensor = torch.tensor(current_board, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device) 

    with torch.no_grad(): 
        output = model(board_tensor)
        probabilities = torch.softmax(output.squeeze(0), dim=0) # (225,) 크기

    valid_moves_prob = []
    for r in range(OmokEnv.BOARD_SIZE):
        for c in range(OmokEnv.BOARD_SIZE):
            if current_board[r][c] == 0: # 빈 칸인 경우만 유효한 수
                idx = r * OmokEnv.BOARD_SIZE + c
                valid_moves_prob.append(((c, r), probabilities[idx].item())) # ((x, y), 확률) 형태로 저장

    if not valid_moves_prob:
        return None, None # 둘 곳이 없음

    # 가장 높은 확률을 가진 수들 중에서 무작위로 하나 선택 (동일 확률 시)
    max_prob = -1
    best_moves = []
    for move_coords, prob in valid_moves_prob:
        if prob > max_prob:
            max_prob = prob
            best_moves = [move_coords]
        elif prob == max_prob:
            best_moves.append(move_coords)
    
    selected_move = random.choice(best_moves) # 가장 좋은 수 중 랜덤 선택
    return selected_move[0], selected_move[1] # (x, y)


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

    data = request.get_json()
    player_color = data.get('player_color', 'black') # 프론트에서 선택된 돌 색깔 (기본값: black)

    omok_env = OmokEnv()
    omok_env.reset() # OmokEnv는 항상 흑돌(1)부터 시작하도록 초기화됨

    response_data = {
        'board': omok_env.board.tolist(), 
        'current_player': omok_env.current_player, # 현재 턴 플레이어 ID
        'done': False,
        'winner': None,
        'ai_first_move': None # AI가 첫 수를 둘 경우, 그 수를 여기에 담아서 보냄
    }

    # 사용자가 백돌(후공)을 선택했다면, AI(흑돌)가 첫 수를 둡니다.
    if player_color == 'white':
        # AI는 현재 omok_env.current_player(즉 1, 흑돌)로 수를 둡니다.
        ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device)
        
        if ai_x is not None and ai_y is not None:
            state, reward, done, info = omok_env.step(ai_x, ai_y)
            response_data['board'] = omok_env.board.tolist()
            response_data['current_player'] = omok_env.current_player # 이제 2 (백돌, 사용자 턴)
            response_data['done'] = done
            response_data['winner'] = omok_env.winner
            response_data['ai_first_move'] = {'x': ai_x, 'y': ai_y}
        else:
            # 빈 보드에서 AI가 수를 못 찾는 경우는 없어야 하지만, 혹시 모를 상황 대비
            omok_env.done = True
            omok_env.winner = 0 # 무승부 처리
            response_data['done'] = True
            response_data['winner'] = 0
            print("경고: AI가 첫 수를 찾지 못했습니다. 무승부 처리.")

    return jsonify(response_data)


# 3. 사용자 수 두기 및 AI 수 계산 API (변경 없음)
@app.route('/make_move', methods=['POST'])
def make_move():
    global omok_env 
    global ai_model 
    global global_device 

    if omok_env is None:
        return jsonify({'error': 'Game not started. Please call /start_game first.'}), 400

    data = request.get_json()
    user_x = data.get('x')
    user_y = data.get('y')

    if user_x is None or user_y is None:
        return jsonify({'error': 'Invalid move data. "x" and "y" are required.'}), 400
    if not omok_env.is_valid(user_x, user_y):
        return jsonify({'error': 'Invalid move: Cell is already occupied or out of bounds.'}), 400

    # 1. 사용자 수 두기 (current_player는 사용자의 돌 ID에 맞춰져 있음)
    state, reward, done, info = omok_env.step(user_x, user_y)
    
    response_data = {
        'board': omok_env.board.tolist(),
        'current_player': omok_env.current_player, # 사용자 수 둔 후 -> AI 턴 플레이어 ID
        'done': done,
        'winner': omok_env.winner,
        'ai_move': None 
    }

    if done: # 사용자 수로 게임이 끝났다면, AI는 수를 두지 않음
        return jsonify(response_data)

    # 2. AI 수 두기 (AI 턴)
    # omok_env.current_player는 이제 AI의 돌 ID로 설정되어 있음
    ai_x, ai_y = get_ai_move(omok_env.board, ai_model, global_device) 

    if ai_x is not None and ai_y is not None:
        state, reward, done, info = omok_env.step(ai_x, ai_y)
        response_data['board'] = omok_env.board.tolist()
        response_data['current_player'] = omok_env.current_player # AI 수 둔 후 -> 다시 사용자 턴 플레이어 ID
        response_data['done'] = done
        response_data['winner'] = omok_env.winner
        response_data['ai_move'] = {'x': ai_x, 'y': ai_y} 
    else:
        # AI가 수를 찾지 못하는 경우 (예: 보드가 가득 참)
        omok_env.done = True
        omok_env.winner = 0 
        response_data['done'] = True
        response_data['winner'] = 0
        response_data['ai_move'] = None
        print("경고: AI가 유효한 수를 찾지 못했습니다. 무승부 처리.")

    return jsonify(response_data)


# 서버 시작 진입점
if __name__ == '__main__':
    load_ai_model() 
    app.run(debug=True)