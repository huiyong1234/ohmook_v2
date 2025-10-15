
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import sqlite3
import json
import os
from tqdm import tqdm
import argparse  # 커맨드 라인 인자 처리를 위해 추가
from datetime import datetime # 타임스탬프를 위해 추가

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOARD_SIZE = 15
DB_NAME = "omok_data.db"
MODEL_PATH = "policy_model_v2.pth"

# --- 모델 정의 (app.py와 동일) ---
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

# --- 데이터베이스 기반 데이터 로더 ---
def load_data_from_db(last_game_id: int):
    """지정된 game_id 이후의 학습 데이터를 DB에서 불러옵니다."""
    print(f"\n[1/4] DB에서 game_id > {last_game_id} 인 새로운 학습 데이터를 로드합니다.")
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # 1. 학습할 게임들 (승자가 있는 게임만)과 승자 정보를 가져옴
    cursor.execute(
        "SELECT game_id, winner FROM games WHERE game_id > ? AND winner IN (1, 2) ORDER BY game_id ASC LIMIT 10", 
        (last_game_id,)
    )
    games_to_train = cursor.fetchall()

    if not games_to_train:
        print("-> 학습할 새로운 게임 데이터가 없습니다.")
        conn.close()
        return None, None, 0, 0

    print(f"-> {len(games_to_train)}개의 새로운 게임을 찾았습니다. 기보 데이터를 추출합니다...")

    states, actions = [], []
    new_last_game_id = last_game_id

    # 2. 각 게임에 대해 승자의 수만 추출
    for game_id, winner_id in tqdm(games_to_train, desc="기보 처리 중"):
        cursor.execute(
            "SELECT board_state, x_coord, y_coord FROM moves WHERE game_id = ? AND player_id = ?",
            (game_id, winner_id)
        )
        moves = cursor.fetchall()
        for board_state_json, x, y in moves:
            # board_state는 수가 놓이기 전 상태이므로 그대로 사용
            state = json.loads(board_state_json)
            states.append(torch.tensor(state, dtype=torch.float32))
            
            # action은 (x, y) 좌표를 1차원 인덱스로 변환
            action_index = y * BOARD_SIZE + x
            actions.append(action_index)
        
        # 현재 게임 ID가 더 크면 마지막 ID 업데이트
        if game_id > new_last_game_id:
            new_last_game_id = game_id

    conn.close()

    if not states:
        print("-> 추출된 학습 데이터가 없습니다.")
        return None, None, 0, 0

    # 3. 텐서로 변환
    states_tensor = torch.stack(states, dim=0).unsqueeze(1) # (N, 1, 15, 15)
    actions_tensor = torch.tensor(actions, dtype=torch.long) # (N) 
    
    print(f"-> 총 {len(states)}개의 학습 샘플(수)을 준비했습니다.")
    print(f"최종 데이터셋: states {states_tensor.shape}, actions {actions_tensor.shape}")
    
    return states_tensor, actions_tensor, new_last_game_id, len(games_to_train)

# --- 학습 로그 DB 업데이트 함수 ---
def update_training_log(last_game_id, games_count, final_loss):
    """학습 완료 후 training_log 테이블에 기록합니다."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    comment = f"Avg Loss: {final_loss:.4f}"
    cursor.execute(
        "INSERT INTO training_log (training_timestamp, last_game_id_trained, new_games_count, comment) VALUES (?, ?, ?, ?)",
        (timestamp, last_game_id, games_count, comment)
    )
    conn.commit()
    conn.close()
    print(f"\n[4/4] 학습 로그를 DB에 기록했습니다. (Last Game ID: {last_game_id})")

# --- 메인 학습 함수 ---
def train(last_game_id: int):
    BATCH_SIZE = 256
    EPOCHS = 10 # 증분 학습이므로 에포크를 너무 길게 하지 않음
    LEARNING_RATE = 0.00001

    # 1. 데이터 로드
    states, actions, new_last_game_id, games_count = load_data_from_db(last_game_id)
    if states is None:
        return

    dataset = TensorDataset(states, actions)
    # num_workers > 0 은 if __name__ == '__main__' 블록 안에서만 안전
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. 모델 로드 (증분 학습을 위해 기존 가중치 불러오기)
    model = PolicyNetwork().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        print(f"\n[2/4] 기존 모델 '{MODEL_PATH}'의 가중치를 불러옵니다.")
        # weights_only=True 추가하여 보안 강화
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    else:
        print(f"\n[2/4] 기존 모델이 없어 새로운 모델을 학습합니다.")

    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # 3. 모델 학습
    model.train()
    # Fine-tuning 시 BatchNorm 레이어의 running statistics를 업데이트하지 않도록 동결
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            
    print("\n[3/4] 모델 학습을 시작합니다...")
    avg_loss = 0 # 마지막 손실을 저장할 변수
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_states, batch_actions in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            batch_states, batch_actions = batch_states.to(DEVICE), batch_actions.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_states)
            loss = criterion(outputs, batch_actions)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{EPOCHS} 완료 | 평균 손실(Loss): {avg_loss:.4f}")

    # 4. 모델 저장 및 로그 기록
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"-> 모델이 '{MODEL_PATH}' 파일로 저장되었습니다.")
    
    update_training_log(new_last_game_id, games_count, avg_loss) # 마지막 에포크의 평균 손실을 전달

    print("\n모든 학습 과정이 완료되었습니다.")


if __name__ == "__main__":
    # --- 커맨드 라인 인자 파서 설정 ---
    parser = argparse.ArgumentParser(description="오목 AI 모델을 데이터베이스 데이터로 증분 학습합니다.")
    parser.add_argument(
        '--last-game-id',
        type=int,
        default=0,
        help='마지막으로 학습에 사용된 게임의 ID. 이 ID 이후의 게임 데이터로 학습합니다.'
    )
    args = parser.parse_args()

    print(f"학습을 시작합니다. [사용 장치: {str(DEVICE).upper()}]")
    train(last_game_id=args.last_game_id)
