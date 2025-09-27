import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import glob
import pickle
import os
from tqdm import tqdm
# ✨ TensorBoard를 위한 임포트
from torch.utils.tensorboard import SummaryWriter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOARD_SIZE = 15

# 💡 1. 모델 개선: 배치 정규화(BatchNorm2d) 추가 및 채널 수 증가
class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # 신경망의 각 블록을 더 효율적인 구조로 변경
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), # 배치 정규화: 학습 안정화 및 속도 향상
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

def load_dataset():
    # 데이터 로딩 경로 변경: "data" -> "data2"
    files = glob.glob("data2/self_play_data_*.pkl") # 이 부분을 "data2"로 변경했습니다.
    if not files:
        print("🚨 'data2' 폴더에 학습 데이터(.pkl 파일)가 없습니다.") # 메시지도 "data2"로 변경
        return None, None
    states, actions = [], []
    print(f"📂 {len(files)}개의 데이터 파일을 찾았습니다. 데이터 로딩을 시작합니다...")
    for f in tqdm(files, desc="[1/3] 데이터 파일 로딩 중"):
        with open(f, "rb") as file:
            data = pickle.load(file)
            for state, action, _ in data:
                states.append(torch.tensor(state, dtype=torch.float32))
                actions.append(action[1] * BOARD_SIZE + action[0])
    print("\n✅ 데이터 로딩 완료. 텐서 변환을 시작합니다...")
    states_tensor = torch.stack(states, dim=0).unsqueeze(1)
    actions_tensor = torch.tensor(actions, dtype=torch.long)
    print(f"📊 최종 데이터셋: states {states_tensor.shape}, actions {actions_tensor.shape}")
    return states_tensor, actions_tensor

def train():
    BATCH_SIZE = 512 # 배치 사이즈를 조금 더 늘려도 좋습니다.
    EPOCHS = 20 # 학습 횟수도 20회 정도로 늘려보는 것을 추천합니다.
    LEARNING_RATE = 0.003 # 학습률을 약간 높여 시작합니다.

    print(f"\n🔥 학습을 시작합니다. [사용 장치: {str(DEVICE).upper()}]")

    model = PolicyNetwork().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 💡 2. 학습률 스케줄러 추가
    # 5 Epoch마다 학습률을 20%씩 감소시킵니다. (gamma=0.2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.2)
    criterion = nn.CrossEntropyLoss()

    states, actions = load_dataset()
    if states is None: return

    dataset = TensorDataset(states, actions)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=os.cpu_count()//2, pin_memory=True)

    # ✨ TensorBoard SummaryWriter 초기화
    # 'runs' 폴더 안에 'ohmook_policy_training'이라는 이름으로 로그가 저장됩니다.
    writer = SummaryWriter('runs/ohmook_policy_training')

    # ✨ Loss 값을 파일로 기록하기 위한 초기화 (선택 사항)
    # with open("training_loss_history.csv", "w") as f:
    #     f.write("Epoch,AverageLoss\n")

    model.train()
    print("\n[2/3] 모델 학습 시작...")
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
        # 💡 3. Epoch마다 스케줄러 업데이트 및 현재 학습률 출력
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        print(f"Epoch {epoch+1}/{EPOCHS} 완료 | 평균 손실(Loss): {avg_loss:.4f} | 현재 학습률: {current_lr:.6f}")

        # ✨ TensorBoard에 Loss 기록
        writer.add_scalar('Loss/Training', avg_loss, epoch)
        writer.add_scalar('Learning Rate', current_lr, epoch) # 학습률도 함께 기록하면 변화 추이를 볼 수 있습니다.

        # ✨ Loss 값을 파일로 기록 (선택 사항)
        # with open("training_loss_history.csv", "a") as f:
        #     f.write(f"{epoch+1},{avg_loss:.4f}\n")

    # ✨ 학습 완료 후 SummaryWriter 닫기
    writer.close()

    torch.save(model.state_dict(), "policy_model_v2.pth") # 새 모델 이름으로 저장
    print("\n[3/3] 모델 학습 완료!")
    print("💾 모델이 'policy_model_v2.pth' 파일로 저장되었습니다.")
    print("✨ TensorBoard 로그가 'runs/ohmook_policy_training' 폴더에 저장되었습니다. ")
    print("   확인하려면 터미널에서 'tensorboard --logdir runs' 명령어를 실행하세요.")


if __name__ == "__main__":
    train()