import pygame
import sys
import random
import torch
import torch.nn as nn
import numpy as np # 모델 출력을 처리하기 위해 numpy 임포트
from omok_env import OmokEnv # omok_env.py에 OmokEnv 클래스 있다고 가정

BOARD_SIZE = 15
# --- PyTorch 모델 정의 (train_policy.py에서 복사) ---
# 이 클래스 정의는 train_policy.py의 PolicyNetwork와 완전히 동일해야 합니다.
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
        
        # BOARD_SIZE는 오목 환경과 동일하게 15로 설정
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

# --- 기본 설정 ---
BOARD_SIZE = 15
CELL_SIZE = 40
MARGIN = 60
SCREEN_SIZE = BOARD_SIZE * CELL_SIZE + MARGIN * 2

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (185, 185, 185)
RED = (255, 0, 0)

pygame.init()
screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))
pygame.display.set_caption("오목 - 사용자 vs AI")

font = pygame.font.SysFont(None, 36)
clock = pygame.time.Clock()

# --- AI 모델 로딩 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ai_model = PolicyNetwork().to(DEVICE)
try:
    ai_model.load_state_dict(torch.load("policy_model_v2.pth", map_location=DEVICE))
    ai_model.eval() # 모델을 평가 모드로 설정 (배치 정규화 등이 학습 모드와 다르게 동작)
    print(f"✅ AI 모델 'policy_model_v2.pth' 로드 완료. [사용 장치: {str(DEVICE).upper()}]")
except FileNotFoundError:
    print("🚨 'policy_model_v2.pth' 파일을 찾을 수 없습니다. 모델을 학습시키지 않았거나 파일 경로가 잘못되었습니다.")
    print("AI는 무작위 수를 두도록 설정됩니다.")
    ai_model = None # 모델 로드 실패 시 None으로 설정하여 무작위 AI 사용

# 게임 환경 초기화
env = OmokEnv()
env.reset()

turn = 1 # 1: 사용자(흑), 2: AI(백)
game_over = False
ai_last_move = None


def draw_board():
    screen.fill(WHITE)
    for i in range(BOARD_SIZE):
        # 가로선
        pygame.draw.line(screen, BLACK,
                         (MARGIN + CELL_SIZE // 2, MARGIN + i * CELL_SIZE + CELL_SIZE // 2),
                         (SCREEN_SIZE - MARGIN - CELL_SIZE // 2, MARGIN + i * CELL_SIZE + CELL_SIZE // 2))
        # 세로선
        pygame.draw.line(screen, BLACK,
                         (MARGIN + i * CELL_SIZE + CELL_SIZE // 2, MARGIN + CELL_SIZE // 2),
                         (MARGIN + i * CELL_SIZE + CELL_SIZE // 2, SCREEN_SIZE - MARGIN - CELL_SIZE // 2))

    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            if env.board[y][x] != 0:
                color = BLACK if env.board[y][x] == 1 else GRAY
                pos = (MARGIN + x * CELL_SIZE + CELL_SIZE // 2,
                       MARGIN + y * CELL_SIZE + CELL_SIZE // 2)
                pygame.draw.circle(screen, color, pos, 15)
    # AI 마지막 수 강조
    if ai_last_move:
        x, y = ai_last_move
        pos = (MARGIN + x * CELL_SIZE + CELL_SIZE // 2,
               MARGIN + y * CELL_SIZE + CELL_SIZE // 2)
        pygame.draw.circle(screen, RED, pos, 7)


def show_message(text):
    msg = font.render(text, True, RED)
    # 중앙 상단에 메시지 표시
    screen.blit(msg, (SCREEN_SIZE // 2 - msg.get_width() // 2, 10))


def draw_quit_button():
    button_rect = pygame.Rect(SCREEN_SIZE - 100, 10, 80, 40)
    pygame.draw.rect(screen, RED, button_rect)
    text = font.render("Quit", True, WHITE)
    screen.blit(text, (SCREEN_SIZE - 100 + (80 - text.get_width()) // 2, 10 + (40 - text.get_height()) // 2))
    return button_rect

# --- AI가 수를 선택하는 함수 (모델 기반) ---
def get_ai_move(current_board, model):
    if model is None: # 모델 로드 실패 시 무작위 AI
        empties = [(x, y) for y in range(BOARD_SIZE) for x in range(BOARD_SIZE) if env.board[y][x] == 0]
        if empties:
            return random.choice(empties)
        return None

    # 현재 보드 상태를 PyTorch 모델 입력 형식으로 변환
    # (배치 크기 1, 채널 1, 보드 크기, 보드 크기)
    board_tensor = torch.tensor(current_board, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad(): # 예측 시에는 기울기 계산 비활성화 (메모리 절약, 속도 향상)
        output = model(board_tensor)
        # 출력은 1x225 형태이므로 1차원 배열로 평탄화하고 소프트맥스 적용
        # 오목판의 각 칸에 대한 확률로 변환
        probabilities = torch.softmax(output.squeeze(0), dim=0) # (225,) 크기

    # 유효한 수(빈 칸)만 필터링하고 해당 확률을 가져옴
    valid_moves_prob = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if current_board[r][c] == 0: # 빈 칸인 경우
                # Pygame 좌표 (x, y)와 모델 출력 인덱스 매핑 (y * BOARD_SIZE + x)
                idx = r * BOARD_SIZE + c
                valid_moves_prob.append(((c, r), probabilities[idx].item())) # ((x, y), 확률) 형태로 저장

    if not valid_moves_prob: # 둘 곳이 없는 경우
        return None

    # 유효한 수 중에서 확률에 기반하여 선택
    # 여기서는 가장 높은 확률을 가진 수들 중에서 무작위로 하나를 선택하도록 구현
    # (train_policy.py의 find_best_move_enhanced_rule_based 로직과 유사하게)
    
    # 확률이 가장 높은 유효한 수 찾기
    max_prob = -1
    best_moves = []
    for move, prob in valid_moves_prob:
        if prob > max_prob:
            max_prob = prob
            best_moves = [move]
        elif prob == max_prob:
            best_moves.append(move)
    
    # 가장 높은 확률을 가진 수들 중에서 무작위로 하나 선택
    return random.choice(best_moves)


# --- 게임 루프 ---
while True:
    mx, my = pygame.mouse.get_pos()
    preview_pos = None
    if (MARGIN <= mx < SCREEN_SIZE - MARGIN) and (MARGIN <= my < SCREEN_SIZE - MARGIN):
        px = (mx - MARGIN) // CELL_SIZE
        py = (my - MARGIN) // CELL_SIZE
        if env.is_valid(px, py):
            preview_pos = (px, py)

    draw_board()

    # 미리보기 돌 그리기
    if preview_pos and turn == 1 and not game_over:
        px, py = preview_pos
        pos = (MARGIN + px * CELL_SIZE + CELL_SIZE // 2,
               MARGIN + py * CELL_SIZE + CELL_SIZE // 2)
        pygame.draw.circle(screen, (100, 100, 50), pos, 15) # 밝은 회색 미리보기 돌

    quit_button_rect = draw_quit_button()

    if game_over:
        winner_text = "DREW!"
        if env.winner == 1:
            winner_text = "PLAYER WIN!"
        elif env.winner == 2:
            winner_text = "AI WIN!"
        show_message(f"END! {winner_text} PUSH : R  RESTART.")
    else:
        if turn == 1:
            show_message("YOUR TURN (BLACK)")
        else:
            show_message("AI IS THINKING... (WHITE)")

    pygame.display.flip()
    clock.tick(60)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

        if event.type == pygame.MOUSEBUTTONDOWN:
            if quit_button_rect.collidepoint(event.pos):
                pygame.quit()
                sys.exit()

            if not game_over and turn == 1: # 사용자 턴
                x = (mx - MARGIN) // CELL_SIZE
                y = (my - MARGIN) // CELL_SIZE
                if env.is_valid(x, y):
                    state, reward, done, info = env.step(x, y)
                    if done:
                        game_over = True
                    else:
                        turn = 2 # 턴 변경
                    ai_last_move = None # 사용자가 두면 AI 마지막 수 하이라이트 해제

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_r: # 'R' 키 누르면 리셋
                env.reset()
                turn = 1
                game_over = False
                ai_last_move = None

    # AI 턴 처리
    if not game_over and turn == 2:
        # AI가 생각하는 시간을 주기 위해 잠시 대기
        pygame.time.delay(500) # 0.5초 대기 (필요에 따라 조절)
        
        # 💡 학습된 모델을 사용하여 AI가 수를 선택
        move = get_ai_move(env.board, ai_model)
        
        if move:
            x, y = move
            state, reward, done, info = env.step(x, y)
            ai_last_move = (x, y) # AI가 둔 마지막 수 저장
            if done:
                game_over = True
            else:
                turn = 1 # 턴 변경
        else: # AI가 둘 곳이 없으면 무승부 처리 (거의 발생하지 않음)
            env.done = True
            env.winner = 0
            game_over = True