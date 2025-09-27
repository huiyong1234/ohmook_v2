# omok_env.py

import numpy as np # <-- ⭐️ numpy를 임포트합니다. 이 줄이 없으면 np.zeros를 사용할 수 없습니다.

class OmokEnv:
    BOARD_SIZE = 15 # 오목판의 크기를 클래스 변수로 정의합니다.

    def __init__(self):
        # ⭐️ OmokEnv 객체가 생성될 때 게임 보드를 초기화합니다.
        # np.zeros를 사용하여 모든 칸이 0(빈칸)인 15x15 크기의 NumPy 배열을 만듭니다.
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=int)
        self.current_player = 1 # 1은 흑돌(사용자), 2는 백돌(AI)
        self.done = False       # 게임 종료 여부
        self.winner = -1        # 승자 (1: 흑, 2: 백, 0: 무승부, -1: 게임 진행 중)
        # 생성자에서 reset()을 호출하여 초기 상태를 설정합니다.
        self.reset() 

    def reset(self):
        # ⭐️ 게임 보드를 초기 상태로 리셋합니다.
        # np.zeros를 사용하여 모든 칸이 0(빈칸)인 15x15 크기의 NumPy 배열을 만듭니다.
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=int)
        self.current_player = 1 # 흑돌부터 시작
        self.done = False
        self.winner = -1
        # 리셋된 보드와 현재 플레이어를 반환합니다.
        return self.board, self.current_player

    def is_valid(self, x, y):
        # 주어진 좌표 (x, y)가 오목판 범위 내에 있고, 해당 칸이 비어있는지 확인합니다.
        return 0 <= x < self.BOARD_SIZE and \
               0 <= y < self.BOARD_SIZE and \
               self.board[y][x] == 0

    def step(self, x, y):
        # 플레이어가 (x, y) 위치에 돌을 두는 동작을 수행합니다.
        # 이 함수는 외부(예: Flask 서버)에서 유효성 검사가 완료된 후 호출된다고 가정합니다.
        if not self.is_valid(x, y):
            # 만약 유효하지 않은 수라면, 현재 상태를 그대로 반환합니다.
            # (실제 게임에서는 이전에 is_valid를 통해 걸러져야 함)
            return self.board, 0, self.done, {'message': 'Invalid move attempt'}

        # 유효한 수라면, 해당 위치에 현재 플레이어의 돌을 놓습니다.
        self.board[y][x] = self.current_player

        # 돌을 놓은 후 승리 여부를 확인합니다.
        if self._check_win(x, y):
            self.done = True      # 게임 종료 상태로 변경
            self.winner = self.current_player # 현재 플레이어를 승자로 설정
        elif self._check_draw():  # 승자가 없고 보드가 가득 찼다면 무승부
            self.done = True
            self.winner = 0       # 0은 무승부
        else:
            # 게임이 종료되지 않았다면 다음 턴으로 플레이어를 변경합니다.
            self.current_player = 3 - self.current_player # 1이면 2로, 2이면 1로 전환
            self.done = False     # 게임 계속 진행

        # 강화 학습 환경에서 일반적으로 반환하는 형식 (상태, 보상, 종료 여부, 추가 정보)
        # 오목에서는 보통 게임 종료 시에만 보상이 주어지므로 중간 보상은 0으로 설정합니다.
        return self.board, 0, self.done, {'message': 'Move successful'}

    def _check_win(self, x, y):
        # 주어진 (x, y) 위치에 놓인 돌을 기준으로 5개 연속된 돌이 있는지 확인합니다.
        player = self.board[y][x] # 현재 수를 둔 플레이어의 돌 색깔
        
        # 승리 조건 확인을 위한 4가지 방향 (가로, 세로, 우하향 대각선, 우상향 대각선)
        directions = [
            (1, 0),   # 가로 (→)
            (0, 1),   # 세로 (↓)
            (1, 1),   # 우하향 대각선 (↘)
            (1, -1)   # 우상향 대각선 (↗)
        ]

        for dx, dy in directions:
            count = 1 # 현재 놓은 돌을 포함하여 연속된 돌의 개수를 셉니다.
            # 한 방향으로 최대 4칸까지 탐색 (총 5개 연속)
            for step in range(1, 5): 
                nx, ny = x + dx * step, y + dy * step
                if 0 <= nx < self.BOARD_SIZE and 0 <= ny < self.BOARD_SIZE and self.board[ny][nx] == player:
                    count += 1
                else:
                    break
            # 반대 방향으로도 최대 4칸까지 탐색
            for step in range(1, 5): 
                nx, ny = x - dx * step, y - dy * step
                if 0 <= nx < self.BOARD_SIZE and 0 <= ny < self.BOARD_SIZE and self.board[ny][nx] == player:
                    count += 1
                else:
                    break
            
            if count >= 5: # 5개 이상 연속되면 승리
                return True
        return False
    
    def _check_draw(self):
        # 보드에 빈 칸(0)이 하나도 없으면 무승부로 판단합니다.
        return not np.any(self.board == 0)

# (선택 사항: 금수 규칙 추가)
# 만약 3-3, 4-4, 6목 이상과 같은 금수(禁手) 규칙을 적용하려면,
# _check_win 함수와 유사하게 _check_forbidden_move 같은 메서드를 추가하고
# step 함수 내에서 _check_win 전에 호출하여 금수 여부를 판단할 수 있습니다.
# 금수일 경우 해당 플레이어의 패배로 처리하거나 수를 둘 수 없게 막습니다.