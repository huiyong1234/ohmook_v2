# omok_env.py

import numpy as np 

class OmokEnv:
    BOARD_SIZE = 15 

    def __init__(self):
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=int)
        self.current_player = 1 
        self.done = False       
        self.winner = -1        
        self.total_moves = 0  # ✨ total_moves 속성 추가 및 초기화
        self.reset() 

    def reset(self):
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=int)
        self.current_player = 1 
        self.done = False
        self.winner = -1
        self.total_moves = 0  # ✨ reset 시 total_moves 초기화
        return self.board, self.current_player, self.done, self.winner

    def is_valid(self, x, y):
        # 주어진 좌표가 보드 범위 내에 있고, 해당 칸이 비어있는지 확인합니다.
        return 0 <= x < self.BOARD_SIZE and 0 <= y < self.BOARD_SIZE and self.board[y][x] == 0

    def step(self, x, y):
        # 플레이어가 수를 둡니다.
        if not self.is_valid(x, y):
            # 유효하지 않은 수라면 예외를 발생시키거나 False를 반환할 수 있습니다.
            # 여기서는 False를 반환하여 호출하는 쪽에서 처리하도록 합니다.
            return self.board, 0, self.done, {'invalid_move': True}

        self.board[y][x] = self.current_player # 현재 플레이어의 돌을 놓습니다.
        self.total_moves += 1 # ✨ 수가 두어질 때마다 total_moves 증가

        # 게임 종료 여부 및 승자 확인
        if self._check_win(x, y):
            self.done = True
            self.winner = self.current_player
        elif self.total_moves == self.BOARD_SIZE * self.BOARD_SIZE: # ✨ 보드가 가득 찼는지 확인 (무승부)
            self.done = True
            self.winner = 0 # 0은 무승부
        else:
            # 턴 변경: 현재 플레이어가 1이면 2로, 2이면 1로 변경합니다.
            self.current_player = 3 - self.current_player # 1 -> 2, 2 -> 1 변환

        # 현재 보드 상태, 보상(여기서는 사용하지 않음), 게임 종료 여부, 추가 정보 반환
        return self.board, 0, self.done, {}

    def _check_win(self, x, y):
        # 특정 위치(x, y)에 돌을 놓았을 때 승리 조건이 충족되는지 확인합니다.
        player = self.board[y][x] 
        
        # 승리 조건 확인을 위한 4가지 방향 (가로, 세로, 우하향 대각선, 우상향 대각선)
        directions = [
            (1, 0),   # 가로 (→)
            (0, 1),   # 세로 (↓)
            (1, 1),   # 우하향 대각선 (↘)
            (1, -1)   # 우상향 대각선 (↗)
        ]

        for dx, dy in directions:
            count = 1 
            # 한 방향으로 최대 4칸까지 탐색 (총 5개 연속)
            for step in range(1, 5): 
                nx, ny = x + dx * step, y + dy * step
                if 0 <= nx < self.BOARD_SIZE and 0 <= ny < self.BOARD_SIZE and self.board[ny][nx] == player:
                    count += 1
                else:
                    break
            # 반대 방향으로도 최대 4칸까지 탐색
            for step in range(1, 15): # 총 5개 연속이 되도록 반대 방향 탐색 길이를 충분히 늘림
                nx, ny = x - dx * step, y - dy * step
                if 0 <= nx < self.BOARD_SIZE and 0 <= ny < self.BOARD_SIZE and self.board[ny][nx] == player:
                    count += 1
                else:
                    break
            
            if count >= 5: # 5개 이상 연속되면 승리
                return True
        return False

    def get_empty_positions(self):
        # 현재 보드에서 비어있는 모든 칸의 좌표 리스트를 반환합니다.
        empties = []
        for r in range(self.BOARD_SIZE):
            for c in range(self.BOARD_SIZE):
                if self.board[r][c] == 0:
                    empties.append((c, r)) # (x, y) 형태로 저장
        return empties

    def render(self):
        # 현재 보드 상태를 콘솔에 출력합니다 (디버깅용)
        for row in self.board:
            print(' '.join(map(str, row)))
        print(f"Current Player: {self.current_player}, Moves: {self.total_moves}, Done: {self.done}, Winner: {self.winner}")
        print("-" * (self.BOARD_SIZE * 2))