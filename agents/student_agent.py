import time
import numpy as np

from agents.agent import Agent
from constants import *
from helpers import (LINES, Move, check_endgame, check_winner, copy_state,
                     execute_move, get_valid_moves, random_move, state_key,
                     top_view)
from store import register_agent

WIN = 1_000_000
TIME_LIMIT = 1.9


class OutOfTime(Exception):
    """Raised inside the search when the time for this move has run out."""


def compute_square_weights(board):
    sq_weights = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for line in LINES[WIN_LENGTH]:
        if any(board[r, c, 0] == OBSTACLE for r, c in line):
            continue
        for r, c in line:
            sq_weights[r][c] += 1.0
    return sq_weights


def evaluate(board, reserves, player, sq_weights):
    opponent = 3 - player
    owners_arr, sizes_arr = top_view(board)
    owners = owners_arr.tolist()
    sizes = sizes_arr.tolist()

    score = 0.0
    my_threats = 0
    opp_threats = 0

    for line in LINES[WIN_LENGTH]:
        cells = [owners[r][c] for r, c in line]
        if OBSTACLE in cells:
            continue
        mine = cells.count(player)
        theirs = cells.count(opponent)

        if theirs == 0 and mine > 0:
            if mine == 1:
                score += 0.072357
            elif mine == 2:
                score -= 0.082511
            elif mine == 3:
                score += 0.062090
                my_threats += 1
        elif mine == 0 and theirs > 0:
            if theirs == 1:
                score += 0.025511
            elif theirs == 3:
                score -= 0.069661
                opp_threats += 1

    if my_threats >= 2:
        score -= 0.082033
    if opp_threats >= 2:
        score -= 0.098613

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            own = owners[r][c]
            if own == EMPTY or own == OBSTACLE:
                continue
            sz = sizes[r][c]
            sign = 1.0 if own == player else -1.0
            w_sq = sq_weights[r][c]

            score += sign * 0.080691 * w_sq

            if sz == MEDIUM:
                score += sign * 0.045744
            elif sz == LARGE:
                score += sign * (0.097183 + 0.030811 * w_sq)

            if sz > SMALL:
                cell_stack = board[r, c]
                for sub_sz in range(sz - 1, -1, -1):
                    under_owner = cell_stack[sub_sz]
                    if under_owner != EMPTY:
                        if own == player and under_owner == opponent:
                            score += 0.100482
                        elif own == opponent and under_owner == player:
                            score -= 0.100482
                        break

    score += 0.086925 * float(reserves[player, MEDIUM] - reserves[opponent, MEDIUM])
    score -= 0.065388 * float(reserves[player, LARGE] - reserves[opponent, LARGE])

    return score


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.best_moves = {}
        self.sq_weights = None

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + TIME_LIMIT
        self.best_moves = {}
        self.sq_weights = compute_square_weights(board)

        best = get_valid_moves(board, reserves, player)[0]
        depth = 1
        try:
            while True:
                score, move = self.negamax(board, reserves, player, depth, -2 * WIN, 2 * WIN)
                best = move
                if abs(score) >= WIN:
                    break
                depth += 1
        except OutOfTime:
            pass
        return best

    def negamax(self, board, reserves, player, depth, alpha, beta):
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        if depth == 0:
            return evaluate(board, reserves, player, self.sq_weights), None

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN, None

        key = state_key(board, reserves, player)
        first = self.best_moves.get(key)
        if first in moves:
            moves.remove(first)
            moves.insert(0, first)

        best_score, best_move = -2 * WIN, moves[0]
        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            winner = check_winner(b, player)

            if winner == player:
                score = WIN + depth
            elif winner != 0:
                score = -WIN - depth
            else:
                score = -self.negamax(b, r, 3 - player, depth - 1, -beta, -alpha)[0]

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        self.best_moves[key] = best_move
        return best_score, best_move