"""Only write here"""

from agents.agent import Agent
from store import register_agent
from helpers import (LINES, Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, state_key)
from constants import *
import numpy as np
import time

WIN = 1_000_000
TIME_LIMIT = 1.9      # seconds per move: leaves a margin under the 2-second limit

# Points for an open line (no opponent piece, no obstacle), by how many of your pieces are in it.
# First guesses, to be tuned.
LINE_WEIGHTS = (0, 1, 10, 100)


class OutOfTime(Exception):
    """Raised inside the search when the time for this move has run out."""


def evaluate(board, player):
    """Score an unfinished position from the view of `player`. Higher is better for them."""
    owners = top_view(board)[0].tolist()
    opponent = 3 - player
    score = 0
    for line in LINES[WIN_LENGTH]:
        cells = [owners[r][c] for r, c in line]
        if OBSTACLE in cells:
            continue                      # this line can never be completed
        mine = cells.count(player)
        theirs = cells.count(opponent)
        if theirs == 0:
            score += LINE_WEIGHTS[mine]
        elif mine == 0:
            score -= LINE_WEIGHTS[theirs]
    return score


@register_agent("student_agent_old")          # do not change this string
class StudentAgentOld(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.best_moves = {}          # filled by negamax; step() empties it before each move



    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        self.deadline = time.perf_counter() + TIME_LIMIT
        self.best_moves = {}                                 # position key -> best move found there
        best =get_valid_moves(board, reserves, player)[0]   # fallback move
        depth = 1
        try:
            while True:                                      # iterative deepening
                score, move = self.negamax(board, reserves, player, depth, -2 * WIN, 2 * WIN)
                best = move                                  # only saved if this depth finished
                if abs(score) >= WIN:                        # forced win or loss found
                    break
                depth += 1
        except OutOfTime:
            pass                                             # keep the last finished depth's move
        return best

    def negamax(self, board, reserves, player, depth, alpha, beta):
        """Alpha-beta search. Return (score, best move), with the score from the view of `player`."""
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        if depth == 0:
            return evaluate(board, player), None

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN, None                                # no legal move loses

        # Move ordering: try the move that was best here at the previous depth first,
        # so alpha-beta can prune more of the other moves.
        key = state_key(board, reserves, player)
        first = self.best_moves.get(key)
        if first in moves:
            moves.remove(first)
            moves.insert(0, first)

        best_score, best_move = -2 * WIN, moves[0]
        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            winner = check_winner(b, player)                 # handles the uncovering rule

            if winner == player:
                score = WIN + depth                          # sooner wins score higher
            elif winner != 0:
                score = -WIN - depth                         # we uncovered their line
            else:
                score = -self.negamax(b, r, 3 - player, depth - 1, -beta, -alpha)[0]

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                break                                        # the pruning
        self.best_moves[key] = best_move                     # remember it for the next depth
        return best_score, best_move
