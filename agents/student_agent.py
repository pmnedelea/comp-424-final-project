"""Student agent: alpha-beta search with iterative deepening.

On each move the agent searches 1 ply ahead, then 2, then 3, and so on until its time runs
out. It plays the best move of the deepest search that finished. Positions at the end of a
search are scored by evaluate_owners().

Speed: the board is a small 4 x 4 x 3 numpy array. On arrays this small, each numpy call
spends more time on its fixed overhead than on the actual work. So the search turns each
position into plain Python lists once (tops()), and does its win checks and scoring on those
lists. It also skips checks that cannot fail (play()) and scores the last ply directly instead
of making one more recursive call per move.

Move ordering: alpha-beta prunes the most when the best move is tried first, and fewer
positions searched means a deeper search in the same time. order_moves() puts first:
  1. the best move found in this exact position before (best_moves, kept between turns);
  2. killer moves: moves that caused a cutoff at the same ply in other positions;
  3. all other moves by history score: how often each one has caused cutoffs.
Ordering changes how fast the search is, never the score it returns.

Earlier versions: student_agent_v1.py (slow numpy version), student_agent_v2.py (fast, with
best_moves as its only ordering), student_agent_v3_archived.py (placement-win checks).
"""

from agents.agent import Agent
from store import register_agent
from helpers import LINES, get_valid_moves, copy_state, state_key
from constants import *
import time

WIN = 1_000_000       # score of a won game; bigger than any score evaluate_owners() can give
TIME_LIMIT = 1.9      # seconds per move: leaves a margin under the 2-second limit
TABLE_LIMIT = 200_000 # best_moves entries kept between turns; emptied above this (about 40 MB)

# Points for an open line (no opponent piece, no obstacle), indexed by how many of your
# pieces are in it: LINE_WEIGHTS[2] is the value of a line holding 2 of yours.
# First guesses, to be tuned.
LINE_WEIGHTS = (0, 1, 10, 100)


# ---------------------------------------------------------------- the board as flat lists
# Cells are numbered row by row: cell = row * BOARD_SIZE + col, so (0, 0) is 0, (0, 3) is 3,
# (1, 0) is 4 and (3, 3) is 15.
# board.ravel().tolist() gives the board's 48 slots in that order, 3 per cell: the slot
# cell * NUM_SIZES + size holds the owner of that cell's piece of that size (EMPTY if none).
CELLS = BOARD_SIZE * BOARD_SIZE

# Every row, column and diagonal of WIN_LENGTH cells, as tuples of cell numbers. Built once,
# when the file is loaded, instead of converting (row, col) pairs at every position.
LINE_CELLS = [tuple(r * BOARD_SIZE + c for r, c in line) for line in LINES[WIN_LENGTH]]


class OutOfTime(Exception):
    """Raised inside the search when the time for this move has run out."""


def tops(stacks):
    """Return (owners, sizes): the owner and the size of each cell's top piece, as two lists
    indexed by cell number. The same answer as helpers.top_view, without numpy.

    Takes: stacks - board.ravel().tolist() (see the layout above).
    An empty cell gives owner EMPTY and size -1. The obstacle gives owner OBSTACLE and size -1.
    """
    owners = [EMPTY] * CELLS
    sizes = [-1] * CELLS
    for c in range(CELLS):
        i = c * NUM_SIZES                    # this cell's SMALL slot; MEDIUM is i + 1, LARGE i + 2
        # The top piece is the largest one in the cell, so look from LARGE down.
        if stacks[i + LARGE]:
            owner, size = stacks[i + LARGE], LARGE
        elif stacks[i + MEDIUM]:
            owner, size = stacks[i + MEDIUM], MEDIUM
        elif stacks[i + SMALL]:
            owner, size = stacks[i + SMALL], SMALL
        else:
            continue                         # empty cell: keep EMPTY and -1
        owners[c] = owner
        # The obstacle fills all three slots, but it is not a piece, so it has no size.
        sizes[c] = size if owner != OBSTACLE else -1
    return owners, sizes


def owns_line(owners, player):
    """Return True if `player` owns the top piece of every cell of some line (has won)."""
    for line in LINE_CELLS:
        for c in line:
            if owners[c] != player:
                break                        # someone else's cell: this line is not complete
        else:
            return True                      # no break: every cell of the line is the player's
    return False


def play(board, reserves, player, move):
    """Play `move` for `player`, changing board and reserves in place.

    The same as helpers.execute_move without its legality check. Every move the search plays
    comes from get_valid_moves, so it is legal already, and checking it again only costs time.
    """
    if move.src is None:
        reserves[player, move.size] -= 1                     # a placement: take it from the reserve
    else:
        board[move.src[0], move.src[1], move.size] = EMPTY   # a board move: lift the piece; the
                                                             # pieces under it stay (now uncovered)
    board[move.dest[0], move.dest[1], move.size] = player    # put it in its size's slot on dest


def evaluate_owners(owners, player):
    """Score an unfinished position from the view of `player`. Higher is better for them.

    Takes: owners - the owner of each cell's top piece, from tops(); only top pieces count.
    Every line that can still be completed is worth LINE_WEIGHTS[n] to the player who has
    n pieces in it, if the other player has none there. Lines holding pieces of both
    players count for nobody.
    """
    opponent = 3 - player
    score = 0
    for line in LINE_CELLS:                  # every row, column and diagonal
        cells = [owners[c] for c in line]
        if OBSTACLE in cells:
            continue                         # this line can never be completed
        mine = cells.count(player)
        theirs = cells.count(opponent)
        if theirs == 0:
            score += LINE_WEIGHTS[mine]      # only our pieces in the line: good for us
        elif mine == 0:
            score -= LINE_WEIGHTS[theirs]    # only theirs: good for them
    return score


def evaluate(board, player):
    """evaluate_owners() for a numpy board: turns the board into lists first."""
    owners, _ = tops(board.ravel().tolist())
    return evaluate_owners(owners, player)


def order_moves(moves, table_move, killers, history):
    """Sort `moves` in place so the moves most likely to be best come first.

    Takes: table_move - the best move found in this exact position before, or None.
           killers    - up to 2 moves that recently caused a cutoff at this ply.
           history    - move -> score that grows each time the move causes a cutoff.
    Order: table_move, then the killers, then the rest by history score, highest first.
    Python's sort is stable, so moves with equal scores keep get_valid_moves' order.
    """
    # The table move and the killers get scores far above any history score.
    top = {}
    if table_move is not None:
        top[table_move] = 1 << 62
    for i, move in enumerate(killers):
        top.setdefault(move, (1 << 61) - i)            # the newer killer (index 0) first
    get_top, get_history = top.get, history.get
    moves.sort(key=lambda m: get_top(m) or get_history(m, 0), reverse=True)


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up the agent. Runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        # Move-ordering memory (see order_moves):
        self.best_moves = {}              # position key -> best move found there; kept between turns
        self.history = {1: {}, 2: {}}     # per player: move -> cutoff score; kept between turns
        self.killers = {}                 # ply -> up to 2 moves that caused a cutoff there; per turn
        self.root_depth = 0               # depth of the current iteration, to turn depth into ply

    def step(self, board, reserves, player, opponent):
        """Return the Move to play.

        Takes: board, reserves - copies of the current position, safe to change.
               player, opponent - our player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        self.deadline = time.perf_counter() + TIME_LIMIT   # negamax stops once this passes

        # Prepare the move-ordering memory for this turn.
        # best_moves is kept: positions searched last turn often come up again. It is only
        # emptied when it gets too big, to keep memory use in check.
        if len(self.best_moves) > TABLE_LIMIT:
            self.best_moves = {}
        # History is kept too, but halved, so recent cutoffs count more than old ones.
        for table in self.history.values():
            for move in table:
                table[move] //= 2
        # Killers are per ply of this turn's search, so they start empty.
        self.killers = {}

        best = get_valid_moves(board, reserves, player)[0]   # fallback if depth 1 does not finish
        depth = 1
        try:
            # Iterative deepening: search depth 1, 2, 3, ... until time runs out. Each search
            # fills best_moves, killers and history, which order the next, deeper search.
            while True:
                self.root_depth = depth
                score, move = self.negamax(board, reserves, player, depth, -2 * WIN, 2 * WIN)
                best = move                                  # only saved if this depth finished
                if abs(score) >= WIN:                        # forced win or loss found: searching
                    break                                    # deeper cannot change the result
                depth += 1
        except OutOfTime:
            pass                                             # keep the last finished depth's move
        return best

    def negamax(self, board, reserves, player, depth, alpha, beta):
        """Alpha-beta search `depth` plies deep. Return (score, best move), with the score from
        the view of `player`, the player to move.

        Negamax is minimax written once for both players: a position's score for one player is
        minus its score for the other. alpha is the score `player` can already guarantee, beta
        the most the opponent will allow. Once alpha >= beta, the remaining moves cannot
        change the result and are skipped (pruned).
        """
        if time.perf_counter() > self.deadline:
            raise OutOfTime                                  # caught in step()
        if depth == 0:
            # Not reached from step(): depth-1 nodes score their children themselves (below).
            return evaluate(board, player), None

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN, None                                # no legal move loses

        # Move ordering: likely best moves first, so alpha-beta can prune more of the rest.
        key = state_key(board, reserves, player)
        ply = self.root_depth - depth                        # how many plies below the root we are
        killers = self.killers.setdefault(ply, [])
        history = self.history[player]
        order_moves(moves, self.best_moves.get(key), killers, history)

        opponent = 3 - player
        best_score, best_move = -2 * WIN, moves[0]
        for move in moves:
            # Play the move on copies, so this node's board stays as it was for the next move.
            b, r = copy_state(board, reserves)
            play(b, r, player, move)

            # Read the new position into lists once. The win checks and, at the last ply,
            # the evaluation all use these lists instead of each rebuilding them from b.
            owners, _ = tops(b.ravel().tolist())

            # Check the opponent first, as helpers.check_winner does: lifting a piece can
            # uncover an opponent's line, and that loses even if the move also completes ours.
            if owns_line(owners, opponent):
                score = -WIN - depth                         # we uncovered their line: a loss
            elif owns_line(owners, player):
                # We win right now. Nothing can score higher at this position, so stop here
                # instead of trying the other moves.
                best_score, best_move = WIN + depth, move    # more depth left = sooner win = higher
                break
            elif depth == 1:
                # Last ply: score the child here instead of calling negamax(depth=0) for it.
                # The child's score is from the opponent's view (they move next), so negate it.
                score = -evaluate_owners(owners, opponent)
            else:
                # The opponent's best reply: their score is minus ours, so negate it and
                # flip the window.
                score = -self.negamax(b, r, opponent, depth - 1, -beta, -alpha)[0]

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)                        # the best we can guarantee so far
            if alpha >= beta:
                # This move was good enough to stop the search here (the opponent will avoid
                # this position). Remember it, so other positions try it early too:
                if move not in killers:                      # as a killer for this ply ...
                    killers.insert(0, move)
                    del killers[2:]                          # (keep the 2 most recent)
                # ... and in the history; cutoffs found by deeper searches count more.
                history[move] = history.get(move, 0) + depth * depth
                break                                        # prune the remaining moves
        self.best_moves[key] = best_move                     # remember it for the next depth
        return best_score, best_move
