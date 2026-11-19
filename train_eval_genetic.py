import csv
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from constants import *
from helpers import (LINES, check_winner, copy_state, execute_move,
                     get_valid_moves, new_game, top_view)

WIN = 1_000_000
SEARCH_DEPTH = 3
POP_SIZE = 28
ROUNDS_PER_GEN = 8
GENERATIONS = 30
NUM_FEATURES = 19
DRAW_FITNESS = 0.15
MIN_WEIGHT_THRESHOLD = 0.015

FEATURE_NAMES = [
    "open_line_1",
    "open_line_2",
    "open_line_3",
    "opp_open_line_1",
    "opp_open_line_2",
    "opp_open_line_3",
    "board_small",
    "board_medium",
    "board_large",
    "res_small",
    "res_medium",
    "res_large",
    "valid_line_control",
    "valid_line_large",
    "covered_opp_pieces",
    "pinned_threat",
    "contested_large_dom",
    "my_fork",
    "opp_fork"
]


def compute_square_weights(board):
    sq_weights = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    for line in LINES[WIN_LENGTH]:
        if any(board[r, c, 0] == OBSTACLE for r, c in line):
            continue
        for r, c in line:
            sq_weights[r][c] += 1.0
    return sq_weights


def extract_features(board, reserves, player, sq_weights):
    opponent = 3 - player
    owners_arr, sizes_arr = top_view(board)
    owners = owners_arr.tolist()
    sizes = sizes_arr.tolist()

    feats = [0.0] * NUM_FEATURES
    opp_two_line_squares = set()
    my_two_line_squares = set()

    for line in LINES[WIN_LENGTH]:
        cells = [owners[r][c] for r, c in line]
        if OBSTACLE in cells:
            continue
        mine = cells.count(player)
        theirs = cells.count(opponent)

        if theirs == 0 and mine > 0:
            feats[mine - 1] += 1.0
        elif mine == 0 and theirs > 0:
            feats[2 + theirs] += 1.0
        elif mine > 0 and theirs > 0:
            my_l = sum(1 for r, c in line if owners[r][c] == player and sizes[r][c] == LARGE)
            opp_l = sum(1 for r, c in line if owners[r][c] == opponent and sizes[r][c] == LARGE)
            feats[16] += (my_l - opp_l)
            if theirs >= 2:
                for r, c in line:
                    if owners[r][c] == player:
                        opp_two_line_squares.add((r, c))
            if mine >= 2:
                for r, c in line:
                    if owners[r][c] == opponent:
                        my_two_line_squares.add((r, c))

    if feats[2] >= 2.0:
        feats[17] = 1.0
    if feats[5] >= 2.0:
        feats[18] = 1.0

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            own = owners[r][c]
            if own == EMPTY or own == OBSTACLE:
                continue
            sz = sizes[r][c]
            sign = 1.0 if own == player else -1.0
            w_sq = sq_weights[r][c]

            feats[12] += sign * w_sq

            if sz == SMALL:
                feats[6] += sign
            elif sz == MEDIUM:
                feats[7] += sign
            elif sz == LARGE:
                feats[8] += sign
                feats[13] += sign * w_sq

            if sz > SMALL:
                cell_stack = board[r, c]
                for sub_sz in range(sz - 1, -1, -1):
                    under_owner = cell_stack[sub_sz]
                    if under_owner != EMPTY:
                        if own == player and under_owner == opponent:
                            feats[14] += 1.0
                            if (r, c) in opp_two_line_squares:
                                feats[15] += 1.0
                        elif own == opponent and under_owner == player:
                            feats[14] -= 1.0
                            if (r, c) in my_two_line_squares:
                                feats[15] -= 1.0
                        break

    for sz, feat_idx in zip((SMALL, MEDIUM, LARGE), (9, 10, 11)):
        feats[feat_idx] = float(reserves[player, sz] - reserves[opponent, sz])

    return feats


def fast_negamax(board, reserves, player, depth, alpha, beta, weights, sq_weights):
    if depth == 0:
        feats = extract_features(board, reserves, player, sq_weights)
        return sum(w * f for w, f in zip(weights, feats)), None

    moves = get_valid_moves(board, reserves, player)
    if not moves:
        return -WIN, None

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
            score = -fast_negamax(b, r, 3 - player, depth - 1, -beta, -alpha, weights, sq_weights)[0]

        if score > best_score:
            best_score, best_move = score, move
        alpha = max(alpha, score)
        if alpha >= beta:
            break

    return best_score, best_move


def play_pair(args):
    idx1, w1, idx2, w2, seed, draw_reward, use_speed_bonus = args
    start_b, start_r, _, _ = new_game(seed)
    sq_weights = compute_square_weights(start_b)
    pts_1, pts_2 = 0.0, 0.0

    for seat_1 in (1, 2):
        b, r = copy_state(start_b, start_r)
        turn = 1
        winner = 0
        plies_played = 100
        for ply in range(100):
            weights = w1 if turn == seat_1 else w2
            _, move = fast_negamax(b, r, turn, SEARCH_DEPTH, -2 * WIN, 2 * WIN, weights, sq_weights)
            if move is None:
                winner = 3 - turn
                plies_played = ply + 1
                break
            execute_move(b, r, turn, move)
            winner = check_winner(b, turn)
            if winner != 0:
                plies_played = ply + 1
                break
            turn = 3 - turn

        speed_bonus = (0.0005 * (100 - plies_played)) if use_speed_bonus else 0.0
        if winner == seat_1:
            pts_1 += 1.0 + speed_bonus
        elif winner == 3 - seat_1:
            pts_2 += 1.0 + speed_bonus
        else:
            pts_1 += draw_reward
            pts_2 += draw_reward

    return idx1, idx2, pts_1, pts_2


def normalize(w):
    total = sum(abs(x) for x in w)
    return [x / total if total > 0 else 0.0 for x in w]


def random_individual():
    w = [0.0] * NUM_FEATURES
    chosen = random.sample(range(NUM_FEATURES), random.randint(8, 15))
    for i in chosen:
        if i in (3, 4, 5, 18):
            w[i] = random.uniform(-100.0, -1.0)
        elif i in (0, 1, 2, 17):
            w[i] = random.uniform(1.0, 100.0)
        else:
            w[i] = random.uniform(-50.0, 50.0)
    return normalize(w)


def crossover_and_mutate(p1, p2, progress):
    sigma = 0.25 * (1.0 - progress) + 0.03 * progress
    reactivate_prob = 0.40 * (1.0 - progress) + 0.05 * progress

    alpha = random.uniform(0.2, 0.8)
    child = [alpha * a + (1.0 - alpha) * b for a, b in zip(p1, p2)]

    num_mut = 3 if progress < 0.3 else (2 if progress < 0.7 else 1)
    for idx in random.sample(range(NUM_FEATURES), k=num_mut):
        if child[idx] == 0.0 and random.random() < reactivate_prob:
            child[idx] = random.uniform(-sigma, sigma)
        else:
            child[idx] += random.gauss(0, sigma)

    child = normalize(child)
    child = [0.0 if abs(w) < MIN_WEIGHT_THRESHOLD else w for w in child]
    return normalize(child)


def anchor_baseline():
    w = [0.0] * NUM_FEATURES
    w[0], w[1], w[2] = 1.0, 10.0, 100.0
    w[3], w[4], w[5] = -1.0, -10.0, -100.0
    return normalize(w)


def save_weights_to_disk(filepath, weights, metadata):
    active = {
        name: round(val, 6)
        for name, val in zip(FEATURE_NAMES, weights)
        if abs(val) > 1e-6
    }
    payload = {
        "metadata": metadata,
        "active_weights": active,
        "full_vector": [round(val, 6) for val in weights]
    }
    with open(filepath, "w") as f:
        json.dump(payload, f, indent=2)


def train():
    baseline = anchor_baseline()
    population = [list(baseline)] + [random_individual() for _ in range(POP_SIZE - 1)]
    checkpoints = []

    log_path = "training_log.csv"
    weights_path = "best_weights.json"
    max_possible_pts = ROUNDS_PER_GEN * 2

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "top_points", "median_points", "elapsed_sec", "top_weights_json"])

    with ProcessPoolExecutor() as pool:
        for gen in range(GENERATIONS):
            t0 = time.perf_counter()
            scores = [0.0] * POP_SIZE
            played_pairs = set()

            for round_num in range(ROUNDS_PER_GEN):
                if round_num == 0:
                    order = list(range(POP_SIZE))
                    random.shuffle(order)
                else:
                    order = sorted(range(POP_SIZE), key=lambda i: scores[i] + random.uniform(-0.01, 0.01), reverse=True)

                used = set()
                matches = []
                for idx_pos in range(POP_SIZE):
                    a = order[idx_pos]
                    if a in used:
                        continue
                    opponent_found = None
                    for opp_pos in range(idx_pos + 1, POP_SIZE):
                        b = order[opp_pos]
                        if b not in used and (min(a, b), max(a, b)) not in played_pairs:
                            opponent_found = b
                            break
                    if opponent_found is None:
                        for opp_pos in range(idx_pos + 1, POP_SIZE):
                            b = order[opp_pos]
                            if b not in used:
                                opponent_found = b
                                break

                    b = opponent_found
                    used.add(a)
                    used.add(b)
                    played_pairs.add((min(a, b), max(a, b)))
                    seed = gen * 100000 + round_num * 1000 + idx_pos
                    matches.append((a, population[a], b, population[b], seed, DRAW_FITNESS, True))

                for idx1, idx2, pts1, pts2 in pool.map(play_pair, matches):
                    scores[idx1] += pts1
                    scores[idx2] += pts2

            ranked = sorted(range(POP_SIZE), key=lambda i: scores[i], reverse=True)
            best_idx = ranked[0]
            median_pts = scores[ranked[POP_SIZE // 2]]
            elapsed = time.perf_counter() - t0

            print(f"Gen {gen+1:02d}/{GENERATIONS} | Top: {scores[best_idx]:.2f}/{max_possible_pts} | "
                  f"Med: {median_pts:.2f} | Time: {elapsed:.1f}s")

            active_dict = {
                name: round(val, 6)
                for name, val in zip(FEATURE_NAMES, population[best_idx])
                if abs(val) > 1e-6
            }
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([gen + 1, round(scores[best_idx], 4), round(median_pts, 4),
                                        round(elapsed, 2), json.dumps(active_dict)])

            save_weights_to_disk(
                weights_path,
                population[best_idx],
                {"stage": f"generation_{gen+1}", "swiss_points": round(scores[best_idx], 4)}
            )

            if (gen + 1) % 5 == 0:
                checkpoints.append((gen + 1, list(population[best_idx])))

            elite_count = POP_SIZE // 4
            breeding_pool = [population[i] for i in ranked[:POP_SIZE // 2]]
            next_pop = [population[i] for i in ranked[:elite_count]]
            progress = gen / GENERATIONS

            while len(next_pop) < POP_SIZE:
                p1, p2 = random.sample(breeding_pool, 2)
                next_pop.append(crossover_and_mutate(p1, p2, progress))

            population = next_pop

        if not checkpoints or checkpoints[-1][0] != GENERATIONS:
            checkpoints.append((GENERATIONS, list(population[best_idx])))

        print("\nRunning final 100-game playoff against baseline...")
        best_weights = checkpoints[-1][1]
        best_win_rate = -1.0
        best_gen = GENERATIONS

        for gen_num, cand in checkpoints:
            playoff_args = [(0, cand, 1, baseline, 500_000 + s, 0.5, False) for s in range(50)]
            pts = sum(res[2] for res in pool.map(play_pair, playoff_args))
            win_rate = pts / 100.0
            print(f"  Gen {gen_num:02d} Champion vs Baseline: {win_rate:.1%} ({pts:.1f}/100 pts)")
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                best_weights = cand
                best_gen = gen_num

        save_weights_to_disk(
            weights_path,
            best_weights,
            {"stage": "final_playoff_winner", "source_generation": best_gen, "win_rate_vs_baseline": best_win_rate}
        )

    print(f"\nSaved winning weights to {os.path.abspath(weights_path)}")
    print(f"Saved generation history to {os.path.abspath(log_path)}")


if __name__ == "__main__":
    train()