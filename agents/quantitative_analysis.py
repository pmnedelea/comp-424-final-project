
# PART 1 QUANTITATIVE ANALYSIS: 
'''
This section analyzes the depth reached by our Negativemax search
algorithm and we want to find out if different branches of the
search tree terminate at different depths.

then run the existing agent on a fixed board position (for the current) with a
maximum search depth that we specify. And then we count the number of
branches terminating at each ply, and thats with the branches that end
earlier because of terminal game states.

This is so that we can compare the requested search depth that we specify
with the actual depths that is explored by the agent, and we can also see if the branches terminate at different depths.
(this is also taking into account the alpha beta pruning that we have implemented in the agent, which can cause some branches 
to terminate earlier than others).
'''

"""
Measuring how deep one fixed-depth Negamax search goes on a given position."""

from collections import Counter
from unittest.mock import patch

from agents import student_agent
from constants import SMALL
from helpers import Move, execute_move, new_game, render_text


def measure_depth(board, reserves, player, depth):

    # First have to initialize our agent and remove the time limit for this experiment.
    # want the search to finish at the depth we specified.
    agent = student_agent.StudentAgent()
    agent.deadline = float("inf")

    # To keep track of the positions visited and expanded at each ply.
    visited = Counter({0: 1})
    expanded = Counter()

    current_ply = 0

    # Saving the original functions such that we are still gonna be able to use the agent's
    # Negamax algorithm without changing its implementation.
    original_negamax = agent.negamax

    original_play = student_agent.play



    def count_negamax(board, reserves, player, remaining, alpha, beta):

        nonlocal current_ply

        # what is the current ply we are exploring?
        previous_ply = current_ply

        current_ply = depth - remaining


        # Then We run the original Negamax search.
        score, move = original_negamax(
            board, reserves, player, remaining, alpha, beta
        )

        # Now if a move was returned, than that means this position expanded at least
        # one child, so we count it as an expanded position.
        if move is not None:
            expanded[current_ply] += 1


    
        current_ply = previous_ply  # Have to restore the previous ply before returning!!!

        return score, move

    def count_play(board, reserves, player, move):

        # simulated move --> another visited position.
        visited[current_ply + 1] += 1

        return original_play(board, reserves, player, move)


    # We also have to replace the functions with our counting versions.
    # so that we can still collect data while usiing the orig. search.
    with patch.object(agent, "negamax", count_negamax), \
         patch.object(student_agent, "play", count_play):           # the counting versions

        bound = 2 * student_agent.WIN

        agent.negamax(board, reserves, player, depth, -bound, bound)

    # And to find the number of search branches that ended at each ply, we subtract the expanded positions from the visited positions.
    return dict(sorted((visited - expanded).items()))



# 2) SETTING UP THE EXPERIMENT

seed = 1 

# just a fixed seed so that we get the same obstacle and initial
# reserves every time we run the experiment.
board, reserves, _, _ = new_game(seed)


# Simulating playing six moves to create a specific board position.
# where the coords are the row and col.
placements = [
    (3, 0), (0, 0), (3, 1),
    (0, 1), (3, 2), (1, 0)
]

for turn, destination in enumerate(placements):

    # to go from player 1 to player 2 and back to player 1 usign the turn 
    player = turn % 2 + 1

    # Place a small piece at the specified position.
    execute_move(board, reserves, player, Move(None, destination, SMALL))



# 3) RUNNING THE EXPERIMENT


# Running with the specified max depth of 3: 
depth = 3
results = measure_depth(board, reserves, player=1, depth=depth)

# - Diplaying the board and the results of our depth analysis.
print(render_text(board, reserves))
print("The requested depth:", depth)
print("The deepest branch:", max(results))

# - For showing how many branches ended at each depth.
for ply, count in results.items():
    print(f"The number of branches ending at ply {ply}: {count}")

# -whether all branches ended at the same depth. t for yes and f for no. 
print("Different branches terminate at different depths?", len(results) > 1)


