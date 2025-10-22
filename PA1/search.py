# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""
import heapq

import util
from util import Queue
from util import Stack
import time


class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


# =====================================================================================================================
#  Heuristic Functions - used in greedyBest and aStar
# =====================================================================================================================

GOAL_STATE = [[1, 2, 3], [8, 0, 4], [7, 6, 5]]  # constant goal state for heuristic algorithms


def manhattanDistance(state):
    distance = 0

    for row in range(3):
        for col in range(3):
            tile = state.cells[row][col]
            if tile != 0:  # ignore the blank tile
                # find where this tile should be in the goal state
                for goal_row in range(3):
                    for goal_col in range(3):
                        if GOAL_STATE[goal_row][goal_col] == tile:
                            distance += abs(row - goal_row) + abs(col - goal_col)
                            break
    return distance


def misplacedTiles(state):
    misplaced = 0
    for row in range(3):
        for col in range(3):
            tile = state.cells[row][col]
            if tile != 0 and tile != GOAL_STATE[row][col]:
                misplaced += 1
    return misplaced


# =====================================================================================================================
#  Search Algorithms
# =====================================================================================================================

def depthFirstSearch(problem):
    """
    This DFS implementation is similar in structure to my
    BFS implementation below. The key difference is using a
    Stack in order to explore the deepest state first. I also
    marked a state as reached when popping as opposed to pushing
    as to prevent the algorithm from skipping valid paths
     *updated to track statistics*
    """
    start_time = time.time()  # start timing
    nodes_expanded = 0  # track number of nodes expanded

    start_state = problem.getStartState()
    if problem.isGoalState(start_state):
        path_output = f"({start_state.cells}, Goal)"
        write_search_output("output DFS.txt", "DFS", path_output, 0, 0, 0, 0)
        return []

    frontier = Stack()
    frontier.push((start_state, [], 0))
    reached = set()

    while not frontier.isEmpty():
        state, path, depth = frontier.pop()
        nodes_expanded += 1

        if state in reached:
            continue
        reached.add(state)

        if problem.isGoalState(state):
            end_time = time.time()
            path_cost = len(path)  # each move costs 1
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output DFS.txt",
                "DFS",
                path_output,
                path_cost,
                depth,
                nodes_expanded,
                end_time - start_time
            )
            return path

        for successor, action, cost in problem.getSuccessors(state):
            if successor not in reached:
                frontier.push((successor, path + [action], depth + 1))

    # If no solution found
    end_time = time.time()
    write_search_output(
        "output DFS.txt",
        "DFS",
        "No solution found",
        0,
        0,
        nodes_expanded,
        end_time - start_time
    )
    return []


def breadthFirstSearch(problem):
    """
    My implementation of BFS is based on pseudocode from our class textbook
    "Artificial Intelligence: A Modern Approach 4th edition
    Textbook by Peter Norvig and Stuart J. Russell"
    PG. 77
     *updated to track statistics*
    """
    start_time = time.time()  # start timing
    nodes_expanded = 0
    max_depth = 0

    start_state = problem.getStartState()
    if problem.isGoalState(start_state):
        path_output = f"({start_state.cells}, Goal)"
        write_search_output("output BFS.txt", "BFS", path_output, 0, 0, 0, 0)
        return []

    frontier = Queue()
    frontier.push((start_state, []))
    reached = {start_state}

    while not frontier.isEmpty():
        state, path = frontier.pop()
        nodes_expanded += 1
        max_depth = max(max_depth, len(path))

        for child_state, action, step_cost in problem.getSuccessors(state):
            if problem.isGoalState(child_state):
                path_to_goal = path + [action]
                end_time = time.time()
                path_output = generate_path_output(problem, path_to_goal)
                write_search_output(
                    "output BFS.txt",
                    "BFS",
                    path_output,
                    path_cost=len(path_to_goal),
                    depth=max_depth,
                    nodes_expanded=nodes_expanded,
                    time_taken=end_time - start_time
                )
                return path_to_goal

            if child_state not in reached:
                reached.add(child_state)
                frontier.push((child_state, path + [action]))

    # No solution found
    end_time = time.time()
    write_search_output(
        "output BFS.txt",
        "BFS",
        "No solution found",
        path_cost=0,
        depth=0,
        nodes_expanded=nodes_expanded,
        time_taken=end_time - start_time
    )
    return []


# =====================================================================================================================
#  functions needed for IDS. IDS calls depth limited Search
"""
    My implementation of IDS is based on pseudocode from our class textbook
    "Artificial Intelligence: A Modern Approach 4th edition
    Textbook by Peter Norvig and Stuart J. Russell"
    PG. 81

    *updated to track statistics*
"""


# =====================================================================================================================

def iterativeDeepeningSearch(problem):
    start_time = time.time()
    nodes_expanded = 0
    depth = 0

    while True:
        result, expanded_in_dls = depthLimitedSearch(problem, depth)
        nodes_expanded += expanded_in_dls
        if result != 'cutoff':
            # Solution found (or failure)
            end_time = time.time()
            if result == 'failure':
                write_search_output(
                    "output IDS.txt",
                    "IDS",
                    "No solution found",
                    path_cost=0,
                    depth=0,
                    nodes_expanded=nodes_expanded,
                    time_taken=end_time - start_time
                )
            else:
                path_cost = len(result)
                max_depth = depth  # depth when solution found
                path_output = generate_path_output(problem, result)
                write_search_output(
                    "output IDS.txt",
                    "IDS",
                    path_output,
                    path_cost=path_cost,
                    depth=max_depth,
                    nodes_expanded=nodes_expanded,
                    time_taken=end_time - start_time
                )
            return result
        depth += 1


def depthLimitedSearch(problem, limit):
    frontier = Stack()
    startState = problem.getStartState()
    frontier.push((startState, [], 0))  # (state, path, depth)
    result = 'failure'
    nodes_expanded = 0

    states_on_path = set()
    states_on_path.add(startState)

    while not frontier.isEmpty():
        node_state, node_path, node_depth = frontier.pop()
        nodes_expanded += 1

        if problem.isGoalState(node_state):
            return node_path, nodes_expanded

        if node_depth > limit:
            result = 'cutoff'
        else:
            for child_state, action, _ in problem.getSuccessors(node_state):
                if child_state not in states_on_path:
                    child_node = (child_state, node_path + [action], node_depth + 1)
                    frontier.push(child_node)
                    states_on_path.add(child_state)

    return result, nodes_expanded


def uniformCostSearch(problem):
    """
       My implementation of UCS is based on pseudocode from our class textbook
       "Artificial Intelligence: A Modern Approach 3rd edition
       Textbook by Peter Norvig and Stuart J. Russell"
       PG. 84
       *updated to track statistics*
       """
    from util import PriorityQueue

    start_time = time.time()  # start timing
    nodes_expanded = 0

    start_state = problem.getStartState()
    frontier = PriorityQueue()
    frontier.push((start_state, [], 0), 0)  # (state, path, cost), priority
    explored = set()

    while not frontier.isEmpty():
        state, path, cost_so_far = frontier.pop()
        nodes_expanded += 1

        if state in explored:
            continue
        explored.add(state)

        if problem.isGoalState(state):
            end_time = time.time()
            path_cost = cost_so_far
            max_depth = len(path)
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output UCS.txt",
                "UCS",
                path_output,
                path_cost=path_cost,
                depth=max_depth,
                nodes_expanded=nodes_expanded,
                time_taken=end_time - start_time
            )
            return path

        for neighbor, action, step_cost in problem.getSuccessors(state):
            new_cost = cost_so_far + step_cost
            child_node = (neighbor, path + [action], new_cost)
            # Use update to handle already-in-frontier with higher cost
            frontier.update(child_node, new_cost)

    # No solution found
    end_time = time.time()
    write_search_output(
        "output UCS.txt",
        "UCS",
        "No solution found",
        path_cost=0,
        depth=0,
        nodes_expanded=nodes_expanded,
        time_taken=end_time - start_time
    )
    return []


def greedyBestFirstSearchManhattan(problem):
    """
        Greedy Best First Search using the Manhattan distance heuristic.
    """
    start_time = time.time()
    nodes_expanded = 0

    startState = problem.getStartState()
    frontier = []
    heapq.heappush(frontier, (manhattanDistance(startState), []))
    visited = set()
    visited.add(startState)

    while frontier:
        _, path = heapq.heappop(frontier)
        nodes_expanded += 1

        current = startState
        for action in path:
            current = current.result(action)

        if problem.isGoalState(current):
            end_time = time.time()
            path_cost = len(path)
            max_depth = len(path)
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output GBS manhattan.txt",
                "GBS (Manhattan)",
                path_output,
                path_cost,
                max_depth,
                nodes_expanded,
                end_time - start_time
            )
            return path

        for successor, action, _ in problem.getSuccessors(current):
            if successor not in visited:
                visited.add(successor)
                heapq.heappush(frontier, (manhattanDistance(successor), path + [action]))

    # No solution found
    end_time = time.time()
    write_search_output(
        "output GBS manhattan.txt",
        "GBS (Manhattan)",
        "No solution found",
        0,
        0,
        nodes_expanded,
        end_time - start_time
    )
    return []


def greedyBestFirstSearchMisplaced(problem):
    """
        Greedy Best First Search using the Misplaced Tiles heuristic.
    """
    start_time = time.time()
    nodes_expanded = 0

    startState = problem.getStartState()
    frontier = []
    heapq.heappush(frontier, (misplacedTiles(startState), []))
    visited = set()
    visited.add(startState)

    while frontier:
        _, path = heapq.heappop(frontier)
        nodes_expanded += 1

        current = startState
        for action in path:
            current = current.result(action)

        if problem.isGoalState(current):
            end_time = time.time()
            path_cost = len(path)
            max_depth = len(path)
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output GBS misplaced.txt",
                "GBS (Misplaced)",
                path_output,
                path_cost,
                max_depth,
                nodes_expanded,
                end_time - start_time
            )
            return path

        for successor, action, _ in problem.getSuccessors(current):
            if successor not in visited:
                visited.add(successor)
                heapq.heappush(frontier, (misplacedTiles(successor), path + [action]))

    # No solution found
    end_time = time.time()
    write_search_output(
        "output GBS misplaced.txt",
        "GBS (Misplaced)",
        "No solution found",
        0,
        0,
        nodes_expanded,
        end_time - start_time
    )
    return []


def aStarSearchManhattan(problem):
    """
    A* search using the Manhattan distance heuristic.
    """
    start_time = time.time()
    nodes_expanded = 0

    start_state = problem.getStartState()
    frontier = []
    heapq.heappush(frontier, (manhattanDistance(start_state), [], start_state, 0))
    visited = set()

    while frontier:
        _, path, current_state, cost_so_far = heapq.heappop(frontier)
        nodes_expanded += 1

        if problem.isGoalState(current_state):
            end_time = time.time()
            path_cost = cost_so_far
            max_depth = len(path)
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output A-star manhattan.txt",
                "A* (Manhattan)",
                path_output,
                path_cost,
                max_depth,
                nodes_expanded,
                end_time - start_time
            )
            return path

        if current_state in visited:
            continue
        visited.add(current_state)

        for neighbor, action, step_cost in problem.getSuccessors(current_state):
            if neighbor not in visited:
                new_cost = cost_so_far + step_cost
                new_priority = new_cost + manhattanDistance(neighbor)
                heapq.heappush(frontier, (new_priority, path + [action], neighbor, new_cost))

    # No solution found
    end_time = time.time()
    write_search_output(
        "output A-star manhattan.txt",
        "A* (Manhattan)",
        "No solution found",
        0,
        0,
        nodes_expanded,
        end_time - start_time
    )
    return []


def aStarSearchMisplaced(problem):
    """
    A* search using the Manhattan distance heuristic.
    """
    start_time = time.time()
    nodes_expanded = 0

    start_state = problem.getStartState()
    frontier = []
    heapq.heappush(frontier, (misplacedTiles(start_state), [], start_state, 0))
    visited = set()

    while frontier:
        _, path, current_state, cost_so_far = heapq.heappop(frontier)
        nodes_expanded += 1

        if problem.isGoalState(current_state):
            end_time = time.time()
            path_cost = cost_so_far
            max_depth = len(path)
            path_output = generate_path_output(problem, path)
            write_search_output(
                "output A-star misplaced.txt",
                "A* (Misplaced Tiles)",
                path_output,
                path_cost,
                max_depth,
                nodes_expanded,
                end_time - start_time
            )
            return path

        if current_state in visited:
            continue
        visited.add(current_state)

        for neighbor, action, step_cost in problem.getSuccessors(current_state):
            if neighbor not in visited:
                new_cost = cost_so_far + step_cost
                new_priority = new_cost + misplacedTiles(neighbor)
                heapq.heappush(frontier, (new_priority, path + [action], neighbor, new_cost))

    # No solution found
    end_time = time.time()
    write_search_output(
        "output A-star misplaced.txt",
        "A* (Misplaced Tiles)",
        "No solution found",
        0,
        0,
        nodes_expanded,
        end_time - start_time
    )
    return []


# Helper function to generate the path string
def generate_path_output(problem, path):
    current = problem.getStartState()
    output = []
    for action in path:
        output.append(f"({current.cells}, {action})")
        current = current.result(action)
    output.append(f"({current.cells}, Goal)")
    return " -> ".join(output)


# Helper function to write search output to a file
def write_search_output(filename, search_name, path_output, path_cost, depth, nodes_expanded, time_taken):
    with open(filename, "w") as f:
        f.write(f"{search_name}\n")
        f.write("**********\n")
        f.write(f"Path: {path_output}\n")
        f.write(f"Path cost: {path_cost}\n")
        f.write(f"Depth of search tree: {depth}\n")
        f.write(f"Time taken: {time_taken:.6f} seconds\n")
        f.write(f"Nodes expanded: {nodes_expanded}\n")


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
# astar = aStarSearch
ucs = uniformCostSearch
