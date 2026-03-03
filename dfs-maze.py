def solve_maze(maze, start, end):
    rows, cols = len(maze), len(maze[0])
    visited = set()
    path = []

    def dfs(r, c):
        # Check boundaries and walls
        if (r < 0 or r >= rows or
            c < 0 or c >= cols or
            maze[r][c] == 1 or
            (r, c) in visited):
            return False
        
        # Add to path
        visited.add((r, c))
        path.append((r, c))
        
        # If reached end
        if (r, c) == end:
            return True
        
        # Explore 4 directions
        if (dfs(r+1, c) or   # down
            dfs(r-1, c) or   # up
            dfs(r, c+1) or   # right
            dfs(r, c-1)):    # left
            return True
        
        # Backtrack
        path.pop()
        return False

    if dfs(start[0], start[1]):
        return path
    else:
        return None


maze = [
    [0, 0, 1, 0],
    [1, 0, 1, 0],
    [0, 0, 0, 1],
    [0, 1, 0, 0]
]

solution = solve_maze(maze, (0,0), (3,3))
print("Path:", solution)
