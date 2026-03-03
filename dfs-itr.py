def dfs_iterative(graph, start):
    visited = set()
    stack = [start]
    
    while stack:
        node = stack.pop()
        
        if node not in visited:
            print(node)
            visited.add(node)
            
            # Add neighbors in reverse to mimic recursive order
            stack.extend(reversed(graph[node]))

dfs_iterative(graph, 'A')
