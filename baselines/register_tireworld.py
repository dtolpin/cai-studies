def generate_level_3_instance():
    """
    Generates a 10-node triangle (Level 3).
    Layout:
           0        (Start)
          1 2
         3 4 5
        6 7 8 9     (9 is Goal)
    """
    # Adjacency list: each node connects to those below it
    # and those to its right (simplified grid-like triangle)
    adj = {
        0: [1, 2],
        1: [3, 4], 2: [4, 5],
        3: [6, 7], 4: [7, 8], 5: [8, 9],
        6: [], 7: [], 8: [], 9: [] # Terminal row
    }
    
    # Spare tires: Placed along the outer edges (0, 1, 3, 6, 7, 8, 9)
    # The 'middle' nodes (2, 4, 5) have NO spares.
    spares = {i: False for i in range(10)}
    for edge_node in [0, 1, 3, 6, 7, 8]:
        spares[edge_node] = True
        
    start_node = 0
    goal_node = 9
    
    return TriangleTireworldEnv(adj, spares, start_node, goal_node, flat_prob=0.3)

# To use with CleanRL:
env = generate_level_3_instance()
