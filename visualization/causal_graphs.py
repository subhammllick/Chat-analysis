import networkx as nx

def build_graph():
    G = nx.DiGraph()
    G.add_edge("Frustration", "Escalation")
    return G
