import networkx as nx
import matplotlib.pyplot as plt
G = nx.erdos_renyi_graph(20,0.3)
nx.draw(G,with_labels=True,
node_color="lightblue")
plt.savefig("network_graph.png")
plt.show()