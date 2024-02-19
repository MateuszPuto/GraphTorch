import torch
from src.pirion.geometric import Set, VectorSpace, Domain, Graph

def prepare_set():
    set = Set([[1, 1], [2, 1], [3, 4]])

    return set

def test_set():
    set = prepare_set()

    assert set.get(1) == [2, 1]

def prepare_vec_space():
    vec_space = VectorSpace((2, 3), lambda x, y: x * y)

    return vec_space

def test_vec_space():
    vec_space = prepare_vec_space()
    vec = vec_space.new_vec(torch.ones)

    assert vec_space.norm(vec) == torch.sqrt(torch.tensor([6]))

def prepare_domain(bound):
    def near(n, points, bound):
        x, y = n

        if bound[0] <= y + 1:
            horizontal = points[x][y-1: y+1]
        else:
            horizontal = points[x][y-1: y+2]

        vertical = []
        if x - 1 >= 0:
            vertical.append(points[x-1][y])
        vertical.append(points[x][y])
        if x + 1 <= len(points) and bound[1] > x + 1:
            vertical.append(points[x+1][y])

        return horizontal, vertical

    dom = Domain([[0, 1, 2], [3, 4, 5], [6, 7, 8]], near, bound)

    return dom

def test_domain():
    dom = prepare_domain([3, 3])
    point = [0, 1]

    neigh = dom.neighbourhood(point)

    assert len(neigh[0]) == 3

def test_domain_with_bound():
    dom = prepare_domain([2, 1])
    point = [0, 1]

    neigh = dom.neighbourhood(point)
    
    assert len(neigh[0]) == 2

def prepare_graph():
    graph = Graph(vertices=[torch.tensor([1, 1]), torch.tensor([1, 2]), torch.tensor([2, 3])], edges=torch.tensor([[0, 1], [1, 2], [1, 0], [1, 1]]), directed=False)

    return graph

def test_graph():
    graph = prepare_graph()

    assert torch.equal(graph.edges, torch.tensor([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]]))