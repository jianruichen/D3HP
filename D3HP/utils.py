from data_process import *
from itertools import combinations
import networkx as nx


def load_data(ratio, seed_num, high_rate, window_num, dataset, cut_degree, high_number):
    print('Loading {} dataset...'.format(dataset))
    path = "new_data/" + dataset

    # loading original dataset
    relation = np.loadtxt(path + "/" + dataset + '-nverts.txt', delimiter=" ")
    relation_node = np.loadtxt(path + "/" + dataset + '-simplices.txt', delimiter=" ")
    relation_time = np.loadtxt(path + "/" + dataset + '-times.txt', delimiter=" ")

    # delete one-order node
    new_relation, mid_new_time, mid_relation_node = delete_one(relation, relation_time, relation_node)
    nodes = np.unique(mid_relation_node)
    node_number = nodes.shape[0]
    new_relation_node = resort_id(nodes, mid_relation_node)
    new_time = resort_id(np.unique(mid_new_time), mid_new_time)
    del relation, relation_node, relation_time, mid_new_time, mid_relation_node

    # all samples contain time
    total_samples = obtain_total(new_relation, new_relation_node, new_time)
    second_train_sample, high_train_sample, high_vali_sample, high_test_sample, high_vali_hang = split_train_vali_test(total_samples, new_relation, new_time)
    del total_samples

    # training adj and three pair samples
    adj_train, binary, pos_train, neg_train, per_scale0 = preprocess_adj_pos_neg(ratio, seed_num, node_number, window_num, second_train_sample, high_train_sample)
    time_unique0 = np.unique(new_time[high_vali_hang])
    vali_window_num = np.round(len(time_unique0) / per_scale0)
    pos_vali, neg_vali = preprocess_pos_neg(ratio, seed_num, node_number, vali_window_num, high_vali_sample)
    pos_test, neg_test = preprocess_pos_neg(ratio, seed_num, node_number, vali_window_num, high_test_sample)
    del second_train_sample, high_train_sample, high_vali_sample, high_test_sample, high_vali_hang

    # delete fully connected hyperedge
    adj_old = [adj_train[i].todense() for i in range(window_num)]

    statis_adj = adj_old[0]
    for i in range(1, len(adj_old)):
        statis_adj = statis_adj + adj_old[i]
    statis_adj = np.where(statis_adj != 0, 1, statis_adj)

    final_pos_train, final_neg_train = [], []
    final_pos_vali, final_neg_vali = [], []
    final_pos_test, final_neg_test = [], []
    for t in range(window_num):
       final_pos_tr, final_neg_tr = delete_circle(ratio, adj_old[t], pos_train[t], neg_train[t])
       final_pos_train.append(final_pos_tr)
       final_neg_train.append(final_neg_tr)
    for t in range(int(vali_window_num)):
       final_pos_va, final_neg_va = delete_circle(ratio, adj_old[-1], pos_vali[t], neg_vali[t])
       final_pos_te, final_neg_te = delete_circle(ratio, adj_old[-1], pos_test[t], neg_test[t])
       final_pos_vali.append(final_pos_va)
       final_neg_vali.append(final_neg_va)
       final_pos_test.append(final_pos_te)
       final_neg_test.append(final_neg_te)
    del pos_train, neg_train, pos_vali, neg_vali, pos_test, neg_test

    subgraph = []
    for i in range(window_num):
        A = adj_train[i]
        G = nx.from_scipy_sparse_matrix(A)
        subgraphs = list(nx.connected_components(G))
        result_set = {tuple(s) for s in subgraphs if len(s) == 1}
        result_list = [list(s)[0] for s in result_set]
        subgraph.append(result_list)

    adj = []
    for i in range(window_num):
        mid_adj = normalize(cir_edge(adj_train[i]))
        adj.append(sparse_mx_to_torch_sparse_tensor(mid_adj))

    high_incidence_trans = []
    high_subgraph = []
    low_node = []
    graph_H = []
    for win in range(window_num):
        random.seed(seed_num)
        pos = final_pos_train[win]
        all_patterns = [i for i in range(len(pos))]
        samples_num = np.round(len(pos) * high_rate).astype(int)
        raw = random.sample(all_patterns, samples_num)
        high_adj_sample = [pos[raw[i]] for i in range(samples_num)]
        inci = high_adj_sample
        H = incidence(inci, node_number)
        graph_H.append(H)
        degree_low = H.sum(axis=1)
        result_set1 = np.where(degree_low < cut_degree)[0]  # 度小节点
        low_node.append(list(result_set1))
        high_incidence_trans.append(sparse_mx_to_torch_sparse_tensor(normalize1(H.transpose())))
        if len(inci) < 100:
            high_subgraph.append(list(range(len(inci))))
        else:
            big_adj = hyper_adj(inci)
            degree_high = np.array(big_adj.sum(axis=1)).flatten()
            temp = np.percentile(degree_high, high_number)
            result_set = np.where((degree_high > round(temp)) | (degree_high < 1))[0]
            high_subgraph.append(list(result_set))

    return statis_adj, adj, high_incidence_trans, subgraph, high_subgraph, low_node, final_pos_train, final_neg_train, final_pos_vali, final_neg_vali, final_pos_test, final_neg_test, node_number, vali_window_num


def incidence(sample, node_number):
    row = []
    colum = []
    value = []
    for i in range(len(sample)):
        for j in range(len(sample[i])):
            row.append(sample[i][j])
            colum.append(i)
            value.append(1)
    incidence_matrix = sp.csc_matrix((value, (row, colum)), shape=(node_number, len(sample)), dtype=np.float32)
    return incidence_matrix


def hyper_adj(samples):
    new_edge = []
    for i in range(len(samples)):
        for j in range(i+1, len(samples)):
            interaction = set(samples[i]) & set(samples[j])
            if interaction:
                new_edge.append([i, j])
    adj = sp.coo_matrix((np.ones(len(new_edge)), ([x[0] for x in new_edge], [x[1] for x in new_edge])),
                        shape=(len(samples), len(samples)), dtype=np.float32)
    adj_list_single = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    return adj_list_single


def normalize1(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def normalize2(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -0.5).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)

    rowsum0 = np.array(mx.sum(0))
    r_inv0 = np.power(rowsum0, -1).flatten()
    r_inv0[np.isinf(r_inv0)] = 0.
    r_mat_inv0 = sp.diags(r_inv0)

    mx = r_mat_inv.dot(mx).dot(r_mat_inv0).dot(mx.transpose()).dot(r_mat_inv)
    return mx


def DAD(matrix):
    matrix = np.array(matrix)
    D = np.diag(np.sum(matrix, axis=1) ** (-0.5))
    D[np.isinf(D)] = 0
    matrix_norm = np.dot(np.dot(D, matrix), D)
    return torch.Tensor(matrix_norm)


def get_adj(edges, node_number):
    binary_edge = []
    for i in range(len(edges)):
        edge = edges[i]
        combs = list(combinations(edge, 2))
        for comb in combs:
            binary_edge.append(list(comb))
        binary_edge = [list(t) for t in set(tuple(_) for _ in binary_edge)]
    adj = sp.coo_matrix((np.ones(len(binary_edge)), ([x[0] for x in binary_edge], [x[1] for x in binary_edge])),
                        shape=(node_number, node_number), dtype=np.float32)
    adj_list_single = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    # final_adj = normalize(adj_list_single + sp.eye(adj_list_single.shape[0]))
    return adj_list_single #sparse_mx_to_torch_sparse_tensor(final_adj)


def normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -0.5).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx).dot(r_mat_inv)
    return mx


# 二阶关系的拉普拉斯矩阵
def cir_edge(data_matrix):
    adj_self_matrix = data_matrix + sp.eye(data_matrix.shape[0])
    return adj_self_matrix


def lap(matrix):
    degree_vector = np.sum(matrix, axis=1)
    degree_matrix = np.diag(degree_vector)
    lap_matrix = degree_matrix - matrix
    return torch.tensor(lap_matrix)


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def delete_circle(ratio, adj, pos, neg):
    with_raw_train = []
    neg_with_raw_train = []
    for i in range(len(pos)):
        adj_ab = 0
        edge_number_diff = len(pos[i]) * (len(pos[i]) - 1) / 2
        for j in range(len(pos[i])):
            for k in range(j + 1, len(pos[i])):
                adj_ab = adj_ab + adj[int(pos[i][j]), int(pos[i][k])]
        if adj_ab != edge_number_diff:
            with_raw_train.append(i)
            for k1 in range(ratio):
                neg_with_raw_train.append(i * ratio + k1)
    final_pos = choose_pos2(with_raw_train, pos)
    final_neg = choose_pos2(neg_with_raw_train, neg)
    return final_pos, final_neg


def get_n_hop_nodes(adj_matrix, hyperedge_index, n, node_set, in_nodes):
    new_edges = set()
    for node in in_nodes:
        new_edges.update(np.nonzero(adj_matrix[node])[0])
    hyper = new_edges - {hyperedge_index}         # 超边ID

    new_in_nodes = set()
    for edge in hyper:
        new_in_nodes.update(np.nonzero(adj_matrix[:, edge])[0])
    new_in_nodes = new_in_nodes - node_set

    return new_in_nodes


def get_new_incidence(H):
    H = H.toarray()
    edges = []
    for i in range(H.shape[1]):
        in_nodes = set(np.nonzero(H[:, i])[0])  # 超边内的节点
        node_edge = [in_nodes]
        node_set = in_nodes
        for j in range(1, 3):  # 获取1到2跳超边中的节点
            in_nodes = get_n_hop_nodes(H, i, j, node_set, in_nodes)
            if len(in_nodes) == 0:
                break
            node_edge.append(in_nodes)
            node_set = node_set.union(in_nodes)
            if len(node_set) == H.shape[0]:
                break
        edges.append(node_edge)
    return edges


def add_new_edges(new_edge, node_number):
    row = []
    colum = []
    value = []
    for i in range(len(new_edge)):
        edge = new_edge[i]
        v = 1
        for j in range(len(edge)):
            temp = list(list(edge)[j])
            for y in range(len(temp)):
                row.append(temp[y])
                colum.append(i)
                value.append(v)
            v = v / 2
    incidence_matrix = sp.csc_matrix((value, (row, colum)), shape=(node_number, len(new_edge)), dtype=np.float32)
    return incidence_matrix