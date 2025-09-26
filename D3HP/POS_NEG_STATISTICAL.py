import numpy as np


def pos_neg_discuss(MLP_output, label0, new_raw):
    old_sample_ID = new_raw.reshape(new_raw.shape[0], 1)
    pos_num = np.int(MLP_output.shape[0]/2)
    sort_ID = np.argsort(MLP_output.reshape(new_raw.shape[0]))
    old_pos_ID = old_sample_ID[sort_ID][pos_num:]  #预测为真的样本ID   T
    old_neg_ID = old_sample_ID[sort_ID][0:pos_num]   #预测为假的样本ID   F
    old_pos_true = []
    old_pos_false = []
    old_neg_true = []
    old_neg_false = []
    for i in range(pos_num):
        ID = old_pos_ID[i]
        if label0[ID] == 1:                         # T P
            old_pos_true.append(ID)
        elif label0[ID] == 0:                       # T N
            old_neg_true.append(ID)
        neg_ID = old_neg_ID[i]
        if label0[neg_ID] == 0:                     # F N
            old_neg_false.append(neg_ID)
        elif label0[neg_ID] == 1:                   # F P
            old_pos_false.append(neg_ID)
    return old_pos_true, old_neg_true, old_neg_false, old_pos_false


def compute_pn(adj, high):
    one_edge0 = 0
    one_edge1 = 0
    one_edge2 = 0
    one_edge3 = 0
    # one_edge4 = 0
    # hyperedge = 0
    for j in range(len(high)):
        sample = high[j]
        temp = 0
        for k in range(len(sample)):
            for l in range(k + 1, len(sample)):
                temp = temp + adj[int(sample[k]), int(sample[l])]
        if temp == 0:
            one_edge0 = one_edge0 + 1
        elif temp == 1:
            one_edge1 = one_edge1 + 1
        elif temp == 2:
            one_edge2 = one_edge2 + 1
        elif temp == 3:
            one_edge3 = one_edge3 + 1
        # elif temp > 3:
        #     one_edge4 = one_edge4 + 1
    return one_edge0, one_edge1, one_edge2, one_edge3 #, one_edge4
