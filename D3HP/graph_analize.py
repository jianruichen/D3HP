import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def high_low_corr_graph(high_node, GCN_output):
    all_features = np.concatenate((high_node.detach().cpu().numpy(), GCN_output.detach().cpu().numpy()), axis=1)
    # # 使用PCA进行降维
    # pca = PCA(n_components=2)
    # transformed_features = pca.fit_transform(all_features)

    # 绘制可视化结果
    # plt.figure(figsize=(8, 6))
    # plt.scatter(transformed_features[:100, 0], transformed_features[:100, 1], color='blue',
    #             label='Model 1 Features')
    # plt.scatter(transformed_features[100:, 0], transformed_features[100:, 1], color='red',
    #             label='Model 2 Features')
    # plt.xlabel('Principal Component 1')
    # plt.ylabel('Principal Component 2')
    # plt.title('PCA Visualization of Model Features')
    # plt.legend()
    # plt.show()

    correlation_matrix = pd.DataFrame(all_features).corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.show()