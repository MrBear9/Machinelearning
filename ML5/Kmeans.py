"""
实验五 聚类实验
主要内容描述：
1. 使用公开的鸢尾花(Iris)数据集，该数据集包含150个样本，每个样本有4个特征
   （花萼长度、花萼宽度、花瓣长度、花瓣宽度）和1个目标类别
2. 应用K-means聚类算法对数据进行聚类分析，将数据分为3个簇
3. 使用PCA降维技术将4维数据可视化到2维平面
4. 评估聚类效果，比较聚类结果与实际分类标签的匹配程度
5. 展示聚类结果的可视化图和分析指标
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 启用Agg后端，无界面，仅保存图片
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, confusion_matrix
import warnings


# 设置中文字体和图形样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载数据集
print("=" * 60)
print("实验五：聚类算法实验")
print("=" * 60)
print("\n1. 加载数据集...")

# 加载鸢尾花数据集
iris = datasets.load_iris()
X = iris.data  # 特征数据
y = iris.target  # 实际标签
feature_names = iris.feature_names  # 特征名称
target_names = iris.target_names  # 类别名称

print(f"数据集形状: {X.shape}")
print(f"特征名称: {feature_names}")
print(f"目标类别: {target_names}")
print(f"样本数量: {len(X)}")
print(f"特征数量: {X.shape[1]}")

# 2. 数据预处理
print("\n2. 数据预处理（标准化）...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. 应用K-means聚类算法
print("\n3. 应用K-means聚类算法...")
# 由于我们知道鸢尾花有3个类别，所以设置n_clusters=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)
y_pred = kmeans.labels_

# 4. 评估聚类效果
print("\n4. 评估聚类效果...")
# 轮廓系数（Silhouette Score）
silhouette_avg = silhouette_score(X_scaled, y_pred)
print(f"轮廓系数: {silhouette_avg:.4f}")

# 调整兰德指数（Adjusted Rand Index）
ari = adjusted_rand_score(y, y_pred)
print(f"调整兰德指数: {ari:.4f}")

# 由于聚类是无监督学习，标签可能不对应，需要重新映射标签以匹配真实类别
print("\n聚类结果统计:")
for i in range(3):
    print(f"  簇 {i}: {np.sum(y_pred == i)} 个样本")

print("\n实际类别统计:")
for i, name in enumerate(target_names):
    print(f"  {name}: {np.sum(y == i)} 个样本")

# 5. 使用PCA降维进行可视化
print("\n5. 使用PCA降维进行可视化...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"PCA解释方差比: {pca.explained_variance_ratio_}")
print(f"累计解释方差: {sum(pca.explained_variance_ratio_):.4f}")

# 6. 创建可视化图形
print("\n6. 生成可视化结果...")
fig = plt.figure(figsize=(18, 12))

# 6.1 原始数据分布
ax1 = plt.subplot(2, 3, 1)
scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', s=50, alpha=0.8)
ax1.set_xlabel('第一主成分')
ax1.set_ylabel('第二主成分')
ax1.set_title('原始数据分布（实际类别）')
legend1 = ax1.legend(handles=scatter1.legend_elements()[0], labels=target_names.tolist(), title="实际类别")
ax1.add_artist(legend1)

# 6.2 K-means聚类结果
ax2 = plt.subplot(2, 3, 2)
scatter2 = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap='plasma', s=50, alpha=0.8)
ax2.set_xlabel('第一主成分')
ax2.set_ylabel('第二主成分')
ax2.set_title('K-means聚类结果')
# 为聚类结果创建图例
unique_labels = np.unique(y_pred)
legend_labels = [f'簇 {label}' for label in unique_labels]
legend2 = ax2.legend(handles=scatter2.legend_elements()[0], labels=legend_labels, title="聚类标签")
ax2.add_artist(legend2)

# 6.3 聚类中心可视化
ax3 = plt.subplot(2, 3, 3)
scatter3 = ax3.scatter(X_pca[:, 0], X_pca[:, 1], c=y_pred, cmap='plasma', s=50, alpha=0.5)
# 绘制聚类中心（在PCA空间）
centers_pca = pca.transform(kmeans.cluster_centers_)
ax3.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', s=300, alpha=0.8, marker='X', edgecolors='black')
ax3.set_xlabel('第一主成分')
ax3.set_ylabel('第二主成分')
ax3.set_title('聚类中心（红色X标记）')

# 6.4 特征关系散点图（选择两个特征）
ax4 = plt.subplot(2, 3, 4)
# 选择前两个特征
scatter4 = ax4.scatter(X[:, 2], X[:, 3], c=y_pred, cmap='coolwarm', s=50, alpha=0.8)
ax4.set_xlabel(feature_names[2])
ax4.set_ylabel(feature_names[3])
ax4.set_title('花瓣特征与聚类结果')

# 6.5 轮廓系数可视化（简化版）
ax5 = plt.subplot(2, 3, 5)
# 计算每个样本的轮廓系数
from sklearn.metrics import silhouette_samples

sample_silhouette_values = silhouette_samples(X_scaled, y_pred)

# 绘制轮廓系数图
y_lower = 10
for i in range(3):
    # 获取第i个簇的轮廓系数
    ith_cluster_silhouette_values = sample_silhouette_values[y_pred == i]
    ith_cluster_silhouette_values.sort()

    size_cluster_i = ith_cluster_silhouette_values.shape[0]
    y_upper = y_lower + size_cluster_i

    color = plt.cm.plasma(float(i) / 3)
    ax5.fill_betweenx(np.arange(y_lower, y_upper),
                      0, ith_cluster_silhouette_values,
                      facecolor=color, edgecolor=color, alpha=0.7)

    # 标记簇标签
    ax5.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    y_lower = y_upper + 10

ax5.set_xlabel('轮廓系数值')
ax5.set_ylabel('簇标签')
ax5.set_title(f'轮廓系数分析 (平均轮廓系数: {silhouette_avg:.3f})')
ax5.axvline(x=silhouette_avg, color="red", linestyle="--")
ax5.set_yticks([])

# 6.6 评估指标和总结
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
summary_text = f"""
聚类实验总结

数据集: Iris (鸢尾花)
样本数: {len(X)}
特征数: {X.shape[1]}
聚类算法: K-means

评估指标:
- 轮廓系数: {silhouette_avg:.4f}
- 调整兰德指数: {ari:.4f}

聚类结果:
- 簇 0: {np.sum(y_pred == 0)} 个样本
- 簇 1: {np.sum(y_pred == 1)} 个样本
- 簇 2: {np.sum(y_pred == 2)} 个样本

解释:
1. 轮廓系数范围[-1,1]，值越大表示聚类效果越好
2. 调整兰德指数范围[-1,1]，值越大表示与真实标签越一致
3. 本实验将数据分为3个簇，与实际类别数一致
"""
ax6.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('聚类算法分析 - K-means在鸢尾花数据集上的应用', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('聚类实验结果.png', dpi=300, bbox_inches='tight')
print("可视化结果已保存为 '聚类实验结果.png'")

# 7. 显示混淆矩阵（调整标签对应关系）
print("\n7. 分析聚类与真实类别的对应关系...")
# 找出最佳的标签映射
from scipy.optimize import linear_sum_assignment

# 创建混淆矩阵
cm = confusion_matrix(y, y_pred)

# 使用匈牙利算法找到最佳标签映射
row_ind, col_ind = linear_sum_assignment(-cm)

print("聚类标签与实际标签的最佳对应关系:")
for i in range(3):
    print(f"  聚类标签 {col_ind[i]} → 实际标签 {row_ind[i]} ({target_names[row_ind[i]]})")

# 重新映射标签以便比较
y_pred_mapped = np.zeros_like(y_pred)
for i in range(3):
    y_pred_mapped[y_pred == col_ind[i]] = row_ind[i]

# 计算准确率（考虑到标签重映射后）
accuracy = np.mean(y_pred_mapped == y)
print(f"聚类准确率（标签映射后）: {accuracy:.4f}")

# 8. 显示混淆矩阵热图
fig2, ax = plt.subplots(figsize=(8, 6))
cm_mapped = confusion_matrix(y, y_pred_mapped)
sns.heatmap(cm_mapped, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
ax.set_xlabel('预测标签')
ax.set_ylabel('实际标签')
ax.set_title('聚类结果混淆矩阵（标签映射后）')
plt.tight_layout()
plt.savefig('聚类混淆矩阵.png', dpi=300, bbox_inches='tight')
print("混淆矩阵已保存为 '聚类混淆矩阵.png'")

plt.show()

print("\n" + "=" * 60)
print("实验完成！")
print("=" * 60)