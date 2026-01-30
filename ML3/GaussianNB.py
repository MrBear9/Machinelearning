# 1. 导入必要的库
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 启用Agg后端，无界面，仅保存图片
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import math
import warnings

warnings.filterwarnings('ignore')

# 创建保存图片的目录
results_dir = "Custom_Results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
    print(f"已创建目录: {results_dir}")
else:
    print(f"目录已存在: {results_dir}")

# 设置中文字体和图形样式
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# sns.set_style("whitegrid")


# 2. 自定义高斯朴素贝叶斯分类器实现
class CustomGaussianNB:
    """
    自定义高斯朴素贝叶斯分类器
    核心原理：
        高斯分布假设：每个特征在每个类别下都服从高斯分布
        朴素假设：特征之间相互独立
        贝叶斯定理：P(y|X) = P(X|y) * P(y) / P(X)
    主要步骤：
    1. fit: 计算每个类别的先验概率、均值和方差
    2. predict: 对每个样本计算后验概率，选择最大概率的类别
    3. predict_proba: 返回每个类别的预测概率
    """

    def __init__(self, var_smoothing=1e-9):
        """
        初始化高斯朴素贝叶斯分类器

        参数:
        var_smoothing: 方差平滑项，防止方差为0的情况
        """
        self.var_smoothing = var_smoothing
        self.classes_ = None  # 类别标签
        self.class_prior_ = None  # 先验概率
        self.theta_ = None  # 均值矩阵 (n_classes, n_features)
        self.sigma_ = None  # 方差矩阵 (n_classes, n_features)

    def fit(self, X, y):
        """
        训练高斯朴素贝叶斯模型

        参数:
        X: 特征矩阵 (n_samples, n_features)
        y: 目标标签 (n_samples,)
        """
        # 获取类别信息
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        # 初始化存储矩阵
        self.theta_ = np.zeros((n_classes, n_features))  # 均值
        self.sigma_ = np.zeros((n_classes, n_features))  # 方差
        self.class_prior_ = np.zeros(n_classes)  # 先验概率

        # 对每个类别进行计算
        for i, c in enumerate(self.classes_):
            # 获取属于当前类别的样本
            X_c = X[y == c]

            # 计算先验概率: P(y=c)
            self.class_prior_[i] = len(X_c) / len(X)

            # 计算每个特征的均值和方差
            self.theta_[i, :] = np.mean(X_c, axis=0)
            self.sigma_[i, :] = np.var(X_c, axis=0)

            # 添加方差平滑项，防止方差为0
            self.sigma_[i, :] += self.var_smoothing

        return self

    def _gaussian_pdf(self, x, mean, var):
        """
        计算高斯概率密度函数

        参数:
        x: 特征值
        mean: 均值
        var: 方差

        返回:
        高斯概率密度值
        """
        # 高斯概率密度公式: (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))
        # 使用对数形式避免数值下溢
        exponent = -0.5 * ((x - mean) ** 2) / var
        # 对数形式: -0.5*log(2π) - 0.5*log(σ²) - (x-μ)²/(2σ²)
        return exponent - 0.5 * np.log(2 * np.pi) - 0.5 * np.log(var)

    def _joint_log_likelihood(self, X):
        """
        计算联合对数似然: log(P(X|y)) + log(P(y))

        参数:
        X: 特征矩阵 (n_samples, n_features)

        返回:
        联合对数似然矩阵 (n_samples, n_classes)
        """
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        # 初始化对数似然矩阵
        log_likelihood = np.zeros((n_samples, n_classes))

        # 对每个类别和每个特征计算对数似然
        for i in range(n_classes):
            # 先验概率的对数: log(P(y=c))
            log_prior = np.log(self.class_prior_[i])

            # 对每个样本
            for j in range(n_samples):
                # 对每个特征
                log_feature_likelihood = 0
                for k in range(X.shape[1]):
                    # 计算高斯概率密度的对数
                    log_feature_likelihood += self._gaussian_pdf(
                        X[j, k], self.theta_[i, k], self.sigma_[i, k]
                    )

                # 联合对数似然: log(P(X|y)) + log(P(y))
                log_likelihood[j, i] = log_feature_likelihood + log_prior

        return log_likelihood

    def predict_proba(self, X):
        """
        预测每个类别的概率

        参数:
        X: 特征矩阵 (n_samples, n_features)

        返回:
        概率矩阵 (n_samples, n_classes)
        """
        # 获取联合对数似然
        log_likelihood = self._joint_log_likelihood(X)

        # 将对数似然转换为概率
        # 为避免数值溢出，减去每行的最大值
        log_likelihood_max = np.max(log_likelihood, axis=1, keepdims=True)
        log_likelihood_shifted = log_likelihood - log_likelihood_max

        # 使用指数函数和归一化得到概率
        exp_log_likelihood = np.exp(log_likelihood_shifted)
        proba = exp_log_likelihood / np.sum(exp_log_likelihood, axis=1, keepdims=True)

        return proba

    def predict(self, X):
        """
        预测类别标签

        参数:
        X: 特征矩阵 (n_samples, n_features)

        返回:
        预测的类别标签 (n_samples,)
        """
        # 获取联合对数似然
        log_likelihood = self._joint_log_likelihood(X)

        # 选择最大对数似然对应的类别
        return self.classes_[np.argmax(log_likelihood, axis=1)]

    def get_params(self):
        """
        获取模型参数

        返回:
        包含模型参数的字典
        """
        return {
            'classes': self.classes_,
            'class_prior': self.class_prior_,
            'theta': self.theta_,
            'sigma': self.sigma_,
            'var_smoothing': self.var_smoothing
        }

    def visualize_parameters(self, feature_names, class_names):
        """
        可视化模型参数

        参数:
        feature_names: 特征名称列表
        class_names: 类别名称列表
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('自定义高斯朴素贝叶斯模型参数可视化', fontsize=16)

        # 1. 先验概率条形图
        ax1 = axes[0, 0]
        bars1 = ax1.bar(class_names, self.class_prior_, alpha=0.7, color=['red', 'green', 'blue'])
        ax1.set_xlabel('类别', fontsize=12)
        ax1.set_ylabel('先验概率', fontsize=12)
        ax1.set_title('类别先验概率', fontsize=14)
        ax1.grid(True, linestyle='--', alpha=0.3, axis='y')
        for bar, val in zip(bars1, self.class_prior_):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                     f'{val:.3f}', ha='center', va='bottom')

        # 2. 均值热图
        ax2 = axes[0, 1]
        im2 = ax2.imshow(self.theta_, aspect='auto', cmap='viridis')
        ax2.set_xlabel('特征', fontsize=12)
        ax2.set_ylabel('类别', fontsize=12)
        ax2.set_title('各类别特征均值', fontsize=14)
        ax2.set_xticks(np.arange(len(feature_names)))
        ax2.set_xticklabels(feature_names, rotation=45, ha='right')
        ax2.set_yticks(np.arange(len(class_names)))
        ax2.set_yticklabels(class_names)

        # 添加颜色条
        plt.colorbar(im2, ax=ax2, shrink=0.8)

        # 在热图中添加数值
        for i in range(len(class_names)):
            for j in range(len(feature_names)):
                ax2.text(j, i, f'{self.theta_[i, j]:.2f}',
                         ha="center", va="center", color="white")

        # 3. 方差热图
        ax3 = axes[1, 0]
        im3 = ax3.imshow(self.sigma_, aspect='auto', cmap='plasma')
        ax3.set_xlabel('特征', fontsize=12)
        ax3.set_ylabel('类别', fontsize=12)
        ax3.set_title('各类别特征方差', fontsize=14)
        ax3.set_xticks(np.arange(len(feature_names)))
        ax3.set_xticklabels(feature_names, rotation=45, ha='right')
        ax3.set_yticks(np.arange(len(class_names)))
        ax3.set_yticklabels(class_names)

        # 添加颜色条
        plt.colorbar(im3, ax=ax3, shrink=0.8)

        # 在热图中添加数值
        for i in range(len(class_names)):
            for j in range(len(feature_names)):
                ax3.text(j, i, f'{self.sigma_[i, j]:.3f}',
                         ha="center", va="center", color="white")

        # 4. 标准差条形图（每个类别的平均标准差）
        ax4 = axes[1, 1]
        avg_std = np.sqrt(np.mean(self.sigma_, axis=1))
        bars4 = ax4.bar(class_names, avg_std, alpha=0.7, color=['red', 'green', 'blue'])
        ax4.set_xlabel('类别', fontsize=12)
        ax4.set_ylabel('平均标准差', fontsize=12)
        ax4.set_title('各类别平均标准差', fontsize=14)
        ax4.grid(True, linestyle='--', alpha=0.3, axis='y')
        for bar, val in zip(bars4, avg_std):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                     f'{val:.3f}', ha='center', va='bottom')

        plt.tight_layout()

        # 保存参数可视化图
        params_path = os.path.join(results_dir, "1_模型参数可视化.png")
        plt.savefig(params_path, dpi=300, bbox_inches='tight')
        print(f"已保存: {params_path}")
        plt.show()


# 3. 加载鸢尾花数据集
iris = datasets.load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names
feature_names = iris.feature_names

print("=" * 60)
print("鸢尾花数据集概览")
print("=" * 60)
print(f"特征矩阵形状: {X.shape}")
print(f"目标标签形状: {y.shape}")
print(f"特征名称: {feature_names}")
print(f"类别名称: {target_names}")

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n" + "=" * 60)
print("数据集划分结果")
print("=" * 60)
print(f"训练集样本数: {X_train.shape[0]} ({X_train.shape[0] / len(X) * 100:.1f}%)")
print(f"测试集样本数: {X_test.shape[0]} ({X_test.shape[0] / len(X) * 100:.1f}%)")

# 5. 使用自定义高斯朴素贝叶斯模型进行训练
print("\n" + "=" * 60)
print("自定义高斯朴素贝叶斯模型训练")
print("=" * 60)

# 创建并训练自定义模型
custom_nb = CustomGaussianNB(var_smoothing=1e-9)
custom_nb.fit(X_train, y_train)
print("模型训练完成！")

# 获取模型参数
params = custom_nb.get_params()
print(f"\n模型参数摘要:")
print(f"类别标签: {params['classes']}")
print(f"先验概率: {params['class_prior']}")
print(f"均值矩阵形状: {params['theta'].shape}")
print(f"方差矩阵形状: {params['sigma'].shape}")

# 6. 可视化模型参数
custom_nb.visualize_parameters(feature_names, target_names)

# 7. 模型预测与评估
y_pred = custom_nb.predict(X_test)
y_pred_proba = custom_nb.predict_proba(X_test)

# 计算准确率
accuracy = accuracy_score(y_test, y_pred)
print("\n" + "=" * 60)
print("自定义模型性能评估")
print("=" * 60)
print(f"测试集准确率: {accuracy:.3f}")

# 8. 可视化分类结果
# 8.1 混淆矩阵
cm = confusion_matrix(y_test, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('自定义高斯朴素贝叶斯分类结果', fontsize=16)

# 混淆矩阵热图
ax1 = axes[0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names, ax=ax1)
ax1.set_xlabel('预测类别', fontsize=12)
ax1.set_ylabel('真实类别', fontsize=12)
ax1.set_title('混淆矩阵热图', fontsize=14)

# 分类报告展示
ax2 = axes[1]
report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

metrics = ['precision', 'recall', 'f1-score']
class_data = {name: [report[name][metric] for metric in metrics] for name in target_names}
x = np.arange(len(metrics))
width = 0.25

for idx, (name, values) in enumerate(class_data.items()):
    offset = width * (idx - 1)
    bars = ax2.bar(x + offset, values, width, label=name, alpha=0.8)
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                 f'{value:.2f}', ha='center', va='bottom', fontsize=9)

ax2.set_xlabel('评估指标', fontsize=12)
ax2.set_ylabel('分数', fontsize=12)
ax2.set_title('各类别分类性能', fontsize=14)
ax2.set_xticks(x)
ax2.set_xticklabels(metrics)
ax2.legend()
ax2.set_ylim(0, 1.1)
ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

plt.tight_layout()

# 保存分类结果图
classification_path = os.path.join(results_dir, "2_分类结果可视化.png")
plt.savefig(classification_path, dpi=300, bbox_inches='tight')
print(f"已保存: {classification_path}")
plt.show()

# 8.2 预测概率分布可视化
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('自定义模型预测概率分析', fontsize=16)

colors = ['red', 'green', 'blue']

# 绘制每个测试样本的预测概率
for i, (true_class, color) in enumerate(zip(target_names, colors)):
    # 获取真实类别为i的测试样本
    mask = y_test == i
    samples_proba = y_pred_proba[mask]

    # 子图1: 各类别预测概率分布
    ax1 = axes[0, i]
    for j in range(3):
        prob_values = samples_proba[:, j]
        ax1.hist(prob_values, bins=15, alpha=0.5, color=colors[j],
                 label=target_names[j], edgecolor='black')

    ax1.set_xlabel('预测概率', fontsize=10)
    ax1.set_ylabel('样本数', fontsize=10)
    ax1.set_title(f'真实类别: {true_class}的预测概率分布', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 1)
    ax1.grid(True, linestyle='--', alpha=0.3)

    # 子图2: 预测概率散点图
    ax2 = axes[1, i]
    sample_indices = np.arange(len(samples_proba))

    # 绘制每个类别的概率
    for j in range(3):
        ax2.scatter(sample_indices, samples_proba[:, j],
                    color=colors[j], alpha=0.6, s=30, label=target_names[j])

    # 绘制正确预测的边界
    correct_mask = y_pred[mask] == i
    if np.any(correct_mask):
        ax2.scatter(sample_indices[correct_mask], samples_proba[correct_mask, i],
                    color='black', marker='o', s=50, facecolors='none',
                    linewidths=1.5, label='正确预测')

    ax2.set_xlabel('样本索引', fontsize=10)
    ax2.set_ylabel('预测概率', fontsize=10)
    ax2.set_title(f'真实类别: {true_class}的概率分布', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 1.1)
    ax2.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()

# 保存预测概率分析图
proba_analysis_path = os.path.join(results_dir, "3_预测概率分析.png")
plt.savefig(proba_analysis_path, dpi=300, bbox_inches='tight')
print(f"已保存: {proba_analysis_path}")
plt.show()

# 9. 特征重要性分析
# 基于每个特征的方差大小，评估特征对分类的重要性
print("\n" + "=" * 60)
print("特征重要性分析")
print("=" * 60)

# 计算每个特征在所有类别中的平均方差倒数（方差越小，特征越重要）
avg_variance = np.mean(custom_nb.sigma_, axis=0)
feature_importance = 1 / avg_variance  # 方差越小，重要性越高
feature_importance = feature_importance / np.sum(feature_importance)  # 归一化

print("特征重要性（基于方差）：")
for i, (feature, importance) in enumerate(zip(feature_names, feature_importance)):
    print(f"  {feature}: {importance:.4f}")

# 可视化特征重要性
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(feature_names, feature_importance, color='skyblue', alpha=0.8)
ax.set_xlabel('特征重要性分数', fontsize=12)
ax.set_ylabel('特征', fontsize=12)
ax.set_title('基于方差的特征重要性分析', fontsize=14)
ax.grid(True, linestyle='--', alpha=0.3, axis='x')

# 在条形上添加数值
for bar, importance in zip(bars, feature_importance):
    width = bar.get_width()
    ax.text(width + 0.005, bar.get_y() + bar.get_height() / 2.,
            f'{importance:.4f}', ha='left', va='center')

plt.tight_layout()

# 保存特征重要性图
importance_path = os.path.join(results_dir, "4_特征重要性分析.png")
plt.savefig(importance_path, dpi=300, bbox_inches='tight')
print(f"已保存: {importance_path}")
plt.show()

# 10. 自定义高斯概率密度函数可视化
# 展示高斯概率密度函数的计算过程
print("\n" + "=" * 60)
print("高斯概率密度函数计算示例")
print("=" * 60)

# 选择第一个特征和第一个类别作为示例
example_feature_idx = 0
example_class_idx = 0
example_mean = custom_nb.theta_[example_class_idx, example_feature_idx]
example_var = custom_nb.sigma_[example_class_idx, example_feature_idx]

# 生成一些特征值
x_values = np.linspace(example_mean - 3 * np.sqrt(example_var),
                       example_mean + 3 * np.sqrt(example_var), 100)

# 计算概率密度
pdf_values = np.exp(custom_nb._gaussian_pdf(x_values, example_mean, example_var))

# 可视化
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x_values, pdf_values, 'b-', linewidth=2, label='高斯概率密度函数')
ax.axvline(example_mean, color='r', linestyle='--', label=f'均值: {example_mean:.2f}')
ax.fill_between(x_values, pdf_values, alpha=0.3, color='blue')

# 添加一些测试样本点
example_samples = X_test[:5, example_feature_idx]
for i, sample in enumerate(example_samples):
    sample_pdf = np.exp(custom_nb._gaussian_pdf(sample, example_mean, example_var))
    ax.scatter(sample, sample_pdf, color='green', s=100, zorder=5)
    ax.annotate(f'样本{i + 1}', (sample, sample_pdf),
                xytext=(10, 10), textcoords='offset points')

ax.set_xlabel(f'特征值 ({feature_names[example_feature_idx]})', fontsize=12)
ax.set_ylabel('概率密度', fontsize=12)
ax.set_title(
    f'高斯概率密度函数示例\n类别: {target_names[example_class_idx]}, 特征: {feature_names[example_feature_idx]}',
    fontsize=14)
ax.legend()
ax.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()

# 保存高斯函数可视化图
gaussian_path = os.path.join(results_dir, "5_高斯概率密度函数示例.png")
plt.savefig(gaussian_path, dpi=300, bbox_inches='tight')
print(f"已保存: {gaussian_path}")
plt.show()

# 11. 与scikit-learn的GaussianNB对比（可选）
from sklearn.naive_bayes import GaussianNB as SKGaussianNB

print("\n" + "=" * 60)
print("与scikit-learn GaussianNB对比")
print("=" * 60)

# 使用scikit-learn的GaussianNB
sk_nb = SKGaussianNB(var_smoothing=1e-9)
sk_nb.fit(X_train, y_train)
sk_y_pred = sk_nb.predict(X_test)
sk_accuracy = accuracy_score(y_test, sk_y_pred)

print(f"自定义模型准确率: {accuracy:.4f}")
print(f"Scikit-learn模型准确率: {sk_accuracy:.4f}")
print(f"准确率差异: {abs(accuracy - sk_accuracy):.6f}")

# 可视化对比
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('自定义模型与Scikit-learn模型对比', fontsize=16)

# 准确率对比
ax1 = axes[0]
models = ['自定义GaussianNB', 'Scikit-learn GaussianNB']
accuracies = [accuracy, sk_accuracy]
colors = ['skyblue', 'lightcoral']

bars = ax1.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black')
ax1.set_xlabel('模型', fontsize=12)
ax1.set_ylabel('准确率', fontsize=12)
ax1.set_title('模型准确率对比', fontsize=14)
ax1.set_ylim(0, 1.1)
ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
             f'{acc:.4f}', ha='center', va='bottom')

# 预测结果对比
ax2 = axes[1]
# 找出预测不一致的样本
disagreement_mask = y_pred != sk_y_pred
n_disagreements = np.sum(disagreement_mask)

if n_disagreements > 0:
    labels = ['一致', '不一致']
    counts = [len(y_pred) - n_disagreements, n_disagreements]
    colors_pie = ['lightgreen', 'lightcoral']
else:
    labels = ['完全一致']
    counts = [len(y_pred)]
    colors_pie = ['lightgreen']

ax2.pie(counts, labels=labels, colors=colors_pie, autopct='%1.1f%%',
        startangle=90, shadow=True)
ax2.set_title('预测结果一致性', fontsize=14)

plt.tight_layout()

# 保存对比图
comparison_path = os.path.join(results_dir, "6_模型对比.png")
plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
print(f"已保存: {comparison_path}")
plt.show()

print("\n" + "=" * 60)
print("自定义高斯朴素贝叶斯实现完成！")
print("=" * 60)
print(f"所有结果已保存到 '{results_dir}' 目录")
print(f"生成的文件:")
for i, file in enumerate(sorted(os.listdir(results_dir)), 1):
    print(f"  {i}. {file}")