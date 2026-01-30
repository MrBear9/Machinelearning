# 基础数据处理库
import numpy as np
import pandas as pd

# 机器学习模型与评估工具
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 可视化工具
import matplotlib.pyplot as plt
from graphviz import Source
import os

plt.rcParams['font.sans-serif'] = ['SimHei'] # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False # 正常显示负号

# 确保实验可复现性
import random

random.seed(42)
np.random.seed(42)


def load_and_preprocess_data():
    """
    加载乳腺癌数据集并进行预处理

    返回:
        X_train, X_test, y_train, y_test: 划分后的训练集和测试集
    """
    # 从sklearn直接加载UCI乳腺癌数据集
    cancer = load_breast_cancer()
    X = cancer.data  # 特征矩阵 (569, 30)
    y = cancer.target  # 标签向量 (569,)，0表示恶性，1表示良性

    # 数据集划分：70%训练集，30%测试集，固定随机种子确保可复现性
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"数据集加载完成 - 特征数: {X.shape[1]}, 训练样本数: {X_train.shape[0]}, 测试样本数: {X_test.shape[0]}")
    print(
        f"类别分布 - 训练集: 良性{sum(y_train)}, 恶性{len(y_train) - sum(y_train)}; 测试集: 良性{sum(y_test)}, 恶性{len(y_test) - sum(y_test)}")

    return X_train, X_test, y_train, y_test


def train_baseline_model(X_train, y_train):
    """
    训练未剪枝的决策树模型（对照组）

    参数:
        X_train: 训练特征
        y_train: 训练标签

    返回:
        baseline_model: 未剪枝的决策树模型
    """
    baseline_model = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=0.0  # 禁用后剪枝
    )
    baseline_model.fit(X_train, y_train)
    return baseline_model


def train_prepruned_model(X_train, y_train):
    """
    使用网格搜索训练预剪枝决策树模型

    参数:
        X_train: 训练特征
        y_train: 训练标签

    返回:
        best_prepruned: 最优预剪枝模型
        prepruned_results: 网格搜索结果
    """
    # 定义预剪枝参数网格
    param_grid = {
        'max_depth': [2, 3, 4],  # 实验设计中的树深度参数
        'min_samples_split': [2, 5, 10]  # 最小分裂样本数参数
    }

    # 初始化决策树模型
    dt = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=0.0  # 禁用后剪枝
    )

    # 网格搜索结合5折交叉验证
    grid_search = GridSearchCV(
        estimator=dt,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1  # 使用所有可用CPU核心
    )

    grid_search.fit(X_train, y_train)

    print(f"预剪枝最优参数: {grid_search.best_params_}")
    print(f"预剪枝交叉验证最优准确率: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.cv_results_


def train_postpruned_model(X_train, y_train):
    """
    训练后剪枝决策树模型（代价复杂度剪枝）

    参数:
        X_train: 训练特征
        y_train: 训练标签

    返回:
        best_postpruned: 最优后剪枝模型
        ccp_path: 剪枝路径
    """
    # 首先训练完全生长的决策树
    full_tree = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=0.0
    )
    full_tree.fit(X_train, y_train)

    # 计算剪枝路径
    path = full_tree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas

    # 从剪枝路径中筛选实验设计中的ccp_alpha值
    selected_alphas = [0.01, 0.05, 0.1]

    # 存储不同alpha值对应的模型和交叉验证分数
    cv_scores = []
    models = []

    # 对每个alpha值进行交叉验证
    for alpha in selected_alphas:
        dt = DecisionTreeClassifier(
            random_state=42,
            ccp_alpha=alpha
        )
        scores = cross_val_score(dt, X_train, y_train, cv=5)
        cv_scores.append(np.mean(scores))
        models.append(dt.fit(X_train, y_train))

    # 选择最优alpha值对应的模型
    best_idx = np.argmax(cv_scores)
    best_alpha = selected_alphas[best_idx]
    best_postpruned = models[best_idx]

    print(f"后剪枝最优alpha值: {best_alpha}")
    print(f"后剪枝交叉验证最优准确率: {cv_scores[best_idx]:.4f}")

    return best_postpruned, path


def evaluate_model(model, X, y, model_name):
    """
    评估模型性能并返回关键指标

    参数:
        model: 待评估模型
        X: 特征数据
        y: 真实标签
        model_name: 模型名称（用于输出）

    返回:
        metrics: 包含评估指标的字典
    """
    y_pred = model.predict(X)

    # 计算核心评估指标
    accuracy = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    tree_depth = model.get_depth()
    leaf_nodes = model.get_n_leaves()

    # 打印评估结果
    print(f"\n{model_name} 评估结果:")
    print(f"准确率: {accuracy:.4f}")
    print(f"F1分数: {f1:.4f}")
    print(f"树深度: {tree_depth}")
    print(f"叶节点数: {leaf_nodes}")
    print("混淆矩阵:")
    print(confusion_matrix(y, y_pred))

    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'f1_score': f1,
        'tree_depth': tree_depth,
        'leaf_nodes': leaf_nodes
    }


def visualize_decision_tree(model, model_name, feature_names=None, class_names=None, max_depth=None):
    """
    可视化决策树模型

    参数:
        model: 决策树模型
        model_name: 模型名称
        feature_names: 特征名称列表
        class_names: 类别名称列表
        max_depth: 最大可视化深度（None表示显示全部）
    """
    # 如果未提供特征名，使用默认占位符
    if feature_names is None:
        cancer = load_breast_cancer()
        feature_names = cancer.feature_names
    if class_names is None:
        cancer = load_breast_cancer()
        class_names = cancer.target_names

    # 创建输出目录
    output_dir = "decision_tree_visualizations"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 方法1: 使用matplotlib绘制决策树
    print(f"\n正在生成 {model_name} 的决策树可视化...")

    plt.figure(figsize=(20, 10))
    plot_tree(model,
              feature_names=feature_names,
              class_names=class_names,
              filled=True,
              rounded=True,
              fontsize=10,
              max_depth=max_depth)
    plt.title(f"{model_name} 决策树 (深度限制: {max_depth if max_depth else '无'})", fontsize=16)

    # 保存图像
    filename = f"{output_dir}/{model_name.replace(' ', '_').replace('（', '_').replace('）', '_')}_matplotlib.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Matplotlib图像已保存: {filename}")

    # 显示图像
    plt.show()

    # 方法2: 导出Graphviz格式（更详细，可用于进一步处理）
    try:
        dot_data = export_graphviz(model,
                                   out_file=None,
                                   feature_names=feature_names,
                                   class_names=class_names,
                                   filled=True,
                                   rounded=True,
                                   special_characters=True)

        # 保存为PDF格式（可缩放，更清晰）
        dot_filename = f"{output_dir}/{model_name.replace(' ', '_').replace('（', '_').replace('）', '_')}.pdf"
        graph = Source(dot_data)
        graph.render(filename=dot_filename.replace('.pdf', ''), format='pdf', cleanup=True)
        print(f"Graphviz PDF已保存: {dot_filename}")

        # 同时保存为DOT格式（文本格式，可用于其他可视化工具）
        dot_text_filename = f"{output_dir}/{model_name.replace(' ', '_').replace('（', '_').replace('）', '_')}.dot"
        with open(dot_text_filename, 'w') as f:
            f.write(dot_data)
        print(f"DOT文本格式已保存: {dot_text_filename}")

        print(f"提示: 可以使用Graphviz工具打开 .dot 文件进行更高级的可视化定制")

    except Exception as e:
        print(f"Graphviz导出失败: {e}")
        print("请确保已安装Graphviz: https://graphviz.org/download/")
        print("对于Anaconda用户，可以运行: conda install python-graphviz")


def compare_tree_complexities(models_info):
    """
    比较不同模型的树复杂度

    参数:
        models_info: 包含模型名称和模型的字典列表
    """
    print("\n===== 决策树复杂度对比 =====")

    complexities = []
    for info in models_info:
        model = info['model']
        name = info['name']

        depth = model.get_depth()
        leaves = model.get_n_leaves()
        params = model.get_params()

        complexities.append({
            '模型': name,
            '深度': depth,
            '叶节点数': leaves,
            'max_depth': params.get('max_depth', '无限制'),
            'min_samples_split': params.get('min_samples_split', 2),
            'ccp_alpha': params.get('ccp_alpha', 0.0)
        })

    # 创建对比表格
    df_complexity = pd.DataFrame(complexities)
    print(df_complexity.to_string(index=False))

    # 可视化复杂度对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 深度对比
    names = [c['模型'] for c in complexities]
    depths = [c['深度'] for c in complexities]
    axes[0].bar(names, depths, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[0].set_title('决策树深度对比')
    axes[0].set_ylabel('深度')
    axes[0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(depths):
        axes[0].text(i, v + 0.1, str(v), ha='center')

    # 叶节点数对比
    leaves = [c['叶节点数'] for c in complexities]
    axes[1].bar(names, leaves, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[1].set_title('决策树叶节点数对比')
    axes[1].set_ylabel('叶节点数')
    axes[1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(leaves):
        axes[1].text(i, v + 0.5, str(v), ha='center')

    plt.tight_layout()
    plt.savefig('decision_tree_visualizations/tree_complexity_comparison.png', dpi=150)
    plt.show()

    return df_complexity


def compare_models(metrics_list, baseline_train_acc):
    """
    对比不同模型的性能指标

    参数:
        metrics_list: 包含各模型评估指标的列表
        baseline_train_acc: 未剪枝模型的训练准确率
    """
    print("\n===== 模型性能对比 =====")
    # 创建对比表格
    df = pd.DataFrame(metrics_list)
    # 按准确率排序
    df = df.sort_values('accuracy', ascending=False)
    # 格式化输出
    print(df.to_string(index=False, float_format='%.4f'))

    # 分析关键发现
    best_accuracy_model = df.iloc[0]['model_name']
    best_complexity_model = df.loc[df['accuracy'] > df['accuracy'].max() * 0.95].sort_values('leaf_nodes').iloc[0][
        'model_name']

    # 获取未剪枝模型的测试准确率（应该是列表中的第一个，但为了安全起见，按名称查找）
    baseline_test_acc = None
    for metric in metrics_list:
        if "未剪枝模型" in metric['model_name'] and "测试集" in metric['model_name']:
            baseline_test_acc = metric['accuracy']
            break

    if baseline_test_acc is not None:
        print(f"\n关键发现:")
        print(f"1. 最高准确率模型: {best_accuracy_model} ({df.iloc[0]['accuracy']:.4f})")
        print(
            f"2. 高效平衡模型: {best_complexity_model} (准确率: {df.loc[df['model_name'] == best_complexity_model, 'accuracy'].values[0]:.4f}, 叶节点数: {df.loc[df['model_name'] == best_complexity_model, 'leaf_nodes'].values[0]})")
        print(f"3. 未剪枝模型过拟合程度: 训练准确率 - 测试准确率 = {(baseline_train_acc - baseline_test_acc):.4f}")
    else:
        print("\n警告: 未找到未剪枝模型的测试准确率")


def main():
    """主函数，执行完整实验流程"""
    print("===== 决策树预剪枝与后剪枝实验 =====")

    # 1. 数据加载与预处理
    print("\n----- 数据加载与预处理 -----")
    X_train, X_test, y_train, y_test = load_and_preprocess_data()

    # 加载特征名称和类别名称用于可视化
    cancer = load_breast_cancer()
    feature_names = cancer.feature_names
    class_names = cancer.target_names

    # 2. 模型训练
    print("\n----- 模型训练 -----")

    # 2.1 训练未剪枝模型（对照组）
    print("\n训练未剪枝模型...")
    baseline_model = train_baseline_model(X_train, y_train)

    # 2.2 训练预剪枝模型
    print("\n训练预剪枝模型...")
    prepruned_model, _ = train_prepruned_model(X_train, y_train)

    # 2.3 训练后剪枝模型
    print("\n训练后剪枝模型...")
    postpruned_model, _ = train_postpruned_model(X_train, y_train)

    # 3. 模型评估
    print("\n----- 模型评估 -----")

    # 3.1 评估未剪枝模型
    baseline_train_metrics = evaluate_model(baseline_model, X_train, y_train, "未剪枝模型（训练集）")
    baseline_train_acc = baseline_train_metrics['accuracy']
    baseline_test_metrics = evaluate_model(baseline_model, X_test, y_test, "未剪枝模型（测试集）")

    # 3.2 评估预剪枝模型
    prepruned_train_metrics = evaluate_model(prepruned_model, X_train, y_train, "预剪枝模型（训练集）")
    prepruned_test_metrics = evaluate_model(prepruned_model, X_test, y_test, "预剪枝模型（测试集）")

    # 3.3 评估后剪枝模型
    postpruned_train_metrics = evaluate_model(postpruned_model, X_train, y_train, "后剪枝模型（训练集）")
    postpruned_test_metrics = evaluate_model(postpruned_model, X_test, y_test, "后剪枝模型（测试集）")

    # 4. 决策树可视化
    print("\n----- 决策树可视化 -----")

    # 由于未剪枝的决策树可能非常深，我们可以限制可视化深度以便查看
    print("\n可视化未剪枝决策树（深度限制为4层）...")
    visualize_decision_tree(baseline_model, "未剪枝决策树", feature_names, class_names, max_depth=4)

    print("\n可视化预剪枝决策树...")
    visualize_decision_tree(prepruned_model, "预剪枝决策树", feature_names, class_names, max_depth=None)

    print("\n可视化后剪枝决策树...")
    visualize_decision_tree(postpruned_model, "后剪枝决策树", feature_names, class_names, max_depth=None)

    # 5. 复杂度对比
    print("\n----- 决策树复杂度分析 -----")
    models_info = [
        {'model': baseline_model, 'name': '未剪枝模型'},
        {'model': prepruned_model, 'name': '预剪枝模型'},
        {'model': postpruned_model, 'name': '后剪枝模型'}
    ]
    compare_tree_complexities(models_info)

    # 6. 模型对比与结果分析
    print("\n----- 结果分析 -----")
    test_metrics = [
        baseline_test_metrics,
        prepruned_test_metrics,
        postpruned_test_metrics
    ]
    compare_models(test_metrics, baseline_train_acc)

    print("\n===== 实验完成 =====")
    print("\n可视化文件保存在 'decision_tree_visualizations' 目录中:")
    print("1. .png 文件: 使用Matplotlib生成的图像")
    print("2. .pdf 文件: 使用Graphviz生成的高质量可缩放图像")
    print("3. .dot 文件: Graphviz文本格式，可用于进一步定制")


# 执行主函数
if __name__ == "__main__":
    main()