from datetime import datetime
import numpy as np
import random
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from selectionstrategy.quiltstrategy import QuiltStrategy
import torch
import pandas as pd
import os

def load_config(config_path):
    """
    加载 YAML 配置文件。

    :param config_path: 配置文件路径。
    :return: 配置字典。
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def findUniqueElements(list1, list2):
    unique_in_list1 = set(list1) - set(list2)
    unique_in_list2 = set(list2) - set(list1)
    return unique_in_list1, unique_in_list2


def removeLabels(data, labels, remove_labels_list):
    """
    从数据集中删除指定的标签及其对应的数据。

    :param data: 数据数组，形状为 (num_samples, ...)
    :param labels: 标签数组，形状为 (num_samples,)
    :param remove_labels_list: 要移除的标签列表
    :return: 新的数据和标签数组，仅保留未被移除的部分
    """
    # 将标签转换为 NumPy 数组（如果不是的话）
    labels = np.array(labels)

    # 过滤掉需要移除的标签
    mask = ~np.isin(labels, list(remove_labels_list))  # True 表示需要保留，False 表示需要移除
    filtered_data = data[mask]
    filtered_labels = labels[mask]

    return filtered_data, filtered_labels

def compute_metrics(y_true, y_pred, y_prob=None):
    """
    计算分类任务中的多个指标，包括 TPR, TNR, PPV, NPV, FPR, FNR, FDR, AUC 等
    :param y_true: 真实标签
    :param y_pred: 预测标签
    :param y_prob: 每个样本的预测概率（用于计算 AUC）
    :return: 包含多种分类指标的字典
    """
    metrics = {}

    # 计算 accuracy
    metrics['accuracy'] = accuracy_score(y_true, y_pred)

    # 定义不同的 average 方式
    average_types = ['micro', 'macro', 'weighted', None]

    for avg in average_types:
        avg_label = 'none' if avg is None else avg  # 用 'none' 表示没有 average
        metrics[f'precision_{avg_label}'] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        metrics[f'recall_{avg_label}'] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        metrics[f'f1_{avg_label}'] = f1_score(y_true, y_pred, average=avg, zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]  # 类别数量

    # 初始化指标
    TPR = np.zeros(n_classes)
    TNR = np.zeros(n_classes)
    PPV = np.zeros(n_classes)
    NPV = np.zeros(n_classes)
    FPR = np.zeros(n_classes)
    FNR = np.zeros(n_classes)
    FDR = np.zeros(n_classes)

    for i in range(n_classes):
        TP = cm[i, i]  # True Positives
        FN = np.sum(cm[i, :]) - TP  # False Negatives
        FP = np.sum(cm[:, i]) - TP  # False Positives
        TN = np.sum(cm) - (TP + FN + FP)  # True Negatives

        TPR[i] = TP / (TP + FN) if (TP + FN) > 0 else 0
        TNR[i] = TN / (TN + FP) if (TN + FP) > 0 else 0
        PPV[i] = TP / (TP + FP) if (TP + FP) > 0 else 0
        NPV[i] = TN / (TN + FN) if (TN + FN) > 0 else 0
        FPR[i] = FP / (FP + TN) if (FP + TN) > 0 else 0
        FNR[i] = FN / (FN + TP) if (FN + TP) > 0 else 0
        FDR[i] = FP / (TP + FP) if (TP + FP) > 0 else 0

    # 平均指标
    metrics['TPR'] = np.mean(TPR)
    metrics['TNR'] = np.mean(TNR)
    metrics['PPV'] = np.mean(PPV)
    metrics['NPV'] = np.mean(NPV)
    metrics['FPR'] = np.mean(FPR)
    metrics['FNR'] = np.mean(FNR)
    metrics['FDR'] = np.mean(FDR)

    # 如果提供了预测概率，计算 AUC
    if y_prob is not None:
        metrics['AUC'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['AUC'] = None

    return metrics

def compute_confusion_matrix(y_true, y_pred, labels=None):
    """
    计算混淆矩阵
    :param y_true: 真实标签
    :param y_pred: 预测标签
    :param labels: 标签类别（可选）
    :return: 混淆矩阵
    """
    return confusion_matrix(y_true, y_pred, labels=labels)

def genNewMetricRow(iteration, method, metrics):
    new_data = {
        'Iteration': iteration,
        'Method': method,
        'Accuracy': metrics['accuracy'],
        'Precision_micro': metrics['precision_micro'],
        'Recall_micro': metrics['recall_micro'],
        'F1_micro': metrics['f1_micro'],
        'Precision_macro': metrics['precision_macro'],
        'Recall_macro': metrics['recall_macro'],
        'F1_macro': metrics['f1_macro'],
        'Precision_weighted': metrics['precision_weighted'],
        'Recall_weighted': metrics['recall_weighted'],
        'F1_weighted': metrics['f1_weighted'],
        'TPR': metrics['TPR'],
        'TNR': metrics['TNR'],
        'PPV': metrics['PPV'],
        'NPV': metrics['NPV'],
        'FPR': metrics['FPR'],
        'FNR': metrics['FNR'],
        'FDR': metrics['FDR'],
    }

    return new_data

def append_to_csv(method, iteration, metrics, metrics_csv_paths):
    file_path = metrics_csv_paths[method]

    # Create a DataFrame for the new row of data
    new_data = genNewMetricRow(iteration=iteration, method=method, metrics=metrics)
    df_new_data = pd.DataFrame([new_data])

    # If file doesn't exist, create and write the header, else append the data
    if not os.path.exists(file_path):
        df_new_data.to_csv(file_path, mode='w', header=True, index=False)
    else:
        df_new_data.to_csv(file_path, mode='a', header=False, index=False)

def optimize_quilt(
    gain_th,
    disp_th,
    E_train,
    Y_train,
    train_loader,
    valid_loader,
    model,
    optimizer,
    loss_func,   # 修改：允许传入不同的损失函数
    num_epochs,
    device
):
    """
    目标函数：优化 gain_th 和 disp_th，返回验证集的最优性能（如最小验证损失）。

    参数：
    - gain_th: 增益阈值
    - disp_th: 差异阈值
    - loss_func: 损失函数（例如交叉熵、均方误差或自定义损失函数）
    其他参数如前文所述。
    """
    # print(f"--- 开始优化: gain_th={gain_th:.4f}, disp_th={disp_th:.4f} ---")

    # 初始化 Quilt 策略
    quilt_strategy = QuiltStrategy(
        trainloader=train_loader,
        valloader=valid_loader,
        model=model,
        loss_func=loss_func,
        eta=0.01,  # 学习率
        device=device,
        num_classes=2,  # 二分类
        linear_layer=False,
        selection_type="PerBatch",
        greedy=True
    )

    # 变为类似[[0], [1], [2], ...]的列表
    groups = [[i] for i in range(len(E_train))]
    # 变为[[0, 1, 2, ...]]的列表
    # groups = [list(range(len(E_train)))]

    # 选择满足 Gain 和 Disparity 条件的数据段
    try:
        selected_indices, weights = quilt_strategy.select(
            model_params=model.state_dict(),  # 模型参数
            groups=groups,  # 数据分段
            x_all=torch.tensor(E_train, dtype=torch.float32).unsqueeze(1),
            y_all=Y_train,
            gain_th=gain_th,  # Gain 阈值
            disp_th=disp_th  # Disparity 阈值
        )
        # print(f"[INFO] Quilt 策略选择完成。选中的样本数量: {len(selected_indices)}")
    except Exception as e:
        # print(f"[ERROR] Quilt 策略选择失败: {str(e)}")
        return float('inf')  # 返回无穷大，表示优化失败

    # 模型训练过程
    val_losses = []
    for epoch in range(num_epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_func(outputs, targets)  # 使用传入的损失函数
            loss.backward()
            optimizer.step()

        # 验证过程
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in valid_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                val_loss += loss_func(outputs, targets).item()  # 使用传入的损失函数

        val_losses.append(val_loss)

    # print(f"--- 优化完成: gain_th={gain_th:.4f}, disp_th={disp_th:.4f}, 最小验证损失: {min(val_losses):.4f} ---")
    # 返回验证集最小损失（负值）
    return -min(val_losses)

def create_result_dir(config):
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = "results/sudden"
    results_path = os.path.join(results_path, current_time)
    os.makedirs(results_path, exist_ok=True)

    config_file_path = os.path.join(results_path, 'config.yaml')
    with open(config_file_path, 'w') as config_file:
        yaml.dump(config, config_file)

    return results_path

def shuffle_windows(*lists):
    # 将所有的list合并成一个元组列表
    zipped = list(zip(*lists))

    # 打乱合并后的列表
    random.shuffle(zipped)

    # 解压回原来的四个list
    return zip(*zipped)