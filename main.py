import argparse
import copy
from collections import deque
import joblib
import numpy as np
from sklearn.utils import resample

from utils import *
from DataFactory import *
from driftlens.driftlens import DriftLens
from models.DFNet import *
from models.TF import *
from models.ARES import *
from models.NetCLR import *
from models.DCWFFeatureExtractor import *
from models.CF import *
from models.netclr_pretrain import netCLR_pretrain
from selectionstrategy.quiltstrategy import QuiltStrategy
from bayes_opt import BayesianOptimization
from alibi_detect.cd import KSDrift, MMDDrift, LSDDDrift, CVMDrift, ChiSquareDrift

def run(config):
    """
    主程序运行逻辑，基于传入的配置参数执行。
    """
    # 从配置文件获取参数
    closed_world_data = config['closed_world_data']
    drift_data = config['drift_data']
    train_ratio = config.get('train_ratio', 0.75)
    test_ratio = config.get('test_ratio', 0.2)
    random_state = config.get('random_state', 42)
    batch_size = config.get('batch_size', 32)
    num_epochs = config.get('num_epochs', 10)
    fine_tune_epochs = config.get('fine_tune_epochs', 5)
    learning_rate = config.get('learning_rate', 0.001)
    fine_tune_learning_rate = config.get('fine_tune_learning_rate', 0.001)
    model_save_path = config.get('model_save_path', 'dfnet_model.pth')
    window_size = config.get('window_size', 100)
    n_windows = config.get('n_windows', 100)
    drift_percentage = config.get('drift_percentage', 0.05)
    flag_shuffle = config.get('flag_shuffle', True)
    flag_replacement = config.get('flag_replacement', True)
    batch_n_pc = config.get('batch_n_pc', 150)
    per_label_n_pc = config.get('per_label_n_pc', 75)
    threshold_estimation_num = config.get('threshold_estimation_num', 500)
    train_model_flag = config.get('train_model', True)
    quilt_train_ratio = config.get('quilt_train_ratio', 0.2)
    loss_func = config.get('loss_func', "cross_entropy")
    min_class_size = config.get('min_class_size', 1000)
    is_load = config.get('is_load', True)
    n_per_label = config.get('n_per_label', 200)
    t_per_label = config.get('t_per_label', 200)
    gen_windows = config.get('gen_windows', True)
    n_recent_windows = config.get('n_recent_windows', 10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    windows_save_path = "/processed_data/AWF_pair10d_dirft"

    # Load data
    (train_data, train_labels), (unseen_data, unseen_labels), (test_data, test_labels), (drift_data, drift_labels) = get_drift_pair10d_awf(closed_world_data_path="data_set/DLWF/ClosedWorld/tor_200w_2500tr.npz",
                                                                                                                                           drift_data_path="data_set/DLWF/ConceptDrift/tor_time_test10d_200w_100tr.npz",
                                                                                                                                           selected_labels_path="data_set/DLWF/fixed_100_labels.npy",
                                                                                                                                           save_path="processed_data/AWF_pair10d_dirft/compress.npz",
                                                                                                                                           load_path="processed_data/AWF_pair10d_dirft/compress.npz",
                                                                                                                                           n_per_label=n_per_label,
                                                                                                                                           t_per_label=t_per_label,
                                                                                                                                           is_load=is_load)

    # 创建结果文件夹
    results_path = create_result_dir(config)

    ks_detector = KSDrift(train_data.astype(np.float32), p_val=.05)
    mmd_detector = MMDDrift(train_data.astype(np.float32), p_val=.05, n_permutations=100, backend="pytorch")
    lsdd_detector = LSDDDrift(train_data.astype(np.float32), backend='pytorch', p_val=.05)
    cvm_detector = CVMDrift(train_data.astype(np.float32), p_val=.05)

    output_dim = len(np.unique(train_labels))  # 输出类别数
    model = DFNet(out_dim=output_dim).to(device)

    if train_model_flag:
        # 开始训练
        model = train_model(
            model=model,
            train_features=train_data,
            train_labels=train_labels,
            batch_size=batch_size,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            device=device,
        )

        # 保存训练好的模型
        torch.save(model.state_dict(), model_save_path)
        print(f"模型已保存至: {model_save_path}")
    else:
        # 加载已有模型
        try:
            model.load_state_dict(torch.load(model_save_path))
            model.to(device)
            print(f"已加载模型: {model_save_path}")
        except FileNotFoundError:
            print(f"模型文件 {model_save_path} 未找到，请检查路径或先训练模型。")
            return

    # 假设 model 是已经创建的模型实例
    df_model = copy.deepcopy(model)
    if loss_func == "cross_entropy":
        loss_func = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # 对测试数据进行预测
    print("开始对测试数据进行预测...")
    test_predictions = predict(
        model=model,
        features=test_data,
        batch_size=batch_size,
        device=device,
    )
    test_predictions = np.asarray(test_predictions)
    print(f"测试数据预测完成，共预测 {len(test_predictions)} 条数据。")

    # 对未见数据进行预测
    print("开始对未见数据进行预测...")
    unseen_predictions = predict(
        model=model,
        features=unseen_data,
        batch_size=batch_size,
        device=device,
    )
    unseen_predictions = np.asarray(unseen_predictions)
    print(f"未见数据预测完成，共预测 {len(unseen_predictions)} 条数据。")

    # 对漂移数据进行预测
    print("开始对漂移数据进行预测...")
    drift_predictions = predict(
        model=model,
        features=drift_data,
        batch_size=batch_size,
        device=device,
    )
    drift_predictions = np.asarray(drift_predictions)
    print(f"漂移数据预测完成，共预测 {len(drift_predictions)} 条数据。")

    # Calculate the threshold values
    l = np.array(per_batch_distances_sorted)
    l = l[(l > np.quantile(l, 0.01)) & (l < np.quantile(l, 0.99))].tolist()
    # per_batch_th = max(l)
    per_batch_th = max(l, key=abs)
    print(f"Pre batch threshold value: {per_batch_th:.4f}")

    if gen_windows == True:
        # 创建窗口生成器
        wg = WindowsGenerator(
            training_label_list=np.unique(train_labels),
            drifted_label_list=np.unique(train_labels),
            E=test_data,
            Y_predicted=test_predictions,
            Y_original=test_labels,
            E_drifted=drift_data,
            Y_predicted_drifted=drift_predictions,
            Y_original_drifted=drift_labels,
        )

        # 使用 balanced_constant_drift_windows_generation 生成窗口
        print("开始生成窗口...")
        E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth = wg.balanced_sudden_drift_windows_generation(
            window_size=window_size,
            n_windows=n_windows,
            sudden_drift_offset=n_windows // 2,
            drift_percentage=drift_percentage,
            flag_shuffle=flag_shuffle,
            flag_replacement=flag_replacement,
        )
        E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth = shuffle_windows(E_windows,
                                                                                                 Y_predicted_windows,
                                                                                                 Y_original_windows,
                                                                                                 drift_ground_truth)
        print(f"窗口生成完成，共生成 {len(E_windows)} 个窗口。")

        np.save(os.path.join(windows_save_path, 'E_windows.npy'), E_windows, allow_pickle=True)
        np.save(os.path.join(windows_save_path, 'Y_predicted_windows.npy'), Y_predicted_windows, allow_pickle=True)
        np.save(os.path.join(windows_save_path, 'Y_original_windows.npy'), Y_original_windows, allow_pickle=True)
        np.save(os.path.join(windows_save_path, 'drift_ground_truth.npy'), drift_ground_truth, allow_pickle=True)

    else:
        E_windows = np.load(os.path.join(windows_save_path, 'E_windows.npy'), allow_pickle=True)
        Y_predicted_windows = np.load(os.path.join(windows_save_path, 'Y_predicted_windows.npy'), allow_pickle=True)
        Y_original_windows = np.load(os.path.join(windows_save_path, 'Y_original_windows.npy'), allow_pickle=True)
        drift_ground_truth = np.load(os.path.join(windows_save_path, 'drift_ground_truth.npy'), allow_pickle=True)

    # 如果你需要把它们转换回 list（有时加载的是 object 数组）
    E_windows = list(E_windows)
    Y_predicted_windows = list(Y_predicted_windows)
    Y_original_windows = list(Y_original_windows)
    drift_ground_truth = list(drift_ground_truth)


    prediction_groundth = np.empty((0,))
    web_predictions = np.empty((0,))

    recent_E_list = deque(maxlen=n_recent_windows)
    recent_Y_predicted_list = deque(maxlen=n_recent_windows)
    recent_Y_original_list = deque(maxlen=n_recent_windows)

    drift_detections = []
    # Initialize empty lists of predictions
    ks_preds = []
    mmd_preds = []
    lsdd_preds = []
    cvm_preds = []
    fine_tune_flag = False
    optim_count = 0
    best_gain_th = 5
    best_disp_th = 5
    for i in range(len(E_windows)):
        # Calculate the drift distance
        E = E_windows[i]
        Y_predicted = Y_predicted_windows[i]
        Y_original = Y_original_windows[i]

        # Our predict
        window_predictions = predict(
            model=model,
            features=E,
            batch_size=batch_size,
            device=device,
        )
        window_predictions = np.asarray(window_predictions)
        Y_predicted = window_predictions
        our_window_metrics = compute_metrics(Y_original, Y_predicted)
        print("Our: ", our_window_metrics['accuracy'])

        # DF predict
        df_window_prediction = predict(
            model=df_model,
            features=E,
            batch_size=batch_size,
            device=device,
        )
        df_window_prediction = np.asarray(df_window_prediction)
        df_window_metrics = compute_metrics(Y_original, df_window_prediction)
        print("DF: ", df_window_metrics['accuracy'])

        # 添加当前窗口到 recent 缓冲区
        recent_E_list.append(E)
        recent_Y_predicted_list.append(Y_predicted)
        recent_Y_original_list.append(Y_original)

        web_predictions = np.concatenate((web_predictions, window_predictions))
        prediction_groundth = np.concatenate((prediction_groundth, Y_original))

        drift_distance = dl.compute_window_distribution_distances(E, Y_predicted)
        pre_batch_distance = drift_distance['per-batch']
        if pre_batch_distance > per_batch_th:
            drift_detections.append(1)
            fine_tune_flag = True
            print(
                f"窗口 {i + 1} 的漂移距离为: {pre_batch_distance:.4f}, 预测漂移标签：1, 真实漂移标签：{drift_ground_truth[i]}")
        else:
            drift_detections.append(0)
            fine_tune_flag = False
            print(
                f"窗口 {i + 1} 的漂移距离为: {pre_batch_distance:.4f}, 预测漂移标签：0, 真实漂移标签：{drift_ground_truth[i]}")

        # Predict drift with the drift detectors used for comparison
        ks_pred = ks_detector.predict(E_windows[i])
        mmd_pred = mmd_detector.predict(E_windows[i].astype(np.float32))
        lsdd_pred = lsdd_detector.predict(E_windows[i], return_p_val=True, return_distance=True)
        cvm_pred = cvm_detector.predict(E_windows[i], drift_type='batch', return_p_val=True, return_distance=True)

        # Append the predictions to the lists
        ks_preds.append(ks_pred["data"]["is_drift"])
        mmd_preds.append(mmd_pred["data"]["is_drift"])
        lsdd_preds.append(lsdd_pred["data"]["is_drift"])
        cvm_preds.append(cvm_pred["data"]["is_drift"])
        if fine_tune_flag:
            print("Fine tuning...")
            # 缓存窗口逻辑
            # 拼接最近窗口的数据作为新的训练集
            E_recent = np.concatenate(list(recent_E_list), axis=0)
            Y_recent = np.concatenate(list(recent_Y_predicted_list), axis=0)
            ##################################################################
            # Y_recent = np.concatenate(list(recent_Y_original_list), axis=0)

            num_train = int(len(E_recent) * quilt_train_ratio)
            train_length = list(range(len(E_recent)))
            train_indices = train_length[:num_train]
            valid_indices = train_length[num_train:]

            E_train = E_recent[train_indices]
            Y_train = Y_recent[train_indices]
            E_valid = E_recent[valid_indices]
            Y_valid = Y_recent[valid_indices]

            train_loader = DataLoader(TensorDataset(torch.tensor(E_train, dtype=torch.float32).unsqueeze(1),
                                                    torch.tensor(Y_train, dtype=torch.long)), batch_size=32,
                                      shuffle=True)
            valid_loader = DataLoader(TensorDataset(torch.tensor(E_valid, dtype=torch.float32).unsqueeze(1),
                                                    torch.tensor(Y_valid, dtype=torch.long)), batch_size=32,
                                      shuffle=False)
            optim_count += 1
            if optim_count % 2000 == 0:
            # 进行 fine-tuning 训练，直接调用 train_model 函数
            model = train_model(
                model=model,
                train_features=E_train[selected_indices],
                train_labels=Y_train[selected_indices],
                batch_size=batch_size,
                num_epochs=fine_tune_epochs,
                learning_rate=fine_tune_learning_rate,
                device=device
            )

            # 保存 fine-tuned 模型
            torch.save(model.state_dict(), "finetuned_model.pth")
            print("Fine-tuned 模型已保存至: finetuned_model.pth")

    driftlen_metric = compute_metrics(drift_ground_truth, drift_detections)
    ks_metric = compute_metrics(drift_ground_truth, ks_preds)
    mmd_metric = compute_metrics(drift_ground_truth, mmd_preds)
    lsdd_metric = compute_metrics(drift_ground_truth, lsdd_preds)
    cvm_metric = compute_metrics(drift_ground_truth, cvm_preds)
    print(f"DriftLens: {driftlen_metric}")
    print(f"KS: {ks_metric}")
    print(f"MMD: {mmd_metric}")
    print(f"LSDD: {lsdd_metric}")
    print(f"CVM: {cvm_metric}")



if __name__ == '__main__':
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description="Drift Data Processing")
    parser.add_argument('--config', type=str, required=True, help="Path to the YAML configuration file")
    args = parser.parse_args()

    # 加载 YAML 配置文件
    config = load_config(args.config)
    run(config)
