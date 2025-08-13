import numpy as np
from numpy import random

# 创建一个字典，计算每个标签在数据中的占比
def create_proportions_dict(Y):
    # 统计每个标签及其出现次数
    labels, counts = np.unique(Y, return_counts=True)
    total_count = counts.sum()
    proportions = {str(label): count / total_count for label, count in zip(labels, counts)}
    return proportions

# 定义窗口生成器类，用于生成不同类型的数据窗口
class WindowsGenerator:
    # 初始化方法，传入训练和漂移数据的相关信息
    def __init__(self, training_label_list, drifted_label_list, E, Y_predicted, Y_original, E_drifted, Y_predicted_drifted, Y_original_drifted):
        self.training_label_list = training_label_list  # 训练数据的标签列表
        self.drifted_label_list = drifted_label_list  # 漂移数据的标签列表
        self.E = E  # 训练数据的特征嵌入
        self.Y_predicted = Y_predicted  # 训练数据的预测标签
        self.Y_original = Y_original  # 训练数据的真实标签

        self.E_drifted = E_drifted  # 漂移数据的特征嵌入
        self.Y_original_drifted = Y_original_drifted  # 漂移数据的预测标签
        self.Y_predicted_drifted = Y_predicted_drifted  # 漂移数据的真实标签
        return

    # 自定义窗口生成方法
    def custom_windows_generation(self, window_size, drift_pattern_dict, flag_shuffle=True, flag_replacement=False):
        if flag_shuffle:
            # 如果设置了flag_shuffle，则对数据进行随机打乱
            self.shuffle_datasets()

        # 按照标签分别存储训练和漂移数据
        per_label_E = {}
        per_label_Y_predicted = {}
        per_label_Y_original = {}

        # 处理训练数据，按标签存储
        for l in self.training_label_list:
            per_label_E[str(l)] = self.E[self.Y_original == l].copy()
            per_label_Y_predicted[str(l)] = self.Y_predicted[self.Y_original == l].copy()
            per_label_Y_original[str(l)] = self.Y_original[self.Y_original == l].copy()

        # 处理漂移数据，按标签存储
        for l in self.drifted_label_list:
            per_label_E[str(l)] = self.E_drifted[self.Y_original_drifted == l].copy()
            per_label_Y_predicted[str(l)] = self.Y_predicted_drifted[self.Y_original_drifted == l].copy()
            per_label_Y_original[str(l)] = self.Y_original_drifted[self.Y_original_drifted == l].copy()

        E_windows = []  # 存储窗口的特征
        Y_predicted_windows = []  # 存储窗口的预测标签
        Y_original_windows = []  # 存储窗口的真实标签

        # 根据漂移模式生成每个窗口
        for drift_pattern_window in drift_pattern_dict:
            E_window_list = []
            Y_predicted_window_list = []
            Y_original_window_list = []

            for l, percentage_l in drift_pattern_window.items():

                if (l in per_label_E) and (percentage_l > 0):
                    # 计算当前标签在窗口中的样本数
                    n_samples_l = int(window_size * percentage_l)

                    # 从数据中随机选择样本
                    m_l = len(per_label_E[str(l)])
                    l_idxs = np.random.choice(m_l, n_samples_l, replace=False)
                    E_l_window = per_label_E[str(l)][l_idxs]
                    Y_predicted_l_window = per_label_Y_predicted[str(l)][l_idxs]
                    Y_original_l_window = per_label_Y_original[str(l)][l_idxs]

                    E_window_list += E_l_window.tolist()
                    Y_predicted_window_list += Y_predicted_l_window.tolist()
                    Y_original_window_list += Y_original_l_window.tolist()

                    if bool(flag_replacement) == False:
                        # If not flag_replacement than remove vectors
                        # 如果不允许重复采样，则移除已选中的样本
                        per_label_E[str(l)] = np.delete(per_label_E[str(l)], l_idxs, 0)
                        per_label_Y_predicted[str(l)] = np.delete(per_label_Y_predicted[str(l)], l_idxs, 0)
                        per_label_Y_original[str(l)] = np.delete(per_label_Y_original[str(l)], l_idxs, 0)

            E_windows.append(np.array(E_window_list))
            Y_predicted_windows.append(np.array(Y_predicted_window_list))
            Y_original_windows.append(np.array(Y_original_window_list))

        return E_windows, Y_predicted_windows, Y_original_windows


    def balanced_without_drift_windows_generation(self, window_size, n_windows, flag_shuffle=True, flag_replacement=False):
        """
        生成没有漂移的平衡数据窗口。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        drift_ground_truth = []
        # 如果设置了 flag_shuffle，则随机打乱数据集
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 使用 _balanced_sampling 方法生成窗口
        E_windows, Y_predicted_windows, Y_original_windows = self._balanced_sampling(self.training_label_list,
                                                                                     self.E,
                                                                                     self.Y_predicted,
                                                                                     self.Y_original,
                                                                                     window_size,
                                                                                     n_windows,
                                                                                     flag_replacement)
        # 对生成的每个窗口随机打乱数据
        for i in range(n_windows):
            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i],
                                                                                                Y_predicted_windows[i],
                                                                                                Y_original_windows[i])
            drift_ground_truth.append(0)  # 对于带漂移的窗口，标记为0
        return E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth

    def proportional_without_drift_windows_generation(self, window_size, n_windows, proportions_dict, flag_shuffle=True, flag_replacement=False):
        """
        生成没有漂移且按照指定比例分布的平衡数据窗口。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param proportions_dict: 每个标签对应的采样比例，格式为 {label: proportion}，proportion 为 0 到 1 的值。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        # 如果设置了 flag_shuffle，则随机打乱数据集
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 使用 _proportional_sampling 方法生成窗口
        E_windows, Y_predicted_windows, Y_original_windows = self._proportional_sampling(self.training_label_list,
                                                                                         self.E,
                                                                                         self.Y_predicted,
                                                                                         self.Y_original,
                                                                                         window_size=window_size,
                                                                                         n_windows=n_windows,
                                                                                         flag_replacement=flag_replacement,
                                                                                         proportions_dict=proportions_dict)
        # 对生成的每个窗口随机打乱数据
        for i in range(n_windows):
            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i],
                                                                                                Y_predicted_windows[i],
                                                                                                Y_original_windows[i])
        return E_windows, Y_predicted_windows, Y_original_windows

    def balanced_constant_drift_windows_generation(self, window_size, n_windows, drift_percentage, flag_shuffle=True, flag_replacement=False):
        """
        生成具有固定比例漂移的平衡数据窗口。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param drift_percentage: 漂移数据在窗口中的比例（0 到 1）。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        # 如果设置了 flag_shuffle，则随机打乱数据集
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 根据漂移比例计算漂移样本和非漂移样本的数量
        m_window_drifted = int(round(window_size*drift_percentage))  # 每个窗口中漂移样本的数量
        m_window = int(window_size-m_window_drifted)  # 每个窗口中非漂移样本的数量

        # 使用 _balanced_sampling 方法生成非漂移部分的窗口
        E_windows, Y_predicted_windows, Y_original_windows = self._balanced_sampling(self.training_label_list,
                                                                                     self.E,
                                                                                     self.Y_predicted,
                                                                                     self.Y_original,
                                                                                     m_window,
                                                                                     n_windows,
                                                                                     flag_replacement)

        # 使用 _balanced_sampling 方法生成漂移部分的窗口
        E_windows_drifted, Y_predicted_windows_drifted, Y_original_windows_drifted = self._balanced_sampling(self.drifted_label_list,
                                                                                     self.E_drifted,
                                                                                     self.Y_predicted_drifted,
                                                                                     self.Y_original_drifted,
                                                                                     m_window_drifted,
                                                                                     n_windows,
                                                                                     flag_replacement)
        # 将漂移数据与非漂移数据合并，并对合并后的数据进行随机打乱
        for i in range(n_windows):
            E_windows[i] = np.concatenate((E_windows[i], E_windows_drifted[i]), axis=0)
            Y_predicted_windows[i] = np.concatenate((Y_predicted_windows[i], Y_predicted_windows_drifted[i]), axis=0)
            Y_original_windows[i] = np.concatenate((Y_original_windows[i], Y_original_windows_drifted[i]), axis=0)

            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i], Y_predicted_windows[i], Y_original_windows[i])

        return E_windows, Y_predicted_windows, Y_original_windows

    def balanced_sudden_drift_windows_generation(self, window_size, n_windows, sudden_drift_offset, drift_percentage, flag_shuffle=True, flag_replacement=False):
        """
        生成带有突发漂移的平衡数据窗口。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param sudden_drift_offset: 突发漂移的起始窗口偏移。
        :param drift_percentage: 漂移数据在窗口中的比例（0 到 1）。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 初始化存储窗口的列表
        E_windows = []
        Y_predicted_windows = []
        Y_original_windows = []
        drift_ground_truth = []  # 用于存储漂移的ground truth

        # 生成突发漂移前的无漂移窗口
        if sudden_drift_offset > 0:
            E_no_drift, Y_predicted_no_drift, Y_original_no_drift = self._balanced_sampling(self.training_label_list,
                                                                                            self.E,
                                                                                            self.Y_predicted,
                                                                                            self.Y_original,
                                                                                            window_size,
                                                                                            sudden_drift_offset,
                                                                                            flag_replacement)
            E_windows.extend(E_no_drift)
            Y_predicted_windows.extend(Y_predicted_no_drift)
            Y_original_windows.extend(Y_original_no_drift)
            drift_ground_truth.extend([0] * sudden_drift_offset)  # 对于无漂移的窗口，标记为0

        # 生成带漂移的数据窗口
        drift_percentage = min(drift_percentage, 1.0)  # 确保漂移比例不超过1
        m_window_drifted = int(round(window_size * drift_percentage))
        m_window = int(window_size - m_window_drifted)

        # 使用 _balanced_sampling 方法生成非漂移部分的窗口
        E_windows_drifted, Y_predicted_windows_drifted, Y_original_windows_drifted = self._balanced_sampling(
            self.drifted_label_list,
            self.E_drifted,
            self.Y_predicted_drifted,
            self.Y_original_drifted,
            m_window_drifted,
            n_windows - sudden_drift_offset,
            flag_replacement)
        E_windows_no_drift, Y_predicted_windows_no_drift, Y_original_windows_no_drift = self._balanced_sampling(
            self.training_label_list,
            self.E,
            self.Y_predicted,
            self.Y_original,
            m_window,
            n_windows - sudden_drift_offset,
            flag_replacement)

        for i in range(n_windows - sudden_drift_offset):
            E_windows.append(np.concatenate((E_windows_no_drift[i], E_windows_drifted[i]), axis=0))
            Y_predicted_windows.append(np.concatenate((Y_predicted_windows_no_drift[i], Y_predicted_windows_drifted[i]), axis=0))
            Y_original_windows.append(np.concatenate((Y_original_windows_no_drift[i], Y_original_windows_drifted[i]), axis=0))

            # 将包含漂移数据的窗口标记为1，不包含漂移数据的窗口标记为0
            drift_ground_truth.append(1)  # 对于带漂移的窗口，标记为1

        return E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth

    def balanced_recurring_drift_windows_generation(self, window_size, n_windows, drift_percentage,
                                                    recurrence_probability, flag_shuffle=True, flag_replacement=False):
        """
        生成带有复发性漂移的平衡数据窗口。漂移在多个窗口中随机复发。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param drift_percentage: 漂移数据在窗口中的比例（0 到 1）。
        :param recurrence_probability: 漂移出现的复发概率（0 到 1）。决定漂移是否会出现在某个窗口中。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 初始化存储窗口的列表
        E_windows = []
        Y_predicted_windows = []
        Y_original_windows = []
        drift_ground_truth = []  # 用于存储漂移的ground truth

        # 计算漂移数据样本的数量
        m_window_drifted = int(round(window_size * drift_percentage))
        m_window = int(window_size - m_window_drifted)

        for i in range(n_windows):
            # 随机判断当前窗口是否加入漂移数据，基于复发概率
            if np.random.rand() < recurrence_probability:  # 漂移复发的概率判断
                drift_ground_truth.append(1)  # 当前窗口为漂移窗口
                # 生成漂移样本
                E_window_drifted, Y_predicted_window_drifted, Y_original_window_drifted = self._balanced_sampling(
                    self.drifted_label_list,
                    self.E_drifted,
                    self.Y_predicted_drifted,
                    self.Y_original_drifted,
                    m_window_drifted,
                    1,
                    flag_replacement)
                # 合并漂移样本和非漂移样本
                E_window_no_drift, Y_predicted_window_no_drift, Y_original_window_no_drift = self._balanced_sampling(
                    self.training_label_list,
                    self.E,
                    self.Y_predicted,
                    self.Y_original,
                    m_window,
                    1,
                    flag_replacement)
                E_windows.append(np.concatenate((E_window_no_drift[0], E_window_drifted[0]), axis=0))
                Y_predicted_windows.append(
                    np.concatenate((Y_predicted_window_no_drift[0], Y_predicted_window_drifted[0]), axis=0))
                Y_original_windows.append(
                    np.concatenate((Y_original_window_no_drift[0], Y_original_window_drifted[0]), axis=0))
            else:
                drift_ground_truth.append(0)  # 当前窗口无漂移
                # 仅生成非漂移样本
                E_window_no_drift, Y_predicted_window_no_drift, Y_original_window_no_drift = self._balanced_sampling(
                    self.training_label_list,
                    self.E,
                    self.Y_predicted,
                    self.Y_original,
                    window_size,
                    1,
                    flag_replacement)
                E_windows.append(E_window_no_drift[0])
                Y_predicted_windows.append(Y_predicted_window_no_drift[0])
                Y_original_windows.append(Y_original_window_no_drift[0])

        # 随机打乱每个窗口的数据
        for i in range(n_windows):
            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i],
                                                                                                Y_predicted_windows[i],
                                                                                                Y_original_windows[i])

        return E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth

    def balanced_incremental_drift_windows_generation(self, window_size, n_windows, starting_drift_percentage, drift_increase_rate, drift_offset=0, flag_shuffle=True, flag_replacement=False):
        """
        生成带有增量漂移的平衡数据窗口。

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param starting_drift_percentage: 初始的漂移数据比例（0 到 1）。
        :param drift_increase_rate: 每个窗口中漂移数据比例的增量（0 到 1）。
        :param drift_offset: 从哪个窗口开始引入漂移（0 表示从第一个窗口开始）。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """

        # 如果设置了 flag_shuffle，则随机打乱数据集
        if bool(flag_shuffle):
            self.shuffle_datasets()

        drift_percentage = 0  # 初始化漂移比例

        # 初始化存储窗口的列表
        E_windows = []
        Y_predicted_windows = []
        Y_original_windows = []
        drift_ground_truth = []  # 用于存储漂移的ground truth

        # 按窗口逐一生成数据
        for i in range(n_windows):

            # 如果达到漂移起点，则开始增加漂移比例
            if i == drift_offset:
                drift_percentage = starting_drift_percentage

            # 计算当前窗口中的漂移样本和非漂移样本数量
            m_window_drifted = int(round(window_size * drift_percentage))  # 漂移样本数量
            m_window = int(window_size - m_window_drifted)  # 非漂移样本数量

            # 如果非漂移样本数量大于 0，则生成非漂移部分的数据窗口
            if m_window > 0:
                E_window, Y_predicted_window, Y_original_window = self._balanced_sampling(self.training_label_list,
                                                                                          self.E,
                                                                                          self.Y_predicted,
                                                                                          self.Y_original,
                                                                                          m_window,
                                                                                          1,
                                                                                          flag_replacement)

            # 如果漂移样本数量大于 0，则生成漂移部分的数据窗口
            if m_window_drifted > 0:
                drift_ground_truth.append(1)
                E_window_drifted, Y_predicted_window_drifted, Y_original_window_drifted = self._balanced_sampling(self.drifted_label_list,
                                                                                                                  self.E_drifted,
                                                                                                                  self.Y_predicted_drifted,
                                                                                                                  self.Y_original_drifted,
                                                                                                                  m_window_drifted,
                                                                                                                  1,
                                                                                                                  flag_replacement)

                # 合并非漂移数据和漂移数据
                if m_window > 0:
                    E_windows.append(np.concatenate((E_window[0], E_window_drifted[0]), axis=0))
                    Y_predicted_windows.append(np.concatenate((Y_predicted_window[0], Y_predicted_window_drifted[0]), axis=0))
                    Y_original_windows.append(np.concatenate((Y_original_window[0], Y_original_window_drifted[0]), axis=0))
                else:
                    E_windows.append(E_window_drifted[0])
                    Y_predicted_windows.append(Y_predicted_window_drifted[0])
                    Y_original_windows.append(Y_original_window_drifted[0])
            else:
                drift_ground_truth.append(0)
                E_windows.append(E_window[0])
                Y_predicted_windows.append(Y_predicted_window[0])
                Y_original_windows.append(Y_original_window[0])

            # 如果窗口数已超过漂移偏移，则增加漂移比例
            if i >= drift_offset:
                drift_percentage += drift_increase_rate
                drift_percentage = float(min(drift_percentage, 1.0))

        # 随机打乱每个窗口的数据
        for i in range(n_windows):
            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i], Y_predicted_windows[i], Y_original_windows[i])

        return E_windows, Y_predicted_windows, Y_original_windows, drift_ground_truth

    def proportional_constant_drift_windows_generation(self, window_size, n_windows, drift_percentage, proportions_dict, flag_shuffle=True, flag_replacement=False):
        if bool(flag_shuffle):
            self.shuffle_datasets()


        m_window_drifted = int(round(window_size*drift_percentage))
        m_window = int(window_size-m_window_drifted)

        E_windows, Y_predicted_windows, Y_original_windows = self._proportional_sampling(self.training_label_list,
                                                                                     self.E,
                                                                                     self.Y_predicted,
                                                                                     self.Y_original,
                                                                                     m_window,
                                                                                     n_windows,
                                                                                     flag_replacement,
                                                                                     proportions_dict)

        E_windows_drifted, Y_predicted_windows_drifted, Y_original_windows_drifted = self._balanced_sampling(self.drifted_label_list,
                                                                                     self.E_drifted,
                                                                                     self.Y_predicted_drifted,
                                                                                     self.Y_original_drifted,
                                                                                     m_window_drifted,
                                                                                     n_windows,
                                                                                     flag_replacement)
        for i in range(n_windows):
            E_windows[i] = np.concatenate((E_windows[i], E_windows_drifted[i]), axis=0)
            Y_predicted_windows[i] = np.concatenate((Y_predicted_windows[i], Y_predicted_windows_drifted[i]), axis=0)
            Y_original_windows[i] = np.concatenate((Y_original_windows[i], Y_original_windows_drifted[i]), axis=0)

            E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i], Y_predicted_windows[i], Y_original_windows[i])

        return E_windows, Y_predicted_windows, Y_original_windows

    def balanced_periodic_drift_windows_generation(self, window_size, n_windows, drift_offset, drift_duration, drift_percentage, flag_shuffle=True, flag_replacement=False):
        """
        生成包含周期性漂移的平衡数据窗口

        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param drift_offset: 每个周期中非漂移窗口的数量。
        :param drift_duration: 每个周期中漂移窗口的数量。
        :param drift_percentage: 漂移数据在漂移窗口中的比例（0 到 1）。
        :param flag_shuffle: 是否在生成窗口前随机打乱数据集。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 生成的特征窗口、预测标签窗口和真实标签窗口列表。
        """
        # 如果设置了 flag_shuffle，则随机打乱数据集
        if bool(flag_shuffle):
            self.shuffle_datasets()

        # 计算每个周期中漂移窗口的数量和剩余窗口数量
        n_periodic = n_windows//(drift_offset+drift_duration)  # 完整周期的数量
        n_periodic_remainder = n_windows%(drift_offset+drift_duration)  # 剩余窗口数量

        # 初始化存储所有窗口的列表
        E_window_periodic = []  # 特征窗口
        Y_predicted_periodic = []  # 预测标签窗口
        Y_original_periodic = []  # 原始标签窗口
        drift_ground_truth = []  # 用于存储漂移的ground truth

        # 如果存在完整的漂移周期
        if n_periodic > 0:
            for i in range(n_periodic):
                # 生成没有漂移的窗口
                E_window_no_drift, Y_predicted_window_no_drift, Y_original_window_no_drift = self._balanced_sampling(label_list=self.training_label_list,
                                                                                                                      E=self.E,
                                                                                                                      Y_predicted=self.Y_predicted,
                                                                                                                      Y_original=self.Y_original,
                                                                                                                      window_size=window_size,
                                                                                                                      n_windows=drift_offset,
                                                                                                                      flag_replacement=flag_replacement)
                drift_ground_truth.extend([0] * drift_offset)  # 对于无漂移的窗口，标记为0

                # 将没有漂移的窗口添加到周期列表中
                E_window_periodic.extend(E_window_no_drift)
                Y_predicted_periodic.extend(Y_predicted_window_no_drift)
                Y_original_periodic.extend(Y_original_window_no_drift)

                # 计算漂移数据和非漂移数据在窗口中的比例
                m_window_drifted = int(round(window_size * drift_percentage))  # 漂移数据样本数量
                m_window = int(window_size - m_window_drifted)  # 非漂移数据样本数量

                # 为当前周期生成非漂移数据窗口
                E_windows, Y_predicted_windows, Y_original_windows = self._balanced_sampling(self.training_label_list,
                                                                                             self.E,
                                                                                             self.Y_predicted,
                                                                                             self.Y_original,
                                                                                             m_window,
                                                                                             drift_duration,
                                                                                             flag_replacement)

                # 为当前周期生成漂移数据窗口
                E_windows_drifted, Y_predicted_windows_drifted, Y_original_windows_drifted = self._balanced_sampling(
                                                                                                                self.drifted_label_list,
                                                                                                                self.E_drifted,
                                                                                                                self.Y_predicted_drifted,
                                                                                                                self.Y_original_drifted,
                                                                                                                m_window_drifted,
                                                                                                                drift_duration,
                                                                                                                flag_replacement)
                # 将漂移数据和非漂移数据合并并添加到周期窗口列表中
                for i in range(drift_duration):
                    E_windows[i] = np.concatenate((E_windows[i], E_windows_drifted[i]), axis=0)
                    Y_predicted_windows[i] = np.concatenate((Y_predicted_windows[i], Y_predicted_windows_drifted[i]), axis=0)
                    Y_original_windows[i] = np.concatenate((Y_original_windows[i], Y_original_windows_drifted[i]), axis=0)
                    # 随机打乱合并后的窗口数据
                    E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i], Y_predicted_windows[i], Y_original_windows[i])
                    drift_ground_truth.append(1)  # 对于带漂移的窗口，标记为1

                # 添加漂移数据窗口到周期列表
                E_window_periodic.extend(E_windows)
                Y_predicted_periodic.extend(Y_predicted_windows)
                Y_original_periodic.extend(Y_original_windows)

            # 如果存在剩余窗口数量
            if n_periodic_remainder > 0:
                # 判断剩余窗口是否属于非漂移部分或漂移部分
                if n_periodic_remainder <= drift_offset:
                    drift_offset_remainder = n_periodic_remainder
                    drift_duration_remainder = 0
                else:
                    drift_offset_remainder = drift_offset
                    drift_duration_remainder = n_periodic_remainder - drift_offset_remainder

                # 生成剩余的非漂移窗口
                E_window_no_drift, Y_predicted_window_no_drift, Y_original_window_no_drift = self._balanced_sampling(label_list=self.training_label_list,
                                                                                                                    E=self.E,
                                                                                                                    Y_predicted=self.Y_predicted,
                                                                                                                    Y_original=self.Y_original,
                                                                                                                    window_size=window_size,
                                                                                                                    n_windows=drift_offset_remainder,
                                                                                                                    flag_replacement=flag_replacement)

                E_window_periodic.extend(E_window_no_drift)
                Y_predicted_periodic.extend(Y_predicted_window_no_drift)
                Y_original_periodic.extend(Y_original_window_no_drift)
                drift_ground_truth.extend([0] * drift_offset_remainder)  # 对于无漂移的窗口，标记为0

                # 如果剩余部分包含漂移窗口
                if drift_duration_remainder > 0:
                    m_window_drifted = int(round(window_size * drift_percentage))
                    m_window = int(window_size - m_window_drifted)

                    # 生成非漂移数据窗口
                    E_windows, Y_predicted_windows, Y_original_windows = self._balanced_sampling(self.training_label_list,
                                                                                                self.E,
                                                                                                self.Y_predicted,
                                                                                                self.Y_original,
                                                                                                m_window,
                                                                                                drift_duration_remainder,
                                                                                                flag_replacement)

                    # 生成漂移数据窗口
                    E_windows_drifted, Y_predicted_windows_drifted, Y_original_windows_drifted = self._balanced_sampling(self.drifted_label_list,
                                                                                                                        self.E_drifted,
                                                                                                                        self.Y_predicted_drifted,
                                                                                                                        self.Y_original_drifted,
                                                                                                                        m_window_drifted,
                                                                                                                        drift_duration_remainder,
                                                                                                                        flag_replacement)

                    # 合并漂移和非漂移数据并添加到周期列表
                    for i in range(drift_duration_remainder):
                        E_windows[i] = np.concatenate((E_windows[i], E_windows_drifted[i]), axis=0)
                        Y_predicted_windows[i] = np.concatenate((Y_predicted_windows[i], Y_predicted_windows_drifted[i]), axis=0)
                        Y_original_windows[i] = np.concatenate((Y_original_windows[i], Y_original_windows_drifted[i]), axis=0)
                        drift_ground_truth.append(1)  # 对于带漂移的窗口，标记为1

                        # E_windows[i], Y_predicted_windows[i], Y_original_windows[i] = self._shuffle_dataset(E_windows[i], Y_predicted_windows[i], Y_original_windows[i])

                    E_window_periodic.extend(E_windows)
                    Y_predicted_periodic.extend(Y_predicted_windows)
                    Y_original_periodic.extend(Y_original_windows)
        return E_window_periodic, Y_predicted_periodic, Y_original_periodic, drift_ground_truth


    @staticmethod
    def _balanced_sampling(label_list, E, Y_predicted, Y_original, window_size, n_windows, flag_replacement):
        """
        根据标签列表均匀采样生成平衡数据窗口。

        :param label_list: 数据中所有标签的列表。
        :param E: 数据的特征矩阵。
        :param Y_predicted: 数据的预测标签。
        :param Y_original: 数据的真实标签。
        :param window_size: 每个窗口的样本大小。
        :param n_windows: 总共生成的窗口数量。
        :param flag_replacement: 是否允许在采样时对同一数据重复使用。
        :return: 包含特征、预测标签和真实标签的窗口列表。
        """

        # 按标签分别存储特征、预测标签和真实标签
        per_label_E = {}
        per_label_Y_predicted = {}
        per_label_Y_original = {}

        # 根据每个标签，将对应的数据分配到字典中
        for l in label_list:
            per_label_E[str(l)] = E[Y_original == l].copy()
            per_label_Y_predicted[str(l)] = Y_predicted[Y_original == l].copy()
            per_label_Y_original[str(l)] = Y_original[Y_original == l].copy()

        # 计算每个标签在窗口中的样本数，以及剩余样本数
        n_samples_per_label = window_size // len(label_list)
        n_residual_samples = window_size % len(label_list)

        # 初始化存储窗口的列表
        E_windows = []
        Y_predicted_windows = []
        Y_original_windows = []

        # 按照窗口数量生成数据
        for i in range(n_windows):
            E_window_list = []
            Y_predicted_window_list = []
            Y_original_window_list = []
            # 为每个标签采样
            for l in label_list:
                m_l = len(per_label_E[str(l)])  # 当前标签的数据总量
                try:
                    # 从当前标签的数据中随机选择样本
                    l_idxs = np.random.choice(m_l, n_samples_per_label, replace=False)
                except:
                    print(f"error: {l} , {m_l}")

                if m_l < n_samples_per_label:
                    print(f"警告：标签 {l} 没有样本可供采样，跳过该标签。")
                    continue
                E_l_window = per_label_E[str(l)][l_idxs]  # 采样后的特征
                Y_predicted_l_window = per_label_Y_predicted[str(l)][l_idxs]  # 采样后的预测标签
                Y_original_l_window = per_label_Y_original[str(l)][l_idxs]  # 采样后的真实标签

                # 将采样数据添加到当前窗口列表
                E_window_list += E_l_window.tolist()
                Y_predicted_window_list += Y_predicted_l_window.tolist()
                Y_original_window_list += Y_original_l_window.tolist()

                # 如果不允许重复采样，移除已采样的数据
                if bool(flag_replacement) == False:
                    # If not flag_replacement than remove vectors
                    per_label_E[str(l)] = np.delete(per_label_E[str(l)], l_idxs, 0)
                    per_label_Y_predicted[str(l)] = np.delete(per_label_Y_predicted[str(l)], l_idxs, 0)
                    per_label_Y_original[str(l)] = np.delete(per_label_Y_original[str(l)], l_idxs, 0)

            # 处理剩余样本数，随机从标签中选择额外的样本
            if n_residual_samples != 0:
                count_residual = 0
                while count_residual < n_residual_samples:

                    random_idx_l = np.random.choice(len(label_list), 1, replace=True)[0]  # 随机选择一个标签索引
                    random_l = label_list[random_idx_l]  # 标签值

                    m_l = len(per_label_E[str(random_l)])  # 当前标签的数据总量
                    # 如果某个标签没有数据，则跳过采样
                    if m_l == 0:
                        print(f"警告：标签 {l} 没有样本可供采样，跳过该标签。")
                        continue
                    idx = np.random.choice(m_l, 1, replace=False)  # 从当前标签中随机选择一个样本
                    E_l_window = per_label_E[str(random_l)][idx]
                    Y_predicted_l_window = per_label_Y_predicted[str(random_l)][idx]
                    Y_original_l_window = per_label_Y_original[str(random_l)][idx]

                    # 将额外样本添加到当前窗口列表
                    E_window_list += E_l_window.tolist()
                    Y_predicted_window_list += Y_predicted_l_window.tolist()
                    Y_original_window_list += Y_original_l_window.tolist()

                    count_residual += 1

                    # 如果不允许重复采样，移除已采样的数据
                    if bool(flag_replacement) == False:
                        # If not flag_replacement than remove vectors
                        per_label_E[str(random_l)] = np.delete(per_label_E[str(random_l)], idx, 0)
                        per_label_Y_predicted[str(random_l)] = np.delete(per_label_Y_predicted[str(random_l)],
                                                                         idx, 0)
                        per_label_Y_original[str(random_l)] = np.delete(per_label_Y_original[str(random_l)],
                                                                        idx, 0)

            # 将当前窗口添加到窗口列表
            E_windows.append(np.array(E_window_list))
            Y_predicted_windows.append(np.array(Y_predicted_window_list))
            Y_original_windows.append(np.array(Y_original_window_list))

        return E_windows, Y_predicted_windows, Y_original_windows

    @staticmethod
    def _proportional_sampling(label_list, E, Y_predicted, Y_original, window_size, n_windows, flag_replacement,
                               proportions_dict):
        per_label_E = {}
        per_label_Y_predicted = {}
        per_label_Y_original = {}

        # Dictionary to keep track of samples per label based on proportions
        n_samples_per_label = {str(l): int(proportions_dict[str(l)] * window_size) for l in label_list}
        total_samples = sum(n_samples_per_label.values())
        n_residual_samples = window_size - total_samples  # Adjust for any rounding errors in proportions

        for l in label_list:
            per_label_E[str(l)] = E[Y_original == l].copy()
            per_label_Y_predicted[str(l)] = Y_predicted[Y_original == l].copy()
            per_label_Y_original[str(l)] = Y_original[Y_original == l].copy()

        E_windows = []
        Y_predicted_windows = []
        Y_original_windows = []

        for i in range(n_windows):
            E_window_list = []
            Y_predicted_window_list = []
            Y_original_window_list = []

            for l in label_list:
                m_l = len(per_label_E[str(l)])
                n_samples = n_samples_per_label[str(l)]
                try:
                    l_idxs = np.random.choice(m_l, n_samples, replace=flag_replacement)
                except:
                    print(f"error: {l} , {m_l}")

                E_l_window = per_label_E[str(l)][l_idxs]
                Y_predicted_l_window = per_label_Y_predicted[str(l)][l_idxs]
                Y_original_l_window = per_label_Y_original[str(l)][l_idxs]

                E_window_list += E_l_window.tolist()
                Y_predicted_window_list += Y_predicted_l_window.tolist()
                Y_original_window_list += Y_original_l_window.tolist()

                if not flag_replacement:
                    # If not flag_replacement then remove vectors
                    per_label_E[str(l)] = np.delete(per_label_E[str(l)], l_idxs, 0)
                    per_label_Y_predicted[str(l)] = np.delete(per_label_Y_predicted[str(l)], l_idxs, 0)
                    per_label_Y_original[str(l)] = np.delete(per_label_Y_original[str(l)], l_idxs, 0)

            # Handling residual samples due to rounding errors in proportions
            if n_residual_samples > 0:
                labels, counts = np.unique(Y_original, return_counts=True)
                label_distribution = counts / counts.sum()
                additional_labels = np.random.choice(labels, n_residual_samples, replace=True, p=label_distribution)

                for l in additional_labels:
                    m_l = len(per_label_E[str(l)])
                    if m_l > 0:
                        idx = np.random.choice(m_l, 1, replace=False)
                        E_l_window = per_label_E[str(l)][idx]
                        Y_predicted_l_window = per_label_Y_predicted[str(l)][idx]
                        Y_original_l_window = per_label_Y_original[str(l)][idx]

                        E_window_list += E_l_window.tolist()
                        Y_predicted_window_list += Y_predicted_l_window.tolist()
                        Y_original_window_list += Y_original_l_window.tolist()

                        if not flag_replacement:
                            # If not flag_replacement then remove vectors
                            per_label_E[str(l)] = np.delete(per_label_E[str(l)], idx, 0)
                            per_label_Y_predicted[str(l)] = np.delete(per_label_Y_predicted[str(l)], idx, 0)
                            per_label_Y_original[str(l)] = np.delete(per_label_Y_original[str(l)], idx, 0)

            E_windows.append(np.array(E_window_list))
            Y_predicted_windows.append(np.array(Y_predicted_window_list))
            Y_original_windows.append(np.array(Y_original_window_list))

            print(create_proportions_dict(Y_original_window_list))

        return E_windows, Y_predicted_windows, Y_original_windows


    @staticmethod
    def _shuffle_dataset(E, Y_predicted, Y_original):
        p = np.random.permutation(len(E))
        E = E[p]
        Y_original = Y_original[p]
        Y_predicted = Y_predicted[p]
        return E, Y_predicted, Y_original

    def shuffle_datasets(self):
        p = np.random.permutation(len(self.E))
        self.E = self.E[p]
        self.Y_original = self.Y_original[p]
        self.Y_predicted = self.Y_predicted[p]

        if self.E_drifted is not None:
            p_drifted = np.random.permutation(len(self.E_drifted))
            self.E_drifted = self.E_drifted[p_drifted]
            self.Y_original_drifted = self.Y_original_drifted[p_drifted]
            self.Y_predicted_drifted = self.Y_predicted_drifted[p_drifted]
        return




if __name__ == '__main__':
    dataset_name = "20_newsgroups"
    use_case_name = "bert_0_1_3"

    training_label_list = [0, 1, 2]
    drifted_label_list = [3, 4]

    embedding_size = 768

    baseline_dataset = "test"
    baseline_name = "baseline_test"

    train_size = 10000
    test_size = 5000
    new_unseen_size = 5000
    drifted_size = 3000

    batch_n_pc = 100
    per_label_n_pc = 50

    E_train = random.rand(train_size, embedding_size)
    Y_train = np.random.choice(3, train_size)

    E_test = random.rand(test_size, embedding_size)
    Y_test = np.random.choice(3, test_size)

    E_new_unseen = random.rand(new_unseen_size, embedding_size)
    Y_original_new_unseen = np.random.choice(3, new_unseen_size)
    Y_predicted_new_unseen = Y_original_new_unseen

    E_drifted = random.rand(drifted_size, embedding_size)
    Y_original_drifted = np.random.choice(2, drifted_size)
    Y_original_drifted = Y_original_drifted+3
    Y_predicted_drifted = Y_original_drifted


    wg = WindowsGenerator(training_label_list, drifted_label_list, E_new_unseen, Y_predicted_new_unseen, Y_original_new_unseen,
                          E_drifted, Y_predicted_drifted, Y_original_drifted)

    #E_windows, Y_predicted_windows, Y_original_windows = wg.balanced_without_drift_windows_generation(40, 3, flag_shuffle=True, flag_replacement=False)
    #E_windows, Y_predicted_windows, Y_original_windows = wg.balanced_constant_drift_windows_generation(40, 3, 0.10, flag_shuffle=True, flag_replacement=False)
    E_windows, Y_predicted_windows, Y_original_windows = wg.balanced_incremental_drift_windows_generation(window_size=40,
                                                                                                          n_windows=10,
                                                                                                          starting_drift_percentage=0.1,
                                                                                                          drift_increase_rate=0.25,
                                                                                                          drift_offset=4,
                                                                                                          flag_shuffle=True,
                                                                                                          flag_replacement=True)

    print(E_windows)
    print("end main")