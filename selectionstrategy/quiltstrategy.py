import math
import random
import time
import copy
import torch
import torch.nn.functional as F
from .dataselectionstrategy import DataSelectionStrategy
from torch.utils.data import Subset, DataLoader
import numpy as np
import torch.nn.functional as f
from numpy.linalg import norm
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from scipy.stats import wasserstein_distance


class QuiltStrategy(DataSelectionStrategy):
    """Quilt data segment selection strategy.

    Attributes:
        trainloader: Train dataloader.
        valloader: Validation dataloader.
        model: Train model.
        loss_func: Loss function.
        eta: Learning rate.
        device: Cuda device number.
        num_classes: Number of classes.
        linear_layer: If True, we use the last layer weights and biases gradients.
                      If False, we use the last layer biases gradients.
        selection_type: If 'PerBatch', Quilt algorithm is applied on each minibatch data points.
    """
    def __init__(self, trainloader, valloader, model, 
                loss_func, eta, device, num_classes, 
                linear_layer, selection_type, greedy,
                r=15):
        super().__init__(trainloader, valloader, model, num_classes, linear_layer, loss_func, device)
        self.eta = eta
        self.init_out = list()
        self.init_l1 = list()
        self.selection_type = selection_type

    def _update_grads_val(self, grads_curr=None, first_init=False):
        """Update the gradient values.
        
        Args:
            grads_curr: Gradients of the current element.
            first_init: Gradient initialization.
        Returns:
            None.
        """
        self.model.zero_grad()  # 清除模型梯度
        embDim = self.model.get_embedding_dim()  # 获取模型的嵌入维度
        
        valloader = self.valloader  # 验证集加载器
        
        if first_init:  # 初次初始化梯度
            for batch_idx, (inputs, targets) in enumerate(valloader):
                inputs, targets = inputs.to(self.device), targets.to(self.device, non_blocking=True)
                if batch_idx == 0:
                    # 获取模型的输出层和隐藏层的输出
                    out, l1 = self.model(inputs, last=True, freeze=True)
                    # 计算损失
                    loss = self.loss(out, targets).sum()
                    # 计算输出层的梯度
                    l0_grads = torch.autograd.grad(loss, out)[0]
                    if self.linear_layer:
                        # 扩展梯度到隐藏层
                        l0_expand = torch.repeat_interleave(l0_grads, embDim, dim=1)
                        l1_grads = l0_expand * l1.repeat(1, self.num_classes)   
                    self.init_out = out  # 保存初始输出
                    self.init_l1 = l1  # 保存初始隐藏层输出
                    self.y_val = targets.view(-1, 1)  # 保存目标标签
                    if self.selection_type == 'PerBatch':
                        # 如果按批次选择，计算每批次的均值梯度
                        l0_grads = l0_grads.mean(dim=0).view(1, -1)
                        if self.linear_layer:
                            l1_grads = l1_grads.mean(dim=0).view(1, -1)
                    
                else:
                    # 处理后续批次数据
                    out, l1 = self.model(inputs, last=True, freeze=True)
                    loss = self.loss(out, targets).sum()
                    batch_l0_grads = torch.autograd.grad(loss, out)[0]
                    if self.linear_layer:
                        batch_l0_expand = torch.repeat_interleave(batch_l0_grads, embDim, dim=1)
                        batch_l1_grads = batch_l0_expand * l1.repeat(1, self.num_classes)
                    if self.selection_type == 'PerBatch':
                        batch_l0_grads = batch_l0_grads.mean(dim=0).view(1, -1)
                        if self.linear_layer:
                            batch_l1_grads = batch_l1_grads.mean(dim=0).view(1, -1)
                            
                    self.init_out = torch.cat((self.init_out, out), dim=0)
                    self.init_l1 = torch.cat((self.init_l1, l1), dim=0)
                    self.y_val = torch.cat((self.y_val, targets.view(-1, 1)), dim=0)
                    
                    l0_grads = torch.cat((l0_grads, batch_l0_grads), dim=0)
                    if self.linear_layer:
                        l1_grads = torch.cat((l1_grads, batch_l1_grads), dim=0)


        elif grads_curr is not None:
            # 非初始更新（使用 `grads_curr` 更新验证集梯度）
            # 更新模型输出值
            out_vec = self.init_out - (
                    self.eta * grads_curr[0][0:self.num_classes].view(1, -1).expand(self.init_out.shape[0], -1))

            if self.linear_layer:
                # 如果启用了线性层，更新隐藏层梯度
                out_vec = out_vec - (self.eta * torch.matmul(self.init_l1, grads_curr[0][self.num_classes:].view(
                    self.num_classes, -1).transpose(0, 1)))

            # 计算新的损失
            loss = self.loss(out_vec, self.y_val.view(-1)).sum()
            # 计算新的输出层梯度
            l0_grads = torch.autograd.grad(loss, out_vec)[0]
            if self.linear_layer:
                # 如果启用了线性层，扩展梯度到隐藏层
                l0_expand = torch.repeat_interleave(l0_grads, embDim, dim=1)
                l1_grads = l0_expand * self.init_l1.repeat(1, self.num_classes)

            # 如果选择按批次计算梯度
            if self.selection_type == 'PerBatch':
                b = int(self.y_val.shape[0]/self.valloader.batch_size)+1
                l0_grads = torch.chunk(l0_grads, b, dim=0)
                new_t = []
                for i in range(len(l0_grads)):
                    new_t.append(torch.mean(l0_grads[i], dim=0).view(1, -1))
                l0_grads = torch.cat(new_t, dim=0)
                
                if self.linear_layer:
                    l1_grads = torch.chunk(l1_grads, b, dim=0)
                    new_t = []
                    for i in range(len(l1_grads)):
                        new_t.append(torch.mean(l1_grads[i], dim=0).view(1, -1))
                    l1_grads = torch.cat(new_t, dim=0)
        # 保存最终的验证集梯度
        if self.linear_layer:
            self.grads_val_curr = torch.mean(torch.cat((l0_grads, l1_grads), dim=1), dim=0).view(-1, 1)
        else:
            self.grads_val_curr = torch.mean(l0_grads, dim=0).view(-1, 1)
        

    def eval_taylor_modular(self, grads):
        """Evaluate gradients.

        Args:
            grads: Gradients.
        Returns:
            gains: Inner product of two tensors.
            disps: L2 norm distance of two tensors.
        """
        grads_val = self.grads_val_curr
        with torch.no_grad():         
            gains = torch.matmul(grads, grads_val)
            
            grads_val_flip = grads_val.view(-1)
            disps = torch.norm(grads - grads_val.view(-1), dim=1)

        return gains, disps

    def _update_gradients_subset(self, grads, element):
        """Update gradients by adding element.

        Args:
            grads: Gradients.
            element: Element that need to be added to the gradients.
        Returns:
            None.
        """
        grads += self.grads_per_elem[element].sum(dim=0)

    def greedy_algo(self, gain_th, disp_th):
        """Greedy algorithm of data segment selection.

        Args:
            gain_th: Gain threshold value.
            disp_th: Disparity threshold value.
        Returns:
            Selected data segments.
        """
        # 初始化变量
        greedySet = list()
        N = self.grads_per_elem.shape[0]  # 样本总数
        
        self.last = N-1  # 保证最后一个数据段一定会被选中
        remainSet = list(range(N))  # 初始化剩余数据段集合（所有数据段的索引）

        # 从剩余的数据集中提取每个样本的梯度
        rem_grads = self.grads_per_elem[remainSet]

        # 使用评估函数计算 Gain 分数和 Disparity 分数
        gains, disps = self.eval_taylor_modular(rem_grads)

        # 将 Gain 和 Disparity 分数从张量转换为 NumPy 数组，方便后续操作
        gains = gains.view(-1).cpu().detach().numpy()
        disps = disps.view(-1).cpu().detach().numpy()

        # 创建 MinMaxScaler，目标范围 [0, 10]
        scaler_gains = MinMaxScaler(feature_range=(0, 10))
        scaler_disps = MinMaxScaler(feature_range=(0, 10))

        scaling_factor = 1e10

        # 分别缩放 gains 和 disps
        scaled_gains = scaler_gains.fit_transform((gains * scaling_factor).reshape(-1, 1)).flatten()
        scaled_disps = scaler_disps.fit_transform((disps * scaling_factor).reshape(-1, 1)).flatten()

        gains = scaled_gains
        disps = scaled_disps

        # 遍历所有样本，选择符合条件的数据段
        for i in range(len(gains)):
            # 如果当前数据段的 Gain 分数大于阈值，且 Disparity 分数小于阈值
            if gains[i] > gain_th and disps[i] < disp_th:
                bestId = [remainSet[i]]  # 当前数据段的索引
                greedySet.append(bestId[0])  # 将该数据段添加到贪心集合中

        # 确保最后一个数据段（索引为 self.last）一定会被选择
        if self.last not in list(greedySet):
            greedySet.append(self.last)

        # 返回被选数据段的索引列表和对应的权重列表（统一设置为 1）
        return list(greedySet), [1] * len(list(greedySet))


    def select(self, model_params, groups, x_all, y_all, gain_th, disp_th):
        """Data selection.

        Args:
            model_params: Model parameters.
            groups: Data segment groups.
            x_all: Data.
            y_all: Label.
            gain_th: Gain threshold value.
            disp_th: Disparity threshold value.
        Returns:
            List containing indices of the best data subsets.
        """
        idxs = []
        gammas = []
        
        self.update_model(model_params)
        self.compute_gradients(perBatch=True, groups=groups, x_all=x_all, y_all=y_all)
        self._update_grads_val(first_init=True)

        idxs_temp, gammas_temp = self.greedy_algo(gain_th, disp_th)

        batch_wise_indices = list(groups)

        for i in range(len(idxs_temp)):
            tmp = batch_wise_indices[idxs_temp[i]]
            idxs.extend(tmp)
            gammas.extend([gammas_temp[i]] * len(tmp))

        idxs = list(set(idxs))
        gammas = [1] * len(idxs)
        
        return idxs, torch.FloatTensor(gammas)

    # ===================================================================
    # START: 新增的先进策略方法 (New Advanced Strategy Methods)
    # ===================================================================

    def _get_per_sample_grads_advanced(self, dataloader):
        """为新策略计算并返回每个样本的梯度。"""
        self.model.eval()
        per_sample_grads = []
        # 获取模型参数列表
        params = list(filter(lambda p: p.requires_grad, self.model.parameters()))

        for inputs, targets in dataloader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            for i in range(inputs.size(0)):
                self.model.zero_grad()
                sample_input = inputs[i].unsqueeze(0)
                sample_target = targets[i].unsqueeze(0)

                loss = self.loss(self.model(sample_input), sample_target)
                grads = torch.autograd.grad(loss, params)

                flat_grads = torch.cat([g.contiguous().view(-1) for g in grads])
                per_sample_grads.append(flat_grads.cpu())

        return torch.stack(per_sample_grads)

    def _calculate_ns_score_advanced(self, grads_h, grads_v):
        """计算1D投影的Wasserstein距离。"""
        if grads_h.numel() == 0 or grads_v.numel() == 0:
            return 0.0

        avg_grad_v = torch.mean(grads_v, dim=0)
        projection_direction = torch.nn.functional.normalize(avg_grad_v, p=2, dim=0)

        projected_h = torch.matmul(grads_h, projection_direction).numpy()
        projected_v = torch.matmul(grads_v, projection_direction).numpy()

        return wasserstein_distance(projected_h, projected_v)

    def _lissa_inverse_hvp_advanced(self, v, val_loader, damping=1e-3, recursion_depth=5, scale=1e4):
        """
        Approximates the Inverse-Hessian-Vector Product H⁻¹v using the LiSSA algorithm.
        FIXED and OPTIMIZED version.
        """
        self.model.eval()
        params = list(filter(lambda p: p.requires_grad, self.model.parameters()))

        ihvp = v.clone()

        # Create an infinite iterator for the validation loader for easy sampling
        val_iterator = iter(val_loader)

        for _ in range(recursion_depth):
            try:
                # Sample one batch from the validation set for this iteration
                val_inputs, val_targets = next(val_iterator)
            except StopIteration:
                # If the iterator is exhausted, reset it
                val_iterator = iter(val_loader)
                val_inputs, val_targets = next(val_iterator)

            val_inputs, val_targets = val_inputs.to(self.device), val_targets.to(self.device)

            # --- FIX: Calculate loss INSIDE the loop using a single batch ---
            # This creates a new computation graph for every iteration.
            stochastic_val_loss = self.loss(self.model(val_inputs), val_targets)
            # -----------------------------------------------------------------

            self.model.zero_grad()

            # Calculate the Hessian-vector product (HvP)
            grad_params = torch.autograd.grad(stochastic_val_loss, params, create_graph=True)
            flat_grad = torch.cat([g.view(-1) for g in grad_params])
            grad_vector_product = torch.dot(flat_grad, ihvp.to(self.device))
            hvp = torch.autograd.grad(grad_vector_product, params, retain_graph=False)  # No need to retain graph here
            flat_hvp = torch.cat([g.contiguous().view(-1) for g in hvp]).cpu()

            # LiSSA update rule
            ihvp = v + (1 - damping) * ihvp - flat_hvp / scale

        return ihvp / scale

    def _calculate_ps_score_advanced(self, grad_h, avg_grad_v, val_loader):
        """为单个历史样本计算影响函数分数。"""
        inverse_hvp = self._lissa_inverse_hvp_advanced(grad_h, val_loader)
        ps_score = -torch.dot(avg_grad_v, inverse_hvp)
        return ps_score.item()

    def select_advanced(self, budget):
        """
        基于DSS置信度分数从trainloader中选择数据子集。
        """
        self.update_model(self.model.state_dict())
        scaler = MinMaxScaler()

        print("Adv. Strategy: Calculating per-sample gradients for historical window...")
        grads_h = self._get_per_sample_grads_advanced(self.trainloader)

        print("Adv. Strategy: Calculating per-sample gradients for validation set...")
        grads_v = self._get_per_sample_grads_advanced(self.valloader)
        avg_grad_v = torch.mean(grads_v, dim=0)

        print("Adv. Strategy: Calculating NS Score (Wasserstein Distance)...")
        ns_score = self._calculate_ns_score_advanced(grads_h, grads_v)
        ns_prime = scaler.fit_transform(np.array([[0], [ns_score]]))[1, 0]
        print(f"  NS Score: {ns_score:.4f}, Normalized NS' Score: {ns_prime:.4f}")

        ps_scores = []
        print(f"Adv. Strategy: Calculating PS Scores for {len(grads_h)} samples...")
        for i, grad_h in enumerate(grads_h):
            # if (i + 1) % 10 == 0:
                # print(f"  ...processed {i + 1}/{len(grads_h)}")
            ps_h = self._calculate_ps_score_advanced(grad_h, avg_grad_v, self.valloader)
            ps_scores.append(ps_h)

        # |H| 就是历史窗口中的样本总数
        num_h = len(ps_scores)

        # 如果没有样本，则PS为0
        if num_h > 0:
            # 严格按照公式，计算最终的 PS 分数
            # sum(ps_scores) 对应 Σ_{h=1}^{|H|}
            # / num_h 对应 1/|H|
            # ps_scores 已经包含了负号，所以这里不需要再加
            final_ps_score = sum(ps_scores) / num_h
        else:
            final_ps_score = 0

        cdss_scores = []
        for ps in ps_scores:
            cdss = ps / (1 + ns_prime) if ps > 0 else 0
            cdss_scores.append(cdss)

        cdss_scores = torch.tensor(cdss_scores)

        num_to_select = int(budget)
        if len(cdss_scores) < num_to_select:
            num_to_select = len(cdss_scores)

        _, selected_indices = torch.topk(cdss_scores, k=num_to_select)

        print(f"Adv. Strategy: Selected {len(selected_indices)} samples.")
        return selected_indices.tolist(), torch.ones(len(selected_indices))

    def select_advanced_group(self, budget, segment_length=1):
        """
        基于DSS置信度分数选择数据子集，支持按段(segment)选择。
        此版本采用最高效的实现方式。
        """
        self.update_model(self.model.state_dict())
        scaler = MinMaxScaler()

        # --- 步骤 1: 计算所有基础梯度 ---
        print("Adv. Strategy: Calculating per-sample gradients for historical window...")
        grads_h = self._get_per_sample_grads_advanced(self.trainloader)
        print("Adv. Strategy: Calculating per-sample gradients for validation set...")
        grads_v = self._get_per_sample_grads_advanced(self.valloader)
        avg_grad_v = torch.mean(grads_v, dim=0)

        # --- 步骤 2: 将样本索引按 segment_length 分组 ---
        num_samples = len(grads_h)
        segments = [
            list(range(i, min(i + segment_length, num_samples)))
            for i in range(0, num_samples, segment_length)
        ]
        print(f"Grouped {num_samples} samples into {len(segments)} segments of length {segment_length}.")

        # --- 步骤 3: 【PS 分数的高效计算】 ---
        # 在循环外，一次性计算出所有单个样本的ps_h分数，避免重复计算。
        print(f"Adv. Strategy: Pre-calculating all {len(grads_h)} individual PS scores...")
        all_ps_scores = np.array([
            self._calculate_ps_score_advanced(grad_h, avg_grad_v, self.valloader)
            for grad_h in grads_h
        ])

        # --- 步骤 4: 遍历每个“段”，计算其最终分数 ---
        segment_ns_scores = []
        segment_ps_scores = []
        print(f"Adv. Strategy: Calculating final scores for {len(segments)} segments...")

        for i, seg_indices in enumerate(segments):
            # 【PS 分数】: 直接从预计算的结果中取平均，非常快。
            ps_for_segment = np.mean(all_ps_scores[seg_indices])
            segment_ps_scores.append(ps_for_segment)

            # 【NS 分数】: 必须为每个段重新计算，以捕捉其内部的分布结构。
            grads_for_segment = grads_h[seg_indices]
            ns_for_segment = self._calculate_ns_score_advanced(grads_for_segment, grads_v)
            segment_ns_scores.append(ns_for_segment)

        # --- 步骤 5 & 6: 归一化、计算C_DSS并选择最好的段 (代码不变) ---
        normalized_ns_scores = scaler.fit_transform(np.array(segment_ns_scores).reshape(-1, 1)).flatten()

        segment_cdss_scores = []
        for ps, ns_prime in zip(segment_ps_scores, normalized_ns_scores):
            cdss = ps / (1 + ns_prime) if ps > 0 else 0
            segment_cdss_scores.append(cdss)

        sorted_segment_indices = np.argsort(segment_cdss_scores)[::-1]

        final_selected_indices = []
        for seg_idx in sorted_segment_indices:
            if len(final_selected_indices) >= budget:
                break
            final_selected_indices.extend(segments[seg_idx])

        final_selected_indices = final_selected_indices[:int(budget)]

        print(f"Adv. Strategy: Selected {len(final_selected_indices)} samples from the best segments.")
        return final_selected_indices, torch.ones(len(final_selected_indices))

    # ===================================================================
    # END: 新增的先进策略方法
    # ===================================================================

