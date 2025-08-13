import torch
import torch.optim as optim
import copy
import torch.nn.functional as f

class DataSelectionStrategy(object):
    """Data Selection Strategy.
    
    Attributes:
        trainloader: Train dataloader.
        valloader: Validation dataloader.
        model: Train model.
        num_classes: Number of classes.

        x linear_layer: If True, we use the last layer weights and biases gradients.
        x               If False, we use the last layer biases gradients.

        linear_layer:
        If True, the gradients are computed for both the last layer outputs (logits)
        and extended to the embedding layer (second-to-last layer).
        This includes the contribution of the embedding layer's output to the final gradients.

        If False, only the gradients for the last layer outputs (logits) are computed,
        without extending to the embedding layer.

        linear_layer:
        如果为 True，则计算最后一层输出（logits）的梯度，并扩展到嵌入层（倒数第二层）。
        这包括嵌入层输出对最终梯度的贡献。

        如果为 False，则仅计算最后一层输出（logits）的梯度，不对嵌入层进行扩展。

        loss: Loss function.
        device: Cuda device number.
    """
    def __init__(self, trainloader, valloader, model, num_classes, linear_layer, loss, device):
        self.trainloader = trainloader
        self.valloader = valloader
        self.model = model
        self.N_trn = len(trainloader.sampler)
        self.N_val = len(valloader.sampler)
        # 每个样本的梯度
        self.grads_per_elem = None
        # 验证集的梯度
        self.val_grads_per_elem = None
        self.numSelected = 0
        # 是否基于最后一层的权重和偏置计算梯度
        self.linear_layer = linear_layer
        self.num_classes = num_classes
        self.trn_lbls = None
        self.val_lbls = None
        self.loss = loss
        self.device = device

    def select(self, budget, model_params):
        pass

    def get_labels(self, valid=False):
        for batch_idx, (inputs, targets) in enumerate(self.trainloader):
            if batch_idx == 0:
                self.trn_lbls = targets.view(-1, 1)
            else:
                self.trn_lbls = torch.cat((self.trn_lbls, targets.view(-1, 1)), dim=0)
        self.trn_lbls = self.trn_lbls.view(-1)

        if valid:
            for batch_idx, (inputs, targets) in enumerate(self.valloader):
                if batch_idx == 0:
                    self.val_lbls = targets.view(-1, 1)
                else:
                    self.val_lbls = torch.cat((self.val_lbls, targets.view(-1, 1)), dim=0)
            self.val_lbls = self.val_lbls.view(-1)

    def compute_gradients(self, valid=False, perBatch=False, perClass=False, groups=[], x_all=[], y_all=[]):
        """Compute the gradient of each sample or per segment.

        Args:
            valid: If True, the function also computes the validation gradients.
            perBatch: If True, the function computes the gradients of each mini-batch.
            perClass: If True, the function computes the gradients using perclass dataloaders.
            groups: Data segment groups.
            x_all: Data.
            y_all: Label.
        Returns:
            None.
        """
        # 获取隐藏层的特征维度
        embDim = self.model.get_embedding_dim()

        # 获取训练集和验证集的数据加载器
        trainloader = self.trainloader
        valloader = self.valloader

        # 遍历每个数据段
        for group_idx in range(len(groups)):
            # 获取当前分组的数据和标签
            inputs = torch.Tensor(x_all[groups[group_idx]])
            # targets = torch.Tensor(y_all[groups[group_idx]])
            targets = torch.tensor(y_all[groups[group_idx]], dtype=torch.int64).to(self.device)
            inputs, targets = inputs.to(self.device), targets.to(self.device, non_blocking=True, dtype=torch.int64)

            # 第一个数据段的处理
            if group_idx == 0:
                # 通过模型获取输出层和隐藏层的输出
                out, l1 = self.model(inputs, last=True, freeze=True)
                self.init_train_out = out
                self.init_train_l1 = l1
                self.y_train = targets.view(-1, 1)
                # 计算损失
                loss = self.loss(out, targets).sum()
                # 计算损失对最终输出层的梯度
                l0_grads = torch.autograd.grad(loss, out)[0]
                if self.linear_layer:
                    # 将梯度扩展到隐藏层
                    l0_expand = torch.repeat_interleave(l0_grads, embDim, dim=1)
                    l1_grads = l0_expand * l1.repeat(1, self.num_classes)
                if group_idx == len(groups)-1:
                    if self.linear_layer:
                        # 保存每个样本的梯度
                        l0_grads_sample = copy.deepcopy(l0_grads)
                        l1_grads_sample = copy.deepcopy(l1_grads)
                        self.grads_new = torch.cat((l0_grads_sample, l1_grads_sample), dim=1)
                    else:
                        self.grads_new = l0_grads
                if perBatch:
                    # 如果需要按小批量计算，取每个批次的均值梯度
                    l0_grads = l0_grads.mean(dim=0).view(1, -1)
                    if self.linear_layer:
                        l1_grads = l1_grads.mean(dim=0).view(1, -1)

            # 处理其余数据段
            else:
                # 通过模型获取输出层和隐藏层的输出
                out, l1 = self.model(inputs, last=True, freeze=True)
                # 累加训练集的输出和隐藏层特征
                self.init_train_out = torch.cat((self.init_train_out, out), dim=0)
                self.init_train_l1 = torch.cat((self.init_train_l1, l1), dim=0)
                self.y_train = torch.cat((self.y_train, targets.view(-1, 1)), dim=0)
                # 计算损失
                loss = self.loss(out, targets).sum()
                # 计算损失对最终输出层的梯度
                batch_l0_grads = torch.autograd.grad(loss, out)[0]
                if self.linear_layer:
                    # 将梯度扩展到隐藏层
                    batch_l0_expand = torch.repeat_interleave(batch_l0_grads, embDim, dim=1)
                    batch_l1_grads = batch_l0_expand * l1.repeat(1, self.num_classes)
                if group_idx == len(groups)-1:
                    # 保存每个样本的梯度
                    if self.linear_layer:
                        l0_grads_sample = copy.deepcopy(batch_l0_grads)
                        l1_grads_sample = copy.deepcopy(batch_l1_grads)
                        self.grads_new = torch.cat((l0_grads_sample, l1_grads_sample), dim=1)
                    else:
                        self.grads_new = batch_l0_grads
                if perBatch:
                    # 如果需要按小批量计算，取每个批次的均值梯度
                    batch_l0_grads = batch_l0_grads.mean(dim=0).view(1, -1)
                    if self.linear_layer:
                        batch_l1_grads = batch_l1_grads.mean(dim=0).view(1, -1)
                # 累加梯度
                l0_grads = torch.cat((l0_grads, batch_l0_grads), dim=0)
                if self.linear_layer:
                    l1_grads = torch.cat((l1_grads, batch_l1_grads), dim=0)

        # 保存每个样本的最终梯度（包括隐藏层和输出层）
        if self.linear_layer:
            self.grads_per_elem = torch.cat((l0_grads, l1_grads), dim=1)
        else:
            self.grads_per_elem = l0_grads

        # 如果需要计算验证集的梯度
        if valid:
            for batch_idx, (inputs, targets) in enumerate(valloader):
                # 将验证集数据移动到指定设备
                inputs, targets = inputs.to(self.device), targets.to(self.device, non_blocking=True)
                if batch_idx == 0:
                    # 计算验证集的初始梯度
                    out, l1 = self.model(inputs, last=True, freeze=False)
                    loss = self.loss(out, targets).sum()
                    l0_grads = torch.autograd.grad(loss, out)[0]
                    if self.linear_layer:
                        l0_expand = torch.repeat_interleave(l0_grads, embDim, dim=1)
                        l1_grads = l0_expand * l1.repeat(1, self.num_classes)
                    if perBatch:
                        # 如果需要按小批量计算，取每个批次的均值梯度
                        l0_grads = l0_grads.mean(dim=0).view(1, -1)
                        if self.linear_layer:
                            l1_grads = l1_grads.mean(dim=0).view(1, -1)
                else:
                    # 累加验证集的梯度
                    out, l1 = self.model(inputs, last=True, freeze=False)
                    loss = self.loss(out, targets).sum()
                    batch_l0_grads = torch.autograd.grad(loss, out)[0]
                    if self.linear_layer:
                        batch_l0_expand = torch.repeat_interleave(batch_l0_grads, embDim, dim=1)
                        batch_l1_grads = batch_l0_expand * l1.repeat(1, self.num_classes)
                    if perBatch:
                        batch_l0_grads = batch_l0_grads.mean(dim=0).view(1, -1)
                        if self.linear_layer:
                            batch_l1_grads = batch_l1_grads.mean(dim=0).view(1, -1)
                            l0_grads = torch.cat((l0_grads, batch_l0_grads), dim=0)
                    if self.linear_layer:
                        l1_grads = torch.cat((l1_grads, batch_l1_grads), dim=0)
            # 清除缓存以释放显存
            torch.cuda.empty_cache()
            # 保存验证集的梯度
            if self.linear_layer:
                self.val_grads_per_elem = torch.cat((l0_grads, l1_grads), dim=1)
            else:
                self.val_grads_per_elem = l0_grads

    def update_model(self, model_params):
        """Update the model parameters.

        Args:
            model_params: Model parameters.
        Returns:
            None.
        """
        self.model.load_state_dict(model_params)
