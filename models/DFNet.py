import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score

class DFNet(nn.Module):
    def __init__(self, out_dim):
        super(DFNet, self).__init__()
        kernel_size = 8
        channels = [1, 32, 64, 128, 256]
        conv_stride = 1
        pool_stride = 4
        pool_size = 8

        self.conv1 = nn.Conv1d(1, 32, kernel_size, stride=conv_stride)
        self.conv1_1 = nn.Conv1d(32, 32, kernel_size, stride=conv_stride)

        self.conv2 = nn.Conv1d(32, 64, kernel_size, stride=conv_stride)
        self.conv2_2 = nn.Conv1d(64, 64, kernel_size, stride=conv_stride)

        self.conv3 = nn.Conv1d(64, 128, kernel_size, stride=conv_stride)
        self.conv3_3 = nn.Conv1d(128, 128, kernel_size, stride=conv_stride)

        self.conv4 = nn.Conv1d(128, 256, kernel_size, stride=conv_stride)
        self.conv4_4 = nn.Conv1d(256, 256, kernel_size, stride=conv_stride)

        self.batch_norm1 = nn.BatchNorm1d(32)
        self.batch_norm2 = nn.BatchNorm1d(64)
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.batch_norm4 = nn.BatchNorm1d(256)

        self.max_pool_1 = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)
        self.max_pool_2 = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)
        self.max_pool_3 = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)
        self.max_pool_4 = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)

        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        self.dropout3 = nn.Dropout(p=0.1)
        self.dropout4 = nn.Dropout(p=0.1)

        self.fc = nn.Linear(5120, out_dim)

    def get_embedding_dim(self):
        return self.fc.in_features

    def weight_init(self):
        for n, m in self.named_modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
                #                 m.weight.data.xavier_uniform_()
                # print (n)
                torch.nn.init.xavier_uniform(m.weight)
                m.bias.data.zero_()

    def forward(self, inp, last=False, freeze=False):
        x = inp
        if freeze:
            with torch.no_grad():
                # ==== first block ====
                x = F.pad(x, (3, 4))
                x = F.elu((self.conv1(x)))
                x = F.pad(x, (3, 4))
                x = F.elu(self.batch_norm1(self.conv1_1(x)))
                #         x = F.elu(self.conv1_1(x))
                x = F.pad(x, (3, 4))
                x = self.max_pool_1(x)
                x = self.dropout1(x)

                # ==== second block ====
                x = F.pad(x, (3, 4))
                x = F.relu((self.conv2(x)))
                x = F.pad(x, (3, 4))
                x = F.relu(self.batch_norm2(self.conv2_2(x)))
                #         x = F.relu(self.conv2_2(x))
                x = F.pad(x, (3, 4))
                x = self.max_pool_2(x)
                x = self.dropout2(x)

                # ==== third block ====
                x = F.pad(x, (3, 4))
                x = F.relu((self.conv3(x)))
                x = F.pad(x, (3, 4))
                x = F.relu(self.batch_norm3(self.conv3_3(x)))
                #         x = F.relu(self.conv3_3(x))
                x = F.pad(x, (3, 4))
                x = self.max_pool_3(x)
                x = self.dropout3(x)

                # ==== fourth block ====
                x = F.pad(x, (3, 4))
                x = F.relu((self.conv4(x)))
                x = F.pad(x, (3, 4))
                x = F.relu(self.batch_norm4(self.conv4_4(x)))
                #         x = F.relu(self.conv4_4(x))
                x = F.pad(x, (3, 4))
                x = self.max_pool_4(x)
                x = self.dropout4(x)

        else:
            # ==== first block ====
            x = F.pad(x, (3, 4))
            x = F.elu((self.conv1(x)))
            x = F.pad(x, (3, 4))
            x = F.elu(self.batch_norm1(self.conv1_1(x)))
            #         x = F.elu(self.conv1_1(x))
            x = F.pad(x, (3, 4))
            x = self.max_pool_1(x)
            x = self.dropout1(x)

            # ==== second block ====
            x = F.pad(x, (3, 4))
            x = F.relu((self.conv2(x)))
            x = F.pad(x, (3, 4))
            x = F.relu(self.batch_norm2(self.conv2_2(x)))
            #         x = F.relu(self.conv2_2(x))
            x = F.pad(x, (3, 4))
            x = self.max_pool_2(x)
            x = self.dropout2(x)

            # ==== third block ====
            x = F.pad(x, (3, 4))
            x = F.relu((self.conv3(x)))
            x = F.pad(x, (3, 4))
            x = F.relu(self.batch_norm3(self.conv3_3(x)))
            #         x = F.relu(self.conv3_3(x))
            x = F.pad(x, (3, 4))
            x = self.max_pool_3(x)
            x = self.dropout3(x)

            # ==== fourth block ====
            x = F.pad(x, (3, 4))
            x = F.relu((self.conv4(x)))
            x = F.pad(x, (3, 4))
            x = F.relu(self.batch_norm4(self.conv4_4(x)))
            #         x = F.relu(self.conv4_4(x))
            x = F.pad(x, (3, 4))
            x = self.max_pool_4(x)
            x = self.dropout4(x)

        x = x.view(x.size(0), -1)

        # 如果 last=True，返回中间特征
        intermediate_features = x.clone()

        #         x = self.projection(x)

        out  = self.fc(x)

        if last:
            return out, intermediate_features  # 返回输出和展平的特征向量
        return out

    # def forward(self, inp):
    #     x = inp
    #     # ==== first block ====
    #     x = F.pad(x, (3, 4))
    #     x = F.elu((self.conv1(x)))
    #     x = F.pad(x, (3, 4))
    #     x = F.elu(self.batch_norm1(self.conv1_1(x)))
    #     #         x = F.elu(self.conv1_1(x))
    #     x = F.pad(x, (3, 4))
    #     x = self.max_pool_1(x)
    #     x = self.dropout1(x)
    #
    #     # ==== second block ====
    #     x = F.pad(x, (3, 4))
    #     x = F.relu((self.conv2(x)))
    #     x = F.pad(x, (3, 4))
    #     x = F.relu(self.batch_norm2(self.conv2_2(x)))
    #     #         x = F.relu(self.conv2_2(x))
    #     x = F.pad(x, (3, 4))
    #     x = self.max_pool_2(x)
    #     x = self.dropout2(x)
    #
    #     # ==== third block ====
    #     x = F.pad(x, (3, 4))
    #     x = F.relu((self.conv3(x)))
    #     x = F.pad(x, (3, 4))
    #     x = F.relu(self.batch_norm3(self.conv3_3(x)))
    #     #         x = F.relu(self.conv3_3(x))
    #     x = F.pad(x, (3, 4))
    #     x = self.max_pool_3(x)
    #     x = self.dropout3(x)
    #
    #     # ==== fourth block ====
    #     x = F.pad(x, (3, 4))
    #     x = F.relu((self.conv4(x)))
    #     x = F.pad(x, (3, 4))
    #     x = F.relu(self.batch_norm4(self.conv4_4(x)))
    #     #         x = F.relu(self.conv4_4(x))
    #     x = F.pad(x, (3, 4))
    #     x = self.max_pool_4(x)
    #     x = self.dropout4(x)
    #
    #     x = x.view(x.size(0), -1)
    #
    #     #         x = self.projection(x)
    #
    #     x = self.fc(x)
    #
    #     return x

    def extract_features(self, inp):
        # 提取特征的方法，返回展平的特征向量
        x = inp
        # ==== first block ====
        x = F.pad(x, (3, 4))
        x = F.elu((self.conv1(x)))
        x = F.pad(x, (3, 4))
        x = F.elu(self.batch_norm1(self.conv1_1(x)))
        x = F.pad(x, (3, 4))
        x = self.max_pool_1(x)
        x = self.dropout1(x)

        # ==== second block ====
        x = F.pad(x, (3, 4))
        x = F.relu((self.conv2(x)))
        x = F.pad(x, (3, 4))
        x = F.relu(self.batch_norm2(self.conv2_2(x)))
        x = F.pad(x, (3, 4))
        x = self.max_pool_2(x)
        x = self.dropout2(x)

        # ==== third block ====
        x = F.pad(x, (3, 4))
        x = F.relu((self.conv3(x)))
        x = F.pad(x, (3, 4))
        x = F.relu(self.batch_norm3(self.conv3_3(x)))
        x = F.pad(x, (3, 4))
        x = self.max_pool_3(x)
        x = self.dropout3(x)

        # ==== fourth block ====
        x = F.pad(x, (3, 4))
        x = F.relu((self.conv4(x)))
        x = F.pad(x, (3, 4))
        x = F.relu(self.batch_norm4(self.conv4_4(x)))
        x = F.pad(x, (3, 4))
        x = self.max_pool_4(x)
        x = self.dropout4(x)

        x = x.view(x.size(0), -1)  # 展平为一维特征
        return x


def train_model(model, train_features, train_labels, batch_size=32, num_epochs=10, learning_rate=0.001, device=None):
    """
    训练 DFNet 模型。

    :param model: DFNet 模型实例。
    :param train_features: 训练特征。
    :param train_labels: 训练标签。
    :param batch_size: 批量大小。
    :param num_epochs: 训练轮数。
    :param learning_rate: 学习率。
    :param device: 训练设备（CPU 或 GPU）。
    :return: 训练完成的模型。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 将模型移动到设备
    model.to(device)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 构造 DataLoader
    train_dataset = TensorDataset(
        torch.tensor(train_features, dtype=torch.float32).unsqueeze(1),
        torch.tensor(train_labels, dtype=torch.long)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 模型训练
    print("开始训练模型...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

            # 前向传播
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)

            # 反向传播与优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")

    print("训练完成。")
    return model

def test_model(model, test_features, test_labels, batch_size=32, device=None):
    """
    测试 DFNet 模型。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    test_dataset = TensorDataset(
        torch.tensor(test_features, dtype=torch.float32).unsqueeze(1),
        torch.tensor(test_labels, dtype=torch.long)
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

            outputs = model(batch_features)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    print(f"测试集准确率: {accuracy:.4f}")
    return accuracy

def predict(model, features, batch_size, device="cpu"):
    """
    使用模型预测给定特征数据。

    :param model: 训练好的 DFNet 模型。
    :param features: 数据特征矩阵。
    :param batch_size: 批量大小。
    :param device:
    :return: 预测的标签列表。
    """
    model.to(device)
    model.eval()

    dataset = DataLoader(
        torch.tensor(features, dtype=torch.float32).unsqueeze(1),
        batch_size=batch_size,
        shuffle=False
    )

    predictions = []
    with torch.no_grad():
        for batch_features in dataset:
            batch_features = batch_features.to(device)
            outputs = model(batch_features)
            _, preds = torch.max(outputs, 1)
            predictions.extend(preds.cpu().numpy())

    return predictions

def predict_open(model, features, batch_size, threshold=0.5, device="cpu"):
    """
    使用模型预测给定特征数据。

    :param model: 训练好的 DFNet 模型。
    :param features: 数据特征矩阵。
    :param batch_size: 批量大小。
    :param device:
    :return: 预测的标签列表。
    """
    model.to(device)
    model.eval()

    dataset = DataLoader(
        torch.tensor(features, dtype=torch.float32).unsqueeze(1),
        batch_size=batch_size,
        shuffle=False
    )

    predictions = []
    with torch.no_grad():
        for batch_features in dataset:
            batch_features = batch_features.to(device)
            outputs = model(batch_features)
            probs = F.softmax(outputs, dim=1)  # 计算softmax概率
            max_probs, preds = torch.max(probs, dim=1)  # 取最大概率及其对应的类别

            # 如果最大概率小于等于 threshold，则判为未知类（output_dim）
            for prob, pred in zip(max_probs, preds):
                if prob.item() < threshold:  # 若最大概率小于阈值
                    predictions.append(outputs.shape[1])  # 第 output_dim+1 类（索引为 output_dim）
                else:
                    predictions.append(pred.item())

    return predictions