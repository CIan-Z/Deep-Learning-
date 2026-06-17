import torch
import torch.nn as nn
from torchsummary import summary # 计算模型参数,查看模型结构
"""
步骤
1.准备数据
2.搭建神经网络
3.模型训练
4.模型测试

神经网络搭建流程
1.定义一个类，继承：nn.Module
2.在__int__（）方法中，搭建
3.在forward()中，完成向前传播
"""
#  todo: 1. 搭建神经网络
class ModelDemo(nn.Module):
    def __init__(self):
        # 初始化父类成员
        super().__init__()
        # 搭建神经网络：隐藏层+输出层
        self.linear1 = nn.Linear(in_features=3, out_features=3)
        self.linear2 = nn.Linear(in_features=3, out_features=2)#权重 W₂ 形状 (2, 3)（注意是 out_features × in_features）。
        self.output = nn.Linear(in_features=2, out_features=2)
        # 对隐藏层进行参数初始化
        # 隐藏层1
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        # 隐藏层2
        nn.init.kaiming_normal(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)
    # 向前传播
    def forward(self,x):
        # 分解版写法
        # x = self.linear1(x) # 加权求和
        # x = torch.sigmoid(x) # 激活函数
        # 合并版写法
        x = torch.sigmoid(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = torch.softmax(self.output(x), dim=-1) #-1表示按行计算，0表示按列计算、

        return x
def train():
    model = ModelDemo()
    my_data = torch.randn(size=(5,3))
    print("Before forward:")
    print("mydata shape", my_data.shape)
    output = model(my_data)
    print("output shape-->", output.shape)
    # 计算模型参数
    # 计算每层每个神经元的w和b个数总和
    summary(model, input_size=(5,3),device='cpu')  #输入数据维度（5，3）,这里报错了，所以增加了device='cpu'
    for name, param in model.named_parameters():
        print(f'name:{name}, param:{param}')
def train2():
    device = torch.device('cpu')
    model = ModelDemo().to(device)
    my_data = torch.randn(5, 3)
    # 再次确认设备
    print("Before forward:")
    print("  model device:", next(model.parameters()).device)
    print("  input device:", my_data.device)
    try:
        output = model(my_data)
        print("Forward succeeded, output device:", output.device)
    except RuntimeError as e:
        print("Error in forward:", e)
    try:
        summary(model, input_size=(5,3))
    except RuntimeError as e:
        print("Error in summary:", e)
def train3():
    print(torch.cuda.is_available())  # 应输出 True
    print(torch.cuda.device_count())  # 查看可用 GPU 数量
    print(torch.cuda.get_device_name(0))  # 查看 GPU 型号
def train4():

        device = torch.device('cuda')  # 或更稳健的判断写法
        model = ModelDemo().to(device)  # 模型移动到 GPU
        my_data = torch.randn(5, 3).to(device)  # 输入也要移到 GPU。 含义：5 个样本，每个样本有 3 个特征。张量内容：5 行 3 列的随机浮点数。
        output = model(my_data)
        print("output device:", output.device)  # cuda:0
        summary(model, input_size=(3,), batch_size=5, device=str(device))#这里使用input_size=(3,), batch_size=5或者input_size=(5,3)（每批5条，每条有3个特征）
        # 或者不指定 device 参数（如果默认设备已经是 cuda）
        for name, param in model.named_parameters():
            print(f'name:{name}, param:{param}')
#todo：模型输入特征数是 3（因为 nn.Linear(3, 3)）→ summary 的 input_size 应写 (3,)，代表单个样本是一个 3 维向量。全连接层期望 (batch, features) 格式
""""
#解释一下每层变化
my_data = torch.randn(5, 3).to(device)   # 形状: (5, 3)
含义：5 个样本，每个样本有 3 个特征。
张量内容：5 行 3 列的随机浮点数。
线性变换 self.linear1(x)：结果形状仍然是 (5, 3)。
此时每个样本从原来的 3 个特征被映射成新的 3 个特征（简单说就是换了组数值）。
激活函数 Sigmoid：将数值压缩到 (0, 1) 区间。
形状不变，仍为 (5, 3)。
该层输出形状：(5, 3)
线性变换：
第二层：self.linear2 + ReLU
输入 (5, 3)，权重 W₂ 形状 (2, 3)（注意是 out_features × in_features）。
矩阵乘法 (5,3) × (3,2)^T 本质上是 (5,3) × (3,2) → (5,2)。
结果形状 (5, 2)，5 个样本，每个样本现在只有 2 个特征。
激活函数 ReLU：
形状不变，还是 (5, 2)。
第三层（输出层）：self.output + Softmax
线性变换：
输入 (5, 2)，权重 W₃ 形状 (2, 2)。
矩阵乘法 (5,2) × (2,2)^T 结果形状 (5, 2)。
此时每个样本得到两个数值（未归一化的“得分”或 logits）。
Softmax 激活（按行计算，dim=-1）：
形状保持 (5, 2)，每一行的两个元素是互斥的类别概率（例如二分类问题）。
最终输出形状：(5, 2)
"""""
if __name__ == "__main__":
    train4()

