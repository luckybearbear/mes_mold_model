# 模具MES微缩Transformer小模型 完整训练方案（可直接开发落地）

# 一、方案核心目标

开发一款「模具MES专属微缩Transformer小模型」，基于Decoder\-only架构，适配模具工厂工艺、工时、异常、报工等核心业务，实现：

- 输入模具类型/规格，自动生成标准工艺路线

- 输入工序/模具参数，自动估算标准工时

- 输入异常现象，自动分析原因及处理建议

- 输出格式标准化，可直接对接MES系统（JSON/固定句式）

核心约束：轻量化（CPU可训练/推理）、私有化（内网离线）、兼容多工厂术语（通过映射表），无需深度学习/数学基础，基于Python\+PyTorch开发。

# 二、前置准备（1天内完成）

## 2\.1 硬件要求（无需GPU）

- 电脑：普通笔记本/台式机（CPU≥i5，内存≥8G）

- 存储：预留100MB\+空间（语料\+模型文件极小）

## 2\.2 软件环境搭建（复制命令直接执行）

前提：已安装Python 3\.8\+（有基础，跳过Python安装），打开CMD/Terminal，执行以下命令安装依赖：

```bash
# 安装核心依赖（PyTorch+工具库）
pip install torch==2.0.1 numpy==1.24.3 pandas==2.0.3 regex==2023.10.3
# 安装辅助工具（语料处理+模型保存）
pip install tqdm==4.65.0 pickle-mixin==1.0.2
```

验证环境：执行以下代码，无报错即正常（复制到Python脚本运行）：

```python
import torch
print(torch.__version__)  # 输出2.0.1即正常
print(torch.cuda.is_available())  # 输出False没关系，CPU完全够用
```

## 2\.3 开发文件目录（手动创建，固定结构）

```bash
mes_mold_model/  # 主目录
├── data/        # 语料相关
│   ├── raw/     # 原始语料（你整理的工厂数据）
│   └── processed/  # 清洗后的数据（脚本自动生成）
├── model/       # 模型相关
│   ├── model_code.py  # Transformer模型代码
│   └── saved_model/   # 训练后保存的模型（自动生成）
├── scripts/     # 工具脚本
│   ├── data_clean.py  # 语料清洗脚本
│   ├── train.py       # 训练脚本
│   └── infer.py       # 推理测试脚本
└── config/      # 配置文件
    ├── config.py       # 模型超参配置
    └── term_mapping.json  # 工厂术语映射表
```

# 三、语料准备与处理（1天内完成）

## 3\.1 语料要求（核心，决定模型效果）

核心原则：只保留模具MES相关文本，统一用「标准术语」整理，不混入工厂自定义别名（别名靠映射表处理）。

### 3\.1\.1 标准术语（固定，训练时统一用）

- 模具类型：塑胶模、压铸模、五金模

- 标准工序：CNC粗加工、CNC精加工、热处理、磨削、EDM放电、线切割、钳工组装、抛光、试模、改模

- 异常类型：刀具磨损、崩刀、图纸变更、来料延迟、机台故障、试模飞边、尺寸偏差

### 3\.1\.2 语料格式（必须严格遵循，模型学得最快）

全部整理成结构化句式，每一条语料对应一个业务场景，示例如下（复制到 data/raw/corpus\.txt 中）：

```text
模具类型：塑胶模，模腔数：2腔，材质：P20，工艺路线：CNC粗加工→CNC精加工→热处理→EDM放电→抛光→钳工组装→试模，标准工时：CNC粗加工5小时、CNC精加工7小时、EDM放电4小时、抛光3小时
模具类型：压铸模，模腔数：1腔，材质：H13，工艺路线：CNC粗加工→热处理→CNC精加工→磨削→线切割→钳工组装→试模，标准工时：CNC粗加工8小时、热处理6小时、CNC精加工10小时
异常现象：试模飞边，模具类型：塑胶模，异常原因：分型面贴合不良、锁模力不足，处理建议：安排钳工配模、重新调整锁模参数
异常现象：崩刀，工序：CNC粗加工，异常原因：刀具材质不符、切削速度过快，处理建议：更换适配刀具、降低切削速度
模具类型：五金模，模腔数：4腔，材质：718，工艺路线：CNC粗加工→线切割→抛光→钳工组装→试模，标准工时：CNC粗加工3小时、线切割6小时、抛光2小时
```

要求：至少整理100～300条，越多效果越好（无需超过500条，小模型足够），保存为 data/raw/corpus\.txt（UTF\-8编码）。

## 3\.2 语料清洗（执行脚本自动完成）

创建 scripts/data\_clean\.py 文件，复制以下代码（无需修改，直接运行）：

```python
import re
import os

# 配置路径
RAW_PATH = "../data/raw/corpus.txt"
PROCESSED_PATH = "../data/processed/cleaned_corpus.txt"

# 创建输出目录
os.makedirs("../data/processed", exist_ok=True)

def clean_text(text):
    """清洗语料：去特殊符号、空行、多余空格，统一格式"""
    # 去掉特殊符号（保留中文、数字、标点、箭头）
    text = re.sub(r'[#@$&*_~<>=\[\]{}|]', '', text)
    # 去掉多余空格和空行
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    # 统一箭头格式（避免不同写法）
    text = re.sub(r'→|->|→', '→', text)
    # 去掉首尾空白
    text = text.strip()
    return text

def process_corpus():
    """读取原始语料，清洗后保存"""
    try:
        with open(RAW_PATH, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
        # 清洗
        cleaned_text = clean_text(raw_text)
        # 按行分割，去空行
        lines = [line.strip() for line in cleaned_text.split("\n") if line.strip()]
        # 保存清洗后的语料
        with open(PROCESSED_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"语料清洗完成！共 {len(lines)} 条有效语料，保存至 {PROCESSED_PATH}")
    except Exception as e:
        print(f"语料清洗失败：{e}")

if __name__ == "__main__":
    process_corpus()
```

运行脚本：进入scripts目录，执行 `python data\_clean\.py`，生成 cleaned\_corpus\.txt 即完成语料处理。

## 3\.3 术语映射表配置（兼容多工厂）

创建 config/term\_mapping\.json 文件，复制以下模板，替换成你们工厂的自定义别名（后续集成MES时用，训练时不用管）：

```json
{
  "工序映射": {
    "粗铣": "CNC粗加工",
    "精铣": "CNC精加工",
    "数控铣": "CNC粗加工",
    "省模": "抛光",
    "打光": "抛光",
    "放电": "EDM放电",
    "线割": "线切割"
  },
  "模具类型映射": {
    "注塑模": "塑胶模",
    "塑料模": "塑胶模",
    "压铸模": "压铸模",
    "五金模": "五金模"
  },
  "异常映射": {
    "刀具坏了": "刀具磨损",
    "试模出边": "试模飞边",
    "机器故障": "机台故障"
  }
}
```

# 四、模型开发（1天内完成，代码可直接复制）

## 4\.1 超参配置（config/config\.py）

创建 config/config\.py 文件，复制以下代码（无需修改，适配小模型，CPU可跑）：

```python
# 模型超参（固定适配模具MES场景，无需调整）
config = {
    "vocab_size": 8192,          # 词表大小（中文+数字+术语足够）
    "d_model": 128,              # 模型维度
    "n_heads": 4,                # 注意力头数
    "n_layers": 4,               # Transformer层数
    "seq_len": 256,              # 上下文窗口（工序/异常文本足够）
    "dropout": 0.1,              # 防止过拟合
    "batch_size": 8,             # 批次大小（CPU可承受）
    "epochs": 50,                # 训练轮次（足够收敛）
    "lr": 3e-4,                  # 学习率
    "train_data_path": "../data/processed/cleaned_corpus.txt",  # 清洗后语料路径
    "model_save_path": "../model/saved_model/mes_mold_model.pth",  # 模型保存路径
    "device": "cpu"              # 用CPU训练（无需GPU）
}
```

## 4\.2 Transformer模型代码（model/model\_code\.py）

创建 model/model\_code\.py 文件，复制以下代码（完整Decoder\-only架构，无需修改）：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from config.config import config

# 1. 位置编码（Transformer必备，给模型时序信息）
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=config["seq_len"]):
        super().__init__()
        # 位置编码参数（可学习，简化实现）
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model))
    
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        return x + self.pos_emb[:, :x.size(1), :]

# 2. Transformer Decoder 单层
class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=config["dropout"]):
        super().__init__()
        # 掩码多头自注意力（看不到未来位置，自回归必备）
        self.masked_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        # 层归一化
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # 构造掩码：上三角掩码，防止看到未来token
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=config["device"]), diagonal=1).bool()
        
        # 自注意力 + 残差连接 + 层归一化
        attn_out, _ = self.masked_attn(x, x, x, attn_mask=mask)
        x = self.ln1(x + attn_out)
        
        # 前馈网络 + 残差连接 + 层归一化
        ffn_out = self.ffn(x)
        x = self.ln2(x + ffn_out)
        
        return x

# 3. 模具MES微缩模型（完整架构）
class MesMoldMiniModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 词嵌入（将token ID转为向量）
        self.embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        # 位置编码
        self.pos_encoding = PositionalEncoding(config["d_model"])
        # 堆叠Decoder层
        self.decoder_blocks = nn.Sequential(
            *[TransformerDecoderBlock(config["d_model"], config["n_heads"]) for _ in range(config["n_layers"])]
        )
        # 输出层（映射到词表，预测下一个token）
        self.fc_out = nn.Linear(config["d_model"], config["vocab_size"])
    
    def forward(self, x):
        # x: [batch_size, seq_len]（输入token ID）
        # 词嵌入 + 位置编码
        x = self.embedding(x)  # [batch_size, seq_len, d_model]
        x = self.pos_encoding(x)
        
        # 经过Decoder层
        x = self.decoder_blocks(x)
        
        # 输出预测
        output = self.fc_out(x)  # [batch_size, seq_len, vocab_size]
        return output
```

## 4\.3 Tokenizer（词表构建，自动完成）

无需单独开发，训练脚本中会自动基于语料构建词表（字符级\+术语，简化实现，不用复杂BPE），直接复用训练脚本即可。

# 五、模型训练（1天内完成，一键启动）

## 5\.1 训练脚本（scripts/train\.py）

创建 scripts/train\.py 文件，复制以下代码（无需修改，一键启动训练）：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import pickle
import os
from model.model_code import MesMoldMiniModel
from config.config import config

# 1. 构建Tokenizer（基于语料自动生成词表）
class SimpleTokenizer:
    def __init__(self):
        self.vocab = {}
        self.id_to_token = {}
        self.vocab_size = 0
        # 基础字符（中文、数字、标点、箭头）
        self.base_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789，。、？！：；→（）【】"
    
    def build_vocab(self, text):
        """基于语料构建词表"""
        # 收集所有字符
        all_chars = list(self.base_chars) + list(set(text))
        # 去重，排序
        all_chars = sorted(list(set(all_chars)))
        # 构建词表（预留0为padding，1为未知token）
        self.vocab = {char: idx+2 for idx, char in enumerate(all_chars)}
        self.vocab["<pad>"] = 0
        self.vocab["<unk>"] = 1
        self.id_to_token = {idx: char for char, idx in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        print(f"词表构建完成，词表大小：{self.vocab_size}")
        # 保存词表（后续推理用）
        with open("../model/saved_model/tokenizer.pkl", "wb") as f:
            pickle.dump(self, f)
        return self
    
    def encode(self, text, max_len=config["seq_len"]):
        """文本转token ID"""
        tokens = []
        for char in text:
            tokens.append(self.vocab.get(char, self.vocab["<unk>"]))
        #  padding 到最大长度
        if len(tokens) < max_len:
            tokens += [self.vocab["<pad>"]] * (max_len - len(tokens))
        else:
            tokens = tokens[:max_len]
        return torch.tensor(tokens, dtype=torch.long)
    
    def decode(self, token_ids):
        """token ID转文本"""
        text = ""
        for idx in token_ids:
            if idx == self.vocab["<pad>"]:
                break
            text += self.id_to_token.get(idx, "<unk>")
        return text

# 2. 加载语料并预处理
def load_data(tokenizer):
    """加载清洗后语料，转为训练数据"""
    with open(config["train_data_path"], "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    # 编码所有语料
    all_tokens = []
    for line in lines:
        if line.strip():
            tokens = tokenizer.encode(line)
            all_tokens.append(tokens)
    # 转为批次数据
    all_tokens = torch.stack(all_tokens)
    # 构建训练样本（自回归：输入前n-1个token，标签后n-1个token）
    inputs = all_tokens[:, :-1]  # 输入：去掉最后一个token
    labels = all_tokens[:, 1:]   # 标签：去掉第一个token
    return inputs, labels

# 3. 训练主函数
def train():
    # 创建模型保存目录
    os.makedirs(os.path.dirname(config["model_save_path"]), exist_ok=True)
    
    # 1. 构建Tokenizer
    with open(config["train_data_path"], "r", encoding="utf-8") as f:
        corpus_text = f.read()
    tokenizer = SimpleTokenizer().build_vocab(corpus_text)
    
    # 2. 加载训练数据
    inputs, labels = load_data(tokenizer)
    print(f"训练数据加载完成，共 {len(inputs)} 个样本")
    
    # 3. 初始化模型、损失函数、优化器
    model = MesMoldMiniModel().to(config["device"])
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.vocab["<pad>"])  # 忽略padding的损失
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    
    # 4. 开始训练
    model.train()
    for epoch in range(config["epochs"]):
        total_loss = 0.0
        # 按批次训练（CPU可承受）
        for i in tqdm(range(0, len(inputs), config["batch_size"]), desc=f"Epoch {epoch+1}/{config['epochs']}"):
            batch_inputs = inputs[i:i+config["batch_size"]].to(config["device"])
            batch_labels = labels[i:i+config["batch_size"]].to(config["device"])
            
            # 前向传播
            outputs = model(batch_inputs)
            # 计算损失（outputs: [batch, seq_len, vocab_size], labels: [batch, seq_len]）
            loss = criterion(outputs.reshape(-1, config["vocab_size"]), batch_labels.reshape(-1))
            
            # 反向传播+参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 打印每轮损失
        avg_loss = total_loss / (len(inputs) // config["batch_size"] + 1)
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")
    
    # 5. 保存训练好的模型
    torch.save(model.state_dict(), config["model_save_path"])
    print(f"模型训练完成！已保存至：{config['model_save_path']}")
    print("训练结束，可执行 infer.py 测试模型效果")

if __name__ == "__main__":
    train()
```

## 5\.2 启动训练（一键执行）

1. 确认 data/processed/cleaned\_corpus\.txt 已生成（语料清洗完成）；

2. 进入 scripts 目录，执行命令：`python train\.py`；

3. 等待训练完成：CPU训练约20～40分钟（50轮），控制台会打印每轮损失，损失逐步下降即正常；

4. 训练完成后，模型文件（mes\_mold\_model\.pth）和词表（tokenizer\.pkl）会自动保存到 model/saved\_model/ 目录。

注意：如果损失下降缓慢，可将 epochs 调整为60～80，其他参数不变。

# 六、模型测试与推理（1天内完成）

## 6\.1 推理脚本（scripts/infer\.py）

创建 scripts/infer\.py 文件，复制以下代码（可直接测试模型效果）：

```python
import torch
import pickle
from model.model_code import MesMoldMiniModel
from config.config import config

# 加载Tokenizer和模型
def load_model_and_tokenizer():
    # 加载Tokenizer
    with open("../model/saved_model/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    # 加载模型
    model = MesMoldMiniModel().to(config["device"])
    model.load_state_dict(torch.load(config["model_save_path"], map_location=config["device"]))
    model.eval()  # 切换到推理模式
    return model, tokenizer

# 模型推理（自回归生成）
def generate_text(model, tokenizer, prompt, max_gen_len=100):
    """
    prompt: 输入提示（如"模具类型：塑胶模"）
    max_gen_len: 最大生成长度
    return: 生成的完整文本
    """
    # 编码输入提示
    input_tokens = tokenizer.encode(prompt).unsqueeze(0).to(config["device"])  # [1, seq_len]
    generated_tokens = input_tokens.clone()
    
    model.eval()
    with torch.no_grad():  # 推理时不计算梯度，节省资源
        for _ in range(max_gen_len):
            # 前向传播，获取预测结果
            outputs = model(generated_tokens)
            # 取最后一个token的预测概率，选概率最大的token
            next_token = torch.argmax(outputs[:, -1, :], dim=-1).unsqueeze(1)
            # 拼接生成的token
            generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
            # 防止生成过长，提前终止（遇到句号/换行）
            if tokenizer.decode(next_token[0]) in ["。", "\n"]:
                break
    
    # 解码为文本
    generated_text = tokenizer.decode(generated_tokens[0])
    return generated_text

# 测试示例
if __name__ == "__main__":
    # 加载模型和Tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # 测试场景1：生成工艺路线
    prompt1 = "模具类型：塑胶模，模腔数：2腔，材质：P20，工艺路线："
    result1 = generate_text(model, tokenizer, prompt1)
    print("测试1：生成工艺路线")
    print(f"输入：{prompt1}")
    print(f"输出：{result1}\n")
    
    # 测试场景2：估算工时
    prompt2 = "模具类型：压铸模，工序：CNC粗加工，标准工时："
    result2 = generate_text(model, tokenizer, prompt2)
    print("测试2：估算工时")
    print(f"输入：{prompt2}")
    print(f"输出：{result2}\n")
    
    # 测试场景3：异常分析
    prompt3 = "异常现象：试模飞边，模具类型：塑胶模，异常原因："
    result3 = generate_text(model, tokenizer, prompt3)
    print("测试3：异常分析")
    print(f"输入：{prompt3}")
    print(f"输出：{result3}")
```

## 6\.2 测试模型效果

1. 进入 scripts 目录，执行命令：`python infer\.py`；

2. 查看控制台输出，验证3个核心场景是否正常：


    - 工艺路线：是否符合塑胶模/压铸模的标准顺序；

    - 工时估算：是否在语料中常见的范围；

    - 异常分析：是否能正确输出原因和处理建议。

3. 优化方向：如果输出错误/混乱，可增加语料数量（补充到300条），重新执行 train\.py 训练即可。

# 七、后续集成MES（2天内完成，下一步）

模型训练完成并测试通过后，下一步就是封装成API，对接MES系统，核心步骤：

1. 用Flask/FastAPI封装模型为RESTful API（提供现成代码）；

2. 对接术语映射表，实现工厂自定义名称自动转换；

3. MES后端调用API，获取模型输出（结构化JSON）；

4. 测试集成效果，微调模型（如需）。

# 八、关键注意事项（必看）

- 语料是核心：语料越贴合你们工厂实际，模型效果越好，优先整理真实的工序、工时、异常数据；

- 无需GPU：全程CPU可完成，无需配置显卡，普通笔记本即可；

- 不依赖外网：所有操作均在内网完成，数据安全可控；

- 代码可复用：后续新增语料，只需重新执行 data\_clean\.py 和 train\.py，即可更新模型；

- 格式统一：训练语料必须严格遵循示例格式，否则模型难以学习到业务逻辑。

# 九、问题排查（常见报错解决）

1. 报错“找不到文件”：检查文件路径是否正确（严格按照目录结构创建）；

2. 训练时损失不下降：语料数量不足（补充到100条以上），或epochs调整为60\+；

3. 推理输出乱码：语料编码不是UTF\-8，重新保存corpus\.txt为UTF\-8编码；

4. 内存不足：将batch\_size调整为4，其他参数不变。

> （注：文档部分内容可能由 AI 生成）
