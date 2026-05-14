# 模具MES微缩Transformer小模型 - 企业级训练与推理框架

基于 Decoder-only 架构的轻量级 Transformer 模型，参考 [MiniMind](https://github.com/jingyaogong/minimind) 实现，适配模具工厂工艺、工时、异常、报工等核心业务场景。

## 核心能力

- **工艺路线生成**: 输入模具类型/规格，自动生成标准工艺路线
- **工时估算**: 输入工序/模具参数，自动估算标准工时
- **异常分析**: 输入异常现象，自动分析原因及处理建议
- **术语标准化**: 多工厂自定义别名通过映射表自动转换
- **结构化API**: 通过 FastAPI 提供 JSON 格式推理接口，可直接对接MES系统

## 项目特点

- **轻量级**: CPU即可训练/推理，普通笔记本即可运行
- **私有化**: 内网离线部署，数据安全可控
- **可扩展**: 模块化设计，支持新增语料快速重训
- **企业级**: YAML配置管理、日志系统、单元测试、Docker部署
- **现代架构**: RoPE + RMSNorm + SwiGLU + GQA + KV Cache

## 模型架构

参考 MiniMind 项目，采用主流小模型架构：

| 组件 | 实现 | 说明 |
|------|------|------|
| 归一化 | RMSNorm | 替代LayerNorm，无需均值中心化，计算更快 |
| 位置编码 | RoPE (旋转位置编码) | 支持长度外推，推理更灵活 |
| 前馈网络 | SwiGLU | gate_proj × SiLU ⊙ up_proj → down_proj |
| 注意力 | GQA (分组查询注意力) | n_heads=4, n_kv_heads=2，KV缓存减半 |
| 推理加速 | KV Cache | 历史KV缓存，每步只计算最新token |
| 权重共享 | Embedding ↔ lm_head | 参数量减少约30% |
| 生成策略 | Temperature + Top-K + Top-P + Repetition Penalty | 多种采样策略抑制重复 |

**模型参数**: ~2M (d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, vocab_size≈229)

## 语料格式

采用 JSONL (JSON Lines) 格式，每行一个JSON对象，对应单一任务：

```jsonl
{"task":"route","mold_type":"塑胶模","cavity":"2腔","material":"P20","output":"CNC粗加工→CNC精加工→热处理→EDM放电→抛光→钳工组装→试模"}
{"task":"hours","mold_type":"压铸模","process":"CNC粗加工","output":"8小时"}
{"task":"issue","symptom":"试模飞边","mold_type":"塑胶模","output":"分型面贴合不良、锁模力不足|处理建议|安排钳工配模、重新调整锁模参数"}
```

训练时自动转换为 `|task|...|output|...|end|` 格式，推理时遇到 `|end|` 自动停止。

## 快速开始

### 1. 安装依赖

```bash
pip install -e ".[dev,api]"
```

### 2. 语料清洗（JSONL验证）

```bash
python scripts/clean_data.py --input data/raw/corpus.jsonl --output data/processed/cleaned_corpus.jsonl
```

### 3. 训练模型

```bash
python scripts/train.py --config configs/train.yaml
```

### 4. 推理测试

```bash
# 使用预设prompt
python scripts/infer.py --config configs/train.yaml

# 自定义prompt
python scripts/infer.py --config configs/train.yaml --prompt "|task|route|塑胶模|2腔|P20|output|"
```

### 5. 启动API服务

```bash
python scripts/serve.py --config configs/train.yaml --host 0.0.0.0 --port 8000
```

## API接口

| 端点 | 方法 | 说明 | 请求示例 |
|------|------|------|---------|
| `/route` | POST | 工艺路线生成 | `{"mold_type":"塑胶模","cavity":"2腔","material":"P20"}` |
| `/hours` | POST | 工时估算 | `{"mold_type":"压铸模","process":"CNC粗加工"}` |
| `/issue` | POST | 异常分析 | `{"symptom":"试模飞边","mold_type":"塑胶模"}` |
| `/map-terms` | POST | 术语标准化 | `{"text":"粗铣加工完成"}` |
| `/health` | GET | 健康检查 | - |
| `/generate` | POST | 通用生成 | `{"prompt":"|task|route|..."}` |

## 项目结构

```
mes_mold_model/
├── configs/              # 配置文件
│   ├── base.yaml         # 基础模型配置
│   ├── train.yaml        # 训练配置
│   └── term_mapping.json # 工厂术语映射表
├── data/
│   ├── raw/              # 原始语料 (JSONL)
│   └── processed/        # 清洗后语料 (自动生成)
├── src/mes_mold/         # 核心源码
│   ├── config/           # 配置管理 (YAML + dataclass)
│   ├── data/             # 数据处理 (JSONL清洗/字符分词/数据集)
│   ├── model/            # Transformer模型 (RoPE/RMSNorm/SwiGLU/GQA)
│   ├── training/         # 训练器 (AdamW/CosineLR/早停/检查点)
│   ├── inference/        # 推理引擎 (KV Cache/多种采样/重复惩罚)
│   └── api/              # FastAPI服务 (结构化JSON端点)
├── scripts/              # CLI脚本
│   ├── clean_data.py     # 语料清洗/JSONL验证
│   ├── train.py          # 训练
│   ├── infer.py          # 推理测试
│   └── serve.py          # API服务
├── tests/                # 单元测试
├── checkpoints/          # 模型检查点
└── logs/                 # 训练日志
```

## 技术演进对比

### 架构对比（原始方案 → 当前方案）

| 组件 | 原始方案 | 当前方案（参考MiniMind） |
|------|---------|------------------------|
| 归一化 | LayerNorm | **RMSNorm**（无需均值中心化） |
| 位置编码 | 正弦固定编码 | **RoPE**（支持长度外推） |
| 前馈网络 | 2层MLP (Linear→GELU→Linear) | **SwiGLU** (gate×SiLU ⊙ up → down) |
| 注意力 | 标准MHA | **GQA** (KV头数减半) |
| 推理加速 | 无 | **KV Cache**（只算最新token） |
| 输出层 | 独立lm_head | **权重绑定**（embedding=lm_head） |

### 工程化对比

| 改进项 | 原始方案 | 当前方案 |
|--------|---------|---------|
| 配置管理 | Python dict硬编码 | YAML + dataclass类型安全 |
| 项目结构 | 扁平 | src/ 标准包结构 + pyproject.toml |
| 语料格式 | 纯文本长句 | **JSONL结构化格式** |
| 训练 | 基础循环 | AdamW + CosineLR + 梯度裁剪 + 早停 |
| 推理 | 贪心解码 | Temperature/Top-K/Top-P/重复惩罚 |
| 生成控制 | 无停止标记 | **\|end\| 标记**，自动停止 |
| 部署 | 无 | FastAPI结构化端点 + Docker |
| 测试 | 无 | pytest单元测试 |

## 术语映射

在 `configs/term_mapping.json` 中配置多工厂别名映射：

```json
{
  "工序映射": { "粗铣": "CNC粗加工", "精铣": "CNC精加工" },
  "模具类型映射": { "注塑模": "塑胶模", "塑料模": "塑胶模" },
  "异常映射": { "刀具坏了": "刀具磨损", "试模出边": "试模飞边" }
}
```

## 许可证

MIT
