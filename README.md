# HuggingFace 基础学习

## 一、虚拟环境管理

### 创建虚拟环境
```bash
python -m venv .venv
```
- `-m venv`：以模块方式运行标准库中的 venv 虚拟环境工具
- `.venv`：虚拟环境的目标目录名，创建后会生成一个 `.venv` 文件夹

### 激活当前文件虚拟环境
```bash
source .venv/bin/activate
```

### 退出当前虚拟环境
```bash
deactivate
```

### 删除虚拟环境目录
```bash
rm -rf .venv
```
- `-r`（recursive）：递归删除目录及其所有子目录（文件、子目录、隐藏文件）
- `-f`（force）：强制删除，不提示确认，忽略不存在的文件，不报错
- 意思：把 `.venv` 目录连同里面所有东西直接删掉，不询问

---

## 二、依赖安装

### 安装 PyTorch 依赖
```bash
pip3 install torch torchvision
```

### 安装 HuggingFace 相关库
```bash
pip install -U transformers datasets accelerate evaluate huggingface_hub
```

| 库 | 说明 |
|---|---|
| `torch` | 深度学习框架 |
| `transformers` | 模型加载、推理和训练 |
| `datasets` | 数据集加载与处理 |
| `accelerate` | 训练设备管理与加速 |
| `evaluate` | 模型评价指标 |
| `huggingface_hub` | 模型下载和上传 |

---

## 三、使用 ModelScope（魔塔）下载

### 安装 ModelScope
```bash
pip install modelscope
```

### 下载模型
```bash
modelscope download --model AI-ModelScope/bert-base-uncased --local_dir ./checkpoints/bert-base-uncased
```

### 终端下载数据集
```bash
modelscope download --dataset 'modelscope/imdb' --local_dir './datasets/imdb'
```

### 注意事项
> ⚠️ ModelScope（魔塔）下载的数据集有问题，需要注意（指定 datasets 版本）

```bash
pip uninstall datasets -y
pip install "datasets==2.21.0"
```