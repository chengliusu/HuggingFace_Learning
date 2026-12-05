# 作者: 橙流苏
# 2026年12月04日13时03分53秒
# 强扭的瓜不甜，但解渴


import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from transformers import AutoModel
from datasets import load_from_disk

dataset = load_from_disk("./datasets/imdb_arrow")
train_dataset = dataset["train"].select(range(2000))

model_name = "./checkpoints/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# ==========================================
# 1. 预处理与分词（如果在前面已经写过，可以跳过）
# ==========================================
def preprocess_function(examples):
    """
    examples:
    {
        "text": ["第一句影评...", "第二句影评..."],
        "label": [0, 1]
    }
    因为传入的是列表，分词器会启动批量处理（Fast Tokenizer 的多线程加速）。它把这一批文本里的每一个词切开，查表变成 ID，并把它们打包成字典
    字典：
    {
        'input_ids': [
            [101, 1045, 2293, 2009, 102],           # 短句
            [101, 2023, 3185, 2003, 2307, 999, 102] # 稍长的句子
        ],
        'token_type_ids': [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0]
        ],
        'attention_mask': [                 # 1表示真实文本内容，0通常代表填充部分
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1]
        ]
    }"""
    # 注意：这里不要写 padding=True，把补齐交给 DataCollator
    result = tokenizer(examples["text"], truncation=True, max_length=512)
    # 2. 把原来的 label 赋值给 labels，一起返回
    result["labels"] = examples["label"]
    return result

# 将 text 转为 input_ids。由于你的 batch 里需要 "labels" 字段，
# 建议把原始字段名改一下（remove_columns 会把原来的 text 和 label 删掉，并替换成 tokenize 的输出）
"""
默认以每批1000条的的规模抓取原始数据（因为batched=True）
把这1000条文本作为一个列表，丢给你的preprocess_function函数
函数里的tokenizer瞬间把这1000条文本切成token ID
map把返回的ID直接写入到一块新的Arrow格式缓存文件中（在磁盘上，而非内存里）
接着抓下一批，知道处理完所有数据
这就是为什么不手写for循环处理每一条数据，map底层效率极高，且不占内存
"""
train_tokenized = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["text", "label"] # 删掉原始文本和无用列
)
# train_tokenized = train_tokenized.rename_column("label", "labels") # 如果没删 label，把这列重命名为 labels

# ==========================================
# 2. 构建 DataCollator 和 DataLoader
# ==========================================
# 动态补齐器：负责把当前 batch 里的句子补到一样长，并转成 Tensor
data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

# 构建 DataLoader
train_loader = DataLoader(
    train_tokenized,
    batch_size=16,          # 每次喂给模型 16 条数据
    shuffle=True,           # 训练集必须打乱顺序
    collate_fn=data_collator # 关键：指定整理器
)

class MyBertModel(nn.Module):

    def __init__(self, model_name, output_dim=2):

        super().__init__()

        # 加载 Hugging Face 预训练模型
        # AutoModel是“裸”的与训练底座，而AutoModelForSequenceClassification是
        # 在AutoModel的基础上额外在底座上加了一个“分类头”，专门用来做分类任务，可通过num_labels定义分类数量
        # 加载预训练权重时，底座部分正常加载，但新加的分类头是随机初始化的，必须通过训练来学习
        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_dim = self.encoder.config.hidden_size

        # 自定义预测头
        self.head = nn.Linear(
            hidden_dim,
            output_dim
        )

    def forward(self, input_ids, attention_mask):

        # BERT 特征提取
        outputs = self.encoder(
            input_ids=input_ids,
            # 形状为 [batch_size, seq_len]，由0和1组成，告诉编码器哪些位置是真实的词，哪些是补齐的废料[PAD]
            attention_mask=attention_mask
        )

        # 提取 CLS(classification) 特征
        # outputs是一个对象，里面最核心的是last_hidden_state，形状[batch_size, seq_len, 768]
        # [CLS]位置的768维向量，是整句话的全局语意表示（句向量）
        features = outputs.last_hidden_state[:, 0, :]

        # 通过一个线性层变成二分类
        logits = self.head(features)

        return logits


model = MyBertModel(
    "./checkpoints/bert-base-uncased"
)
device = "cpu"
model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

criterion = nn.CrossEntropyLoss()

# 保存检查点
def save_checkpoint(
    model,
    optimizer,
    epoch,
    global_step,
    loss,
    save_path
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "loss": loss,

        # 保存完整模型参数(同时保存 model.encoder, model.head)
        "model_state_dict": model.state_dict(),

        # 保存优化器状态
        "optimizer_state_dict": optimizer.state_dict(),
    }

    torch.save(checkpoint, save_path)

    print(f"Checkpoint saved: {save_path}")

# 加载检查点
def load_checkpoint(
    model,
    optimizer,
    checkpoint_path,
    device
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1
    global_step = checkpoint["global_step"]

    print("Checkpoint loaded!")
    print("Start epoch:", start_epoch)
    print("Global step:", global_step)
    print("Previous loss:", checkpoint["loss"])

    return start_epoch, global_step

# 定义保存路径和步数
output_dir = "./outputs/mybert_ckpt"
save_steps = 250
global_step = 0

for epoch in range(3):

    total_loss = 0.0
    model.train()

    for batch in train_loader:

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        logits = model(
            input_ids,
            attention_mask
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        # 3. 步数 +1
        global_step += 1

        # ==========================================
        # 4. 核心：手动保存检查点
        # ==========================================
        # if global_step % save_steps == 0:
        #     checkpoint_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
        #     os.makedirs(checkpoint_dir, exist_ok=True)
        #
        #     # 1. 存底座（HF格式）
        #     model.encoder.save_pretrained(checkpoint_dir)
        #     # 2. 存头 + 优化器（原生 PyTorch 格式，名字区分开）
        #     torch.save({
        #         'head_state_dict': model.head.state_dict(),
        #         'optimizer_state_dict': optimizer.state_dict()
        #     }, os.path.join(checkpoint_dir, "train_state.pt"))
        #
        #     print(f"已保存检查点: {checkpoint_dir}")

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)  # 🚨 计算平均
    print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")

final_dir = "./outputs/mybert_final"
from transformers import AutoModelForSequenceClassification

# 训练结束后
print("正在转换为标准 Hugging Face 模型格式...")
std_model = AutoModelForSequenceClassification.from_pretrained(
    "./checkpoints/bert-base-uncased",
    num_labels=2
)
# 把训练好的 encoder 和 head 的权重装进去
std_model.bert.load_state_dict(model.encoder.state_dict())
std_model.classifier.load_state_dict(model.head.state_dict())

os.makedirs(final_dir, exist_ok=True)
std_model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)