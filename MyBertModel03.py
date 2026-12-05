# 作者: 橙流苏
# 2026年12月04日22时08分47秒
# 强扭的瓜不甜，但解渴


import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 如果你在国内，强烈建议开启镜像，否则下载极易中断
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import (
    AutoTokenizer,
    AutoModel,
    DataCollatorWithPadding
)
from datasets import load_from_disk

# ==========================================
# 1. 从远端拉取数据集和分词器
# ==========================================
# 从 Hugging Face 远端直接拉取 IMDB
print("正在加载 IMDB 数据集...")
dataset = load_from_disk("./datasets/imdb_arrow")

# 为了测试速度，依然截取 2000 条
train_dataset = dataset["train"].select(range(500))
eval_dataset = dataset["test"].select(range(100))

# 从远端拉取 BERT 分词器
model_name = "./checkpoints/bert-base-uncased"
print(f"正在加载分词器: {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)


# ==========================================
# 数据预处理
# ==========================================
def preprocess_function(examples):
    result = tokenizer(examples["text"], truncation=True, max_length=256)
    # 这里修改的标签名不重要，重要的是修改了。label列必须要添加到分词器中
    result["labels"] = examples["label"]
    return result


# 批量处理数据
print("正在处理数据集...")
train_tokenized = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["text", "label"]
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

train_loader = DataLoader(
    train_tokenized,
    batch_size=16,
    shuffle=True,
    collate_fn=data_collator
)


# ==========================================
# 2. 从远端拉取模型
# ==========================================
class MyBertModel(nn.Module):
    def __init__(self, model_name, output_dim=2):
        super().__init__()
        # 自动从远端下载模型权重
        print(f"正在加载模型底座: {model_name}...")
        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_dim = self.encoder.config.hidden_size
        dropout_prob = (self.encoder.config.classifier_dropout
                        if self.encoder.config.classifier_dropout is not None
                        else self.encoder.config.hidden_dropout_prob)

        self.dropout = nn.Dropout(dropout_prob)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        features = outputs.last_hidden_state[:, 0, :]
        features = self.dropout(features)
        logits = self.head(features)
        return logits


model = MyBertModel(model_name)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

# ==========================================
# 3. 训练准备
# ==========================================
# if torch.cuda.is_available():
#     device = torch.device("cuda")
# elif torch.backends.mps.is_available():
#     device = torch.device("mps")
# else:
#     device = torch.device("cpu")
device = "cpu"
model.to(device)
print(f"当前设备: {device}")

save_steps = 25
output_dir = "./outputs/mybert_ckpt"
os.makedirs(output_dir, exist_ok=True)

start_epoch = 0
num_epochs = 3
global_step = 0

# ==========================================
# tqdm进度条
# ==========================================
from tqdm import tqdm

# todo 计算总步数（用于进度条准确显示）：所有样本*循环次数（totally false）-> batch总数 * epoch循环次数
"""
len(train_loader)返回的是batch的数量（即迭代次数），而非样本总数
原因：DataLoader 实现了 __len__,其定义即：len(train_loader) = ceil(len(train_loader)/batch_size)
"""
total_steps = len(train_loader) * num_epochs

# 创建全局进度条
progress_bar = tqdm(total=total_steps, desc="Training")

# ==========================================
# 4. 开始训练
# ==========================================
for epoch in range(start_epoch, num_epochs):
    total_loss = 0.0
    model.train()

    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        # 进度条更新 1 步
        progress_bar.update(1)

        # 实时显示当前的 Loss 到进度条后面（可选）
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        global_step += 1
        total_loss += loss.item()

        print(f"global的值：{global_step}，save_steps的值：{save_steps}")


        if global_step % save_steps == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint-{global_step}.pth")
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item()
            }, checkpoint_path)
            print(f"已保存检查点: {checkpoint_path}")

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}, Average Loss: {avg_loss:.4f}")

    latest_path = os.path.join(output_dir, "latest_checkpoint.pth")
    torch.save({
        'epoch': epoch + 1,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss
    }, latest_path)
    print(f"已保存最新检查点: {latest_path}")

progress_bar.close()  # 训练结束后关闭

print("训练完成！")