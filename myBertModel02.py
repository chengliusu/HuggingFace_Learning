# 作者: 橙流苏
# 2026年12月04日19时20分38秒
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
    DataCollatorWithPadding,
    AutoModel
)
from datasets import load_from_disk

# -----------------------------------------------------------------------------------------------------
dataset = load_from_disk("./datasets/imdb_arrow")
train_dataset = dataset["train"].select(range(2000))

model_name = "./checkpoints/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512)


# token化的训练集数据
train_tokenized = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["text"]
)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

train_loader = DataLoader(
    train_tokenized,
    batch_size=16,  # 每次喂给模型 16 条数据
    shuffle=True,  # 训练集必须打乱顺序
    collate_fn=data_collator  # 关键：指定整理器
)


# -----------------------------------------------------------------------------------------------------


class MyBertModel(nn.Module):

    def __init__(self, model_name, output_dim=2):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_dim = self.encoder.config.hidden_size

        dropout_prob = (self.encoder.config.classifier_dropout
                        if self.encoder.config.classifier_dropout is not None
                        else self.encoder.config.hidden_dropout_prob)

        # 与 BertForSequenceClassification 保持一致
        self.dropout = nn.Dropout(dropout_prob)

        self.head = nn.Linear(
            hidden_dim,
            output_dim
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        features = outputs.last_hidden_state[:, 0, :]

        logits = self.head(features)

        return logits


model = MyBertModel(
    "./checkpoints/bert-base-uncased"
)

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


device = "cpu"
model.to(device)

output_dir = "./outputs/mybert_ckpt"
os.makedirs(output_dir, exist_ok=True)

save_steps = 250

global_step = 0
start_epoch = 0
num = 1
num_epochs = 3

for epoch in range(start_epoch, num_epochs):

    total_loss = 0.0

    model.train()

    for batch in train_loader:
        if num == 1:
            print(batch.keys())
            num += 1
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

        global_step += 1

        total_loss += loss.item()

        if global_step % save_steps == 0:

            checkpoint_path = os.path.join(output_dir, f"checkpoint-{global_step}.path")

            save_checkpoint(model=model,
                            optimizer=optimizer,
                            epoch=epoch,
                            global_step=global_step,
                            loss=loss.item(),
                            save_path=checkpoint_path)

    avg_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch + 1}, "
          f"Average Loss: {avg_loss:.4f}")

    # 每轮结束保存一次(这是最新检查点，会覆盖)
    save_checkpoint(model, optimizer, epoch, global_step, avg_loss, os.path.join(output_dir, "latest_checkpoint.pth"))

final_dir = "./outputs/mybert_final"
os.makedirs(final_dir, exist_ok=True)

# 训练结束后
print("正在转换为标准 Hugging Face 模型格式...")
std_model = AutoModelForSequenceClassification.from_pretrained(
    "./checkpoints/bert-base-uncased",
    num_labels=2
)

# 预训练bert主体
std_model.bert.load_state_dict(model.encoder.state_dict())

# 分类头
std_model.classifier.load_state_dict(model.head.state_dict())

std_model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)
"""以后可直接：
model = AutoModelForSequenceClassification.from_pretrained(
    "./outputs/mybert_final"
    )
加载自己训练的模型"""


# model.eval()
# std_model.eval()
#
# test_batch = next(iter(train_loader))
#
# input_ids = test_batch["input_ids"].to(device)
# attention_mask = test_batch["attention_mask"].to(device)
#
# with torch.no_grad():
#
#     my_logits = model(
#         input_ids,
#         attention_mask
#     )
#
#     hf_logits = std_model(
#         input_ids=input_ids,
#         attention_mask=attention_mask
#     ).logits
#
# # 这里是取前两个样本的logits
# print("自定义模型输出:", my_logits[:2])
# print("HF模型输出:", hf_logits[:2])
#
# print(f"自定义模型的所有输出：{my_logits[:, :2]}")
#
# print(
#     "最大误差:",
#     (my_logits - hf_logits).abs().max().item()
# )