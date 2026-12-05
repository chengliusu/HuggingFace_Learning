# 作者: 橙流苏
# 2026年12月04日12时16分25秒
# 强扭的瓜不甜，但解渴


import numpy as np

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

# =========================
# 1. 加载数据集
# =========================

dataset = load_from_disk("./datasets/imdb_arrow")
# imdb影评：text字段为影评内容；label为影评正负0、1表示
print(type(dataset))

# 加载的imdb_arrow是经过datasets库处理后的完整数据集字典（DatasetDict）
# 在这个字典里，train和test是两个独立的键（Key），这也是机器学习领域最标准的数据划分方式
# dataset_dict.json文件，就是用来记录这三个划分的索引文件
train_dataset = dataset["train"].select(
    range(2000)
)

eval_dataset = dataset["test"].select(
    range(500)
)

# =========================
# 2. 加载 Tokenizer
# =========================

model_name = "./checkpoints/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# =========================
# 3. 数据预处理
# =========================

# 预处理函数
def preprocess_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=256
    )

train_dataset = train_dataset.map(
    preprocess_function,
    batched=True
)

eval_dataset = eval_dataset.map(
    preprocess_function,
    batched=True
)

# =========================
# 4. 数据整理
# =========================

# 用空格进行数据校对
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# =========================
# 5. 加载模型
# =========================

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)

# =========================
# 6. 定义评价指标
# =========================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = np.mean(predictions == labels)

    return {
        "accuracy": accuracy
    }

# =========================
# 7. 训练参数
# =========================

training_args = TrainingArguments(
    # Hugging Face Trainer 在训练过程中自动生成的“检查点”（Checkpoint）
    output_dir="./outputs/bert_imdb",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=1,

    eval_strategy="epoch",

    save_strategy="epoch",

    logging_steps=50,

    report_to="none",

    use_cpu=True,  # 强制使用 CPU
)

# =========================
# 8. 创建 Trainer
# =========================

trainer = Trainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=eval_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)

# =========================
# 9. 开始训练
# =========================

trainer.train()
"""
等价于下面的循环
for epoch in range(num_epochs):

for inputs, labels in train_loader:

    optimizer.zero_grad()

    outputs = model(inputs)

    loss = criterion(outputs, labels)

    loss.backward()

    optimizer.step()
"""

# =========================
# 10. 模型评估
# =========================

results = trainer.evaluate()

print(results)

# =========================
# 11. 保存模型
# =========================

trainer.save_model("./outputs/final_model")

tokenizer.save_pretrained("./outputs/final_model")