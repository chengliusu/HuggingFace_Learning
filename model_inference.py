# 作者: 橙流苏
# 2026年12月03日21时50分50秒
# 强扭的瓜不甜，但解渴


import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)

model_name = "./checkpoints/bert-base-uncased"

# 1. 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
print(f"the type of tokenizer is {type(tokenizer)}")    # <class 'transformers.models.bert.tokenization_bert.BertTokenizer'>

# 2. 加载预训练模型
model = AutoModel.from_pretrained(model_name)
print(f"the type of the model is {type(model)}")    # <class 'transformers.models.bert.modeling_bert.BertModel'>

# 3. 输入文本
text = "Deep learning is very interesting."

# 4. 文本编码
"""
input_ids：文本对应的数字 ID。101 是 [CLS]，1045 是 "I"，2293 是 "love"，2009 是 "it"，102 是 [SEP]。
attention_mask：1 代表真实的词，0 代表补齐的无效词（[PAD]）。
token_type_ids：全 0，因为只有一句话
{
    # 形状: [2, 7] -> 2句话，每句话长度补齐到7
    'input_ids': tensor([
        [ 101, 2023, 3185, 2003, 2307,  999,  102], # "This movie is great!"
        [ 101, 1045, 5223, 2023, 2143, 1012,  102]  # "I hate this film."
    ]),
    # 形状: [2, 7]
    'token_type_ids': tensor([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]
    ]),
    # 形状: [2, 7] -> 注意掩码
    'attention_mask': tensor([
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1]
    ])
}
"""
inputs = tokenizer(
    # 例：text = ["This movie is great!", "I hate this film."]
    text,
    # return_tensors="pt"：告诉分词器返回 PyTorch 的张量（pt 代表 PyTorch）。
    # 如果你用 TensorFlow 就写 "tf"，用 NumPy 就写 "np"。因为你要用 BERT 模型，所以这里用 pt
    return_tensors="pt",
    # padding=True：自动补齐。一个 batch 里，如果句子有长有短，它会自动在短句后面补上 [PAD]，让所有句子长度一样，方便矩阵运算。
    # 补到 batch 里最长的那句的长度
    padding=True,
    # truncation=True：自动截断。BERT 的最大输入长度是 512。
    # 如果有的影评特别长，超过 512 个 token，它会自动把超出的部分切掉，防止报错
    truncation=True
)
print(f"the type of the inputs is {type(inputs)}")  # <class 'transformers.tokenization_utils_base.BatchEncoding'>

# 5. 模型推理
model.eval()

with torch.no_grad():
    """inputs = {
        "input_ids": torch.tensor([[101, 2003, 102]]),
        "attention_mask": torch.tensor([[1, 1, 1]])
    }"""
    outputs = model(**inputs)

# 6. 查看输出
print("输入形状：", inputs["input_ids"].shape)

print("输出形状：", outputs.last_hidden_state.shape)

print("CLS 特征形状：", outputs.last_hidden_state[:, 0, :].shape)