# 作者: 橙流苏
# 2026年12月03日21时22分21秒
# 强扭的瓜不甜，但解渴


from transformers import AutoModel
#
model_name = "./checkpoints/bert-base-uncased"

# AutoModel是一个自动模型加载接口（它会根据模型仓库中的config.json，自动识别模型架构并创建对应模型）
model = AutoModel.from_pretrained(model_name)

print(model)

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "./checkpoints/bert-base-uncased"
)

text = "Deep learning is very interesting."

inputs = tokenizer(text)

print(inputs)
"""
input_ids = inputs["input_ids"]：文本经过分词后得到的Token编号
token_type_ids = inputs["token_type_ids"]：区分句子A和句子B，具体取决于模型
attention_mask：区分有效Token和填充Token
{
    'input_ids': [101, ... , 102],
    'token_type_ids': [0, ...],
    'attention_mask': [1, ...]
}
"""

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"]
)

print(tokens)