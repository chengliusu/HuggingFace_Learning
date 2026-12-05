# 作者: 橙流苏
# 2026年12月03日22时08分26秒
# 强扭的瓜不甜，但解渴


from datasets import load_dataset

# 默认将数据分成两部分存放，原始数据文件默认路径 ~/.cache/huggingface/hub；
# 处理后的缓存文件：为加速读取，库会把数据转换成Arrow格式（一种高效内存/磁盘格式），默认路径 ~/.cache/huggingface/datasets
dataset = load_dataset("./datasets/imdb")

# 这里将imdb数据集显式保存在imdb_arrow文件夹下
dataset.save_to_disk("./datasets/imdb_arrow")

print(dataset)

print(dataset["train"][0])

print(dataset["train"].features)


# 首次加载：datasets 会下载原始数据，转成 Arrow 格式，存到本地缓存目录（默认 ~/.cache/huggingface/datasets/
# from modelscope.msdatasets import MsDataset
#
# # 加载训练集
# train_data = MsDataset.load('./datasets/imdb', split='train')
# # 也可以加载测试集
# test_data = MsDataset.load('modelscope/imdb', split='test')


# 数据预处理
# from datasets import load_dataset
"""load_dataset 是专门用来“从零开始”解析数据的（比如读 CSV、JSON，或者解析旧版脚本）。
而你现在的 imdb_arrow 已经是 datasets 库最底层的缓存格式了，相当于已经是“加工好的成品”。
如果再用 load_dataset 去套，它会找不到解析脚本而报错"""
from datasets import load_from_disk
from transformers import AutoTokenizer

# dataset = load_dataset("./datasets/imdb_arrow/imdb")
# 路径直接指向包含 dataset_dict.json 的那个文件夹
dataset = load_from_disk("./datasets/imdb_arrow")

tokenizer = AutoTokenizer.from_pretrained(
    "./checkpoints/bert-base-uncased"
)

def preprocess_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

tokenized_dataset = dataset.map(
    # 遍历数据集中的每一条文本，调用 preprocess_function（里面通常包含了上一步的 tokenizer(...)），
    # 把文本变成数字 ID，并生成一个全新的、可以直接喂给模型的 Tokenized 数据集。
    preprocess_function,
    batched=True
)

print(tokenized_dataset["train"][0])


# 只取部分数据进行实验
train_dataset = tokenized_dataset["train"].select(
    range(2000)
)

eval_dataset = tokenized_dataset["test"].select(
    range(500)
)