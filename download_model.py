# 作者: 橙流苏
# 2026年12月03日20时33分01秒
# 强扭的瓜不甜，但解渴


from huggingface_hub import snapshot_download


"""
snapshot_download是huggingface_hub库提供的一个函数，把Hugging Face仓库在某个时刻的完整文件“快照”下载到本地
snapshot（快照）：指仓库在某一版本下的全部文件状态————包括模型权重、配置、分词器文件、README等，一整套
download（下载）：把这些文件拉到本地磁盘
    它不是“只下某个文件”的接口，而是整个仓库级别的下载器
    
repo_id     Hugging Face Repository ID，组织名/模型名
local_id    指定下载到哪个本地目录；不写则落到默认缓存 ~/.cache/huggingface/hub
"""


model_path = snapshot_download(
    repo_id="google-bert/bert-base-uncased",
    local_dir="./checkpoints/bert-base-uncased"
)

print("模型保存位置：", model_path)