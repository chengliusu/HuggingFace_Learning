这是一个HuggingFace基础学习！
创建虚拟环境  python -m venv .venv
    -m venv 以模块方式运行标准库中的venv虚拟环境工具
    .venv   虚拟环境的目标目录名，创建后会生成一个.venv文件夹
激活当前文件虚拟环境  source .venv/bin/activate
退出当前虚拟环境    deactivate
删除虚拟环境目录    rm -rf .venv
    -r  recursive   递归删除目录及其所有子目录（文件、子目录、隐藏文件）
    -f  force       强制删除，不提示确认，忽略不存在的文件，不报错
    意思：把.venv目录连同里面所有东西直接删掉，不询问
安装PyTorch依赖     pip3 install torch torchvision
安装HuggingFace相关库    pip install -U transformers datasets accelerate evaluate huggingface_hub
    torch           深度学习框架
    transformers    模型加载、推理和训练
    datasets        数据集加载与处理
    accelerate      训练设备管理与加速
    evaluate        模型评价指标
    huggingface_hub 模型下载和上传 

使用ModelScope（魔塔）下载模型
    pip install modelscope
    modelscope download --model AI-ModelScope/bert-base-uncased --local_dir ./checkpoints/bert-base-uncased
使用ModelScope（魔塔）终端下载数据集
    modelscope download --dataset 'modelscope/imdb' --local_dir './datasets/imdb'
ModelScope（魔塔）下载的数据集有问题，需要注意（指定datasets版本）
    pip uninstall datasets -y
    pip install "datasets==2.21.0"