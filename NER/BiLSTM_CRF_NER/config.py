'''
配置文件  定义常量和超参数
# 作者：刘泽宇
# 创建日期：2023年11月7日
'''

# 训练数据集
TRAIN_SAMPLE_PATH = r'D:\医学数据\tianjin_data\命名实体识别基线模型\BiLSTM_CRF_NER\data\陕西数据_持续时间\train.csv'
# 测试数据集
TEST_SAMPLE_PATH = r'D:\医学数据\tianjin_data\命名实体识别基线模型\BiLSTM_CRF_NER\data\陕西数据_持续时间\dev.csv'
# 验证数据集
DEV_SAMPLE_PATH = r'D:\医学数据\tianjin_data\命名实体识别基线模型\BiLSTM_CRF_NER\data\陕西数据_持续时间\dev.csv'


# #词表路径
# VOCAB_PATH = './dataset/output_症状_舌脉/vocab.txt'
# #标签表路径
# LABEL_PATH = './dataset/output_症状_舌脉/label.txt'

#词表路径
VOCAB_PATH = './data/output_持续时间/vocab.txt'
#标签表路径
LABEL_PATH = './data/output_持续时间/label.txt'

# 训练好的模型存放地址
MODEL_DIR = 'model_shanxi/ckpt_持续时间/'
# 日志存放地址
LOG_PATH = 'logger/train.log'

# 填充字符  保证句子长度相等
WORD_PAD = '<PAD>'
# 训练时未见过的未知字符
WORD_UNK = '<UNK>'

# 词表大小  汉语常见字也就3000个
VOCAB_SIZE = 4000

# 跟输出的词表中保持一致 PAD 0，UNK 1
WORD_PAD_ID = 0
WORD_UNK_ID = 1

# 跟输出的词表中保持一致  O为0
LABEL_O_ID = 0

# 转换的词向量的维度 300维
EMBEDDING_DIM = 300
# LSTM输出的隐层的大小
HIDDEN_SIZE = 128

# 学习率
LR = 5e-5
BATCH_SIZE = 32
# 迭代轮数
EPOCH_NUMS = 30

DROPOUT_PROBABILITY = 0.3
MIN_EPOCH_NUM = 10
PATIENCE = 0.0002
PATIENCE_NUM = 5
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# DEVICE = 'cpu'