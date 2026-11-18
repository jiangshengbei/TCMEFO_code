import torch.nn as nn
from utils import set_logger
from vocabulary import Vocabulary
from config import *
from torchcrf import CRF


class BiLSTMCRF(nn.Module):
    # 继承一个nn.Module
    def __init__(self,num_labels, embedding_size, hidden_size, vocab_size, drop_out):
        # 调用父类的构造方法
        super(BiLSTMCRF, self).__init__()
        # Embedding操作：词典大小‘词向量维度；PAD的id
        self.embed = nn.Embedding(vocab_size, embedding_size, WORD_PAD_ID)
        # LSTM参数：第一个是词向量的维度；LSTM输出的隐层的大小；第一个维度表示每个batch的大小；双向LSTM的设置
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size,
            num_layers=2,
            dropout=drop_out,
            batch_first=True,
            bidirectional=True,
        )

        # 加一个linear层：将LSTM输出的隐层，转为目标大小,*2是因为双向LSTM有两个方向
        self.hidden2tag = nn.Linear(2 * hidden_size, num_labels)
        # 实例化CRF模型：输出的都是31
        self.crf = CRF(num_labels, batch_first=True)

    # LSTM特征提取的方法：
    def _get_lstm_feature(self, input_ids):
        print(input_ids.shape)
        embeddings = self.embed(input_ids)
        print(embeddings.shape)
        # 只关注每个字对应的一个输出用out接收，隐层并不关心，就忽略掉。
        sequence_output, _ = self.lstm(embeddings)
        # print(sequence_output.shape)
        # exit()
        emissions = self.hidden2tag(sequence_output)#输出每个标签的得分
        return emissions

    def forward(self, input_ids, input_mask):
        # 两个参数  mask是之后CRF需要用到的
        emissions = self._get_lstm_feature(input_ids)
        return self.crf.decode(emissions, input_mask)

    # 损失函数的定义  也可以在模型外面  这里放一起方便管理
    def loss_fn(self, input_ids, label_ids, input_mask):
        y_pred = self._get_lstm_feature(input_ids)
        return -1*self.crf.forward(y_pred, label_ids, input_mask, reduction='mean')


if __name__ == '__main__':
    set_logger(LOG_PATH)
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_vocab(data)
    vocab.generate_label(data)
    # model
    model = BiLSTMCRF(embedding_size=EMBEDDING_DIM,
                      hidden_size=HIDDEN_SIZE,
                      drop_out=DROPOUT_PROBABILITY,
                      vocab_size=vocab.vocab_size(),
                      num_labels=vocab.label_size())
    model.to(DEVICE)
    print(model)
    exit()

