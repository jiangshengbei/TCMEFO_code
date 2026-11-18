import torch.nn as nn
from transformers import BertModel
from config import *
from torchcrf import CRF
from utils import set_logger
from vocabulary import Vocabulary

# 定义BERT-CRF模型
class BertCRF(nn.Module):
    def __init__(self, bert_model, num_labels):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model)
        self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob) #bert层的dropout  下面lstm可以直接加dropout参数
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        '''
        Args:
            input_ids: 填充后的id  [batch_size, max_len]
            attention_mask:
            labels:
        Returns：
        带crf层的输出都已经解码，即List[List[int]]  每个列表不一样长，因为已经去除了mask对应的标签 [[3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3], [0, 0, 2, 2, 2, 2, 0, 0, 3, 3, 0, 3, 2, 2, 2, 3]...]
        '''
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 经过self.bert后 input_ids才变为768维
        sequence_output = bert_output.last_hidden_state #或bert_output[0]
        sequence_output = self.dropout(sequence_output)
        emissions = self.classifier(sequence_output)
        #如果传入真实labels则计算损失 否则进行预测
        if labels is not None:
            loss = -self.crf(emissions, labels, mask=attention_mask)  # 注意：可能需要调整为bool类型，取决于PyTorch版本
            return loss
        else:
            predictions = self.crf.decode(emissions, mask=attention_mask)  # 注意：同上
            return predictions


if __name__ == '__main__':
    set_logger(LOG_PATH)
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_label(data)
    model = BertCRF(bert_model=bert_model,
                 num_labels=vocab.label_size())
    model.to(DEVICE)
    print(model)
    exit()