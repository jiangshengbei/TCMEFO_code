import torch.nn as nn
from transformers import BertModel
from config import *
from utils import set_logger
from vocabulary import Vocabulary
import torch

# 定义BERT模型
class Bert(nn.Module):
    def __init__(self, bert_model, num_labels):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model) #加载预训练bert模型
        self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob) #bert层的dropout
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def remove_masks(self, predictions, attention_mask):
        """
             根据attention_mask展平并过滤掉被mask的预测，同时将标签索引转换为标签。
             Args:
                 predictions (torch.Tensor): 模型的预测结果，形状为[batch_size, sequence_length]。
                 attention_mask (torch.Tensor): attention mask，形状为[batch_size, sequence_length]。

             Returns:
                 active_predictions:List[List[int]]: 处理后的预测结果和真实标签，二维列表形式。
             """
        # 使用mask直接过滤predictions
        active_predictions = []
        for sample_pred, sample_mask in zip(predictions, attention_mask):
            sample_active_pred = sample_pred[sample_mask == 1].tolist()
            active_predictions.append(sample_active_pred)
        return active_predictions

    def forward(self, input_ids, attention_mask, labels=None):
        '''
        Args:
            input_ids: 填充后的id  [batch_size, max_len]
            attention_mask:
            labels:
        Returns:
        不带crf层的输出返回的是一个tensor[batch_size, seq_len]矩阵中所有序列一样长，因为是有填充的，需要添加去除mask的逻辑
        '''
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # 经过self.bert后 input_ids才变为768维
        sequence_output = bert_output.last_hidden_state #或bert_output[0]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        #如果传入真实labels则计算损失 否则进行预测
        '''
        logits: 这是模型的输出，其形状通常是 [batch_size, sequence_length, num_labels]。这里 num_labels 是可能标签的数量。logits 包含了模型对于每个输入token属于每个标签类别的预测得分。
        logits.view(-1, self.classifier.out_features): 这个操作将 logits 重塑（flatten）为二维张量，其形状是 [batch_size * sequence_length, num_labels]。这是因为交叉熵损失函数期望得到的输入是二维的，其中第一个维度是批次中所有样本的累积，第二个维度是类别得分。
        labels: 这是真实的标签数据，其形状通常是 [batch_size, sequence_length]。
        labels.view(-1): 这个操作将 labels 也重塑为一维张量，其长度是 batch_size * sequence_length。这样做是为了与重塑后的 logits 对齐，使每个输入token的预测得分都有一个对应的真实标签。
        '''
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            # 忽略掩码为0的部分
            active_loss = attention_mask.view(-1) == 1
            active_logits = logits.view(-1, self.classifier.out_features)[active_loss]
            active_labels = labels.view(-1)[active_loss]
            loss = loss_fct(active_logits, active_labels)
            return loss
        else:
            # 预测：选取概率最高的标签
            predictions = torch.argmax(logits, dim=2)

            '''
            假设 logits 的形状为 [2, 5, 3]（即2个样本，每个样本有5个token，每个token有3种可能的标签）。
            当调用 torch.argmax(logits, dim=2) 时，PyTorch会在每个 [5, 3] 形状的切片上找到最大值的索引。这意味着对于每个token，都会在3个标签得分中找到最高的一个，并返回其索引。
            结果将是一个形状为 [2, 5] 的张量，其中包含了每个token最可能的标签索引。
            '''
            return self.remove_masks(predictions, attention_mask)





if __name__ == '__main__':
    set_logger(LOG_PATH)
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_label(data)
    model = Bert(bert_model=bert_model,
                 num_labels=vocab.label_size())
    model.to(DEVICE)
    print(model)
    exit()

