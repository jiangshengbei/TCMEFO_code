from config import *
from utils import set_logger
from vocabulary import Vocabulary
import pandas as pd
from torch.utils.data import Dataset, DataLoader

'''
定义数据集 
- mode 参数，这个类是训练和测试公用的，所以定义一个参数来区分加载哪个文件,默认值是训练集。
- base_len 参数，用来定义句子的参考长度默认值是50（切分句子），特殊情况再稍做处理。
'''


class NERDataset(Dataset):
    def __init__(self, vocab, mode='train', base_len=50):
        super().__init__()
        self.base_len = base_len
        if mode == 'train':
            sample_path = TRAIN_SAMPLE_PATH
        elif mode == 'test':
            sample_path = TEST_SAMPLE_PATH
        elif mode == 'dev':
            sample_path = DEV_SAMPLE_PATH
        else:
            raise ValueError("mode must be one of train, dev, or test")
        self.data = pd.read_csv(sample_path)  # 加载标注好的数据
        # 将word2id和label2id定义为类的成员变量，存到self里之后就不用每次都调用两个get方法
        self.word2id = vocab.word2id
        self.label2id = vocab.label2id
        self.get_points()

    def get_points(self):
        '''
        采用等长切分，每隔base_len个字切分一次。
        但有一种情况需要处理，切点上是非O标签，则需要将切点往后移动，直达O标签为止（避免切到实体上）。
        Returns:self.points=[0，50，102，140]
        '''
        self.points = [0]
        i = 0
        while True:
            # 判断是否为结尾 最后一次切分
            if i + self.base_len >= len(self.data):
                self.points.append(len(self.data))
                break
            # 判断切分位置是否为O标签 不是则继续后移
            if self.data.loc[i + self.base_len, 'label'] == 'O':
                i += self.base_len
                self.points.append(i)
            else:
                i += 1

    def __len__(self):
        # 计算共有多少个句子的方法  points列表长度-1
        return len(self.points) - 1

    def __getitem__(self, index):
        # 此时的__getitem__方法还有问题，即拿到的单个句子向量长度不都是50，转tensor会报错。
        # 该方法将长文本切分成了单句，但每个句子长度又不完全一样。
        # 取到单个句子的方法  index即points的索引
        df = self.data[self.points[index]:self.points[index + 1]]
        # 先对df切片 拿到第index个句子的word和label并转为向量
        word_unk_id = self.word2id[WORD_UNK]
        label_o_id = self.label2id['O']
        # 列表推导式 ：先循环word取到w，get方法若w存在则取到其id，否则是未知id
        input_ids = [self.word2id.get(w, word_unk_id) for w in df['word']]
        label_ids = [self.label2id.get(l, label_o_id) for l in df['label']]
        return input_ids, label_ids


# 在批处理时，要求每个batch的句子长度必须一致，所以我们需要填充 PAD，来保证句子每个batch的句子长度一样。
# 需要在 DataLoader 批量加载数据阶段，填充 PAD 来保证批数据长度一致，且需要记录 MASK（在后续模型 CRF 阶段计算损失时，可以通过MASK，将填充的 PAD 数值忽略掉，以消除填充值 PAD 的影响。）。
def collate_fn(batch):
    # collate_fn是一个回调函数：填充PAD和设置MASK都是在这个函数中实现（类似web的中间件，从数据进来到返回中间对数据的处理）回调函数只需要传一个函数名。
    # key定义排序规则：len（x[0]）表示以元组第一个元素长度排序。倒序从大到小
    batch.sort(key=lambda x: len(x[0]), reverse=True)
    # 倒序后第一个即最长句子
    max_len = len(batch[0][0])
    input_ids = []
    label_ids = []
    input_mask = []
    for item in batch:
        # item是input_ids和label_ids的元组
        # 最长的句子减去该句长度即需要填充的长度
        pad_len = max_len - len(item[0])
        # word填充PAD
        input_ids.append(item[0] + [WORD_PAD_ID] * pad_len)
        # label填充O
        label_ids.append(item[1] + [LABEL_O_ID] * pad_len)
        # mask掉填充的字符，即原先的句子长度填1，后面我们填充的为0；
        input_mask.append([1] * len(item[0]) + [0] * pad_len)

    # 最后把数据转为模型需要的tensor形式。mask转为byte或bool型是CRF的要求,取决于pytorch版本。
    return torch.tensor(input_ids), torch.tensor(label_ids), torch.tensor(input_mask).bool()


if __name__ == '__main__':
    set_logger(LOG_PATH)
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_vocab(data)
    vocab.generate_label(data)
    # vocab.save_vocab_label()

    train_dataset = NERDataset(vocab=vocab, mode='train', base_len=15)
    print(train_dataset.word2id)
    print(train_dataset.label2id)
    print(train_dataset.data.head())

    train_dataloader = DataLoader(train_dataset, batch_size=32, collate_fn=collate_fn, shuffle=True)
    # 迭代DataLoader对象
    for data in train_dataloader:
        # 在每次迭代中处理数据
        print(data)
        exit()
