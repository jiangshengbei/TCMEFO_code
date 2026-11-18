import os
import re
import pandas as pd
from tqdm import tqdm
from utils import set_logger
from vocabulary import Vocabulary
from config import *
'''
预测前要先清洗文本 去掉换行、制表等空白符号
预测位置发生错乱不是英文 而是空格的原因
”上肢颤抖“病史十余年，未予诊治否认脑出血  引号错乱的会识别错  换行制表符会识别错
'''
def remove_whitespace(text):
    # 遇到复杂的病历文本包括大量换行、制表符而训练集中没有见过可能标错
    # 使用正则表达式匹配所有空白字符并替换为空字符串
    # \s 匹配任何空白字符；+ 表示匹配一次或多次
    if pd.isna(text):
        return text
    cleaned_text = re.sub(r'\s+', '', text)
    return cleaned_text


class Predict():
    def __init__(self, ner_model, load_model_path, vocab):
        self.device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
        self.id2word, self.word2id = vocab.get_vocab()
        self.id2label, self.label2id = vocab.get_label()
        self.model = ner_model
        self.model.eval()

    def tokenize_sentences(self, texts):
        '''
        处理多个句子  堆叠为一个batch"
        Args:
            texts: 不同句子的列表，如texts = ["今天天气真好", "我们去公园玩吧", "晚上吃什么好呢"]
        Returns:input_ids, input_mask
        '''

        # max_len = max([len(text) for text in texts if pd.notnull(text) and str(text).strip()])
        # input_ids = torch.tensor(
        #     [self.pad([self.word2id.get(w, WORD_UNK_ID) for w in text], max_len) for text in texts]).to(self.device)
        # input_mask = torch.tensor([[1] * len(text) + [0] * (max_len - len(text)) for text in texts]).bool().to(self.device)
        # return input_ids, input_mask

        # 注意：在predict函数中调用tokenize_sentences前进行texts的筛去空值操作
        # 计算非空字符串的最大长度
        max_len = max(len(text) for text in texts)

        input_ids = torch.tensor(
            [self.pad([self.word2id.get(w, WORD_UNK_ID) for w in text], max_len) for text in texts]
        ).to(self.device)
        input_mask = torch.tensor(
            [[1] * len(text) + [0] * (max_len - len(text)) for text in texts]
        ).bool().to(self.device)

        return input_ids, input_mask

    def pad(self, lst, length):
        """填充或截断列表到指定长度"""
        return lst[:length] + [WORD_PAD_ID] * (length - len(lst))


    def predict_batch(self, texts, remove_white=False):
        """批量预测——预测全部的 I I  BB也看作一个实体"""
        # 预先为每个输入文本初始化空的预测结果
        batch_predictions = []

        # 仅对非空和非空字符串的文本进行处理
        # valid_texts = [text for text in texts if pd.notnull(text) and str(text).strip()]
        # 是否去除文本中的空白
        if remove_white:
            texts = [remove_whitespace(text) for text in texts]

        valid_texts = [text for text in texts if pd.notnull(text) and str(text).strip()]

        if not valid_texts:
            batch_predictions = ['' for _ in texts]
            return batch_predictions  # 如果所有输入都是空的，则直接返回空的预测结果列表

        input_ids, input_mask = self.tokenize_sentences(valid_texts)

        with torch.no_grad():  # 在预测时不计算梯度
            y_pred = self.model(input_ids, input_mask) #得到一个batch的预测list[list[int]]


        # 确保预测结果的数量与输入文本的数量相匹配
        assert len(y_pred) == len(valid_texts), "预测结果的数量与输入文本的数量不匹配"
        # print(f"预测句子数：{len(y_pred)}")

        valid_text_idx = 0  # 用于跟踪非空文本在原始列表中的位置
        for idx, sentence in enumerate(texts):
            # 检查句子是否是NaN或为空
            if pd.isna(sentence) or not str(sentence).strip():
                batch_predictions.append('')  # 对于NaN或空的句子，添加空列表作为预测结果
                continue  # 跳过当前循环的剩余部分

            labels = [self.id2label[label_id] for label_id in y_pred[valid_text_idx]] #只有句子非空才增加valid_text_idx索引 保证索引不会超出
            valid_text_idx += 1  # 更新非空文本的索引

            i = 0
            res = []

            while i < len(labels):
                if labels[i] != 'O':  # 非'O'标签表示实体的开始
                    if labels[i].startswith('B'):
                        prefix, name = labels[i].split('-')
                        start = end = i
                        i += 1
                        # 找到实体的结尾  注意：可能出现咳嗽咳痰 BEBE这种
                        while i < len(labels) and (labels[i] == ('I-' + name) or labels[i] == ('E-' + name)):
                            end = i
                            i += 1
                        entity = sentence[start:end + 1]
                        res.append({
                            "entity": entity,
                            "label": name,
                            "pos_start": start,
                            "pos_end": end
                        })
                    else:
                        i += 1
                else:
                    i += 1

            batch_predictions.append(res)
        return batch_predictions


    # def tokenize_sentence(self, text):
    #     '''
    #     预测单个句子
    #     Args:
    #         text: str（单个句子）
    #     Returns:input_ids, input_mask
    #
    #     '''
    #     # 处理unkown的字符 避免keyerror char2id = {"[PAD]": 0, "[UNK]": 1, "[START]": 2, "[END]": 3}
    #     input_ids = torch.tensor([[self.word2id.get(w, WORD_UNK_ID) for w in text]]).to(DEVICE)
    #     input_mask = torch.tensor([[1] * len(text)]).byte().to(DEVICE)
    #     return input_ids, input_mask

    # def predict(self, text):
    #     """预测"""
    #     # 对句子进行分句并且tokenize
    #     input_ids, input_mask = self.tokenize_sentence(text)
    #
    #     y_pred = self.model(input_ids, input_mask)[0]
    #     labels = [self.id2label[l] for l in y_pred]
    #     i = 0
    #     res = []
    #     entity = {}
    #     while i < len(labels):
    #         # 如果不是O  则说明实体chunk开始
    #         if labels[i] != 'O':
    #             if labels[i].startswith('B'):
    #                 prefix, name = labels[i].split('-')
    #                 start = end = i
    #                 i += 1
    #                 while i < len(labels) and (labels[i] == 'I-' + name or labels[i] == 'E-' + name):
    #                     end = i
    #                     i += 1
    #                 entity = text[start:end + 1]
    #                 label = name
    #                 res.append({
    #                     "entity": entity,
    #                     "label": label,
    #                     "pos_start": start,
    #                     "pos_end": end
    #                 })
    #
    #         else:
    #             i += 1
    #     return res



if __name__ == '__main__':
    '''
    预测时 记得将服务器的词表、标签表更新到本地...
    '''
    set_logger(LOG_PATH)
    vocab = Vocabulary()
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    # 获取ckpt目录下所有.pth文件的路径列表
    model_list = os.listdir(MODEL_DIR)

    if len(model_list) == 0:
        print("--------No model to load !--------")
        exit(0)

    else:
        pth_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pth')]

        model_path = os.path.join(MODEL_DIR, pth_files[-1])

        # 使用哪种方法加载模型取决于训练模块中保存代码的方式

        # (1) 方法1：初始化模型并加载模型字典。当save时只保存模型参数字典（state_dict）时需要先初始化一个一样的网络结构  这种save的好处是不保存

        # model = BiLSTMCRF(bert_model=bert_model, lstm_dim=HIDDEN_SIZE, num_labels=vocab.label_size())

        # model.load_state_dict(torch.load(model_path, map_location=DEVICE))

        # （2） 方法2：直接加载整个模型，保存了模型结构的文件

        model = torch.load(model_path, map_location=DEVICE)

        predictor = Predict(ner_model=model, load_model_path=model_path, vocab=vocab)

        print(f"load model from {model_path}")


    # 静滴药物后无后遗症，有”上肢颤抖“病史十余年，未予诊治否认脑出血；
    # #  不是英文 而是空格的原因
    # texts = ['舌质红，苔白，表情正常，反复腰痛，腰痛间断性发作，呈阵发性疼痛。','专科检查:胸廓正常,胸骨无叩痛。乳房正常对称，呼吸运动正常,肋间隙正常，语颤正常,无胸膜摩擦感，未触及皮下捻发感，叩诊清音，呼吸规整。肺下界正常，双肺呼吸音粗，双肺可闻及干湿性啰音。双侧粗测耳听力减弱。',"中医望、闻、切诊：表情痛苦，面色红，精神差,形体正常，动静姿态，语声清，无异常气味，舌质暗红，舌质红,苔黄腻,脉滑数，眠可，纳差，二便调。。",
    #     """既往史:平素身体健康状况较差，否认高血压；否认糖尿病；否认脑梗塞；否认脑出血；否认肺结核；否认肝炎；否认其它疾病；否认手术史；否认输血史；预防接种随当地进行。入院前用药清单：（患者提供的用药情况）药物名称                          	使用剂量       	使用频次       	最后用药时间       	是否继续使用       艾司西酞普兰(百适可)草酸盐片      	5 mg           	qn             	2019-08-25         	是                 氯硝西泮片 (氯硝安定)             	2 mg           	qn             	2019-08-25         	是                。舌质暗红，苔白腻，脉弦滑。头晕头痛明显减轻，无胸闷气短，无视物黑曚旋转，无双脚踩棉花感，双上肢无厥冷感，双胁部行经前胀痛明显减轻不适，纳食一般，夜寐不佳，二便调。
    # 后每遇冷热交替上述症状时有发作，均未重视未治疗。2月前患者因受凉上述症状再发，于我院积极抗感染、止咳化痰、解痉平喘等治疗，病情好转后出院；1周前患者因受凉出现咳嗽，
    # 咳痰加重，无发热、胸闷、喘息等不适，现为求进一系统治疗，门诊以“肺部感染”为诊断收入我科。""",]
    # print(texts)
    # prec = predictor.predict_batch(texts)
    # print(prec)
    #
    # exit()


    # df = pd.read_excel(r"D:\医学数据\河南项目\data_process\2013-2019年河南病历数据.xlsx")
    df = pd.read_excel(r"D:\医学数据\河南项目\A 2013至2023年呼吸科慢阻肺病历数据\data_process3\data\2013-2023呼吸慢阻肺病历数据_全10k.xlsx")
    # df = df.head(10)
    batch_size = 50  # 定义每个批次的大小

    '''
    预测单列
    '''
    # all_predictions = []
    # # 获取列的文本数据
    # texts = df['入院症见'].tolist()
    #
    #
    # # 计算需要的批次数量
    # num_batches = len(texts) // batch_size + (1 if len(texts) % batch_size else 0)
    #
    # # 分批处理
    # for batch_idx in tqdm(range(num_batches), desc=f"Predicting {'入院症见'}"):
    #     # 计算当前批次的起始和结束索引
    #     start_idx = batch_idx * batch_size
    #     end_idx = start_idx + batch_size
    #
    #     # 获取当前批次的文本
    #     batch_texts = texts[start_idx:end_idx]
    #
    #     # 对当前批次的文本进行预测
    #     batch_predictions = predictor.predict_batch(batch_texts)
    #
    #     # 将当前批次的预测结果添加到所有预测结果列表中
    #     all_predictions.extend(batch_predictions)
    #
    # assert len(all_predictions) == len(
    #     df), f"预测结果的长度与DataFrame的长度不匹配。预测结果长度: {len(all_predictions)}, DataFrame长度: {len(df)}"
    #
    # # 将预测结果作为新列添加到DataFrame中
    # df[f'入院症见_抽取结果'] = all_predictions
    # df.to_excel('./prediction_results/2013-2019年河南病历数据_NER11.xlsx', index=False)
    # exit()

    '''
    预测所有列
    '''
    # 使用tqdm遍历DataFrame的每一列
    for column in tqdm(df.columns, desc="Processing columns"):

        if column == '编号':
            continue
        # 初始化一个用于存放预测结果的列表
        all_predictions = []

        # 获取列的文本数据
        texts = df[column].tolist()

        # 计算需要的批次数量
        num_batches = len(texts) // batch_size + (1 if len(texts) % batch_size else 0)

        # 分批处理
        for batch_idx in tqdm(range(num_batches), desc=f"Predicting {column}"):
            # 计算当前批次的起始和结束索引
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size

            # 获取当前批次的文本
            batch_texts = texts[start_idx:end_idx]

            # 对当前批次的文本进行预测
            batch_predictions = predictor.predict_batch(batch_texts, remove_white=False)

            # 将当前批次的预测结果添加到所有预测结果列表中
            all_predictions.extend(batch_predictions)

        assert len(all_predictions) == len(df), f"预测结果的长度与DataFrame的长度不匹配。预测结果长度: {len(all_predictions)}, DataFrame长度: {len(df)}"

        # 将预测结果作为新列添加到DataFrame中
        df[f'{column}_抽取结果'] = all_predictions

    # 使用 apply 结合 lambda 函数和 map 替换所有的空列表为 ''
    # 使用 DataFrame.apply 方法遍历 DataFrame 的每一列（x）。
    # 对于每一列，使用 Series.map 方法应用一个 lambda 函数（y），该函数检查元素是否为空列表并相应地替换。
    df = df.apply(lambda x: x.map(lambda y: '' if y == [] else y))
    df.to_excel('./prediction_results/持续时间-NER.xlsx', index=False)
