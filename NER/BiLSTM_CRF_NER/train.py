from prettytable import PrettyTable
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from data_loader import *
from utils import *
from model import *
from config import *


def epoch_train(train_loader, model, optimizer, device, epoch, scheduler):
# def epoch_train(train_loader, model, optimizer, device, epoch):
    '''
    训练一个epoch，并计算一个轮次的损失
    Args:
        epoch:第几个轮次
    Returns: 训练集上的损失
    '''
    # set model to training mode
    model.train()


    # 打印每个epoch开始时的学习率
    current_lr = optimizer.param_groups[0]['lr']
    logging.info("Epoch: {} - Start Learning Rate: {}".format(epoch, current_lr))

    train_loss = 0.0
    for idx, batch_samples in enumerate(tqdm(train_loader)):
        input_ids, label_ids, input_mask = batch_samples
        input_ids = input_ids.to(device)
        label_ids = label_ids.to(device)
        input_mask = input_mask.to(device)
        loss = model.loss_fn(input_ids, label_ids, input_mask)
        train_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # # 打印每个batch后的学习率
        # batch_lr = optimizer.param_groups[0]['lr']
        # logging.info("Epoch: {} - Batch: {} - Learning Rate: {}".format(epoch, idx, batch_lr))

    train_loss = float(train_loss) / len(train_loader)
    logging.info("epoch: {}, train loss: {}".format(epoch, train_loss))


def evaluate(dev_loader, model, id2label, device, epoch):
    '''
    在验证集上评估，
    Returns:计算验证集上的损失  返回真实标签列表和预测标签列表
    '''
    logging.info("evaluating...")
    # set model to eval mode
    model.eval()
    # step number in one epoch: 336
    dev_loss = 0.0
    # 存真实标签序列
    y_true_list = []
    # 存预测标签序列
    y_pred_list = []
    # 指定不进行梯度计算（没有反向传播也会计算梯度，增大GPU开销
    with torch.no_grad():
        for idx, batch_samples in enumerate(tqdm(dev_loader)):
            input_ids, label_ids, input_mask = batch_samples
            input_ids = input_ids.to(device)
            label_ids = label_ids.to(device)
            input_mask = input_mask.to(device)
            y_pred = model(input_ids, input_mask)
            loss = model.loss_fn(input_ids, label_ids, input_mask)
            dev_loss += loss.item()
            for lst in y_pred:
                y_pred_list.append([id2label[i] for i in lst])
            for y, m in zip(label_ids, input_mask):
                y_true_list.append([id2label[i] for i in y[m == True].tolist()])

    dev_loss = float(dev_loss) / len(dev_loader)
    logging.info("epoch: {}, dev loss: {}".format(epoch, dev_loss))
    return y_true_list, y_pred_list


def train(train_loader, dev_loader, model, id2label, optimizer, device, scheduler):
    """train the model and evaluate model performance"""
    best_val_f1 = 0.0
    best_epoch = 0  # Initialize a variable to store the epoch of the best F1 score
    patience_counter = 0
    # start training
    for epoch in range(1, EPOCH_NUMS + 1):
        # epoch_train(train_loader, model, optimizer, device, epoch, scheduler)
        epoch_train(train_loader, model, optimizer, device, epoch, scheduler)
        with torch.no_grad():
            y_true_list, y_pred_list = evaluate(dev_loader, model,id2label, device, epoch)
            report_dict = report(y_true_list, y_pred_list, output_dict=True)
            # print(report(y_true_list, y_pred_list))
            # logging.info(report(y_true_list, y_pred_list))
            # 创建表格对象
            table = PrettyTable()
            table.field_names = ['Class', 'Precision', 'Recall', 'F1-Score', 'Support']
            # 填充表格数据
            for class_name, metrics in report_dict.items():
                precision = "{:.3f}".format(metrics['precision'])
                recall = "{:.3f}".format(metrics['recall'])
                f1_score = "{:.3f}".format(metrics['f1-score'])
                support = metrics['support']
                table.add_row([class_name, precision, recall, f1_score, support])

            # 输出表格
            # logging.info(table)
            for row in str(table).split('\n'):
                logging.info(row)
            val_f1 = report_dict["macro avg"]["f1-score"]
            improve_f1 = val_f1 - best_val_f1
            # 有提升
            if improve_f1 > 1e-5:
                # 如果有提升，则更新最高f1
                best_val_f1 = val_f1
                best_epoch = epoch # Update the best epoch when a new best F1 score is found
                # 这里是缓存的整个模型而不是模型的参数。
                # 检查目录是否存在，如果不存在则创建
                if not os.path.exists(MODEL_DIR):
                    os.makedirs(MODEL_DIR)
                torch.save(model.state_dict(), MODEL_DIR + f'model_{epoch}.pth')
                logging.info("Current val f1: {}".format(val_f1))
                logging.info("Best val f1: {}".format(best_val_f1))
                logging.info(f"Best val f1 was observed at epoch: {best_epoch}")
                logging.info("-------------Save best model!-------------")
                if improve_f1 < PATIENCE:
                    patience_counter += 1
                else:
                    patience_counter = 0
            # 没有提升
            else:
                logging.info("Current val f1: {}".format(val_f1))
                logging.info("Best val f1: {}".format(best_val_f1))
                logging.info(f"Best val f1 was observed at epoch: {best_epoch}")
                patience_counter += 1

            # Early stopping and logging best f1
            if (patience_counter >= PATIENCE_NUM and epoch > MIN_EPOCH_NUM) or epoch == EPOCH_NUMS:
                break
    logging.info("Training Finished!")
    logging.info("Best val f1: {}".format(best_val_f1))
    logging.info(f"Best val f1 was observed at epoch: {best_epoch}")




if __name__ == '__main__':
    set_logger(LOG_PATH)
    # 生成词表和标签表
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_vocab(data)
    vocab.generate_label(data)

    train_dataset = NERDataset(vocab=vocab, mode='train', base_len=50)
    dev_dataset = NERDataset(vocab=vocab,mode='dev', base_len=50)
    train_size = len(train_dataset)
    dev_size = len(dev_dataset)
    logging.info(f"length of train_dataset:{train_size}")
    logging.info(f"length of dev_dataset:{dev_size}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=collate_fn,
    )

    # model
    model = BiLSTMCRF(embedding_size=EMBEDDING_DIM,
                      hidden_size=HIDDEN_SIZE,
                      drop_out=DROPOUT_PROBABILITY,
                      vocab_size=vocab.vocab_size(),
                      num_labels=vocab.label_size())
    model.to(DEVICE)
    logging.info(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_steps_per_epoch = train_size // BATCH_SIZE  # 计算每个epoch的训练步数 即iterations
    # get_cosine_schedule_with_warmup 是一个创建余弦退火调度器的函数，这种调度器会在初期的预热阶段逐渐增加学习率，然后根据余弦函数逐渐减少学习率。
    # -num_warmup_steps: 预热阶段的步数。在这里，它被设置为总训练轮数（config.epoch_num）的十分之一，乘以每个epoch的训练步数。即在初始10%的训练期间，学习率会逐渐增加。
    # -num_training_steps: 总的训练步数，等于总训练轮数乘以每个epoch的训练步数。
    scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                num_warmup_steps=(EPOCH_NUMS // 20) * train_steps_per_epoch,
                                                num_training_steps=EPOCH_NUMS * train_steps_per_epoch)
    # train(train_loader=train_loader, dev_loader=dev_loader, id2label=vocab.id2label, model=model, optimizer=optimizer, device=DEVICE, scheduler=scheduler)

    # 尝试使用StepLR学习率调度器
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    # step_size=5意味着每5个epoch后学习率乘以0.1
    train(train_loader=train_loader, dev_loader=dev_loader, id2label=vocab.id2label, model=model, optimizer=optimizer, device=DEVICE,scheduler=scheduler)
