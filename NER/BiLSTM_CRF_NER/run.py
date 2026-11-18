from transformers import get_cosine_schedule_with_warmup
from data_loader import *
from utils import *
from model import *
from config import *
from train import train
from test import test


def run():
    """train without k-fold"""
    # set the logger
    set_logger(LOG_PATH)
    # 生成词表和标签表
    vocab = Vocabulary()
    data = vocab.load_data(TRAIN_SAMPLE_PATH)
    vocab.generate_vocab(data)
    vocab.generate_label(data)
    vocab.save_vocab_label()
    logging.info("device: {}".format(DEVICE))

    # simple run without k-fold
    # build dataset
    train_dataset = NERDataset(vocab=vocab, mode='train', base_len=50)
    test_dataset = NERDataset(vocab=vocab, mode='test', base_len=50)
    dev_dataset = NERDataset(vocab=vocab, mode='dev', base_len=50)

    train_size = len(train_dataset)
    dev_size = len(dev_dataset)
    test_size = len(test_dataset)

    logging.info(f"length of train_dataset:{train_size}")
    logging.info(f"length of dev_dataset:{dev_size}")
    logging.info(f"length of test_dataset:{test_size}")
    logging.info("--------Dataset Build!--------")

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
    logging.info("--------Get Dataloader!--------")
    # model
    model = BiLSTMCRF(embedding_size=EMBEDDING_DIM,
                      hidden_size=HIDDEN_SIZE,
                      drop_out=DROPOUT_PROBABILITY,
                      vocab_size=vocab.vocab_size(),
                      num_labels=vocab.label_size())
    model.to(DEVICE)

    logging.info(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_steps_per_epoch = train_size // BATCH_SIZE #计算每个epoch的训练步数 即iterations
    # # get_cosine_schedule_with_warmup 是一个创建余弦退火调度器的函数，这种调度器会在初期的预热阶段逐渐增加学习率，然后根据余弦函数逐渐减少学习率。
    # #-num_warmup_steps: 预热阶段的步数。在这里，它被设置为总训练轮数（config.epoch_num）的十分之一，乘以每个epoch的训练步数。即在初始10%的训练期间，学习率会逐渐增加。
    # # -num_training_steps: 总的训练步数，等于总训练轮数乘以每个epoch的训练步数。
    scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                num_warmup_steps=(EPOCH_NUMS // 20) * train_steps_per_epoch,
                                                num_training_steps=EPOCH_NUMS * train_steps_per_epoch)

    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1) # 尝试使用StepLR学习率调度器  step_size=5意味着每5个epoch后学习率乘以0.1


    # Train the model
    logging.info("--------Start Training!--------")


    # train and test
    train(train_loader = train_loader, dev_loader=dev_loader, id2label=vocab.id2label, model=model, optimizer=optimizer, device=DEVICE,scheduler=scheduler)
    with torch.no_grad():
        # test on the final test set
        test(test_dataset=test_dataset, id2label=vocab.id2label, device=DEVICE)


if __name__ == '__main__':
    run()
