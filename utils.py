import torch

from torchinfo import summary
import time

"""
储存成log形式
"""
def test_log(config, result):
    #---------------------设计log的内容---------------------------
    #---------time&result-----------
    now_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    #--------------title----------------
    log = ""
    log += "==========================================================================================\n"
    log += f"{config.model_name:70s} {now_time}\n"
    log += "==========================================================================================\n"
    log += f"{result[0]:.4f} {result[1]:12.4f} {result[2]:12.4f}\n"
    #-------------------config---------------------
    log += "==========================================================================================\n"
    log += "CONFIG                VALUE\n"
    log += "==========================================================================================\n"
    for item in vars(config).items():
        log += f"{str(item[0]):22s}{str(item[1])}\n"

    #-------------------------输出到文件-------------------------------
    with open(f"./{config.model}/Results/{config.file_name}/{config.model_name} {now_time}.txt", 'w') as file:
        file.write(log)

"""
初始化模型的gpu数据
"""
def init_gpu_data(config, data):
    user_reviews, item_reviews, user_masks, item_masks, overall, uid, iid = data
    user_reviews, item_reviews = user_reviews.cuda(device=config.device_id), item_reviews.cuda(device=config.device_id)
    user_masks, item_masks = user_masks.cuda(device=config.device_id), item_masks.cuda(device=config.device_id)
    uid, iid = uid.cuda(device=config.device_id), iid.cuda(device=config.device_id)
    overall = torch.tensor(overall, dtype=torch.float).cuda(device=config.device_id)
    return user_reviews, item_reviews, user_masks, item_masks, overall, uid, iid