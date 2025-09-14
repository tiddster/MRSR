from collections import Counter
import json
from tqdm import tqdm

path1 = "K:\_Dataset\YELP\\5_score\yelp_academic_dataset_review.json"  # 文件的存储位置
date = "2021"
user_data = {}
user_list = []
buss_data = {}
buss_list = []
right_data_list = []

cnt = 0
with open(path1, 'r', encoding='utf-8') as f:
    while True:
        line_data = f.readline()
        if line_data:
            data = json.loads(line_data)  # 把读取的一行的json数据加载出来
            user_id, buss_id = data["user_id"], data["business_id"]
            if data["date"][:4] == date:
                cnt += 1
                user_list.append(user_id)
                buss_list.append(buss_id)
                right_data_list.append(data)
        else:
            break

print(cnt)

'''
print(111)
user_data = Counter(user_list)
print(111)
buss_data = Counter(buss_list)
print(111)

final_user = []
final_buss = []
cnt = 0
with open(f"K:\_Dataset\YELP\\5_score\\yelp_academic_dataset_review_{date}_1.json", 'a', encoding='utf-8') as write_f:
    for data in tqdm(right_data_list):
        user_id, buss_id = data["user_id"], data["business_id"]
        if user_data[user_id] >= 1 and buss_data[buss_id] >= 1:
            final_user.append(user_id)
            final_buss.append(buss_id)
            cnt += 1
            json_str = json.dumps(data)
            write_f.write(json_str)
            write_f.write("\n")

print(len(list(set(final_user))))
print(len(list(set(final_buss))))
print(cnt)
'''
