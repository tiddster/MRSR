import json
from collections import Counter

from tqdm import tqdm

path = "K:\\_Dataset\\Amazon\\Books.json"
user_data = {}
user_list = []
item_data = {}
item_list = []
data_list = []
with open(path, 'r', encoding='utf-8') as f:
    while True:
        line_data = f.readline()
        if line_data:
            data = json.loads(line_data)  # 把读取的一行的json数据加载出来
            user_id, item_id = data["reviewerID"], data["asin"]
            user_list.append(user_id)
            item_list.append(item_id)
            data_list.append(data)
        else:
            break

user_data = Counter(user_list)
buss_data = Counter(item_list)
print(user_data)

final_user = []
final_buss = []
cnt = 0
with open(f"K:\\_Dataset\\Amazon\\Books_20.json", 'w', encoding='utf-8') as write_f:
    for data in tqdm(data_list):
        user_id, item_id = data["reviewerID"], data["asin"]
        if user_data[user_id] >= 20 and buss_data[item_id] >= 20:
            final_user.append(user_id)
            final_buss.append(item_id)
            cnt += 1
            json_str = json.dumps(data)
            write_f.write(json_str)
            write_f.write("\n")
print(len(list(set(final_user))))
print(len(list(set(final_buss))))
print(cnt)