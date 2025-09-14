import json
import random

path="P:\RecommandOnTransformer\dataset\AppInformation-washed-append.json"
with open(path, 'r', encoding='utf-8') as fp:
    data_list = []
    allLibraries = []
    count = 0
    sum = 0
    for line in fp.readlines():
        json_data = json.loads(line)
        listL = json_data['libraries']
        if listL is not None:
            allLibraries += listL
            sum += len(listL)
        count += 1
    librariesSet = list(set(allLibraries))

with open(path, 'r', encoding='utf-8') as fp:
    for linee in fp.readlines():
        json_data = json.loads(linee)
        listL = json_data['libraries']

        chosen = random.sample(librariesSet, 10)
        if listL is not None:
            for l in listL:
                p = {}
                p["package"] = json_data["package"]
                p["shortDescription"] = json_data["shortDescription"]
                p['library'] = l
                p['is_use'] = 1
                data_list.append(p)

        for l in chosen:
            p = {}
            p["package"] = json_data["package"]
            p["shortDescription"] = json_data["shortDescription"]
            p['library'] = l
            p['is_use'] = 0
            data_list.append(p)

def save_data():
    print("-----随机化数据集-----")
    json_path = f"AppInformation-washed-append-pre.json"
    with open(json_path, "w") as outFile:  # 用追加的方式打开要写入的文件，没有会自动创建
        for i in data_list:
            json_str = json.dumps(i)
            outFile.write(json_str + '\n')