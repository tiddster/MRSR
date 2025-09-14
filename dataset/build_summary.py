from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

import nltk

nltk.download("punkt")


def generate_summary():
    parser = PlaintextParser.from_file("tmp.txt", Tokenizer("english"))
    stemmer = Stemmer("english")

    summarizer = LsaSummarizer(stemmer)

    summarizer.stop_words = get_stop_words("english")

    summary = summarizer(parser.document, 1)

    if len(summary) >= 1:
        final_text = summary[0]
        return final_text.__str__()
    else:
        return "ERROR"


""" ========================================================================= """
# Automotive_5
# Musical_Instruments_5
import json

file_path = "K:\_Dataset\Amazon\\Musical_Instruments_5.json"
data_list = []
with open(file_path, 'r', encoding='utf-8') as fp:
    while True:
        line_data = fp.readline()
        new_dict = {}
        if line_data:
            data = json.loads(line_data)  # 把读取的一行的json数据加载出来
            data_list.append(data)
        else:
            break

"""==============================================================="""

from tqdm import tqdm

out_path = "K:\_Dataset\Amazon\\Musical_Instruments_5_Gen_Summary.json"
with open(out_path, 'a', encoding='utf-8') as write_f:
    for data in tqdm(data_list):
        review = data["reviewText"]
        with open("tmp.txt", 'w', encoding='utf-8') as ft:
            ft.write(review)
        summary = generate_summary()
        if summary == "ERROR":
            continue
        data["summary"] = summary

        json_str = json.dumps(dict(data))
        write_f.write(json_str)
        write_f.write("\n")