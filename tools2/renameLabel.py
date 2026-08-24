import os
import glob
import json


def renameLabel(path):
    result = ""
    with open(path, 'r', encoding='utf-8') as file:
        settings = file.readlines()
        for i,line in enumerate(settings):
            result += "  "+str(i)+": "+line+"\n"
        return result

if __name__ == "__main__":
    #rename_into_name()
    print("重命名完成")