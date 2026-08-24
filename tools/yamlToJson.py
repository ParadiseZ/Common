import yaml
import json

def is_valid_value(value):
    # 检查值是否为数字或字符串
    return isinstance(value, (int, float, str))

def filter_yaml_data(data):
    # 递归地过滤数据
    if isinstance(data, dict):
        return {k: filter_yaml_data(v) for k, v in data.items() if is_valid_value(v) or isinstance(v, (dict, list))}
    elif isinstance(data, list):
        return [filter_yaml_data(item) for item in data if is_valid_value(item) or isinstance(item, (dict, list))]
    else:
        return data

def yaml_to_json(file_path):
    # 从文件中读取YAML数据
    with open(file_path, 'r', encoding='utf-8') as file:
        yaml_data = yaml.safe_load(file)
    
    # 过滤数据
    filtered_data = filter_yaml_data(yaml_data)
    
    # 将过滤后的数据转换为JSON字符串
    json_str = json.dumps(filtered_data, indent=4, ensure_ascii=False)
    
    return json_str

# 示例文件路径
file_path = './config/coco8.yaml'

# 调用函数转换YAML到JSON
json_data = yaml_to_json(file_path)

# 输出JSON字符串
print(json_data)