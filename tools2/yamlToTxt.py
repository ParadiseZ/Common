import os
import sys
import yaml


def yaml_to_txt(yaml_path: str, output_path: str = None) -> str:
    """
    读取 YAML 配置文件中的标签 (names)，在相同目录下生成同名 .txt 文件。
    每行仅包含一个标签名称，顺序与 YAML 中定义的类别索引一致。

    :param yaml_path: 输入的 yaml 文件路径 (如 img.yaml)
    :param output_path: 可选的输出 txt 路径，默认为同目录下同名的 .txt 文件
    :return: 生成的 txt 文件路径
    """
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"未找到 YAML 配置文件: {yaml_path}")

    # 读取并解析 YAML 文件
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"YAML 文件格式不正确，解析结果应为字典对象: {yaml_path}")

    if 'names' not in data:
        raise KeyError(f"YAML 配置文件中未找到 'names' 字段: {yaml_path}")

    names_data = data['names']
    labels = []

    # 解析 names 字段（支持字典或列表格式）
    if isinstance(names_data, dict):
        # 字典格式：按类别序号数值大小排序
        def parse_key(k):
            try:
                return int(k)
            except (ValueError, TypeError):
                return k

        sorted_keys = sorted(names_data.keys(), key=parse_key)
        for k in sorted_keys:
            val = names_data[k]
            labels.append(str(val).strip() if val is not None else "")
    elif isinstance(names_data, list):
        # 列表格式：保持原有顺序
        for item in names_data:
            labels.append(str(item).strip() if item is not None else "")
    else:
        raise TypeError(f"'names' 字段类型必须为 dict 或 list，实际为: {type(names_data)}")

    # 确定输出 txt 文件路径（同目录、同名、后缀为 .txt）
    if not output_path:
        base_name, _ = os.path.splitext(yaml_path)
        output_path = f"{base_name}.txt"

    # 写入 txt 文件，一行一个标签
    with open(output_path, 'w', encoding='utf-8') as f:
        for label in labels:
            f.write(f"{label}\n")

    print(f"成功将 '{yaml_path}' 的标签提取至: '{output_path}' (共 {len(labels)} 个标签)")
    return output_path


def find_default_yaml() -> str:
    """寻找默认的 img.yaml 路径"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        # 当前工作目录下的常见相对路径
        os.path.join(os.getcwd(), 'datasets', 'conf', 'img.yaml'),
        os.path.join(os.getcwd(), 'conf', 'img.yaml'),
        os.path.join(os.getcwd(), 'img.yaml'),
        # 脚本上级目录下的路径
        os.path.normpath(os.path.join(script_dir, '..', 'datasets', 'conf', 'img.yaml')),
        os.path.normpath(os.path.join(script_dir, '..', 'conf', 'img.yaml')),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return ""


def main():
    target_path = None
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    else:
        target_path = find_default_yaml()
        if not target_path:
            print("用法: python yamlToTxt.py <yaml文件路径或目录路径>")
            print("未找到默认的 datasets/conf/img.yaml 文件。")
            return

    if os.path.isdir(target_path):
        # 如果传入的是目录，转换该目录下所有 yaml / yml 文件
        yaml_files = [f for f in os.listdir(target_path) if f.lower().endswith(('.yaml', '.yml'))]
        if not yaml_files:
            print(f"目录 '{target_path}' 下没有找到任何 YAML 文件。")
            return
        for file in yaml_files:
            full_path = os.path.join(target_path, file)
            yaml_to_txt(full_path)
    elif os.path.isfile(target_path):
        yaml_to_txt(target_path)
    else:
        print(f"错误: 路径不存在: {target_path}")


if __name__ == "__main__":
    main()
