import os
import shutil
def delete_already_file(dir):
    if not os.path.exists(dir):
        return False
    if os.path.isfile(dir):
        os.remove(dir)
        return
    for i in os.listdir(dir):
        t = os.path.join(dir, i)
        if os.path.isdir(t):
            delete_already_file(t)#重新调用次方法
        else:
            os.unlink(t)
    #os.rmdir(dir) #递归删除目录下面的空文件

def move_files(src_dir, dest_dir):
    """
    将src_dir目录下的所有文件移动到dest_dir目录下。

    :param src_dir: 源目录路径
    :param dest_dir: 目标目录路径
    """
    # 确保源目录存在
    if not os.path.exists(src_dir):
        print(f"源目录 {src_dir} 不存在")
        return

    # 确保目标目录存在，如果不存在则创建
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    # 获取源目录下的所有文件和子目录
    items = os.listdir(src_dir)

    for item in items:
        src_item_path = os.path.join(src_dir, item)
        dest_item_path = os.path.join(dest_dir, item)

        # 检查是否为文件
        if os.path.isfile(src_item_path):
            # 移动文件
            shutil.move(src_item_path, dest_item_path)
            print(f"文件 {item} 已从 {src_dir} 移动到 {dest_dir}")
        elif os.path.isdir(src_item_path):
            # 如果是目录，递归处理
            move_files(src_item_path, dest_item_path)

path_parent = './datasets/'
train = "train"
val_xml = "val/annotations"
val_label = "val/labels"
val_label_cache = "val/labels.cache"
runs = "./runs"
delete_already_file(path_parent+train)
delete_already_file(path_parent+val_xml)
delete_already_file(path_parent+val_label)
delete_already_file(path_parent+val_label_cache)
delete_already_file(runs)

src_directory = './model'
dest_directory = '../train_res_model'
#move_files(src_directory, dest_directory)